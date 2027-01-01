"""语音通道层·播报：把文本合成成 Opus 帧，并按帧速匀速推给设备。

职责边界：
- 生产者 tts_loop：文本 → 合成 → Opus 帧进 frame_queue
- 消费者 send_loop：frame_queue → 匀速下发，负责 tts start/sentence_start/stop
- 收尾判定：队列空且设备缓冲播完后发 tts stop，恢复推流

状态仍留在会话对象（DeviceSession）里：轮次、播报代号、预缓冲标记等
被会话其它逻辑读写，这里只经由 host 访问，避免把状态一分为二。
"""

from __future__ import annotations

import asyncio
import logging
import time

import xiaozhi_protocol as xp
from audio.opus_codec import DEVICE_FRAME_MS, OpusStreamEncoder
from config import Config
from gateway.dsp import (
    FADE_MS,
    VAD_ECHO_GUARD_SECONDS,
    VAD_POST_PLAYBACK_GUARD_SECONDS,
    DeClicker,
    SilenceScan,
    SilenceSqueeze,
    fade_edges,
    first_loud,
    last_loud,
)
from gateway.rules import trim_candidates
from telecom.dialect import voice_of as dialect_voice

from .transport import AUDIO_PACE_FACTOR

logger = logging.getLogger(__name__)

# 合成端与发送端之间的缓冲上限（帧数）。60ms 一帧，300 帧约 18 秒音频，
# 用来吸收“星辰合成忽快忽慢”的波动，内存约 0.9MB。
FRAME_QUEUE_MAX = 300
# 星辰 TTS 从收到文字到吐出首包音频的最长等待（秒）。合成长度越久首包越晚，
# 但实测首包正常在 0.6~1.5 秒，超过 2.5 秒基本就是这条通道挂了（握手成功却
# 不出音频），继续干等只会让用户听不到声音：实测有一句等了 13.7 秒、0 帧音频，
# 用户完全没听到"已下单"那句。所以单通道首包只等 2.5 秒，超时立刻切下一条。
TTS_FIRST_CHUNK_TIMEOUT = 2.5
TTS_FIRST_CHUNK_TIMEOUT_MAX = 3.0
TTS_FIRST_CHUNK_CHARS_PER_SECOND = 20
# 首包总预算（秒）：跨通道累加，超过就直接放弃本段并走兜底提示，
# 不能因为多条通道各挂一次就把"说完话到出声"拖成十几秒。
TTS_FIRST_AUDIO_BUDGET = 4.0
# 已经开始出声后，两包音频之间允许的最长间隔（秒）。星辰偶发卡顿实测约 5 秒，
# 放宽到 5 秒续上；真断连时最多多等 5 秒。
TTS_CHUNK_TIMEOUT = 5.0
# 本段一个字都没合成出来时重试一次；还失败就播这句兜底提示，避免整句静默。
TTS_FALLBACK_HINT = "网络有点慢，请再说一遍。"
# 开播前先攒这么多帧（60ms/帧，8 帧约 0.48 秒）。星辰合成实测约 0.95 倍实时，
# 长句播到尾声会差出 0.7 秒；不预缓冲就会在句子后段断一下。
# 原来取 15 帧（0.9 秒），实测首帧因此又多等 0.9 秒（距文字下发 1.75 秒才出声）；
# 报价文案压缩后单段变短，折中取 0.48 秒，首帧提前约 0.45 秒。
PREBUFFER_FRAMES = 8
# 预缓冲最长等多久（秒）：短句合成完就直接开播，不能被这个值拖住
PREBUFFER_MAX_WAIT = 2.0
# 进入播报后等第一帧音频的最长时间。星辰首包要 1 秒以上，这段时间队列是空的，
# 绝不能当成“播完了”去下发 tts stop，否则设备退回聆听态，随后到达的整段音频
# 会被设备丢弃（表现为开头好几句话没有声音）。
SPEAK_START_TIMEOUT = 15.0
# 固定短话术的预合成缓存：第二次说同一句时直接用上次的 opus 帧，
# 屏幕显示文字的同时就能出声，不用再等 0.9 秒的星辰合成。
SPEECH_CACHE_MAX_CHARS = 40
SPEECH_CACHE_MAX_ENTRIES = 40
_SPEECH_CACHE: dict[tuple[str, str], list[bytes]] = {}
# 两包合成音频间隔超过这么久，说明是星辰那一侧在憋音频（不是我们发得慢）
TTS_CHUNK_GAP_WARN = 1.0


class Speaker:
    """播报管道：只管文本进、音频出，不认识业务。

    host 提供会话级状态（轮次、播报代号、ASR 挂起状态等）与几个回调：
    _remember_prompt/_pause_asr_for_playback/_open_asr/_end_session。
    """

    def __init__(self, host, out):
        self.host = host
        self.out = out
        self.tts_worker: asyncio.Task | None = None
        self.send_worker: asyncio.Task | None = None

    def start(self):
        self.tts_worker = asyncio.create_task(self._tts_loop())
        self.send_worker = asyncio.create_task(self._send_loop())

    async def stop(self):
        for worker in (self.tts_worker, self.send_worker):
            if worker is not None:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
        self.tts_worker = None
        self.send_worker = None

    async def _tts_loop(self):
        """生产者：把待播文本合成成 Opus 帧放进 frame_queue。

        与发送端解耦后才能“边播边合成下一段”：星辰合成速度在 0.94~1.17 倍
        实时之间波动，同步合成+发送时只要某一刻慢于实时，播放就会断粮。
        """
        host = self.host
        while True:
            turn, text = await host.tts_queue.get()
            try:
                if not host.abort_event.is_set() and turn == host.turn_id:
                    host._tts_busy = True
                    produced = await self._synthesize(text, turn)
                    if (
                        not produced
                        and turn == host.turn_id
                        and not host.abort_event.is_set()
                    ):
                        # 首包熔断后连接已关，换一条通道再合成一次，多数情况能救回来
                        logger.warning("本段没有合成出音频，重试一次：%s", text[:20])
                        produced = await self._synthesize(text, turn, remember=False)
                    if (
                        not produced
                        and turn == host.turn_id
                        and not host.abort_event.is_set()
                    ):
                        # 还失败就播一句短提示：宁可让用户重说，也不能整句静默
                        await self._speak_fallback(turn)
            except Exception:
                logger.exception("TTS 播放失败")
                # 一个字都没合成出来：别让设备停在播报态干等 SPEAK_START_TIMEOUT，
                # 把开播计时清零，收尾逻辑最多再等 0.8 秒尾音就发 tts stop、恢复推流。
                host._speak_started_at = 0.0
            finally:
                host._tts_busy = False
                host.tts_queue.task_done()

    async def _speak_fallback(self, turn: int):
        """合成彻底失败时的兜底提示，只试一次，不再递归兜底。"""
        logger.warning("TTS 连续失败，播报兜底提示：%s", TTS_FALLBACK_HINT)
        try:
            await self._synthesize(TTS_FALLBACK_HINT, turn, remember=False)
        except Exception:
            logger.warning("兜底提示也没合成出来，本次静默", exc_info=True)
            self.host._speak_started_at = 0.0

    async def _tts_stream(self, text: str, voice: str):
        """给星辰合成加超时熔断：单通道首包 2.5 秒、首包总预算 4 秒、包间隔 5 秒。

        上游 1002 时请求会挂死而不是报错，不设超时的话网关会一直等，设备端
        表现为“说完话后一直没声音、也不回到聆听”。超时后关掉连接，避免
        残留音频污染下一句。首包预算跨通道累加，防止几条通道各挂一次把
        “说完话到出声”拖成十几秒。
        """

        first_timeout = min(
            TTS_FIRST_CHUNK_TIMEOUT_MAX,
            TTS_FIRST_CHUNK_TIMEOUT + len(text) / TTS_FIRST_CHUNK_CHARS_PER_SECOND,
        )
        iterator = self.host.tts.synthesize(text, voice=voice).__aiter__()
        started = asyncio.get_running_loop().time()
        first = True
        while True:
            if first:
                left = TTS_FIRST_AUDIO_BUDGET - (
                    asyncio.get_running_loop().time() - started
                )
                if left <= 0.2:
                    logger.warning(
                        "TTS 熔断：首包总预算 %.1fs 已用完，放弃本段播报「%s」",
                        TTS_FIRST_AUDIO_BUDGET,
                        text[:20],
                    )
                    await self.host.tts.close()
                    return
                timeout = min(first_timeout, left)
            else:
                timeout = TTS_CHUNK_TIMEOUT
            try:
                pcm = await asyncio.wait_for(iterator.__anext__(), timeout=timeout)
            except StopAsyncIteration:
                return
            except asyncio.TimeoutError:
                logger.warning(
                    "TTS 熔断：%s超时 %.1fs，放弃本段播报「%s」",
                    "首包" if first else "包间隔",
                    timeout,
                    text[:20],
                )
                await self.host.tts.close()
                return
            first = False
            yield pcm

    async def _synthesize(self, text: str, turn: int, remember: bool = True) -> bool:
        """合成一段并推帧。返回是否真的产出了音频（False = 整段静默）。"""
        host = self.host
        playback_id = host._playback_id
        elapsed_from = asyncio.get_running_loop().time()
        encoder = OpusStreamEncoder(Config.TELECOM_TTS_SAMPLE_RATE, DEVICE_FRAME_MS)
        declick = DeClicker(fade_samples=3 * Config.TELECOM_TTS_SAMPLE_RATE // 1000)
        squeeze = SilenceSqueeze(Config.TELECOM_TTS_SAMPLE_RATE)
        pcm_bytes = 0
        interrupted = False

        def stale() -> bool:
            return (
                host.abort_event.is_set()
                or playback_id != host._playback_id
                or turn != host.turn_id
            )

        logger.info("开始播报：%s", text)
        # 候选点位只念前两个，第三个仍可报序号选
        text = trim_candidates(text)
        # 音色跟着用户方言走；同一句话换了音色就不能复用上一版音频
        voice = dialect_voice(host._dialect)
        cache_key = (text, voice)
        if remember:
            # 记下这一轮到底说了什么：4G 断线时如果正播到一半，重连后要补播
            host._reply_texts.append(text)
            host._remember_prompt(text)
        # 文字立刻下发：屏幕上的即时反馈越早越好。用户看到文字就知道设备在等什么、
        # 可以继续说，不会干等；音频随后按合成进度推。
        await host.frame_queue.put(("text", text, turn, playback_id))
        # 预合成缓存：同一句固定话术（"请告诉我你的出发位置"）第二次出现时，
        # 直接推上次的 opus 帧——省掉一次合成等待。
        cached = (
            _SPEECH_CACHE.get(cache_key) if len(text) <= SPEECH_CACHE_MAX_CHARS else None
        )
        if cached:
            for frame in cached:
                if stale():
                    return False
                await host.frame_queue.put(("audio", frame, turn, playback_id))
            seconds = len(cached) * DEVICE_FRAME_MS / 1000.0
            logger.info("复用预合成语音：%d 帧 / %.2fs「%s」", len(cached), seconds, text)
            await host.frame_queue.put(
                ("end", (len(text), seconds, 0.0, 0, 0.0, 0.0, 0.0), turn, playback_id)
            )
            return True
        # 段首段尾各留一小截不立即编码：开头等找到第一个有声样本再起，
        # 结尾等这一句真正结束再淡出。星辰每段自带上百毫秒静音，两段直接
        # 拼接会出现约 0.4 秒的停顿（听感就是播报中间卡一下）。
        fade = Config.TELECOM_TTS_SAMPLE_RATE * FADE_MS // 1000
        rate = Config.TELECOM_TTS_SAMPLE_RATE
        tail = bytearray()
        lead = bytearray()
        retain = max(fade * 4, rate * 600 // 1000 * 2)
        faded_in = False
        # 文字已经在上面下发过了，这里只负责收集本段帧（用于预合成缓存）
        text_sent = True
        produced: list[bytes] = []
        scan = SilenceScan(rate)
        chunk_prev = 0.0
        chunk_max_gap = 0.0
        async for pcm in self._tts_stream(text, voice):
            now_chunk = asyncio.get_running_loop().time()
            if chunk_prev:
                gap = now_chunk - chunk_prev
                if gap > chunk_max_gap:
                    chunk_max_gap = gap
                if gap >= TTS_CHUNK_GAP_WARN:
                    logger.info(
                        "合成间隙 %.2fs（本段已收 %.1fs 音频）「%s」",
                        gap,
                        pcm_bytes / 2 / rate,
                        text[:20],
                    )
            chunk_prev = now_chunk
            if stale():
                interrupted = True
                break
            if not faded_in:
                lead.extend(pcm)
                cut = first_loud(bytes(lead), rate)
                if cut is None:
                    continue
                # first_loud 返回的是样本下标，切片要换算回字节
                pcm = fade_edges(bytes(lead[cut * 2 :]), fade, fade_in=True)
                lead.clear()
                faded_in = True
            pcm_bytes += len(pcm)
            tail.extend(pcm)
            # 尾部要多留 600ms 才剪得掉星辰自带的段末静音（否则数据早就送进
            # 编码器了，等发现是静音已经播出去了，两段之间就是那 0.4 秒停顿）
            if len(tail) > retain:
                cut = (len(tail) - retain) // 2 * 2
                block = bytes(tail[:cut])
                del tail[:cut]
                block = squeeze.process(block)
                scan.feed(block)
                for frame in encoder.feed(declick.process(block)):
                    if stale():
                        interrupted = True
                        break
                    if not text_sent:
                        await host.frame_queue.put(("text", text, turn, playback_id))
                        text_sent = True
                    produced.append(frame)
                    await host.frame_queue.put(("audio", frame, turn, playback_id))
            if interrupted:
                break
        if interrupted:
            # 合成流被迫中断，这条连接里还留着没读完的音频。不关掉的话，
            # 下一次合成会先读到上一句的残留，出现"17 字播 14 秒"这种错位。
            logger.info("播报被打断，关闭当前 TTS 连接以丢弃残留音频")
            await host.tts.close()
            return bool(produced)
        data = bytes(tail)
        end = last_loud(data, rate)
        if end is not None:
            data = data[: end * 2]
        rest = fade_edges(data, fade, fade_in=False)
        rest = squeeze.process(rest) + squeeze.flush()
        scan.feed(rest)
        for frame in encoder.feed(declick.process(rest)) + encoder.feed(declick.flush()) + encoder.flush():
            if stale():
                logger.info(
                    "播报收尾时已作废（第 %s 轮 → 当前第 %s 轮），丢弃尾部：%s",
                    turn,
                    host.turn_id,
                    text[:20],
                )
                return bool(produced)
            if not text_sent:
                await host.frame_queue.put(("text", text, turn, playback_id))
                text_sent = True
            produced.append(frame)
            await host.frame_queue.put(("audio", frame, turn, playback_id))
        audio_seconds = pcm_bytes / 2 / Config.TELECOM_TTS_SAMPLE_RATE
        cost = asyncio.get_running_loop().time() - elapsed_from
        gap_count, gap_total, gap_max = scan.result()
        # 短话术存下来，下次同一句直接复用（长句不缓存，避免占内存又不常复用）
        if (
            produced
            and text_sent
            and len(text) <= SPEECH_CACHE_MAX_CHARS
            and len(_SPEECH_CACHE) < SPEECH_CACHE_MAX_ENTRIES
        ):
            _SPEECH_CACHE[cache_key] = produced
        await host.frame_queue.put(
            (
                "end",
                (
                    len(text),
                    audio_seconds,
                    cost,
                    gap_count,
                    gap_total,
                    gap_max,
                    chunk_max_gap,
                ),
                turn,
                playback_id,
            )
        )
        return bool(produced)

    async def _send_loop(self):
        """消费者：按帧速把 frame_queue 里的音频匀速推给设备。"""
        host = self.host
        while True:
            try:
                item = await asyncio.wait_for(host.frame_queue.get(), timeout=0.3)
            except asyncio.TimeoutError:
                if await self._maybe_finish_playback():
                    continue
                continue
            kind, payload, turn, playback_id = item

            try:
                if turn != host.turn_id or playback_id != host._playback_id:
                    if kind == "audio":
                        host._frames_dropped += 1
                    elif kind in ("text", "screen"):
                        logger.info(
                            "播报已作废（第 %s 轮 → 当前第 %s 轮），丢弃「%s」",
                            turn,
                            host.turn_id,
                            str(payload)[:20],
                        )
                    continue
                if kind == "screen":
                    # 只上屏不出声：等待类占位（"起点…终点…正在查询价格…"）
                    await self.out.send_json(
                        xp.tts_message("sentence_start", host.session_id, payload)
                    )
                    continue
                if kind == "text":
                    # 新的一段：发送侧的停顿取证从零开始
                    self.out.reset_segment_stats()
                    host._text_sent_at = time.monotonic()
                    if not host.speaking:
                        host.speaking = True
                        host._speak_started_at = time.monotonic()
                        await host._pause_asr_for_playback()
                        await self.out.send_json(
                            xp.tts_message("start", host.session_id)
                        )
                    await self.out.send_json(
                        xp.tts_message("sentence_start", host.session_id, payload)
                    )
                elif kind == "audio":
                    if not host._playback_started:
                        await self._wait_prebuffer()
                        if turn != host.turn_id or playback_id != host._playback_id:
                            continue
                        host._playback_started = True
                        logger.info(
                            "首帧音频待发：距文字下发 %.2fs",
                            time.monotonic() - host._text_sent_at,
                        )
                    await self.out.send_opus(payload)
                elif kind == "end":
                    (
                        chars,
                        audio_seconds,
                        cost,
                        gap_count,
                        gap_total,
                        gap_max,
                        chunk_max_gap,
                    ) = payload
                    # 音频全部下发完，设备还落后约 (1-节流系数) 的那一截没播
                    host._device_lag = audio_seconds * (1.0 - AUDIO_PACE_FACTOR)
                    host._last_audio_end_at = time.monotonic()
                    logger.info(
                        "TTS 片段 %d 字 / 音频 %.2fs / 合成耗时 %.2fs / %s / 已发 %d 帧 / 丢弃 %d 帧 / 播报期间收到麦克风 %d 帧 / 播报期峰值 RMS %.0f / 段内静音 %d 处共 %.2fs（最长 %.2fs） / 合成最大间隙 %.2fs / 下发停顿 %d 次共 %.2fs",
                        chars,
                        audio_seconds,
                        cost,
                        "合成慢于实时" if cost > audio_seconds else "合成快于实时",
                        self.out.frames_sent,
                        host._frames_dropped,
                        host._speaking_frames,
                        host._speak_peak_rms,
                        gap_count,
                        gap_total,
                        gap_max,
                        chunk_max_gap,
                        self.out.send_stalls,
                        self.out.send_stall_total,
                    )
                    host._frames_dropped = 0
                    host._speaking_frames = 0
                    host._speak_peak_rms = 0.0
                    self.out.reset_segment_stats()
            except Exception:
                logger.exception("音频发送失败")
            finally:
                host.frame_queue.task_done()

    async def _wait_prebuffer(self):
        """开播前等合成端先攒够一小段音频。

        星辰合成速度比实时慢约 5%，边合成边播时缓冲只会越来越薄，播到长句
        后半段就断一下。先攒 0.9 秒再开，等于给这一段播报预留了等量的余量。
        短句合成完（_tts_busy 落回 False）就立刻开播，不额外拖慢首字。
        """
        host = self.host
        loop = asyncio.get_running_loop()
        deadline = loop.time() + PREBUFFER_MAX_WAIT
        while host.frame_queue.qsize() < PREBUFFER_FRAMES:
            if not host._tts_busy or host.abort_event.is_set():
                return
            if loop.time() >= deadline:
                return
            await asyncio.sleep(0.02)

    async def _maybe_finish_playback(self) -> bool:
        """队列空了就检查这一轮是否播完，播完则收尾。返回是否做了收尾动作。"""
        host = self.host
        if not host.speaking or host._tts_busy or host.pending_replies != 0:
            return False
        if not host._playback_started:
            # 刚进入播报、第一帧音频还没发出去：星辰首包要 1 秒以上，这段空窗
            # 不能当成播完。否则 tts stop 会让设备退回聆听态，随后到达的整段
            # 音频被设备当作“非播报态”全部丢弃。
            if time.monotonic() - host._speak_started_at < SPEAK_START_TIMEOUT:
                return False
        if not host.frame_queue.empty() or not host.tts_queue.empty():
            return False
        # 设备端还有尾部缓冲没播完，立刻发 stop 会把最后几个字截断
        await asyncio.sleep(0.8)
        if (
            not host.frame_queue.empty()
            or not host.tts_queue.empty()
            or host._tts_busy
        ):
            return True
        host.speaking = False
        host._playback_started = False
        # 播报结束，恢复推流；通道还活着就不重建
        host._asr_paused = False
        # 播报期不上行、不出识别结果，这段静默不能算进“通道无回应”的计时：
        # 实测连播几轮后被误判成 79 秒无回应，白重建一次还提示了用户。
        host._asr_active_at = time.monotonic()
        logger.info(
            "播报结束，恢复推流（本段上行 %d 帧，通道%s）",
            host._speaking_frames,
            "可用" if (host.asr is not None and not host.asr.is_closed()) else "需重建",
        )
        host._vad_ignore_until = (
            time.monotonic() + VAD_ECHO_GUARD_SECONDS + VAD_POST_PLAYBACK_GUARD_SECONDS
        )
        await self.out.send_json(xp.tts_message("stop", host.session_id))
        host.last_activity = time.monotonic()
        # 播报期间星辰的识别通道常被 TTS 抢占（4003）。只在通道确实已经不可用时
        # 才重建：无条件重建会让每轮播报都去抢一个新连接，撞上星辰握手超时，
        # 反而在用户开口时没有可用通道（实测 6 秒握手超时，整句丢失）。
        if host.listening and (host.asr is None or host.asr.is_closed()):
            stale = host.asr
            host.asr = None
            if stale is not None:
                asyncio.create_task(stale.close())
            host.asr_task = asyncio.create_task(host._open_asr())
        if host.conversation_done and not host.abort_event.is_set():
            # 这一单已经结束：再多等 1 秒让尾部播完，然后回待机
            host.conversation_done = False
            await asyncio.sleep(1.0)
            logger.info("本单流程结束，让设备回待机（保留连接）")
            await host._end_session()
        return True
