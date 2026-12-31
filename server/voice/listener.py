"""语音通道层·上行：识别通道的生命周期管理。

职责：
- 按通道池顺序建连（主通道建不起来就换备用，过了探测期自动试回主通道）
- 建好后补推断线期间缓存的音频（空窗缓存 / 最近 6 秒整段重推）
- 播报期挂起而不关连接（避免每轮建两路把上游配额撞死）
- 通道僵死时按需重建，连续失败向用户提示一次

只管"识别通道能不能用"，不认识订单、车型这些业务语义。
状态留在会话对象上，这里经 host 读写。
"""

from __future__ import annotations

import asyncio
import logging
import random
import time

from config import Config
from telecom.asr import TelecomAsrSession
from telecom.asr import stats_text as asr_stats_text
from telecom.asr_stream import StreamAsrSession
from telecom.mock import MockAsrSession

logger = logging.getLogger(__name__)

# 识别通道池（Config.ASR_CHANNELS）：主通道建不起来就依次换备用通道。
# 备用通道生效后记下下标，过 ASR_FALLBACK_PROBE_SECONDS 再试回主通道，
# 主通道恢复了就自动切回去。
_ASR_STATE = {"index": 0, "since": 0.0, "logged": False}
ASR_FALLBACK_PROBE_SECONDS = 180.0
# 一整池通道（含退避重试）最多花这么久，超了就等下一轮，别让用户对着空气说话
ASR_POOL_BUDGET_SECONDS = 4.0
# 识别通道“看着还在、其实已僵死”的判据（秒）。4G 空闲久了服务端会悄悄断开，
# 客户端收不到 close 帧；用户说话后通道长时间毫无回应就当它死了重建。
# 实测那次整整 58 秒没有回应，用户的一句话被完全吞掉，设备一直停在聆听中。
ASR_IDLE_REBUILD_SECONDS = 12.0
# 连续建连失败后的退避上限（秒）。原来固定等 2 秒无限重试，实测一小时内
# 撞了 222 次 1002，把上游配额彻底撞死。
ASR_RETRY_MAX_DELAY = 30.0
# 连着一整轮（6 次）都建不起来就告诉用户一句，别让他对着空气反复说话。
ASR_NOTICE_ROUNDS = 1
# 同一句"识别服务暂时不可用"最多每分钟说一次：上游抖动往往持续几十秒，
# 每轮都提示会让设备反复打断用户。
ASR_NOTICE_COOLDOWN = 60.0
# 补推缓存音频的时效：用户话已说完按 3 秒上限丢，避免旧话被当成新回答
PENDING_REPLAY_MAX_AGE_SECONDS = 3.0
# 用户还在说话、通道却被上游掐断时，这段音频是"正在说的话"，补推期限放宽
PENDING_REPLAY_ACTIVE_MAX_AGE_SECONDS = 8.0


def _channel_name(channel: dict, index: int) -> str:
    return str(channel.get("name") or f"通道{index + 1}")


def _asr_channel_session(channel: dict, callbacks: dict, device_uuid: str):
    """按通道的 proto 造会话：binary 走二进制帧，json 走 rec_status 协议。"""
    proto = str(channel.get("proto") or "binary").strip().lower()
    cls = TelecomAsrSession if proto == "json" else StreamAsrSession
    return cls(
        device_uuid=device_uuid,
        url=str(channel.get("url") or ""),
        key=str(channel.get("key") or ""),
        **callbacks,
    )


class Listener:
    """识别通道控制器。host 提供会话状态与回调（_on_partial/_on_sentence/…）。"""

    def __init__(self, host):
        self.host = host

    async def pause_for_playback(self):
        """进入播报：挂起推流，但不关连接。

        以前是直接关掉通道、播报结束再重建：一轮对话里"收尾重建一次、
        播报关掉再一次"等于每轮建两路，实测一轮打断多的话 3 分钟能建到 11 路，
        随后上游开始一律以 1002 拒绝新会话（重启网关才恢复）。
        现在只置挂起标记：播报期的上行帧本来就没有，通道留着下一轮的
        抢话直接复用；真被星辰关掉了，播报收尾会按需重建。
        """
        host = self.host
        if host.asr is None:
            return
        host._asr_paused = True
        logger.info("播报开始，挂起识别通道（不关连接，播完继续用）")

    async def open(self, replay_recent: bool = False):
        # 星辰对新连接不稳定（常以 1002 拒绝握手），失败必须换连接重试；
        # 否则聆听期间没有识别通道，用户说的话只会堆在缓存里，表现为“没拾音”。
        # replay_recent=True 表示这是"通道活着却一个字不吐"的自愈重建：
        # 此时整段最近语音要重推，只补空窗等于永远只送半句话的尾巴。
        host = self.host
        if host._opening_asr:
            return
        host._opening_asr = True
        holder: dict[str, object] = {}
        channels = Config.ASR_CHANNELS or [{"name": "默认"}]
        total = len(channels)
        # 上次成功的通道优先；备用通道用满探测期就回主通道试一次，通了自动切回去
        start = _ASR_STATE["index"] % total
        if start and time.monotonic() - _ASR_STATE["since"] >= ASR_FALLBACK_PROBE_SECONDS:
            logger.info(
                "备用识别通道已用 %.0f 秒，先试回主通道",
                time.monotonic() - _ASR_STATE["since"],
            )
            start = 0

        async def _on_session_end() -> None:
            await self.on_end(holder.get("s"))

        try:
            deadline = time.monotonic() + ASR_POOL_BUDGET_SECONDS
            for attempt in range(6):
                if not host.listening or host.asr is not None:
                    return
                if not Config.TELECOM_MOCK and time.monotonic() > deadline:
                    logger.warning(
                        "识别通道池 %.0f 秒内没建成，等下一轮退避",
                        ASR_POOL_BUDGET_SECONDS,
                    )
                    break
                index = (start + attempt) % total
                channel = channels[index]
                name = _channel_name(channel, index)
                if Config.TELECOM_MOCK:
                    session = MockAsrSession(
                        on_partial=host._on_partial,
                        on_sentence=host._on_sentence,
                        on_end=_on_session_end,
                    )
                else:
                    session = _asr_channel_session(
                        channel,
                        {
                            "on_partial": host._on_partial,
                            "on_sentence": host._on_sentence,
                            "on_end": _on_session_end,
                        },
                        host.device_id,
                    )
                holder["s"] = session
                t_attempt = time.monotonic()
                try:
                    await session.start()
                except Exception as exc:
                    logger.warning(
                        "识别通道「%s」建立失败（耗时 %.1f 秒，第 %d/6 次）：%s",
                        name,
                        time.monotonic() - t_attempt,
                        attempt + 1,
                        exc,
                    )
                    # 备用通道照样听得懂方言，用户不需要知道切换这回事：
                    # 播一句"通道有问题"只会打断他，还白花一次合成与播报时间
                    await asyncio.sleep(0.15 + random.uniform(0, 0.15))
                    continue
                if not host.listening or host.asr is not None or host.speaking:
                    # 收尾过程中用户又开始说话，或者已经进入播报（播报期不上行），
                    # 多开的那条会话直接丢掉
                    await session.close()
                    return
                host.asr = session
                # 把会话建立期间缓存的音频补进去。
                # 但缓存音频如果已经过期（通道重试期间攒的旧话），补推进去会被
                # 当成用户的最新回答：实测 16.7 秒前的"苏州"被当成出发地，
                # 滴滴据此搜出"苏州站"当起点。过期的直接丢掉。
                if replay_recent and host._replay_ring:
                    # 自愈重建：用户这几秒说的话整段重推，让上游从句子开头重新识别
                    logger.info(
                        "重建补推最近 %.1f 秒整段语音（空窗缓存 %.1f 秒已并入）",
                        len(host._replay_ring) / 32000,
                        len(host.pending_pcm) / 32000,
                    )
                    session.push_pcm(bytes(host._replay_ring))
                    host.pending_pcm.clear()
                elif host.pending_pcm:
                    age = time.monotonic() - host._pending_at
                    # 用户话说到一半、通道被 4003 掐断重建的：这段是他正在说的话，
                    # 放宽期限也要补推；说完的话才按 3 秒上限丢，避免旧话被当成新回答
                    limit = (
                        PENDING_REPLAY_ACTIVE_MAX_AGE_SECONDS
                        if host._utterance_has_speech and not host._utterance_finalized
                        else PENDING_REPLAY_MAX_AGE_SECONDS
                    )
                    if age > limit:
                        logger.info("补推跳过：缓存音频已过期 %.1f 秒", age)
                        host.pending_pcm.clear()
                    else:
                        logger.info(
                            "补推识别通道缓存音频：%.1f 秒", len(host.pending_pcm) / 32000
                        )
                        session.push_pcm(bytes(host.pending_pcm))
                        host.pending_pcm.clear()
                host._asr_fail_rounds = 0
                host._asr_notice_at = 0.0
                host._asr_retry_at = 0.0
                if index != _ASR_STATE["index"]:
                    _ASR_STATE["index"] = index
                    _ASR_STATE["logged"] = False
                    if index:
                        _ASR_STATE["since"] = time.monotonic()
                        logger.warning("识别通道降级到备用「%s」", name)
                    else:
                        logger.info("主识别通道已恢复，切回「%s」", name)
                if index and not _ASR_STATE["logged"]:
                    _ASR_STATE["logged"] = True
                    logger.warning("本次识别使用备用通道「%s」", name)
                logger.info("星辰 ASR 会话已建立（%s · %s）", name, asr_stats_text())
                host._asr_active_at = time.monotonic()
                if host._deferred_finalize:
                    # 建连期间用户已经说完，补做一次收尾，别把这一句丢掉
                    host._deferred_finalize = False
                    logger.info("识别通道已就绪，补做本句收尾")
                    asyncio.create_task(host._finalize_utterance())
                return
        finally:
            host._opening_asr = False
        # 一整轮都失败：指数退避，别每 2 秒一窝蜂去撞上游（实测撞 222 次后
        # 上游会持续拒绝，只能重启网关）。同时告诉用户一句，别让他对着空气说话。
        host._asr_fail_rounds += 1
        delay = min(2.0 * (2 ** (host._asr_fail_rounds - 1)), ASR_RETRY_MAX_DELAY)
        host._asr_retry_at = time.monotonic() + delay
        logger.error(
            "星辰 ASR 连续 %d 轮建立失败，%.0f 秒后重试（%s）",
            host._asr_fail_rounds,
            delay,
            asr_stats_text(),
        )
        if (
            host._asr_fail_rounds >= ASR_NOTICE_ROUNDS
            and self.notice_due()
            and host.listening
            and not host.speaking
        ):
            logger.warning("识别服务连续不可用，向用户播报提示")
            await host.tts_queue.put(
                (host.turn_id, "识别服务暂时不可用，请稍等一下再说。")
            )

    def notice_due(self) -> bool:
        """识别不可用提示的限流：同一分钟内只播一次。"""
        now = time.monotonic()
        if now - self.host._asr_notice_at < ASR_NOTICE_COOLDOWN:
            return False
        self.host._asr_notice_at = now
        return True

    async def stop(self):
        host = self.host
        host.listening = False
        # 停止聆听：历史语音环不再有用途，留着只会被下一次重建误重推
        host._replay_ring.clear()
        if host.asr is not None:
            session = host.asr
            host.asr = None
            asyncio.create_task(session.finish())

    async def on_end(self, session=None):
        """识别会话结束（正常收尾，或星辰以 4003 推理资源不足主动断开）。

        必须把死掉的会话丢掉，否则 host.asr 永远非空，空闲巡检不会再重建，
        设备就会一直停在“聆听中”却再也没有识别结果。
        """
        host = self.host
        logger.info("星辰 ASR 本次识别结束")
        if session is not None and host.asr is session:
            host.asr = None
            # 上游主动关的连接也要记账，否则统计里的"活跃"只增不减
            asyncio.create_task(session.close())
            if host.speaking or host._asr_paused:
                # 播报期通道被星辰关掉是常态，播完由播报收尾按需重建；
                # 这里抢着建只会多一路，正是上游配额被吃光的原因
                logger.info("播报期识别通道被关闭，播完再按需重建")
                return
            if host.listening and not host._finalizing:
                # 星辰在 TTS 忙碌时会以 4003 掐断识别通道，等一秒再建就可能
                # 把用户正在说的插话整句丢掉。这里立刻重建，断线期间的麦克风
                # 音频会在上行走廊里缓存，新会话建成后补推。
                logger.info("识别通道已失效，立即重建")
                host._asr_retry_at = 0.0
                if not host._opening_asr:
                    host.asr_task = asyncio.create_task(self.open())
            else:
                host._asr_retry_at = time.monotonic() + 1.0
                logger.info("识别通道已失效，1 秒后自动重建")

    async def maintain(self):
        """空闲巡检调用：聆听期间保证有一条可用通道，僵死的按需重建。"""
        host = self.host
        now = time.monotonic()
        # 聆听期间必须有识别通道：被星辰拒绝后在这里持续补建。
        # 播报期间不补建：设备不上行，建了也只会闲置到被星辰关掉。
        if (
            host.listening
            and not host.speaking
            and (host.asr is None or host.asr.is_closed())
            and not host._finalizing
            and not host._opening_asr
            and now >= host._asr_retry_at
        ):
            if host.asr is not None:
                # 看着还在、其实已经关了（播报期被 TTS 抢占）：换一条新的
                stale = host.asr
                host.asr = None
                asyncio.create_task(stale.close())
            host.asr_task = asyncio.create_task(self.open())
        # 通道看着还在、实际已经僵死（4G 空闲久了服务端悄悄断开，我们收不到
        # close 帧）：用户已经在说话、音频也在推，通道却长时间没有任何回应，
        # 就当它死了重建一次，别让整句被吞掉。
        # 必须限流：星辰对长句的识别本身就可能要好几秒才吐结果，无节制重建
        # 会把正在识别的会话反复砍断（实测每 16 秒砍一次，越砍越没结果）。
        if (
            host.listening
            and not host.speaking
            and not host._asr_paused
            and host.asr is not None
            and (host._vad_speaking or host._utterance_has_speech)
            and now - host._asr_active_at > ASR_IDLE_REBUILD_SECONDS
            and now >= host._asr_rebuild_at
        ):
            logger.warning(
                "识别通道 %.0f 秒无任何回应（用户在说话），重建",
                now - host._asr_active_at,
            )
            stale = host.asr
            host.asr = None
            asyncio.create_task(stale.close())
            host._asr_active_at = now
            # 12 秒内不再自愈，避免把新通道也砍掉
            host._asr_rebuild_at = now + 12.0
            host.asr_task = asyncio.create_task(self.open(replay_recent=True))
            # 连着两次重建还是一个字的都没吐出来：上游确实病了，
            # 别让用户继续对着空气说话（原来只在整轮 6 次全失败时才提示，
            # 而实测多数是"第 2~4 次就建连成功"，永远等不到那句提示）。
            host._asr_rebuild_count += 1
            if host._asr_rebuild_count >= 2 and self.notice_due():
                logger.warning(
                    "识别通道连续 %d 次重建无结果，提示用户", host._asr_rebuild_count
                )
                await host.tts_queue.put(
                    (host.turn_id, "识别服务暂时不可用，请稍等一下再说。")
                )
