"""星辰 Xing-Audio4.0-ASR-Streaming（方言实时识别）接入。

与 telecom.asr.TelecomAsrSession 保持同一套接口，app.py 通过 VOICE_PROVIDER 选择：
上行是专属二进制帧（config / stream / eos），下行是文本 JSON，
res_status 依次为 ready / speech_begin / partial / speech_end / paragraph / eos。
开启 enable_dialect_trans 后，paragraph 的 smart_text 已翻成普通话，
方言口音也能交给后面的叫车智能体。
"""
import asyncio
import json
import logging
import uuid

from config import Config
from telecom.asr import _STATS, stats_text
from telecom.ws_util import connect_ws

logger = logging.getLogger(__name__)

# 上行消息类型（header 高 4 位）与序列化方式（低 4 位）
MSG_CONFIG = 0b0001
MSG_STREAM = 0b0010
MSG_EOS = 0b1000
SER_NONE = 0b0000
SER_JSON = 0b0001

SAMPLE_RATE = 16000
CHUNK_MS = 100
CHUNK_BYTES = SAMPLE_RATE * 2 * CHUNK_MS // 1000
# 句末先等一小会儿：段落级结果（smart_text，翻成普通话的版本）往往紧随
# speech_end 到达，等它到了就用普通话送下游，等不到再用句级文本。
SMART_GRACE_SECONDS = 1.5
# 连上之后等 ready 回执的上限：超时说明这条通道不可用，交给通道池换下一条
READY_TIMEOUT = 1.0


def _frame(msg_type: int, payload: bytes, sequence: int, serialization: int) -> bytes:
    """构造二进制帧：header(4B) + sequence(4B) + payload_size(4B) + payload。"""
    header = bytes(
        [
            (0b0001 << 4) | 0b0001,  # 版本 1，head_len=1（4 字节）
            (msg_type << 4) | serialization,
            0x00,
            0x00,
        ]
    )
    return (
        header
        + sequence.to_bytes(4, "big")
        + len(payload).to_bytes(4, "big")
        + payload
    )


def _overlap(a: str, b: str) -> float:
    """两句话的字集合重合度，用来判断"同一句的原文版和普通话版"。"""
    sa = {ch for ch in (a or "") if ch.strip("。！？，、 ")}
    sb = {ch for ch in (b or "") if ch.strip("。！？，、 ")}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


class StreamAsrSession:
    """一路设备对应一路方言识别会话，接口与 TelecomAsrSession 一致。"""

    def __init__(
        self,
        on_partial,
        on_sentence,
        on_end,
        device_uuid: str = "",
        url: str = "",
        key: str = "",
        open_timeout: float = 0.0,
    ):
        self._on_partial = on_partial
        self._on_sentence = on_sentence
        self._on_end = on_end
        self._device_uuid = device_uuid or "xiaozhi-gateway"
        # 通道池按条传接入点与 Key；留空回落到 .env 的 TELEAI_ASR_URL / TELEAI_API_KEY
        self._url = url
        self._key = key
        self._open_timeout = open_timeout or Config.ASR_CHANNEL_TIMEOUT
        self._ws = None
        self._pcm = bytearray()
        self._sender_task: asyncio.Task | None = None
        self._receiver_task: asyncio.Task | None = None
        self._ready = asyncio.Event()
        self._eos = asyncio.Event()
        self._closing = False
        self._started = False
        self._sequence = 1
        self._last_partial = ""
        self._last_sentence = ""
        self._paragraph = ""
        self._seen_sn: set = set()
        # 方言判断要用原始文本（smart_text 已经被翻成普通话，特征词全没了）
        self.last_raw = ""
        self.last_lang = ""
        # 翻译成普通话的版本：给 LLM 仲裁/下游智能体用
        self.last_smart = ""
        # 句末待发文本与等待段落级结果的定时任务
        self._pending_text = ""
        self._flush_task: asyncio.Task | None = None
        # 这一句已经发过普通话翻译版：后面再到的原文就别再发了，
        # 否则同一句会以"原文+普通话+原文"三份拼在一起送给下游
        self._smart_emitted = False
        # 正在把终稿回调给网关：收尾关通道时不能 cancel 接收任务，
        # 否则回调会被从中间掐断（终稿已经识别出来却被丢掉，实测"白塘景苑东区东门"就是这样消失的）
        self._in_callback = False

    # ---------- 与 TelecomAsrSession 相同的公共接口 ----------
    def is_closed(self) -> bool:
        return self._ws is None or self._closing

    def push_pcm(self, pcm: bytes):
        if not pcm or self._closing:
            return
        self._pcm.extend(pcm)

    @property
    def last_partial(self) -> str:
        return self._last_partial

    def has_unemitted(self) -> bool:
        """识别出来了却还没当终稿发出去的尾巴文本。"""
        partial = self._last_partial.strip()
        if not partial:
            return False
        return partial not in self._last_sentence

    async def start(self):
        _STATS["start"] += 1
        try:
            await self._start()
        except Exception:
            _STATS["fail"] += 1
            raise
        _STATS["ok"] += 1
        _STATS["active"] += 1
        self._started = True

    # ---------- 内部实现 ----------
    async def _start(self):
        url = self._url or Config.TELEAI_ASR_URL
        headers = {
            "Content-Type": "application/json",
            "Device-Uuid": self._device_uuid,
            "Authorization": f"Bearer {self._key or Config.TELEAI_API_KEY}",
        }
        try:
            # 通道池里每条通道只等 ASR_CHANNEL_TIMEOUT（默认 0.9 秒）：建不起来
            # 就由上层换下一条通道，比在同一条上死等 5~8 秒快得多
            self._ws = await connect_ws(url, headers, open_timeout=self._open_timeout)
        except Exception as exc:
            raise RuntimeError(
                f"方言 ASR 连接失败（{url}）: {type(exc).__name__}: {exc}"
            ) from exc

        payload = {
            "req_id": str(uuid.uuid4()),
            "audio": {
                "format": "pcm",
                "sample_rate": SAMPLE_RATE,
                "num_channels": 1,
                "bit_depth": 16,
            },
            "option": {
                "smart_level": Config.TELEAI_ASR_SMART_LEVEL,
                "enable_dialect_trans": Config.TELEAI_ASR_DIALECT_TRANS,
            },
        }
        await self._ws.send(
            _frame(
                MSG_CONFIG,
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                0,
                SER_JSON,
            )
        )
        self._receiver_task = asyncio.create_task(self._recv_loop())
        self._sender_task = asyncio.create_task(self._send_loop())
        try:
            await asyncio.wait_for(self._ready.wait(), timeout=READY_TIMEOUT)
        except asyncio.TimeoutError as exc:
            # 连上了却一直不给 ready：就地关掉，别把连接留给下一条通道占配额
            self._closing = True
            for task in (self._receiver_task, self._sender_task):
                if task is not None and not task.done():
                    task.cancel()
            if self._ws is not None:
                try:
                    await self._ws.close()
                except Exception:
                    pass
                self._ws = None
            raise RuntimeError(f"方言 ASR {READY_TIMEOUT} 秒内未就绪") from exc

    async def _send_loop(self):
        """按 100ms 一帧把上行的 PCM 发出去。

        设备侧音频本来就是实时到达，这里凑够一帧就发，
        避免攒包导致服务端 speech_end 判得比人说话还慢。
        """
        try:
            while not self._closing and self._ws is not None:
                if len(self._pcm) >= CHUNK_BYTES:
                    chunk = bytes(self._pcm[:CHUNK_BYTES])
                    del self._pcm[:CHUNK_BYTES]
                    await self._ws.send(
                        _frame(MSG_STREAM, chunk, self._sequence, SER_NONE)
                    )
                    self._sequence += 1
                else:
                    await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("方言 ASR 上行异常")

    async def _recv_loop(self):
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                try:
                    message = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                code = message.get("code")
                if code not in (10000, None):
                    logger.warning(
                        "方言 ASR 错误 code=%s message=%s",
                        code,
                        message.get("message"),
                    )
                    break
                await self._dispatch(message)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.info("方言 ASR 连接中断", exc_info=True)
        finally:
            self._eos.set()
            # 被我们主动收尾（finish/close）时不再回调，避免多送一轮
            if not self._closing:
                try:
                    await self._on_end()
                except Exception:
                    logger.exception("方言 ASR on_end 回调异常")

    async def _dispatch(self, message: dict):
        status = message.get("res_status")
        segments = (message.get("result") or {}).get("segments") or []
        lang = message.get("lang") or next(
            (seg.get("lang") for seg in segments if seg.get("lang")), ""
        )
        if lang:
            self.last_lang = str(lang)
        if status == "ready":
            self._ready.set()
        elif status == "partial":
            text = "".join(seg.get("raw_text") or "" for seg in segments).strip()
            if text:
                self._last_partial = text
                await self._on_partial(text)
        elif status == "speech_end":
            await self._flush_sentence(segments)
        elif status == "paragraph":
            # 段落结果是累积的，且开了方言翻译时是普通话版本：优先用它
            if segments:
                text = "".join(
                    seg.get("smart_text") or seg.get("refined_text") or ""
                    for seg in segments
                ).strip()
                if text:
                    self._paragraph = text
                    self.last_smart = text
                    logger.info("方言 ASR 段落结果：%s", text)
                    await self._take_smart(text)
        elif status == "eos":
            self._eos.set()

    async def _flush_sentence(self, segments):
        parts = []
        raw_parts = []
        for seg in segments:
            raw = seg.get("raw_text") or ""
            if raw:
                raw_parts.append(raw)
            sn = seg.get("sn")
            if sn is not None:
                if sn in self._seen_sn:
                    continue
                self._seen_sn.add(sn)
            parts.append(
                seg.get("smart_text")
                or seg.get("refined_text")
                or seg.get("raw_text")
                or ""
            )
        if raw_parts:
            self.last_raw = "".join(raw_parts).strip()
        text = "".join(parts).strip()
        if not text:
            return
        self._last_partial = text
        # 先压住 0.3 秒：段落级普通话翻译往往紧随其后，等到就发普通话，
        # 等不到再发这句原文，两种情况都只发一次。
        self._pending_text = text
        if self._flush_task is not None and not self._flush_task.done():
            self._flush_task.cancel()
        self._flush_task = asyncio.create_task(self._flush_later())

    async def _flush_later(self):
        try:
            await asyncio.sleep(SMART_GRACE_SECONDS)
        except asyncio.CancelledError:
            return
        text, self._pending_text = self._pending_text, ""
        if text and not self._same_as_emitted(text):
            await self._emit(text)

    def _same_as_emitted(self, text: str) -> bool:
        """这句是否就是刚才已经发过的普通话版（原文版就别再发一遍）。"""
        if not self._smart_emitted:
            return False
        return _overlap(text, self._last_sentence) >= 0.6

    async def _take_smart(self, text: str):
        """拿到普通话翻译版：取消等待，直接发它。"""
        self._pending_text = ""
        if self._flush_task is not None and not self._flush_task.done():
            self._flush_task.cancel()
        if text and text not in self._last_sentence:
            self._smart_emitted = True
            # 普通话版发过之后，原文版的"尾巴"就不能再当兜底发出去了
            self._last_partial = ""
            await self._emit(text)

    async def _emit(self, text: str):
        text = (text or "").strip()
        if not text or text == self._last_sentence:
            return
        self._last_sentence = text
        self._in_callback = True
        try:
            await self._on_sentence(text)
        finally:
            self._in_callback = False

    async def finish(self, timeout: float = 3.0):
        """设备说完：发完剩余音频和 EOS，等最终结果。"""
        if self._ws is None:
            return
        self._closing = True
        if self._sender_task is not None:
            self._sender_task.cancel()
            await asyncio.gather(self._sender_task, return_exceptions=True)
        try:
            if self._pcm and self._ws is not None:
                await self._ws.send(
                    _frame(MSG_STREAM, bytes(self._pcm), self._sequence, SER_NONE)
                )
                self._pcm.clear()
                self._sequence += 1
            if self._ws is not None:
                await self._ws.send(_frame(MSG_EOS, b"", self._sequence, SER_NONE))
            # 收尾时别再等翻译了，压着的这句先发出去
            if self._flush_task is not None and not self._flush_task.done():
                self._flush_task.cancel()
            if self._pending_text:
                pending, self._pending_text = self._pending_text, ""
                if not self._same_as_emitted(pending):
                    await self._emit(pending)
            try:
                await asyncio.wait_for(self._eos.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
            # 服务端没有给终稿时必须用中间结果兜底，否则整句静默丢掉
            if self.has_unemitted() and not self._same_as_emitted(self._last_partial):
                logger.warning(
                    "方言 ASR 未给终稿，用中间结果兜底：%s", self._last_partial
                )
                await self._emit(self._last_partial)
        except Exception:
            logger.exception("方言 ASR 收尾异常")
        finally:
            await self.close()

    async def close(self):
        if self._started:
            self._started = False
            _STATS["close"] += 1
            _STATS["active"] = max(0, _STATS["active"] - 1)
        self._closing = True
        for task in (self._sender_task, self._flush_task):
            if task is not None and not task.done():
                task.cancel()
        if self._receiver_task is not None and not self._receiver_task.done():
            if self._in_callback:
                # 终稿正在交给网关处理：让它跑完，关闭 ws 后接收循环会自己退出
                logger.info("收尾时终稿正在处理，等它跑完再关识别通道")
            else:
                self._receiver_task.cancel()
        self._sender_task = None
        self._receiver_task = None
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        self._eos.set()

    def __repr__(self) -> str:  # 日志里能直接看到是哪套实现
        return f"<StreamAsrSession {stats_text()}>"
