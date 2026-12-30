"""星辰语音合成接入（TTS 通道池）。

接口与 telecom.tts.TelecomTtsClient 一致：`synthesize(text)` 是 async generator，
吐 PCM（24kHz / 16bit / 单声道），app.py 通过 VOICE_PROVIDER 选择实现。

通道池按 Config.TTS_CHANNELS 的顺序走：主通道 0.5 秒建不起来就立刻切备用1，
再 0.5 秒切备用2；同一时刻只有一条通道在合成，不会重复计费。
每条通道自带协议：
  binary —— 专属二进制帧（xingTtsStreaming/llm-tts，支持 voice 音色）
  json   —— JSON 文本回执，音频在 result.audio 里（tts/stream、超多方言），
            不支持 voice 参数，采样率也不一定等于设备输出，需要网关内重采样
"""
import array
import asyncio
import base64
import json
import logging
import re
import uuid

from config import Config
from telecom.ws_util import connect_ws

logger = logging.getLogger(__name__)

# 下行消息类型（header 高 4 位）
MSG_STREAM = 0b0011
MSG_SESSION_END = 0b1111
# 单次合成上限 500 字符，留出余量
MAX_TEXT_CHARS = 480
# 单段合成本身挂死时的硬上限（app 侧还有首包/包间隔熔断）
RECV_TIMEOUT = 15.0
# 一整池（3 条通道 × 0.5 秒）都失败后再走一圈，最坏约 3 秒放弃
TTS_ROUNDS = 2


def _split_text(text: str) -> list:
    """按句切分并合并到 500 字符以内，避免被服务端截断。"""
    sentences = [s for s in re.split(r"(?<=[。！？!?；;\n])", text) if s.strip()]
    chunks, buf = [], ""
    for sentence in sentences:
        while len(sentence) > MAX_TEXT_CHARS:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(sentence[:MAX_TEXT_CHARS])
            sentence = sentence[MAX_TEXT_CHARS:]
        if len(buf) + len(sentence) <= MAX_TEXT_CHARS:
            buf += sentence
        else:
            chunks.append(buf)
            buf = sentence
    if buf:
        chunks.append(buf)
    return chunks or [text[:MAX_TEXT_CHARS]]


def _parse_frame(data: bytes):
    """解析下行二进制帧：header + 4B 保留 + sequence + payload_size + payload。"""
    msg_type = (data[1] >> 4) & 0x0F
    header_size = (data[0] & 0x0F) * 4
    base = header_size + 4
    if len(data) < base + 8:
        return msg_type, b""
    payload_size = int.from_bytes(data[base + 4 : base + 8], "big")
    return msg_type, data[base + 8 : base + 8 + payload_size]


def channel_name(channel: dict, index: int) -> str:
    return str(channel.get("name") or f"通道{index + 1}")


class _Resampler:
    """按固定倍率做线性插值，只用于采样率与设备输出不一致的通道（16k → 24k）。

    分块进来，逐块拼出去：块与块之间靠 _tail（上一块末样本）和 _pos（小数位置）
    接上，避免每个 12800 字节的小包都产生一次断点。
    """

    def __init__(self, src_rate: int, dst_rate: int):
        self._step = src_rate / dst_rate
        self._pos = 0.0
        self._tail = 0
        self._primed = False

    def push(self, pcm: bytes) -> bytes:
        data = array.array("h")
        data.frombytes(pcm[: len(pcm) // 2 * 2])
        total = len(data)
        if total < 2:
            return b""
        if not self._primed:
            self._tail = data[0]
            self._primed = True
        samples = [self._tail]
        samples.extend(data)
        out = array.array("h")
        pos = self._pos
        while pos < total - 1:
            index = int(pos) + 1
            frac = pos - int(pos)
            start = samples[index]
            end = samples[index + 1]
            value = start + (end - start) * frac
            out.append(int(max(-32768, min(32767, value))))
            pos += self._step
        self._pos = pos - total
        self._tail = data[-1]
        return out.tobytes()


class StreamTtsClient:
    """一次合成走通道池：先用主通道，建不起来立刻换下一条。"""

    def __init__(self, device_uuid: str = ""):
        self._device_uuid = device_uuid or "xiaozhi-gateway"
        self._lock = asyncio.Lock()

    async def synthesize(self, text: str, voice: str | None = None):
        if not text or not text.strip():
            return
        async with self._lock:
            for piece in _split_text(text):
                async for pcm in self._stream_piece(piece, voice):
                    yield pcm

    async def _stream_piece(self, text: str, voice: str | None):
        channels = Config.TTS_CHANNELS
        last_error: Exception | None = None
        for round_index in range(TTS_ROUNDS):
            for index, channel in enumerate(channels):
                name = channel_name(channel, index)
                emitted = False
                try:
                    async for pcm in self._stream_channel(channel, name, text, voice):
                        emitted = True
                        yield pcm
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    last_error = exc
                    if emitted:
                        # 已经推过音频，换通道会重复播报，这一段直接放弃
                        logger.warning("TTS 通道 %s 中途失败，放弃本段：%s", name, exc)
                        return
                    logger.warning(
                        "TTS 通道 %s 合成失败（第 %d/%d 圈）：%s: %s",
                        name,
                        round_index + 1,
                        TTS_ROUNDS,
                        type(exc).__name__,
                        exc,
                    )
        raise RuntimeError(
            f"TTS 全部通道失败: {type(last_error).__name__}: {last_error}"
        )

    async def _stream_channel(self, channel: dict, name: str, text: str, voice: str | None):
        url = str(channel.get("url") or "")
        proto = str(channel.get("proto") or "binary").strip().lower()
        out_rate = int(Config.TELECOM_TTS_SAMPLE_RATE)
        in_rate = int(channel.get("sample_rate") or out_rate)
        resampler = _Resampler(in_rate, out_rate) if in_rate != out_rate else None
        headers = {
            "Content-Type": "application/json",
            "Device-Uuid": self._device_uuid,
            "Authorization": f"Bearer {channel.get('key') or Config.TELEAI_API_KEY}",
        }
        # 0.5 秒握手：实测正常握手 0.16~0.30 秒，挂住时多等只会白等，
        # 直接换下一条通道比在同一条上重试快得多
        ws = await connect_ws(url, headers, open_timeout=Config.TTS_CHANNEL_TIMEOUT)
        emitted = 0
        try:
            if proto == "json":
                payload = {
                    "req_id": uuid.uuid4().hex,
                    "text": text,
                    "audio": {"format": "pcm", "sample_rate": in_rate},
                }
                # 只有 4.0 那套音色表认 voice，其它接入点带上直接报参数错误
                if channel.get("voice") and voice:
                    payload["voice"] = voice
                await ws.send(json.dumps(payload, ensure_ascii=False))
                async for pcm in self._read_json(ws, name, resampler):
                    emitted += len(pcm)
                    yield pcm
            else:
                request = {
                    "req_id": uuid.uuid4().hex,
                    "event": "request-oneshot",
                    "text": text,
                    "voice": voice or Config.TELEAI_TTS_VOICE,
                    "audio": {"format": "pcm", "sample_rate": out_rate},
                    "speech": {
                        "speed": Config.TELECOM_TTS_SPEECH_RATE,
                        "volume": Config.TELECOM_TTS_VOLUME,
                        "pitch": 0,
                    },
                }
                await ws.send(json.dumps(request, ensure_ascii=False))
                async for pcm in self._read_binary(ws, name):
                    emitted += len(pcm)
                    yield pcm
        finally:
            try:
                await ws.close()
            except Exception:
                pass
        if not emitted:
            # 连上了却一个字没合成出来（实测超多方言偶发 0 字节），当失败换下一条
            raise RuntimeError(f"{name} 没有返回音频")

    async def _read_binary(self, ws, name: str):
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=RECV_TIMEOUT)
            if isinstance(raw, str):
                message = json.loads(raw)
                code = message.get("code")
                if code not in (10000, 101, None):
                    raise RuntimeError(
                        f"{name} 错误 code={code} message={message.get('message')}"
                    )
                continue
            msg_type, payload = _parse_frame(raw)
            if msg_type == MSG_STREAM:
                if payload:
                    yield payload
            elif msg_type == MSG_SESSION_END:
                try:
                    message = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return
                code = message.get("code")
                if code not in (10000, 101, None):
                    raise RuntimeError(
                        f"{name} 错误 code={code} message={message.get('message')}"
                    )
                return
        return

    async def _read_json(self, ws, name: str, resampler: _Resampler | None):
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=RECV_TIMEOUT)
            if isinstance(raw, bytes):
                continue
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                continue
            code = message.get("code")
            if code not in (10000, 101, None):
                raise RuntimeError(
                    f"{name} 错误 code={code} message={message.get('message')}"
                )
            result = message.get("result") or {}
            chunk = result.get("audio")
            if chunk:
                pcm = base64.b64decode(chunk)
                if resampler is not None:
                    pcm = resampler.push(pcm)
                if pcm:
                    yield pcm
            if result.get("is_end") or message.get("is_end"):
                return
        return

    async def close(self):
        """没有常驻连接，预留空实现以对齐 TelecomTtsClient 接口。"""
        return None


_shared: StreamTtsClient | None = None


def shared_client() -> StreamTtsClient:
    global _shared
    if _shared is None:
        _shared = StreamTtsClient()
    return _shared
