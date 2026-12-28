"""星辰 Xing-Audio4.0-TTS-Streaming（方言音色）接入。

接口与 telecom.tts.TelecomTtsClient 一致：`synthesize(text)` 是 async generator，
吐 PCM（24kHz / 16bit / 单声道），app.py 通过 VOICE_PROVIDER 选择实现。
上行是 JSON（request-oneshot），下行是专属二进制帧：type=3 为音频、type=15 为会话结束。
"""
import asyncio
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
# 合成失败重试次数与单次握手超时：网络抖动时最坏等待 = 次数 × 超时 ≈ 10 秒
TTS_RETRIES = 2
TTS_OPEN_TIMEOUT = 5.0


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


class StreamTtsClient:
    """一次合成一条连接（request-oneshot），与方言项目的用法一致。"""

    def __init__(self, device_uuid: str = ""):
        self._device_uuid = device_uuid or "xiaozhi-gateway"
        self._lock = asyncio.Lock()

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "Device-Uuid": self._device_uuid,
            "Authorization": f"Bearer {Config.TELEAI_API_KEY}",
        }

    async def synthesize(self, text: str, voice: str | None = None):
        if not text or not text.strip():
            return
        async with self._lock:
            for piece in _split_text(text):
                async for pcm in self._stream_once(piece, voice):
                    yield pcm

    async def _stream_once(self, text: str, voice: str | None = None):
        request = {
            "req_id": uuid.uuid4().hex,
            "event": "request-oneshot",
            "text": text,
            "voice": voice or Config.TELEAI_TTS_VOICE,
            "audio": {
                "format": "pcm",
                # 必须与设备侧/Opus 编码用的采样率一致，避免设备端再重采样
                "sample_rate": Config.TELECOM_TTS_SAMPLE_RATE,
            },
            "speech": {
                "speed": Config.TELECOM_TTS_SPEECH_RATE,
                "volume": Config.TELECOM_TTS_VOLUME,
                "pitch": 0,
            },
        }
        last_error: Exception | None = None
        # 失败重试 2 次、单次握手 5 秒封顶：原来 3 次 × 8 秒，网络抖动时
        # 最坏要等 20 多秒才死心，用户早就不耐烦了。缩短后最坏约 10 秒放弃，
        # 代价是网络偶发抖动时更容易直接丢掉这一段（届时用户重说一句即可）。
        for attempt in range(TTS_RETRIES):
            emitted = False
            ws = None
            try:
                ws = await connect_ws(
                    Config.TELEAI_TTS_URL, self._headers(), open_timeout=TTS_OPEN_TIMEOUT
                )
                await ws.send(json.dumps(request, ensure_ascii=False))
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=RECV_TIMEOUT)
                    if isinstance(raw, str):
                        message = json.loads(raw)
                        code = message.get("code")
                        if code not in (10000, None):
                            raise RuntimeError(
                                f"方言 TTS 错误 code={code} message={message.get('message')}"
                            )
                        continue
                    msg_type, payload = _parse_frame(raw)
                    if msg_type == MSG_STREAM:
                        if payload:
                            emitted = True
                            yield payload
                    elif msg_type == MSG_SESSION_END:
                        try:
                            message = json.loads(payload.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            break
                        code = message.get("code")
                        if code not in (10000, None):
                            raise RuntimeError(
                                f"方言 TTS 错误 code={code} message={message.get('message')}"
                            )
                        break
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_error = exc
                if emitted:
                    # 已经推过音频，重试会重复播报，直接放弃这一段
                    logger.warning("方言 TTS 中途失败，放弃本段：%s", exc)
                    return
                logger.warning(
                    "方言 TTS 合成失败（第 %d/%d 次）：%s: %s",
                    attempt + 1,
                    TTS_RETRIES,
                    type(exc).__name__,
                    exc,
                )
                await asyncio.sleep(0.4 * (attempt + 1))
            finally:
                if ws is not None:
                    try:
                        await ws.close()
                    except Exception:
                        pass
        raise RuntimeError(
            f"方言 TTS 合成失败: {type(last_error).__name__}: {last_error}"
        )

    async def close(self):
        """没有常驻连接，预留空实现以对齐 TelecomTtsClient 接口。"""
        return None


_shared: StreamTtsClient | None = None


def shared_client() -> StreamTtsClient:
    global _shared
    if _shared is None:
        _shared = StreamTtsClient()
    return _shared
