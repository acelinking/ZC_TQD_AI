import asyncio
import base64
import json
import logging
import uuid

import websockets

try:
    from websockets.exceptions import InvalidStatus
except ImportError:  # 兼容旧版本
    InvalidStatus = getattr(websockets, "InvalidStatus", Exception)

from config import Config
from telecom.auth import build_auth_headers
from telecom.errors import TTS_CODES, describe
from telecom.ws_util import connect_ws, describe_status, resolve_url

logger = logging.getLogger(__name__)

OK_CODES = (10000, 101)
# 服务端偶发返回的错误码：换一条连接重来即可恢复，不做快速失败
RETRY_CODES = (1002, 10503)
MAX_TEXT_CHARS = 500
# 服务端对新建连接不稳定：握手后约 1.3 秒内可能直接以 1002 关闭，或完全不响应。
# 因此每次请求都允许换新连接快速重试；正常首包在 0.3~0.6 秒到达。
FIRST_MESSAGE_TIMEOUT = 5.0
MESSAGE_TIMEOUT = 10.0
MAX_ATTEMPTS = 6


class RetryableError(RuntimeError):
    """可换连接重试的失败（服务端偶发协议错误或超时）。"""


class TelecomTtsClient:
    """超自然流式 TTS，返回 16 bit 单声道 PCM。"""

    def __init__(self, device_uuid: str = ""):
        self._device_uuid = device_uuid
        self._ws = None
        self._lock = asyncio.Lock()
        self._last_done_at = 0.0

    async def _ensure(self):
        if self._ws is not None:
            return
        url, sign_path = resolve_url(Config.TELECOM_WS_BASE, Config.TELECOM_TTS_PATH)
        headers = build_auth_headers(
            "GET", sign_path, device_uuid=self._device_uuid
        )
        try:
            self._ws = await connect_ws(url, headers)
        except InvalidStatus as exc:
            raise RuntimeError(
                f"星辰 TTS 握手被拒绝: HTTP {exc.response.status_code}"
                f"{describe_status(exc)}"
            ) from exc
        except Exception as exc:
            # 连接超时是常态（实测每个请求前都可能握手超时），必须按可重试处理：
            # 之前包成 RuntimeError，synthesize 的重试分支抓不到，整段文字直接
            # 丢掉，设备表现为车型报价那几句完全没播。
            raise RetryableError(
                f"星辰 TTS 连接失败: {type(exc).__name__}: {exc!r}（URL={url}）"
            ) from exc

        if Config.TELECOM_AUTH_MODE == "bearer":
            # 新接口连接后不主动下发握手包，连上即可直接发请求
            return

        # 官方会先回一条握手结果，成功为 101
        try:
            raw = await asyncio.wait_for(self._ws.recv(), timeout=3)
            message = json.loads(raw)
            code = message.get("code")
            if code not in OK_CODES:
                raise RuntimeError(
                    f"星辰 TTS 握手失败: code={code} "
                    f"{describe(code, TTS_CODES)} message={message.get('message')}"
                )
        except asyncio.TimeoutError:
            # 部分环境不主动下发握手包，直接继续
            logger.debug("星辰 TTS 未收到握手包，直接开始合成")

    async def synthesize(self, text: str, voice: str | None = None):
        # voice 只为兼容方言实现（tts_stream）的调用签名，原接口不支持按句换音色
        async with self._lock:
            if len(text) > MAX_TEXT_CHARS:
                logger.warning("TTS 文本超过 %s 字，已截断", MAX_TEXT_CHARS)
                text = text[:MAX_TEXT_CHARS]

            # 新连接有约一半概率被服务端以 1002 断开，换新连接重试即可恢复；
            # 一旦成功，该连接后续请求稳定，因此保持复用。
            loop = asyncio.get_running_loop()
            for attempt in range(MAX_ATTEMPTS):
                wait = self._last_done_at + Config.TELECOM_TTS_MIN_INTERVAL - loop.time()
                if wait > 0:
                    await asyncio.sleep(wait)
                try:
                    async for chunk in self._stream_once(text):
                        yield chunk
                    self._last_done_at = loop.time()
                    return
                except (websockets.ConnectionClosed, asyncio.TimeoutError, RetryableError) as exc:
                    await self.close()
                    if attempt < MAX_ATTEMPTS - 1:
                        # 服务端的坏窗口会持续若干秒，退避要逐次拉长才能躲开
                        backoff = min(0.4 * (2**attempt), 3.0)
                        logger.warning(
                            "星辰 TTS 连接不稳定（%s），%.1f 秒后换连接重试 %s/%s",
                            type(exc).__name__,
                            backoff,
                            attempt + 1,
                            MAX_ATTEMPTS,
                        )
                        await asyncio.sleep(backoff)
                        continue
                    raise RuntimeError(
                        f"星辰 TTS 合成失败: {type(exc).__name__}: {exc}"
                    ) from exc
                except Exception:
                    await self.close()
                    raise

    async def _stream_once(self, text: str):
        await self._ensure()
        payload = {
            "req_id": str(uuid.uuid4()),
            "text": text,
        }
        # bearer 模式（supernaturalrt 接口）只接受 req_id + text，
        # 多传音色/采样率等字段会被服务端丢弃并导致超时。
        if Config.TELECOM_AUTH_MODE != "bearer":
            payload.update(
                {
                    "format": "pcm",
                    "sample_rate": Config.TELECOM_TTS_SAMPLE_RATE,
                    "voice": Config.TELECOM_TTS_VOICE,
                    "speech_rate": Config.TELECOM_TTS_SPEECH_RATE,
                    "volume": Config.TELECOM_TTS_VOLUME,
                }
            )
        await self._ws.send(json.dumps(payload, ensure_ascii=False))
        received_any = False
        yielded = False
        while True:
            timeout = MESSAGE_TIMEOUT if received_any else FIRST_MESSAGE_TIMEOUT
            raw = await asyncio.wait_for(self._ws.recv(), timeout=timeout)
            received_any = True
            message = json.loads(raw)
            code = message.get("code")
            if code not in OK_CODES:
                detail = (
                    f"星辰 TTS 合成失败: code={code} "
                    f"{describe(code, TTS_CODES)} message={message.get('message')}"
                )
                if code in RETRY_CODES:
                    raise RetryableError(detail)
                raise RuntimeError(detail)
            result = message.get("result")
            if not result:
                continue
            audio = result.get("audio")
            if audio:
                yielded = True
                yield base64.b64decode(audio)
            if result.get("is_end"):
                break
        # 服务端偶发只回 is_end 不给音频，按失败重试
        if not yielded:
            raise RetryableError(f"星辰 TTS 未返回音频: {text[:20]}")

    async def close(self):
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None


_shared: TelecomTtsClient | None = None


def shared_client() -> TelecomTtsClient:
    """星辰 TTS 同一 AppKey 只允许一条连接，因此全进程共用一条并按请求串行化。"""
    global _shared
    if _shared is None:
        _shared = TelecomTtsClient()
    return _shared
