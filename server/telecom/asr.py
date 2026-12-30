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
from telecom.errors import ASR_CODES, describe
from telecom.ws_util import connect_ws, describe_status, resolve_url

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHUNK_MS = 200
CHUNK_BYTES = SAMPLE_RATE * 2 * CHUNK_MS // 1000
MAX_BUFFER_BYTES = SAMPLE_RATE * 2 * 10
OK_CODES = (10000, 101)


# 进程内的建连计数。上游按 AppId 限并发，出问题时必须能一眼看出是
# "建得太多"还是"关不掉"，否则只能靠猜。
_STATS = {"start": 0, "ok": 0, "fail": 0, "close": 0, "active": 0}


def stats_text() -> str:
    return (
        f"累计 建 {_STATS['start']} / 成 {_STATS['ok']} / 败 {_STATS['fail']} / "
        f"关 {_STATS['close']} / 活跃 {_STATS['active']}"
    )


class TelecomAsrSession:
    """一路设备对应一路星辰超多方言实时 ASR。"""

    def __init__(
        self,
        on_partial,
        on_sentence,
        on_end,
        device_uuid: str = "",
        url: str = "",
        key: str = "",
        open_timeout: float = 0.9,
    ):
        self._on_partial = on_partial
        self._on_sentence = on_sentence
        self._on_end = on_end
        self._device_uuid = device_uuid
        # 通道池会给每条通道单独传接入点与 Key；留空则回落到 .env 里的
        # TELECOM_WS_BASE / TELECOM_ASR_PATH + 签名鉴权（老的单通道形态）
        self._url = url
        self._key = key
        self._open_timeout = open_timeout
        self._ws = None
        self._pcm = bytearray()
        self._sender_task: asyncio.Task | None = None
        self._receiver_task: asyncio.Task | None = None
        self._end_event = asyncio.Event()
        self._closing = False
        self._started = False
        self._next_send_at = 0.0
        self._last_sentence = ""
        self._last_partial = ""
        self._req_id = str(uuid.uuid4())
        # 本会话已经推上去多少块 200ms 音频（关闭/无响应时用于判断是空转还是没人推理）
        self._sent_chunks = 0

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

    async def _start(self):
        if self._url:
            url = self._url
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._key or Config.TELEAI_API_KEY}",
            }
            if self._device_uuid:
                headers["Device-Uuid"] = self._device_uuid
        else:
            url, sign_path = resolve_url(Config.TELECOM_WS_BASE, Config.TELECOM_ASR_PATH)
            headers = build_auth_headers(
                "GET", sign_path, device_uuid=self._device_uuid
            )
        try:
            # 握手实测 0.16~0.30 秒：真挂住时 2 秒全在干等，用户开口时通道还没建好。
            # 收到 0.9 秒，失败就立刻换连接重试，配合上层 6 次重试 + 抖动，
            # 上游抖动时恢复时间从 12 秒压到 4 秒左右。
            self._ws = await connect_ws(url, headers, open_timeout=self._open_timeout)
        except InvalidStatus as exc:
            raise RuntimeError(
                f"星辰 ASR 握手被拒绝: HTTP {exc.response.status_code}"
                f"{describe_status(exc)}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"星辰 ASR 连接失败: {type(exc).__name__}: {exc!r}（URL={url}）"
            ) from exc

        await self._ws.send(
            json.dumps(
                {
                    "req_id": self._req_id,
                    "rec_status": 0,
                    "option": {
                        "format": "pcm",
                        "sample_rate": SAMPLE_RATE,
                        "enable_punctuation": True,
                        "enable_inverse_text_normalization": True,
                    },
                },
                ensure_ascii=False,
            )
        )

        try:
            message = {}
            for _ in range(2):
                try:
                    raw = await asyncio.wait_for(self._ws.recv(), timeout=4)
                except asyncio.TimeoutError as exc:
                    if message:
                        break
                    raise RuntimeError(
                        "星辰 ASR 启动超时，4 秒内未返回识别就绪"
                    ) from exc
                except websockets.ConnectionClosed as exc:
                    raise RuntimeError(
                        f"星辰 ASR 启动后连接被关闭: code={exc.code} reason={exc.reason}"
                    ) from exc
                message = json.loads(raw)
                if message.get("code") is not None:
                    break
        except websockets.ConnectionClosed as exc:
            raise RuntimeError(
                f"星辰 ASR 启动后连接被关闭: code={exc.code} reason={exc.reason}"
            ) from exc

        code = message.get("code")
        if code is not None and code not in OK_CODES:
            raise RuntimeError(
                f"星辰 ASR 启动失败: code={code} {describe(code, ASR_CODES)} "
                f"message={message.get('message')}"
            )

        self._next_send_at = asyncio.get_event_loop().time()
        self._sender_task = asyncio.create_task(self._send_loop())
        self._receiver_task = asyncio.create_task(self._recv_loop())

    def is_closed(self) -> bool:
        """通道是否已经不可用（连接没了或被标记收尾）。"""
        return self._ws is None or self._closing

    def push_pcm(self, pcm: bytes):
        if self._closing or not pcm:
            return
        overflow = len(self._pcm) + len(pcm) - MAX_BUFFER_BYTES
        if overflow > 0:
            del self._pcm[:overflow]
        self._pcm.extend(pcm)

    async def _send_audio(self, pcm: bytes):
        await self._ws.send(
            json.dumps(
                {
                    "rec_status": 1,
                    "audio_stream": base64.b64encode(pcm).decode("ascii"),
                }
            )
        )
        # 关闭时打出来，用来判断“通道被关”时到底推了多少音频上去：
        # 推了 0 块 = 一直在空转；推了很多块却没有任何识别 = 服务端没在推理
        self._sent_chunks += 1

    async def _send_loop(self):
        """按实时节奏推流，避免触发 4007 非实时音频。"""
        try:
            while not self._closing:
                now = asyncio.get_event_loop().time()
                if len(self._pcm) >= CHUNK_BYTES and now >= self._next_send_at:
                    pcm = bytes(self._pcm[:CHUNK_BYTES])
                    del self._pcm[:CHUNK_BYTES]
                    await self._send_audio(pcm)
                    self._next_send_at = now + CHUNK_MS / 1000
                await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            pass
        except websockets.ConnectionClosed as exc:
            # 星辰自己断开（4003 推理资源不足、会话超时）是正常生命周期事件，
            # 打整段 traceback 只会淹掉真正的问题。把原因记清楚，交给上层重建。
            logger.warning(
                "星辰 ASR 发送中连接被关闭: code=%s reason=%s",
                getattr(exc, "code", "?"),
                getattr(exc, "reason", ""),
            )
            self._end_event.set()
        except Exception:
            logger.exception("星辰 ASR 发送循环异常")
            self._end_event.set()

    async def _recv_loop(self):
        try:
            async for raw in self._ws:
                message = json.loads(raw)
                code = message.get("code")
                if code not in OK_CODES:
                    logger.error(
                        "星辰 ASR 返回错误: code=%s %s message=%s",
                        code,
                        describe(code, ASR_CODES),
                        message.get("message"),
                    )
                    self._end_event.set()
                    break

                status = message.get("res_status")
                text = self._extract_text(message)
                if status == 2 and text:
                    self._last_partial = text
                    await self._on_partial(text)
                elif status == 3 and text:
                    await self._emit_sentence(text)
                elif status == 4:
                    if text:
                        await self._emit_sentence(text)
                    self._end_event.set()
                    break
        except asyncio.CancelledError:
            pass
        except websockets.ConnectionClosed as exc:
            # 必须记关闭码，否则只能看到“关闭”两个字，查不出是哪种关闭：
            # 1000 正常关闭 / 1001 服务端换节点 / 4003 推理资源不足 /
            # 1006 异常断开（4G 空闲后 NAT 映射被回收时常见，收不到 close 帧）
            logger.info(
                "星辰 ASR 连接已关闭: code=%s reason=%s（已推 %d 块 / %.1f 秒音频）",
                getattr(exc, "code", "?"),
                getattr(exc, "reason", ""),
                self._sent_chunks,
                self._sent_chunks * CHUNK_MS / 1000.0,
            )
            self._end_event.set()
        except Exception:
            logger.exception("星辰 ASR 接收循环异常")
            self._end_event.set()
        finally:
            # 必须通知上层：星辰会主动关连接（如 4003 推理资源不足），
            # 上层若不知道，就会一直以为识别通道还在
            try:
                await self._on_end()
            except Exception:
                logger.exception("星辰 ASR 结束回调异常")

    @staticmethod
    def _norm_text(text: str) -> str:
        """去掉标点空白再比较：终稿带句号、中间结果不带，直接比会判成两句。"""
        for ch in " \t\r\n。！？!?，,、.；;：:":
            text = text.replace(ch, "")
        return text

    async def _emit_sentence(self, text: str):
        # res_status=4 可能重复最后一句，做一次去重
        if self._norm_text(text) == self._norm_text(self._last_sentence):
            return
        self._last_sentence = text
        await self._on_sentence(text)

    @property
    def last_partial(self) -> str:
        """最近一次中间结果（星辰已识别但可能还没给终稿）。"""
        return self._last_partial

    def has_unemitted(self) -> bool:
        """是否还有“识别出来了但星辰没给终稿”的尾巴文本。

        星辰会在 res_status=3 主动按语义断句，多数情况下不需要我们补刀；
        只有它一直没断句时（长句没说完就停下）才需要用 rec_status=2 逼一次。

        判断用“包含”而不是“相等”：星辰先给终稿「苏州园区站。」，随后又补一条
        过时的中间结果「苏州园区」，两者不相等，会被当成没说完的尾巴再送一次
        （日志实证：23:41:58 终稿“苏州园区站。”，23:42:00 兜底又送“苏州园区”，
        同一句出现两个版本，滴滴据此把“苏州园区”当成起点）。
        """
        partial = self._norm_text(self._last_partial)
        if not partial:
            return False
        return partial not in self._norm_text(self._last_sentence)

    @staticmethod
    def _extract_text(message: dict) -> str:
        results = (message.get("data") or {}).get("results") or []
        if not results:
            return ""
        item = results[0]
        return (item.get("smart_text") or item.get("text") or "").strip()

    async def finish(self, timeout: float = 3.0):
        """设备停止说话：按实时节奏发完剩余音频并等待最终结果。"""
        if self._ws is None:
            return
        self._closing = True
        if self._sender_task is not None:
            self._sender_task.cancel()
            await asyncio.gather(self._sender_task, return_exceptions=True)
        try:
            while self._pcm:
                pcm = bytes(self._pcm[:CHUNK_BYTES])
                del self._pcm[:CHUNK_BYTES]
                await self._send_audio(pcm)
                if len(self._pcm):
                    await asyncio.sleep(CHUNK_MS / 1000)
            await self._ws.send(json.dumps({"rec_status": 2}))
            # 终稿通常 1 秒内到达；等太久会拖慢下一句的静音判断
            try:
                await asyncio.wait_for(self._end_event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
            # 不管是被星辰直接结束还是超时，只要中间结果还没转成终稿就必须补上。
            # 实测星辰收到 rec_status=2 后经常只回 res_status=4（空文本）就关连接，
            # 原来只在超时分支兜底，这种情况整句会被静默丢掉：
            # 设备停在“聆听中”，用户等不到任何回应。
            if self.has_unemitted():
                logger.warning(
                    "星辰未给终稿，用中间结果兜底：%s", self._last_partial
                )
                await self._emit_sentence(self._last_partial)
        except Exception:
            logger.exception("星辰 ASR 收尾异常")
        finally:
            await self.close()

    async def close(self):
        if self._started:
            self._started = False
            _STATS["close"] += 1
            _STATS["active"] = max(0, _STATS["active"] - 1)
        self._closing = True
        for task in (self._sender_task, self._receiver_task):
            if task is not None and not task.done():
                task.cancel()
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
