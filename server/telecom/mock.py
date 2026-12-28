import asyncio
import logging

from config import Config

logger = logging.getLogger(__name__)


class MockAsrSession:
    """与其他 ASR 会话同接口的桩实现，用于本地联调设备协议。"""

    def __init__(self, on_partial, on_sentence, on_end):
        self._on_partial = on_partial
        self._on_sentence = on_sentence
        self._on_end = on_end
        self._pcm_bytes = 0
        self._emitted = False
        self._closed = False

    async def start(self):
        logger.info("Mock ASR 会话已建立")

    def push_pcm(self, pcm: bytes):
        if self._closed:
            return
        self._pcm_bytes += len(pcm)
        # 收到约 0.6 秒音频后给出中间结果，模拟实时识别
        if not self._emitted and self._pcm_bytes >= 16000 * 2 * 6 // 10:
            self._emitted = True
            asyncio.create_task(self._on_partial(Config.MOCK_ASR_TEXT))
            asyncio.create_task(self._on_sentence(Config.MOCK_ASR_TEXT))

    async def finish(self):
        if not self._emitted:
            self._emitted = True
            await self._on_sentence(Config.MOCK_ASR_TEXT)
        await self._on_end()
        self._closed = True

    async def close(self):
        self._closed = True

    def is_closed(self) -> bool:
        return self._closed

    def has_unemitted(self) -> bool:
        # 桩没有中间结果状态，按"没有待发文本"处理，保持通道可复用
        return False


class MockTtsClient:
    """返回 24 kHz 静音 PCM，验证服务端分帧与下发链路。"""

    def __init__(self, sample_rate: int = 24000):
        self._sample_rate = sample_rate

    async def synthesize(self, text: str):
        logger.info("Mock TTS 合成: %s", text)
        total = b"\x00\x00" * int(self._sample_rate * 0.4)
        step = self._sample_rate * 2 // 50  # 20 ms
        for offset in range(0, len(total), step):
            await asyncio.sleep(0.02)
            yield total[offset : offset + step]

    async def close(self):
        return None
