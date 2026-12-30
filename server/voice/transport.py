"""语音通道层·下行：协议指令与 Opus 音频帧的发送。

只管"把字节按协议的节奏送到设备"，不认识车型、订单、司机这些业务概念。
会话对象（DeviceSession）持有一个 Outbound，播报管道通过它下发文字与音频。
"""

from __future__ import annotations

import asyncio
import logging
import time

import xiaozhi_protocol as xp
from audio.opus_codec import DEVICE_FRAME_MS

logger = logging.getLogger(__name__)

# 音频推送节奏（相对实时帧时长的系数）。设备解码队列仅 40 帧（2.4 秒），
# 满了会丢帧；0.99 相当于每分钟多推约 0.6 秒，既不涨满队列也能吸收网络抖动。
AUDIO_PACE_FACTOR = 0.99
# 相邻两帧 Opus 的下发间隔超过这么久，说明发送端被饿住了
SEND_STALL_WARN = 0.3
# 心跳间隔：设备端 120 秒没收到任何指令会判通道超时
KEEPALIVE_SECONDS = 50


class Outbound:
    """设备下行通道。

    - send_json：协议指令（stt / tts start / tts stop / end_session / ping）
    - send_opus：每帧 60ms 的音频，按 AUDIO_PACE_FACTOR 匀速推送
    """

    def __init__(self, websocket, session_id: str, version: int = 1):
        self.ws = websocket
        self.session_id = session_id
        self.version = version
        self.send_lock = asyncio.Lock()
        # 发送失败后一律丢弃后续指令，避免每帧都刷一遍异常栈
        self.send_failed = False
        # Opus 帧头部时间戳（毫秒），按帧时长递增
        self.timestamp = 0
        # 下一帧该发的时间点（monotonic 秒）
        self._next_audio_at = 0.0
        # 本段统计：已发帧数、发送停顿次数与合计时长
        self.frames_sent = 0
        self.send_stalls = 0
        self.send_stall_total = 0.0
        self._last_audio_sent_at = 0.0
        self._keepalive_task: asyncio.Task | None = None

    async def send_json(self, payload: str):
        if self.send_failed:
            return
        async with self.send_lock:
            try:
                await self.ws.send_text(payload)
            except Exception:
                # 设备已经断开，后续指令一律丢弃，避免刷屏异常栈
                self.send_failed = True

    async def send_opus(self, frame: bytes):
        # 按帧时长匀速推送。固件侧解码队列是 240 帧（14.4 秒，
        # main/audio/audio_service.h 的 MAX_DECODE_PACKETS_IN_QUEUE），
        # 下行音频走 wait=true 入队，所以不会因队列满丢帧；真正的风险是
        # 队列被我们喂空——空了设备就没数据可播，听感就是"卡一下"。
        # 因此比实时略快一点（0.99 倍）持续累积缓冲。
        loop = asyncio.get_running_loop()
        now = loop.time()
        if self._next_audio_at < now - 0.5:
            self._next_audio_at = now
        delay = self._next_audio_at - now
        if delay > 0:
            await asyncio.sleep(delay)
        if self.send_failed:
            return
        # 取证：相邻两帧的下发间隔（正常 60ms）。超过 SEND_STALL_WARN 说明
        # 发送端被饿住了（队列没货），设备那边必然出现断音。
        sent_at = time.monotonic()
        if self._last_audio_sent_at:
            stall = sent_at - self._last_audio_sent_at
            if 0 < stall < 5.0 and stall > SEND_STALL_WARN:
                self.send_stalls += 1
                self.send_stall_total += stall
                logger.info(
                    "下发停顿 %.2fs（本段已发 %d 帧 / %.1fs 音频）",
                    stall,
                    self.frames_sent,
                    self.frames_sent * DEVICE_FRAME_MS / 1000.0,
                )
        self._last_audio_sent_at = sent_at
        async with self.send_lock:
            try:
                await self.ws.send_bytes(
                    xp.pack_audio(frame, self.version, self.timestamp)
                )
            except Exception:
                self.send_failed = True
                logger.warning("下行音频发送失败，后续帧全部丢弃")
                return
        self.frames_sent += 1
        # 每 25 帧（1.5 秒音频）报一次真实播出进度：测试脚本据此判断
        # "设备已经播到第几秒"，比"合成开始"那行日志准得多
        if self.frames_sent % 25 == 0:
            logger.info(
                "播报进度：本段已播 %.1f 秒（%d 帧）",
                self.frames_sent * DEVICE_FRAME_MS / 1000.0,
                self.frames_sent,
            )
        self.timestamp += DEVICE_FRAME_MS
        self._next_audio_at = (
            max(self._next_audio_at, now) + DEVICE_FRAME_MS * AUDIO_PACE_FACTOR / 1000.0
        )

    def reset_segment_stats(self):
        """新的一段播报开始：发送侧的停顿取证从零开始。"""

        self.frames_sent = 0
        self.send_stalls = 0
        self.send_stall_total = 0.0
        self._last_audio_sent_at = 0.0

    def start_keepalive(self):
        self._keepalive_task = asyncio.create_task(self._keepalive())

    async def _keepalive(self):
        """定时给设备发一条空指令，刷新它的 120 秒通道超时，避免待机久了被判超时。"""

        while True:
            await asyncio.sleep(KEEPALIVE_SECONDS)
            try:
                await self.send_json(xp.system_message("ping"))
            except Exception:
                return

    async def stop(self):
        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
            await asyncio.gather(self._keepalive_task, return_exceptions=True)
            self._keepalive_task = None
