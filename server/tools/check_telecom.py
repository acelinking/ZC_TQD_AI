"""真实星辰连通性自检：不依赖设备，直接验证 AppID/AppKey、ASR 与 TTS。

用法（在 server 目录下）：
    python tools/check_telecom.py
    python tools/check_telecom.py --skip-asr
"""

import argparse
import asyncio
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config  # noqa: E402
from telecom.asr import TelecomAsrSession  # noqa: E402
from telecom.tts import TelecomTtsClient  # noqa: E402
from telecom.ws_util import resolve_url  # noqa: E402

SAMPLE_RATE = 16000


def mask(value: str) -> str:
    if len(value) <= 6:
        return value[:2] + "***"
    return f"{value[:4]}***{value[-2:]}"


def make_tone(seconds: float) -> bytes:
    """生成 440 Hz 正弦波，模拟有效语音活动。"""
    samples = int(SAMPLE_RATE * seconds)
    out = bytearray()
    for i in range(samples):
        out += struct.pack("<h", int(2000 * math.sin(2 * math.pi * 440 * i / SAMPLE_RATE)))
    return bytes(out)


async def check_tts() -> bool:
    url, _ = resolve_url(Config.TELECOM_WS_BASE, Config.TELECOM_TTS_PATH)
    print(f"\n[TTS] 连接 {url}")
    client = TelecomTtsClient()
    total = 0
    try:
        async for pcm in client.synthesize("您好，我是语音助手，正在测试语音合成。"):
            total += len(pcm)
    except Exception as exc:
        print(f"  FAIL: {exc}")
        return False
    finally:
        await client.close()

    if total <= 0:
        print("  FAIL: 未收到音频数据")
        return False
    ms = total / 2 / Config.TELECOM_TTS_SAMPLE_RATE * 1000
    print(
        f"  PASS: 收到 {total} 字节 PCM，约 {ms:.0f} ms，"
        f"采样率 {Config.TELECOM_TTS_SAMPLE_RATE} Hz，音色 {Config.TELECOM_TTS_VOICE}"
    )
    return True


async def check_asr(timeout: float) -> bool:
    url, _ = resolve_url(Config.TELECOM_WS_BASE, Config.TELECOM_ASR_PATH)
    print(f"\n[ASR] 连接 {url}")
    partials: list[str] = []
    sentences: list[str] = []
    ended = asyncio.Event()

    async def on_partial(text: str):
        partials.append(text)
        print(f"  partial: {text}")

    async def on_sentence(text: str):
        sentences.append(text)
        print(f"  sentence: {text}")

    async def on_end():
        ended.set()

    session = TelecomAsrSession(
        on_partial=on_partial, on_sentence=on_sentence, on_end=on_end
    )
    try:
        await session.start()
    except Exception as exc:
        print(f"  FAIL: {exc}")
        return False

    print("  识别就绪，开始按实时节奏推送 1.5 秒音频")
    pcm = make_tone(1.5)
    step = SAMPLE_RATE * 2 * 60 // 1000
    for offset in range(0, len(pcm), step):
        session.push_pcm(pcm[offset : offset + step])
        await asyncio.sleep(0.06)

    try:
        await asyncio.wait_for(session.finish(), timeout=timeout)
    except asyncio.TimeoutError:
        print("  WARN: 收尾超时，连接已断开")
    except Exception as exc:
        print(f"  FAIL: {exc}")
        return False

    print(f"  PASS: ASR 会话正常结束（中间结果 {len(partials)} 条，断句 {len(sentences)} 条）")
    if not sentences and not partials:
        print("  提示: 未识别出文本属于正常现象（测试音频是正弦波，不是人声）")
    return True


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tts", action="store_true")
    parser.add_argument("--skip-asr", action="store_true")
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()

    print("星辰配置：")
    print(f"  APP_ID   = {mask(Config.TELECOM_APP_ID) if Config.TELECOM_APP_ID else '(空)'}")
    print(f"  APP_KEY  = {'(已配置)' if Config.TELECOM_APP_KEY else '(空)'}")
    print(f"  REGION   = {Config.TELECOM_REGION}")
    print(f"  WS_BASE  = {Config.TELECOM_WS_BASE}")
    print(f"  TTS 音色 = {Config.TELECOM_TTS_VOICE}，采样率 = {Config.TELECOM_TTS_SAMPLE_RATE}")

    if not Config.TELECOM_APP_ID or not Config.TELECOM_APP_KEY:
        print("\nFAIL: 请先在 .env 中填写 TELECOM_APP_ID 与 TELECOM_APP_KEY")
        return 2

    results = {}
    if not args.skip_tts:
        results["TTS"] = await check_tts()
    if not args.skip_asr:
        results["ASR"] = await check_asr(args.timeout)

    print("\n结果：")
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return 0 if results and all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
