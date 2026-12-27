"""语音闭环自测：星辰 TTS 合成一句话，再把音频喂给星辰 ASR，验证识别结果。

不需要麦克风，也不依赖设备，直接验证「文本 -> 语音 -> 文本」整条链路。

用法（在 server 目录下）：
    python tools/check_voice_loop.py
    python tools/check_voice_loop.py --text "帮我叫一辆车去杭州东站"
"""

import argparse
import asyncio
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config  # noqa: E402
from telecom.asr import TelecomAsrSession  # noqa: E402
from telecom.tts import TelecomTtsClient  # noqa: E402

ASR_RATE = 16000
CHUNK_MS = 200
TAIL_SILENCE_MS = 800


def resample(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """线性插值重采样，16 bit 单声道。"""
    if src_rate == dst_rate or not pcm:
        return pcm
    count = len(pcm) // 2
    src = struct.unpack(f"<{count}h", pcm)
    if count < 2:
        return pcm
    ratio = src_rate / dst_rate
    out_count = int(count / ratio)
    out = [0] * out_count
    for i in range(out_count):
        pos = i * ratio
        i0 = int(pos)
        i1 = min(i0 + 1, count - 1)
        frac = pos - i0
        out[i] = int(src[i0] * (1 - frac) + src[i1] * frac)
    return struct.pack(f"<{out_count}h", *out)


async def synthesize(text: str) -> bytes:
    client = TelecomTtsClient(device_uuid="loop-check")
    chunks: list[bytes] = []
    try:
        async for pcm in client.synthesize(text):
            chunks.append(pcm)
    finally:
        await client.close()
    return b"".join(chunks)


async def recognize(pcm: bytes) -> tuple[list[str], list[str]]:
    partials: list[str] = []
    sentences: list[str] = []
    ended = asyncio.Event()

    async def on_partial(t: str):
        partials.append(t)
        print(f"  partial : {t}")

    async def on_sentence(t: str):
        sentences.append(t)
        print(f"  sentence: {t}")

    async def on_end():
        ended.set()

    session = TelecomAsrSession(on_partial, on_sentence, on_end, device_uuid="loop-check")
    await session.start()
    # 尾部补静音：真实设备说完话后仍有静音，ASR 需要它才能把最后几个字定稿
    pcm = pcm + b"\x00\x00" * int(ASR_RATE * TAIL_SILENCE_MS / 1000)
    step = ASR_RATE * 2 * CHUNK_MS // 1000
    seconds = len(pcm) / (ASR_RATE * 2)
    print(f"  推送 {seconds:.2f} 秒音频")
    for offset in range(0, len(pcm), step):
        session.push_pcm(pcm[offset : offset + step])
        await asyncio.sleep(CHUNK_MS / 1000)
    await asyncio.wait_for(session.finish(), timeout=20)
    return partials, sentences


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="我要打车去火车站")
    args = parser.parse_args()

    if not Config.TELECOM_APP_KEY:
        print("FAIL: 请先在 .env 中配置 TELECOM_APP_KEY")
        return 2

    print(f"待合成文本: {args.text}")
    print(f"[TTS] 采样率 {Config.TELECOM_TTS_SAMPLE_RATE} Hz")
    pcm = await synthesize(args.text)
    if not pcm:
        print("FAIL: TTS 未返回音频")
        return 1
    print(f"  收到 {len(pcm)} 字节 PCM")

    pcm16 = resample(pcm, Config.TELECOM_TTS_SAMPLE_RATE, ASR_RATE)
    print(f"[ASR] 重采样到 {ASR_RATE} Hz，{len(pcm16)} 字节")
    partials, sentences = await recognize(pcm16)

    if not partials and not sentences:
        print("\nFAIL: ASR 未识别出任何文本")
        return 1

    heard = sentences[-1] if sentences else partials[-1]
    print(f"\n识别结果: {heard}")
    print(f"原始文本: {args.text}")
    print("\nPASS: 语音闭环打通（合成 -> 识别）")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
