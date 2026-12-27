"""假设备全自动下行音频测试。

以真机协议连上网关，注入一句用户话，把网关下发的 Opus 帧按设备的方式
解码成 PCM，再检查：
1. 总时长、帧数是否连续（一帧 60ms，缺帧会表现为时间不连续）；
2. 字间爆音：相邻取样阶跃远超局部中位跳变；
3. 句中缺口：有声区间里出现整段零值。

用法：
    python fake_device_probe.py --text "帮我叫个车从苏州工业园区东沙湖邻里中心到苏州火车站"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import wave

import numpy as np

SERVER_DIR = r"c:\Users\admin\Trae\ZC_TQD_AI\server"
sys.path.insert(0, SERVER_DIR)

import xiaozhi_protocol as xp  # noqa: E402
from audio.opus_codec import OpusDecoder  # noqa: E402

OUT_DIR = os.path.join(os.environ["TEMP"], "fake_device_probe")


def analyze(pcm: np.ndarray, rate: int) -> dict:
    x = pcm.astype(np.float32) / 32768.0
    frame = max(1, int(0.02 * rate))
    count = len(x) // frame
    blocks = x[: count * frame].reshape(count, frame)
    rms = np.sqrt((blocks**2).mean(axis=1) + 1e-12)

    silent = rms < 1e-4
    gaps = []
    index = 0
    while index < count:
        if not silent[index]:
            index += 1
            continue
        begin = index
        while index < count and silent[index]:
            index += 1
        if begin > 0 and index < count and (index - begin) >= 5:
            gaps.append({"at": round(begin * 0.02, 2), "ms": (index - begin) * 20})

    diff = np.abs(np.diff(x))
    window = int(0.05 * rate)
    clicks = []
    for position in np.flatnonzero(diff > 0.25):
        low = max(0, position - window)
        high = min(len(diff), position + window)
        local = float(np.median(diff[low:high])) + 1e-6
        if diff[position] > max(0.25, 20 * local):
            clicks.append({"at": round(position / rate, 2), "jump": round(float(diff[position]), 3)})
    merged = []
    for click in clicks:
        if merged and click["at"] - merged[-1]["at"] < 0.1:
            continue
        merged.append(click)

    return {
        "duration": round(len(x) / rate, 2),
        "frames": count,
        "silent_seconds": round(float(silent.sum()) * 0.02, 2),
        "gaps": gaps,
        "clicks": merged,
        "rms_per_second": [
            round(float(rms[i : i + 50].mean()), 4) for i in range(0, count, 50)
        ],
    }


async def run(text: str, url: str, wait: float) -> tuple[bytes, int, list[dict]]:
    import websockets

    headers = {"device-id": "debug-probe", "authorization": "Bearer debug"}
    try:
        ws = await websockets.connect(url, additional_headers=headers)
    except TypeError:
        ws = await websockets.connect(url, extra_headers=headers)

    async with ws:
        await ws.send(json.dumps({
            "type": "hello",
            "version": 3,
            "transport": "websocket",
            "audio_params": {"format": "opus", "sample_rate": 24000, "channels": 1, "frame_duration": 60},
        }))
        hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        rate = int(hello.get("audio_params", {}).get("sample_rate", 24000))
        print(f"服务端 hello: session={hello.get('session_id')} rate={rate}", flush=True)

        await ws.send(json.dumps({"type": "listen", "state": "start", "mode": "auto"}))
        await ws.send(json.dumps({"type": "listen", "state": "start", "text": text}))
        print(f"已注入用户语句：{text}", flush=True)

        # 下行是 24 kHz Opus，必须按 hello 里的采样率解码，否则样本数会被当成 16 kHz 处理
        decoder = OpusDecoder(rate, 60)
        pcm = bytearray()
        count = 0
        events: list[dict] = []
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            try:
                message = await asyncio.wait_for(ws.recv(), timeout=2.0)
            except asyncio.TimeoutError:
                continue
            except websockets.ConnectionClosed:
                break
            if isinstance(message, bytes):
                count += 1
                pcm.extend(decoder.decode(xp.unpack_audio(message, 3)))
            else:
                data = json.loads(message)
                events.append(data)
                if data.get("type") == "tts":
                    print(
                        f"  [{time.strftime('%H:%M:%S')}] tts {data.get('state')} "
                        f"{data.get('text') or ''}",
                        flush=True,
                    )
    return bytes(pcm), rate, events, count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="帮我叫个车从苏州工业园区东沙湖邻里中心到苏州火车站")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/xiaozhi/v1/")
    parser.add_argument("--wait", type=float, default=45.0)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    pcm, rate, events, count = asyncio.run(run(args.text, args.url, args.wait))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(OUT_DIR, f"downlink_{stamp}.wav")
    with wave.open(path, "wb") as fp:
        fp.setnchannels(1)
        fp.setsampwidth(2)
        fp.setframerate(rate)
        fp.writeframes(pcm)
    print(f"收到 {count} 帧 / {len(pcm) / 2 / rate:.2f}s → {path}", flush=True)

    report = analyze(np.frombuffer(pcm, dtype=np.int16), rate)
    print(f"帧数 {report['frames']}（每帧 20ms 统计）静音 {report['silent_seconds']}s")
    print(f"句中缺口 {len(report['gaps'])} 处：" + ("" if report["gaps"] else "无"))
    for gap in report["gaps"][:12]:
        print(f"  t={gap['at']}s 零值 {gap['ms']}ms")
    print(f"爆音 {len(report['clicks'])} 处：" + ("" if report["clicks"] else "无"))
    for click in report["clicks"][:12]:
        print(f"  t={click['at']}s 阶跃 {click['jump']}")
    print(f"每秒能量 {report['rms_per_second']}")


if __name__ == "__main__":
    main()
