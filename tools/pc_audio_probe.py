"""电脑侧闭环音频测试。

流程：
1. 把电脑扬声器音量设为 70%；
2. 用星辰 TTS 合成"唤醒词 + 指令"并从扬声器播放，驱动设备收音；
3. 全程用电脑麦克风录音；
4. 分析录音里的断点（说话中间的静音缺口）和爆音（取样阶跃），
   给出时间点，便于和网关日志对齐。

用法：
    python pc_audio_probe.py --text "帮我叫个车从苏州工业园区东沙湖邻里中心到苏州火车站"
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
import sounddevice as sd

WAKE_WORD = "你好小智"
OUT_DIR = os.path.join(os.environ["TEMP"], "pc_audio_probe")


def set_speaker_volume(percent: int) -> float:
    """把默认扬声器音量设成指定百分比，返回设置后的实际值。"""
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities

    device = AudioUtilities.GetSpeakers()
    try:
        volume = device.EndpointVolume
    except AttributeError:
        from pycaw.pycaw import IAudioEndpointVolume

        interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = interface.QueryInterface(IAudioEndpointVolume)
    volume.SetMasterVolumeLevelScalar(percent / 100.0, None)
    return volume.GetMasterVolumeLevelScalar()


def sapi_synth(text: str, path: str, voice: str = "Microsoft Huihui Desktop") -> tuple[np.ndarray, int]:
    """用 Windows 自带语音合成生成 WAV（不依赖星辰 TTS，避免受其服务波动影响）。"""
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SelectVoice('{voice}'); "
        f"$s.SetOutputToWaveFile('{path}'); "
        f"$s.Speak([Console]::In.ReadToEnd()); $s.Dispose()"
    )
    import subprocess

    subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        input=text.encode("utf-8"),
        check=True,
    )
    with wave.open(path, "rb") as fp:
        rate = fp.getframerate()
        channels = fp.getnchannels()
        width = fp.getsampwidth()
        raw = fp.readframes(fp.getnframes())
    if width != 2:
        raise RuntimeError(f"语音合成输出位深不支持: {width * 8} bit")
    data = np.frombuffer(raw, dtype=np.int16)
    if channels > 1:
        data = data.reshape(-1, channels)[:, 0]
    return data, rate


def play_file(path: str) -> None:
    """交给 Windows 自己的播放器放音，避免和 PortAudio 的录音流抢设备。"""
    import subprocess

    subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"(New-Object Media.SoundPlayer '{path}').PlaySync()"],
        check=True,
    )


def analyze(pcm: np.ndarray, rate: int, start_offset: float) -> dict:
    """按 20 ms 帧统计能量，找断点和爆音。"""
    x = pcm.astype(np.float32) / 32768.0
    frame = max(1, int(0.02 * rate))
    count = len(x) // frame
    blocks = x[: count * frame].reshape(count, frame)
    rms = np.sqrt((blocks**2).mean(axis=1) + 1e-12)

    noise = float(np.percentile(rms, 10))
    threshold = max(noise * 3.0, 0.004)
    active = rms > threshold

    # 断点：一段连续有声之中，夹着 140 ms 以上的静音
    gaps = []
    index = 0
    while index < count:
        if active[index]:
            index += 1
            continue
        begin = index
        while index < count and not active[index]:
            index += 1
        length = index - begin
        if length >= 7 and begin > 0 and index < count:
            gaps.append(
                {
                    "at": round(start_offset + begin * frame / rate, 2),
                    "ms": round(length * frame / rate * 1000),
                    "before_rms": round(float(rms[begin - 1]), 4),
                    "after_rms": round(float(rms[index]) if index < count else 0.0, 4),
                }
            )

    # 爆音：相邻取样跳变远超局部中位跳变
    diff = np.abs(np.diff(x))
    window = int(0.05 * rate)
    clicks = []
    if len(diff) > window * 2:
        for position in np.flatnonzero(diff > 0.25):
            low = max(0, position - window)
            high = min(len(diff), position + window)
            local = float(np.median(diff[low:high])) + 1e-6
            if diff[position] > max(0.25, 20 * local):
                clicks.append(
                    {"at": round(start_offset + position / rate, 2), "jump": round(float(diff[position]), 3)}
                )
    # 相邻的爆音归并成一处
    merged = []
    for click in clicks:
        if merged and click["at"] - merged[-1]["at"] < 0.1:
            continue
        merged.append(click)

    return {
        "duration": round(len(x) / rate, 2),
        "noise_floor": round(noise, 4),
        "threshold": round(threshold, 4),
        "speech_ratio": round(float(active.mean()), 3),
        "gaps": gaps,
        "clicks": merged,
        "rms_per_second": [
            round(float(rms[i : i + int(1 / 0.02)].mean()), 4)
            for i in range(0, count, max(1, int(1 / 0.02)))
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="帮我叫个车从苏州工业园区东沙湖邻里中心到苏州火车站")
    parser.add_argument("--volume", type=int, default=70)
    parser.add_argument("--seconds", type=float, default=45.0)
    parser.add_argument("--skip", type=float, default=13.5, help="分析时跳过开头的秒数（避开电脑自己播的声音）")
    parser.add_argument("--rate", type=int, default=48000, help="录音采样率")
    parser.add_argument("--input-device", type=int, default=20, help="录音设备索引（WDM-KS 麦克风阵列 1）")
    parser.add_argument("--in-channels", type=int, default=2, help="录音通道数")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    wav_path = os.path.join(OUT_DIR, f"mic_{stamp}.wav")
    report_path = os.path.join(OUT_DIR, f"report_{stamp}.json")

    actual = set_speaker_volume(args.volume)
    print(f"[1] 扬声器音量已设为 {actual * 100:.0f}%（目标 {args.volume}%）", flush=True)

    wake_path = os.path.join(OUT_DIR, f"wake_{stamp}.wav")
    cmd_path = os.path.join(OUT_DIR, f"cmd_{stamp}.wav")
    wake, wake_rate = sapi_synth(WAKE_WORD, wake_path)
    command, command_rate = sapi_synth(args.text, cmd_path)
    print(
        f"[2] 语音已合成：唤醒词 {len(wake) / wake_rate:.1f}s / 指令 {len(command) / command_rate:.1f}s",
        flush=True,
    )
    cmd_at = 0.8 + len(wake) / wake_rate + 4.0
    print(f"    唤醒词 0.8s 处播放，指令 {cmd_at:.1f}s 处播放", flush=True)

    total = int(args.seconds * args.rate)
    recorded = sd.rec(
        total,
        samplerate=args.rate,
        channels=args.in_channels,
        dtype="int16",
        device=args.input_device,
    )
    started = time.time()
    print(f"[3] 开始录音 {args.seconds:.0f}s，{time.strftime('%H:%M:%S', time.localtime(started))}", flush=True)

    def drive_device():
        time.sleep(0.8)
        play_file(wake_path)
        print(f"[4] 唤醒词已播完 {time.strftime('%H:%M:%S')}", flush=True)
        time.sleep(4.0)
        play_file(cmd_path)
        print(f"[5] 指令已播完 {time.strftime('%H:%M:%S')}", flush=True)

    import threading

    driver = threading.Thread(target=drive_device, daemon=True)
    driver.start()
    sd.wait()
    driver.join(timeout=1.0)

    elapsed = time.time() - started
    pcm = recorded[:, 0]

    with wave.open(wav_path, "wb") as fp:
        fp.setnchannels(1)
        fp.setsampwidth(2)
        fp.setframerate(args.rate)
        fp.writeframes(pcm.tobytes())
    print(f"[6] 录音完成 {elapsed:.1f}s → {wav_path}", flush=True)

    skip = args.skip if args.skip > 0 else 0.0
    report = analyze(pcm[int(skip * args.rate) :], args.rate, skip)
    report["started_at"] = time.strftime("%H:%M:%S", time.localtime(started))
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)

    print(f"    噪声底 {report['noise_floor']}  门限 {report['threshold']}  有声占比 {report['speech_ratio']}")
    print(f"    断点 {len(report['gaps'])} 处：" + ("" if report["gaps"] else "无"))
    for gap in report["gaps"][:10]:
        print(f"      t={gap['at']}s 静音 {gap['ms']}ms（前后能量 {gap['before_rms']} / {gap['after_rms']}）")
    print(f"    爆音 {len(report['clicks'])} 处：" + ("" if report["clicks"] else "无"))
    for click in report["clicks"][:10]:
        print(f"      t={click['at']}s 阶跃 {click['jump']}")
    print(f"    每秒能量 {report['rms_per_second']}")
    print(f"[7] 报告 → {report_path}")


if __name__ == "__main__":
    main()
