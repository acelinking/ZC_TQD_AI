"""设备协议仿真器：冒充小智 ESP32 设备，验证自建网关的 OTA 与 WebSocket 链路。

用法（默认就是对着麦克风说话）：
    python tools/device_sim.py                                # 麦克风拾音
    python tools/device_sim.py --speak "我要打车去火车站"      # 用星辰 TTS 合成人声
    python tools/device_sim.py --sine                          # 正弦波假音频（配合 TELECOM_MOCK=1）
    python tools/device_sim.py --loopback                      # 采集扬声器播放的声音
"""

import argparse
import asyncio
import json
import os
import queue
import struct
import sys
import threading

import httpx
import websockets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import xiaozhi_protocol as xp
from audio.opus_codec import OpusDecoder, OpusStreamEncoder  # noqa: E402

DEVICE_SAMPLE_RATE = 16000
FRAME_MS = 60
FRAME_SAMPLES = DEVICE_SAMPLE_RATE * FRAME_MS // 1000


def pack_v3(packet: bytes) -> bytes:
    return struct.pack(">BBH", 0, 0, len(packet)) + packet


def fetch_ota(ota_url: str) -> dict:
    # 本机联调必须直连：Windows 用户级代理会让 127.0.0.1 的请求得到 502
    try:
        response = httpx.get(ota_url, timeout=10.0, trust_env=False)
    except httpx.ConnectError as exc:
        raise SystemExit(
            f"无法连接 {ota_url}\n"
            "请先在另一个终端启动服务：\n"
            "  python -m uvicorn app:app --host 127.0.0.1 --port 8000"
        ) from exc
    if response.status_code >= 500:
        raise SystemExit(
            f"OTA 返回 {response.status_code}，通常是系统代理劫持了本机请求。\n"
            "可临时关闭代理，或用 --ota 指定其他地址。"
        )
    response.raise_for_status()
    return response.json()


def make_pcm(seconds: float) -> bytes:
    """生成低幅 440 Hz 正弦波，只为让服务端有音频可解码。"""
    import math

    samples = int(DEVICE_SAMPLE_RATE * seconds)
    frames = bytearray()
    for i in range(samples):
        value = int(1200 * math.sin(2 * math.pi * 440 * i / DEVICE_SAMPLE_RATE))
        frames += struct.pack("<h", value)
    return bytes(frames)


async def make_speech_pcm(text: str, voice: str = "") -> bytes:
    """用星辰 TTS 合成真实人声，作为设备上行音频，从而跑通真实识别链路。"""
    from config import Config
    from tools.check_voice_loop import resample

    # 跟着网关的语音实现走：方言版合成的是方言音色，网关侧才认得出方言
    if Config.VOICE_PROVIDER == "stream":
        from telecom.tts_stream import StreamTtsClient

        client = StreamTtsClient(device_uuid="device-sim")
    else:
        from telecom.tts import TelecomTtsClient

        client = TelecomTtsClient(device_uuid="device-sim")
    chunks: list[bytes] = []
    try:
        async for chunk in client.synthesize(text, voice=voice or None):
            chunks.append(chunk)
    finally:
        await client.close()
    pcm = resample(b"".join(chunks), Config.TELECOM_TTS_SAMPLE_RATE, DEVICE_SAMPLE_RATE)
    # 尾部补静音，让 ASR 把最后几个字定稿
    return pcm + b"\x00\x00" * (DEVICE_SAMPLE_RATE * 800 // 1000)


def _vad_capture(read_block, block_ms: int, wait_seconds: float, silence_ms: float,
                 max_seconds: float):
    """按能量 VAD 采集一段话。read_block() 返回 float32 单声道数组，判不到说话返回 None。"""
    import numpy as np

    collected: list = []
    speaking = False
    noise_floor = 0.0
    noise_blocks = 0
    silent_blocks = 0
    silence_limit = max(1, int(silence_ms / block_ms))
    max_blocks = int(max_seconds * 1000 / block_ms)
    wait_blocks = int(wait_seconds * 1000 / block_ms)

    while True:
        mono = read_block()
        rms = float(np.sqrt(np.mean(mono**2)))

        if not speaking:
            # 前 10 块用来估计底噪，之后按底噪自适应阈值
            if noise_blocks < 10:
                noise_floor = max(noise_floor, rms)
                noise_blocks += 1
                continue
            threshold = min(max(noise_floor * 3.0, 0.006), 0.05)
            if rms >= threshold:
                speaking = True
                print("      检测到说话，开始录音…")
            else:
                wait_blocks -= 1
                if wait_blocks <= 0:
                    print("      超时未检测到说话")
                    return None
                continue

        collected.append(mono)
        silent_blocks = silent_blocks + 1 if rms < 0.008 else 0
        if silent_blocks >= silence_limit or len(collected) >= max_blocks:
            break
    return collected


def _to_device_pcm(blocks, rate: int) -> bytes:
    """float32 分块 -> 16 kHz 单声道 16 bit PCM。"""
    import numpy as np

    from tools.check_voice_loop import resample

    raw = np.concatenate(blocks)
    print(f"      录音结束，共 {len(raw) / rate:.2f} 秒")
    pcm = (np.clip(raw, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    return resample(pcm, rate, DEVICE_SAMPLE_RATE)


def record_from_mic(
    max_seconds: float, wait_seconds: float, silence_ms: float, device: int | None = None
) -> bytes:
    """从麦克风录一句话，返回 16 kHz 单声道 16 bit PCM。

    device 为 None 时用系统默认输入设备（可用 --mic-device 指定）。
    """
    import sounddevice as sd

    info = sd.query_devices(device, kind="input")
    rate = int(info["default_samplerate"])
    block_ms = 30
    block = rate * block_ms // 1000
    print(f"      麦克风: {info['name']} @ {rate} Hz")
    print(f"      请说话（{wait_seconds:.0f} 秒内开始，说完停顿 {silence_ms:.0f} ms 自动结束）")

    with sd.InputStream(
        device=device,
        samplerate=rate,
        channels=info["max_input_channels"],
        dtype="float32",
        blocksize=block,
    ) as stream:
        def read_block():
            data, _ = stream.read(block)
            return data.mean(axis=1)

        blocks = _vad_capture(read_block, block_ms, wait_seconds, silence_ms, max_seconds)

    return b"" if blocks is None else _to_device_pcm(blocks, rate)


def record_loopback(
    max_seconds: float, wait_seconds: float, silence_ms: float, device_name: str = ""
) -> bytes:
    """用 WASAPI 回环采集扬声器正在播放的声音，因此不需要麦克风。

    device_name 为空时采集当前默认扬声器的回环。
    """
    import soundcard as sc

    rate = 48000
    block_ms = 30
    block = rate * block_ms // 1000
    if device_name:
        mic = sc.get_microphone(id=device_name, include_loopback=True)
    else:
        mic = sc.get_microphone(id=str(sc.default_speaker().name), include_loopback=True)
    print(f"      回环采集: {mic.name} @ {rate} Hz")
    print(f"      请让扬声器播放语音（{wait_seconds:.0f} 秒内，播完停顿 {silence_ms:.0f} ms 自动结束）")

    with mic.recorder(samplerate=rate, channels=1) as recorder:
        def read_block():
            return recorder.record(numframes=block)[:, 0]

        blocks = _vad_capture(read_block, block_ms, wait_seconds, silence_ms, max_seconds)

    return b"" if blocks is None else _to_device_pcm(blocks, rate)


class Speaker:
    """把服务端下行的 Opus 解成 PCM，直接放到扬声器播放。"""

    def __init__(self, sample_rate: int, version: int, enabled: bool = True):
        self._rate = sample_rate
        self._version = version
        self._enabled = enabled
        self._decoder = OpusDecoder(sample_rate, FRAME_MS)
        self._stream = None
        self._queue = queue.Queue()
        self._thread = None
        self._busy = 0
        self._lock = threading.Lock()

    def _ensure_thread(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _run(self):
        while True:
            data = self._queue.get()
            if data is None:
                return
            try:
                self._play(data)
            finally:
                with self._lock:
                    self._busy -= 1

    def _play(self, data: bytes):
        pcm = self._decoder.decode(xp.unpack_audio(data, self._version))
        if self._stream is None:
            import sounddevice as sd

            self._stream = sd.RawOutputStream(
                samplerate=self._rate, channels=1, dtype="int16"
            )
            self._stream.start()
        self._stream.write(pcm)

    def write(self, data: bytes):
        if not self._enabled:
            return
        try:
            self._ensure_thread()
            with self._lock:
                self._busy += 1
            self._queue.put(data)
        except Exception as exc:
            self._enabled = False
            self.close()
            print(f"      扬声器播放失败，本轮起不再播放: {type(exc).__name__}: {exc}")

    async def wait_idle(self, timeout: float = 40.0):
        """等扬声器把队列里的音频播完，避免下一轮录音把自己的播报听进去。"""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            with self._lock:
                if self._busy <= 0:
                    return
            await asyncio.sleep(0.05)

    def close(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


async def capture_input(args, cached_speech: bytes = b"") -> bytes:
    """按模式采集本轮上行音频，返回 16 kHz 单声道 PCM。"""
    if args.speak:
        # 星辰 TTS 同一 AppKey 只允许一条连接，服务端回复时会占用，
        # 所以合成音频在对话开始前一次性做好并复用
        return cached_speech
    if args.sine:
        return make_pcm(args.seconds)

    if args.loopback:
        pcm = await asyncio.to_thread(
            record_loopback,
            args.mic_seconds,
            args.mic_wait,
            args.mic_silence,
            args.loopback_device,
        )
    else:
        # 录音是阻塞调用，必须放线程里跑，否则会阻塞事件循环导致 WebSocket 心跳超时
        pcm = await asyncio.to_thread(
            record_from_mic,
            args.mic_seconds,
            args.mic_wait,
            args.mic_silence,
            args.mic_device,
        )
    if not pcm:
        return b""
    # 尾部补静音，让 ASR 把最后几个字定稿
    return pcm + b"\x00\x00" * (DEVICE_SAMPLE_RATE * 800 // 1000)


async def push_audio(ws, pcm: bytes) -> int:
    """按 60 ms 实时节奏把 PCM 编码成 Opus 帧推给服务端。"""
    encoder = OpusStreamEncoder(DEVICE_SAMPLE_RATE, FRAME_MS)
    chunk = FRAME_SAMPLES * 2
    sent = 0
    for offset in range(0, len(pcm), chunk):
        for packet in encoder.feed(pcm[offset : offset + chunk]):
            await ws.send(pack_v3(packet))
            sent += 1
        await asyncio.sleep(FRAME_MS / 1000)
    for packet in encoder.flush():
        await ws.send(pack_v3(packet))
        sent += 1
    print(f"      已发送 {sent} 个 Opus 帧")
    return sent


async def collect_reply(ws, session_id: str, timeout: float, speaker: Speaker) -> dict:
    """等本轮回复：stt、tts 字幕与下行音频（边收边播）。"""
    stt_texts: list[str] = []
    tts_states: list[str] = []
    tts_sentences: list[str] = []
    audio_packets = 0
    deadline = asyncio.get_event_loop().time() + timeout
    while True:
        remaining = deadline - asyncio.get_event_loop().time()
        if remaining <= 0:
            break
        try:
            message = await asyncio.wait_for(ws.recv(), timeout=remaining)
        except asyncio.TimeoutError:
            break
        if isinstance(message, bytes):
            audio_packets += 1
            speaker.write(message)
            continue
        data = json.loads(message)
        kind = data.get("type")
        if kind == "stt":
            stt_texts.append(data.get("text", ""))
        elif kind == "tts":
            state = data.get("state")
            tts_states.append(state)
            if state == "sentence_start":
                text = data.get("text", "")
                tts_sentences.append(text)
                print(f"      播报: {text}")
            if state == "stop":
                break

    print(f"      stt: {stt_texts[-1] if stt_texts else '(无)'}")
    print(f"      下行音频: {audio_packets} 包")
    # 让扬声器把缓冲播完，避免下一轮被自己的声音触发
    await asyncio.sleep(0.4)
    return {
        "stt": stt_texts,
        "tts_states": tts_states,
        "tts_sentences": tts_sentences,
        "audio_packets": audio_packets,
    }


async def run(args) -> int:
    print(f"[1/5] 请求 OTA: {args.ota}")
    payload = fetch_ota(args.ota)
    ws_cfg = payload.get("websocket") or {}
    ws_url = args.ws or ws_cfg.get("url")
    if not ws_url:
        print("FAIL: OTA 未返回 websocket.url")
        return 1
    print(f"      websocket.url = {ws_url}")

    print(f"[2/5] 连接设备 WebSocket")
    async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
        hello = {
            "type": "hello",
            "version": 3,
            "transport": "websocket",
            "features": {"mcp": False},
            "audio_params": {
                "format": "opus",
                "sample_rate": DEVICE_SAMPLE_RATE,
                "channels": 1,
                "frame_duration": FRAME_MS,
            },
        }
        await ws.send(json.dumps(hello))
        raw = await asyncio.wait_for(ws.recv(), timeout=10)
        server_hello = json.loads(raw)
        if server_hello.get("type") != "hello":
            print(f"FAIL: 首条响应不是 hello: {server_hello}")
            return 1
        params = server_hello.get("audio_params", {})
        print(f"      server hello: transport={server_hello.get('transport')} "
              f"format={params.get('format')} rate={params.get('sample_rate')} "
              f"frame={params.get('frame_duration')}")
        if params.get("format") != "opus":
            print("FAIL: 服务端音频格式不是 opus")
            return 1

        session_id = server_hello.get("session_id", "")
        speaker = Speaker(int(params.get("sample_rate") or 24000), 3,
                          enabled=not args.no_play)

        # 麦克风/回环是可交互的，默认一直聊到采集不到语音；其他模式只跑 --turns 轮
        interactive = not args.sine and not args.speak
        total_turns = args.turns if args.turns > 0 else (0 if interactive else 1)
        timeout = max(args.timeout, 25.0) if not args.sine else args.timeout
        turns: list[dict] = []

        print("[3/5] 开始对话")
        cached_speech = b""
        if args.speak:
            print(f"      用星辰 TTS 合成真实人声: {args.speak}")
            cached_speech = await make_speech_pcm(args.speak, args.voice)
        try:
            while True:
                turn = len(turns) + 1
                if total_turns and turn > total_turns:
                    break
                print(f"\n--- 第 {turn} 轮 ---")
                await ws.send(json.dumps({
                    "type": "listen", "state": "start", "mode": "auto",
                    "session_id": session_id,
                }))
                pcm = await capture_input(args, cached_speech)
                if not pcm:
                    print("      未采集到语音，结束对话")
                    break
                await push_audio(ws, pcm)
                await ws.send(json.dumps({
                    "type": "listen", "state": "stop", "session_id": session_id,
                }))

                print("[4/5] 等待 stt / tts / 下行音频")
                turns.append(await collect_reply(ws, session_id, timeout, speaker))
                # 等本轮播报放完，否则下一轮录音会把扬声器的声音听进去
                await speaker.wait_idle()
                await asyncio.sleep(0.3)
        finally:
            speaker.close()

    print("\n[5/5] 汇总")
    for index, item in enumerate(turns, 1):
        print(f"      第 {index} 轮 stt={item['stt'][-1] if item['stt'] else '(无)'} "
              f"字幕={len(item['tts_sentences'])} 音频={item['audio_packets']} 包")

    checks = {
        "收到 stt 文本": any(t["stt"] for t in turns),
        "tts 已开始": any("start" in t["tts_states"] for t in turns),
        "tts 有字幕": any(t["tts_sentences"] for t in turns),
        "收到下行音频": any(t["audio_packets"] for t in turns),
        "tts 已结束": any("stop" in t["tts_states"] for t in turns),
    }
    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"      [{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if not failed else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ota", default="http://127.0.0.1:8000/xiaozhi/ota/")
    parser.add_argument("--ws", default="", help="覆盖 OTA 返回的 websocket 地址")
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument(
        "--speak",
        default="",
        help="用星辰 TTS 合成这句话作为上行语音，跑通真实识别链路",
    )
    parser.add_argument(
        "--sine",
        action="store_true",
        help="改用正弦波假音频（仅配合 TELECOM_MOCK=1 调试协议）",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=0,
        help="对话轮数，0 表示麦克风模式一直聊到不说话为止",
    )
    parser.add_argument("--no-play", action="store_true", help="不播放服务端下行语音")
    parser.add_argument(
        "--voice",
        default="",
        help="合成 --speak 用的音色（如 chengdunv 四川话），默认用网关普通话配置",
    )
    parser.add_argument(
        "--loopback",
        action="store_true",
        help="采集扬声器正在播放的声音，而不是麦克风",
    )
    parser.add_argument(
        "--loopback-device",
        default="",
        help="回环设备名，默认当前默认扬声器",
    )
    parser.add_argument(
        "--mic-device",
        type=int,
        default=None,
        help="输入设备编号（默认用系统默认设备；可用 python -m sounddevice 查看列表）",
    )
    parser.add_argument("--mic-seconds", type=float, default=10.0, help="单次录音最长秒数")
    parser.add_argument("--mic-wait", type=float, default=15.0, help="等待开始说话的秒数")
    parser.add_argument("--mic-silence", type=float, default=2000, help="停顿多少毫秒判定说完")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
