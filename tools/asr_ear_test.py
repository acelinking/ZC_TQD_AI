"""用「独立星辰 ASR 通道」听设备扬声器，再据此决定说什么。

和 device_scenario_test.py 的根本区别：
1. 判定依据只有本程序自己听到的文字（电脑麦克风 → 第二路星辰 ASR），
   完全不读网关日志里的播报内容；
2. 用独立的 AppKey/接入点，避免和网关抢同一账号的并发；
3. 说话内容（选车型/确认/取消）都由听到的文字推导出来。

用法：
    # 只听，验证麦克风能不能转出设备播报
    python asr_ear_test.py --probe 25
    # 完整剧本（全程只听，不看日志）
    python asr_ear_test.py --scenario --volume 70
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import sys
import time
import uuid
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"c:\Users\admin\Trae\ZC_TQD_AI\server")

import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402

from pc_audio_probe import OUT_DIR, play_file, sapi_synth, set_speaker_volume  # noqa: E402
from telecom.ws_util import connect_ws  # noqa: E402

# —— 独立的第二路星辰 ASR（听设备用，不占网关那一路）——
ASR_URL = "wss://api-maas.teleai.com.cn/aipaas/voice/v1/StandardAsrRealtime160/asr"
ASR_KEY = "sk-nya8HJtwbfacVkjlm9EIzHNHekdpjKqmZ1LOaw6MJIm8iv47QwB3"

MIC_RATE = 16000
CHUNK_MS = 200
CHUNK_BYTES = MIC_RATE * 2 * CHUNK_MS // 1000
OK_CODES = (10000, 101)
# 播放用的输出设备号；None = 系统默认（本机为耳机孔接外置小音箱）
OUT_DEVICE: int | None = None


def log(*args) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


def find_speaker() -> int | None:
    """返回播放用的输出端点。

    默认走系统默认输出：实测这台机器的默认输出是耳机孔，
    外置小音箱接在耳机孔上，而内置 Speaker 端点没有接任何东西。
    用 --out-device 可以显式指定（sounddevice 的设备号）。
    """
    if OUT_DEVICE is not None:
        return OUT_DEVICE
    return None


def play_wav(path: str, device: int | None) -> None:
    """按语速正常播放 WAV，并强制走扬声器。"""
    with wave.open(path, "rb") as fp:
        rate = fp.getframerate()
        channels = fp.getnchannels()
        raw = fp.readframes(fp.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    # 用线程播放：sd.play(blocking=True) 会卡住事件循环，导致后续探针句与 ASR 心跳都不动
    sd.play(data, rate, device, True)


class EarAsr:
    """第二路星辰 ASR：把麦克风采集的设备播报转成文字。"""

    def __init__(self, gain: float = 1.0):
        self.gain = gain
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.partials: list[str] = []
        self._last_queued = ""
        self._ws = None
        self._pcm = bytearray()
        self._next_send_at = 0.0
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        self._ws = await connect_ws(ASR_URL, {"Authorization": f"Bearer {ASR_KEY}"})
        await self._ws.send(
            json.dumps(
                {
                    "req_id": str(uuid.uuid4()),
                    "rec_status": 0,
                    "option": {
                        "format": "pcm",
                        "sample_rate": MIC_RATE,
                        "enable_punctuation": True,
                        "enable_inverse_text_normalization": True,
                    },
                },
                ensure_ascii=False,
            )
        )
        raw = await asyncio.wait_for(self._ws.recv(), timeout=10)
        message = json.loads(raw)
        code = message.get("code")
        if code is not None and code not in OK_CODES:
            raise RuntimeError(f"听端 ASR 启动失败: {message}")
        log("听端 ASR 已建立")
        self._next_send_at = asyncio.get_event_loop().time()
        self._tasks = [
            asyncio.create_task(self._send_loop()),
            asyncio.create_task(self._recv_loop()),
        ]

    def push(self, samples: np.ndarray) -> None:
        if samples.size == 0:
            return
        # 自动增益：设备播报经空气衰减后只有 0.01~0.02 量级，固定增益要么听不见、
        # 要么把底噪一起放大。按块测 RMS，有声块拉到目标电平，静音块原样送。
        level = float(np.sqrt(np.mean(samples**2)))
        gain = self.gain
        if level > 0.0015:
            gain = max(gain, min(30.0, 0.12 / level))
        data = np.clip(samples * gain, -1.0, 1.0)
        self._pcm.extend((data * 32767).astype("<i2").tobytes())

    async def _send_loop(self) -> None:
        try:
            while True:
                now = asyncio.get_event_loop().time()
                if len(self._pcm) >= CHUNK_BYTES and now >= self._next_send_at:
                    pcm = bytes(self._pcm[:CHUNK_BYTES])
                    del self._pcm[:CHUNK_BYTES]
                    await self._ws.send(
                        json.dumps(
                            {
                                "rec_status": 1,
                                "audio_stream": base64.b64encode(pcm).decode("ascii"),
                            }
                        )
                    )
                    self._next_send_at = now + CHUNK_MS / 1000
                await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            log(f"听端发送异常：{type(exc).__name__}: {exc}")

    async def _recv_loop(self) -> None:
        try:
            async for raw in self._ws:
                message = json.loads(raw)
                text = ""
                results = (message.get("data") or {}).get("results") or []
                if results:
                    item = results[0]
                    text = (item.get("smart_text") or item.get("text") or "").strip()
                status = message.get("res_status")
                if status == 2 and text:
                    self.partials.append(text)
                    log(f"听到（中间）：{text}")
                    # 中间结果也放进队列：设备播报常拿不到终稿，
                    # 但中间结果已经足够判断“听到了报价/确认/司机信息”
                    if text != self._last_queued:
                        self._last_queued = text
                        await self.queue.put(text)
                elif status in (3, 4) and text:
                    log(f"听到（终稿）：{text}")
                    self._last_queued = text
                    await self.queue.put(text)
                elif status == 4:
                    break
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            log(f"听端接收异常：{type(exc).__name__}: {exc}")

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass


class Mic:
    """WASAPI 48k 采集 → 16k 单声道，交给听端 ASR。"""

    def __init__(self, on_samples, rate: int = MIC_RATE):
        self.rate = rate
        self.on_samples = on_samples
        self.factor = 3
        self.stream: sd.InputStream | None = None
        self.peak = 0.0

    def start(self) -> None:
        device, native = None, 48000
        for index, info in enumerate(sd.query_devices()):
            if info["max_input_channels"] <= 0:
                continue
            host = sd.query_hostapis(info["hostapi"])["name"]
            if "WASAPI" in host and "阵列" in info["name"]:
                device, native = index, 48000
                break
        self.factor = max(1, native // self.rate)
        channels = 2 if device is not None else 1

        def callback(indata, frames, time_info, status):
            data = indata.mean(axis=1) if indata.shape[1] > 1 else indata[:, 0]
            usable = (len(data) // self.factor) * self.factor
            if not usable:
                return
            data = data[:usable].reshape(-1, self.factor).mean(axis=1)
            self.peak = max(self.peak, float(np.max(np.abs(data))) if data.size else 0.0)
            self.on_samples(data.astype(np.float32))

        self.stream = sd.InputStream(
            samplerate=native, channels=channels, dtype="float32",
            device=device, callback=callback,
        )
        self.stream.start()
        log(f"麦克风就绪：设备号={device} 原生 {native}Hz → {self.rate}Hz")

    def stop(self) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None


_PRODUCT = re.compile(r"([\u4e00-\u9fa5]{2,8})\s*[，,]?\s*(\d+(?:\.\d+)?)\s*元")
_NOT_PRODUCT = ("券后", "约", "预估", "车型", "起点", "终点", "元", "订单", "节后", "最后")


def parse_products(text: str) -> list[tuple[str, float]]:
    items: list[tuple[str, float]] = []
    for name, price in _PRODUCT.findall(text):
        # 「元」「约」这类字会被贪婪吸进车型名（"63元六座专车100元" → "元六座专车"，
        # "经济特价约22元" → "经济特价约"），两侧都剥掉再判断
        name = re.sub(r"^[元约券后预估]+|[约元]+$", "", name)
        if len(name) < 2 or any(bad in name for bad in _NOT_PRODUCT):
            continue
        items.append((name, float(price)))
    return items


async def speak(text: str, note: str) -> None:
    path = os.path.join(OUT_DIR, f"ear_{int(time.time() * 1000)}.wav")
    sapi_synth(text, path)
    log(f"说话：{note} → 「{text}」")
    play_wav(path, find_speaker())
    os.remove(path)


async def replay(path: str, gain: float) -> None:
    """把录好的 WAV 按实时速度喂给听端 ASR，验证“能不能听懂设备播报”。"""
    ear = EarAsr(gain)
    await ear.start()
    with wave.open(path, "rb") as fp:
        rate = fp.getframerate()
        channels = fp.getnchannels()
        raw = fp.readframes(fp.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != MIC_RATE:
        step = rate / MIC_RATE
        index = (np.arange(int(len(data) / step)) * step).astype(int)
        data = data[index]
    log(f"回放 {path}：{data.size / MIC_RATE:.1f}s，增益 {gain:g}")
    hop = MIC_RATE // 5
    for start in range(0, data.size, hop):
        ear.push(data[start : start + hop])
        await asyncio.sleep(0.2)
    await asyncio.sleep(3)
    log(f"回放结束，收到终稿 {ear.queue.qsize()} 条")
    while not ear.queue.empty():
        log("终稿：", await ear.queue.get())
    await ear.close()


async def probe(seconds: float, gain: float, pokes: list[str]) -> None:
    ear = EarAsr(gain)
    await ear.start()
    mic = Mic(ear.push)
    mic.start()

    async def poke() -> None:
        for index, text in enumerate(pokes):
            await asyncio.sleep(5 if index == 0 else 8)
            try:
                await speak(text, f"探针第 {index + 1} 句")
            except Exception as exc:
                log(f"探针第 {index + 1} 句播放失败：{type(exc).__name__}: {exc}")

    task = asyncio.create_task(poke()) if pokes else None
    log(f"只听 {seconds:.0f} 秒（增益 {gain:g}）")
    await asyncio.sleep(seconds)
    if task is not None:
        task.cancel()
    mic.stop()
    log(f"麦克风峰值 {mic.peak:.4f}；收到终稿 {ear.queue.qsize()} 条")
    while not ear.queue.empty():
        log("终稿汇总：", await ear.queue.get())
    await ear.close()


_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _cn_to_int(text: str) -> int:
    if "百" in text:
        head, _, tail = text.partition("百")
        hundreds = _CN_DIGITS.get(head, 1) if head else 1
        return hundreds * 100 + (_cn_to_int(tail) if tail else 0)
    if "十" in text:
        head, _, tail = text.partition("十")
        tens = _CN_DIGITS.get(head, 1) if head else 1
        ones = _CN_DIGITS.get(tail, 0) if tail else 0
        return tens * 10 + ones
    return _CN_DIGITS.get(text[:1], 0)


def cn_number(text: str) -> str:
    """把「二十二元」这类中文数字价格换成阿拉伯数字，否则价格解析会漏。"""
    def repl(match):
        try:
            return str(_cn_to_int(match.group(1)))
        except Exception:
            return match.group(0)

    return re.sub(r"([零一二两三四五六七八九十百]{1,4})(?=\s*元)", repl, text)


# 听错的车型名纠正（"惊喜特价"常被听成"惊喜油价"）
_NAME_FIX = {"油价": "特价", "轻侠": "轻享", "快东": "快车"}


def fix_name(name: str) -> str:
    for wrong, right in _NAME_FIX.items():
        name = name.replace(wrong, right)
    return name


async def scenario(volume: int, gain: float, route: tuple[str, str]) -> None:
    origin, destination = route
    ear = EarAsr(gain)
    await ear.start()
    mic = Mic(ear.push)
    mic.start()
    set_speaker_volume(volume)

    said: set[str] = set()
    self_talk_until = 0.0
    joined = ""
    # 出发地重复次数：设备侧 ASR 对长地名经常“听到了但不出文本”，需要补说
    origin_at = 0.0
    origin_tries = 0
    origin_done = False

    async def say(key: str, text: str, note: str, repeat: bool = False) -> None:
        nonlocal self_talk_until, origin_at, origin_tries
        if key in said and not repeat:
            return
        said.add(key)
        await speak(text, note)
        # 自己刚说的话也会被同一个麦克风收到，若不屏蔽，会用自己的话触发自己的判定
        self_talk_until = time.monotonic() + 1.5
        if key == "origin":
            origin_at = time.monotonic()
            origin_tries += 1

    await speak("你好百应", "唤醒")
    await asyncio.sleep(4)
    await say("dest", f"打车到{destination}", "叫车：目的地")

    deadline = time.monotonic() + 240
    done = False
    while time.monotonic() < deadline:
        try:
            text = await asyncio.wait_for(ear.queue.get(), timeout=2.0)
        except asyncio.TimeoutError:
            now = time.monotonic()
            if (
                "origin" in said
                and not origin_done
                and origin_tries < 3
                and now - origin_at > 9
            ):
                log(f"9 秒没等到设备回应出发地，第 {origin_tries + 1} 次重说")
                await say("origin", f"从{origin}出发", "叫车：出发地（重说）", repeat=True)
            continue
        if time.monotonic() < self_talk_until:
            continue
        joined = (joined + text)[-800:]
        norm = cn_number(joined)
        if any(word in norm for word in ("车型", "起点", "上车点", "元")):
            origin_done = True

        if any(word in text for word in ("出发", "起点位置", "哪里")):
            await say("origin", f"从{origin}出发", "叫车：出发地")
            continue

        products: dict[str, float] = {}
        for name, price in parse_products(norm):
            products.setdefault(fix_name(name), price)

        if "product" not in said:
            pick = ""
            if len(products) >= 2:
                pick = min(products.items(), key=lambda item: item[1])[0]
            elif "特价" in norm:
                # 设备常把价格念成独立一句（"经济特价约22元" 之后才念别的），
                # 只听到一个车型时，只要它是最便宜的特价档就直接选
                pick = next((n for n in products if "特价" in n), "特价")
            if pick:
                log(f"听到车型 {products or norm[-60:]} → 选最便宜 {pick}")
                await asyncio.sleep(0.8)
                await say("product", f"选{pick}", "插话选最便宜车型")
                continue

        if "confirm" not in said and (
            "确认发单" in joined
            or ("车型" in norm and any(w in norm for w in ("起点", "上车点")))
        ):
            log("听到订单确认信息 → 确认发单")
            await asyncio.sleep(0.8)
            await say("confirm", "确认发单", "插话确认发单")
            continue

        if "cancel" not in said and "司机" in text and any(
            word in text for word in ("接单", "车牌", "赶来", "到达")
        ):
            log("听到司机信息 → 取消订单")
            await asyncio.sleep(0.5)
            await say("cancel", "取消订单", "插话取消订单")
            continue

        if "取消" in joined and any(
            word in joined for word in ("取消成功", "已取消", "已为您取消")
        ):
            done = True
            break

    log("结果：", "已听到取消成功" if done else "没听到取消结果")
    log(f"麦克风峰值 {mic.peak:.4f}")
    mic.stop()
    await ear.close()
    log(f"麦克风峰值 {mic.peak:.4f}，共听到 {len(ear.partials)} 条中间结果")
    mic.stop()
    await ear.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=float, default=0, help="只监听指定秒数")
    parser.add_argument("--scenario", action="store_true")
    parser.add_argument("--volume", type=int, default=70)
    parser.add_argument("--gain", type=float, default=1.0, help="麦克风增益（设备音太小可放大）")
    parser.add_argument("--origin", default="东沙湖邻里中心")
    parser.add_argument("--destination", default="苏州站")
    parser.add_argument("--poke", action="append", default=[], help="探针模式下依次播放的句子")
    parser.add_argument("--wav", help="回放指定 WAV 验证听端识别能力")
    parser.add_argument("--out-device", type=int, default=None, help="播放输出设备号（默认系统默认）")
    args = parser.parse_args()

    global OUT_DEVICE
    OUT_DEVICE = args.out_device
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.wav:
        asyncio.run(replay(args.wav, args.gain))
    elif args.probe:
        asyncio.run(probe(args.probe, args.gain, args.poke))
    elif args.scenario:
        asyncio.run(scenario(args.volume, args.gain, (args.origin, args.destination)))
    else:
        parser.error("需要 --probe 或 --scenario")


if __name__ == "__main__":
    main()
