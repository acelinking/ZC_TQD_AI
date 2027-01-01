"""真机剧本测试：唤醒 → 叫车 → 报价播到一半插话选车型 → 确认 → 取消。

改进点：
1. 触发条件用网关日志里的实际播报内容（`开始播报：…`），不靠固定延时；
2. 电脑麦克风持续录音，用本机 Windows 离线中文识别器（System.Speech，
   不占用星辰并发）听设备扬声器到底播了什么，据此决定什么时候插话；
3. 插话时机改为"报价播到一半"：听到价格/车型词之后再等一小段才打断。

用法：
    python device_scenario_test.py --log <网关日志路径> [--no-listen]
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"c:\Users\admin\Trae\ZC_TQD_AI\server")

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402
from pc_audio_probe import OUT_DIR, play_file, sapi_synth, set_speaker_volume  # noqa: E402

MIC_RATE = 16000
# 插话时设备正在出声，70% 外放被 AEC 削掉后只剩碎片（“确认发单”→“这也很麻烦”）。
# 真人插话本来就会提高音量，所以只对插话那几句临时抬到 90%，播完立刻还原。
BARGE_IN_VOLUME = 90


class LogTail:
    """从文件当前末尾跟踪新日志。"""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as fp:
            fp.seek(0, os.SEEK_END)
            self.pos = fp.tell()

    def poll(self) -> list[str]:
        try:
            with open(self.path, "rb") as fp:
                fp.seek(self.pos)
                data = fp.read()
                self.pos = fp.tell()
        except FileNotFoundError:
            return []
        return [l for l in data.decode("utf-8", "replace").splitlines() if l.strip()]

    def wait(self, pattern: str, timeout: float) -> str | None:
        regex = re.compile(pattern)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for line in self.poll():
                if regex.search(line):
                    return line
            time.sleep(0.2)
        return None


class Recorder:
    """持续录音，保留带时间戳的分块，便于事后按窗口取用。

    优先用 WASAPI 48k 立体声采集再降到 16k：设备是 4 通道阵列，
    经 MME 强行按 16k 单声道打开时容易只拿到参考通道或劣化采样。
    """

    def __init__(self, rate: int = MIC_RATE):
        self.rate = rate
        self.blocks: list[tuple[float, np.ndarray]] = []
        self._stream: sd.InputStream | None = None
        self._lock = threading.Lock()
        self._factor = 1
        self._carry = np.zeros(0, dtype=np.float32)

    def _pick_device(self) -> tuple[int | None, int]:
        """找 WASAPI 输入设备，返回 (设备号, 采样率)。"""
        for index, info in enumerate(sd.query_devices()):
            if info["max_input_channels"] <= 0:
                continue
            host = sd.query_hostapis(info["hostapi"])["name"]
            if "WASAPI" in host and "阵列" in info["name"]:
                return index, 48000
        return None, 48000

    def start(self) -> None:
        device, native = self._pick_device()
        self._factor = max(1, native // self.rate)
        channels = 2 if device is not None else 1

        def callback(indata, frames, time_info, status):
            data = indata.mean(axis=1) if indata.shape[1] > 1 else indata[:, 0]
            if self._factor > 1:
                # 简单块平均当低通，再按整数倍抽取到 16k
                usable = (len(data) // self._factor) * self._factor
                if usable:
                    data = data[:usable].reshape(-1, self._factor).mean(axis=1)
                else:
                    return
            with self._lock:
                self.blocks.append((time.monotonic(), data.copy()))

        self._stream = sd.InputStream(
            samplerate=native,
            channels=channels,
            dtype="float32",
            device=device,
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def window(self, start: float, end: float) -> np.ndarray:
        with self._lock:
            picked = [b for t, b in self.blocks if start <= t <= end]
        return np.concatenate(picked) if picked else np.zeros(0, dtype=np.float32)

    def peak_rms(self, start: float, end: float) -> float:
        data = self.window(start, end)
        if data.size == 0:
            return 0.0
        step = self.rate // 20
        return max(
            float(np.sqrt(np.mean(data[i : i + step] ** 2)))
            for i in range(0, max(1, data.size - step), step)
        )

    def save(self, path: str) -> None:
        with self._lock:
            data = (
                np.concatenate([b for _, b in self.blocks])
                if self.blocks
                else np.zeros(0, np.float32)
            )
        write_wav(data, path, self.rate)


def write_wav(samples: np.ndarray, path: str, rate: int = MIC_RATE) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    with wave.open(path, "wb") as fp:
        fp.setnchannels(1)
        fp.setsampwidth(2)
        fp.setframerate(rate)
        fp.writeframes((pcm * 32767).astype("<i2").tobytes())


_ASR_SCRIPT: str | None = None


def _asr_script() -> str:
    """生成一次性 PowerShell 脚本，用 Windows 自带 zh-CN 识别器转写 WAV。

    刻意不用星辰 ASR：那会占用设备同一账号的并发，还会让"听设备"和
    "听用户"抢同一个通道。
    """
    global _ASR_SCRIPT
    if _ASR_SCRIPT is None:
        path = os.path.join(OUT_DIR, "local_asr.ps1")
        with open(path, "w", encoding="utf-8-sig") as fp:
            fp.write(
                r"""
param([string]$Wav, [string]$Out)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$culture = [System.Globalization.CultureInfo]::GetCultureInfo('zh-CN')
$engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine($culture)
$engine.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
$engine.SetInputToWaveFile($Wav)
$parts = New-Object System.Collections.Generic.List[string]
while ($true) {
    $r = $engine.Recognize()
    if ($null -eq $r) { break }
    $parts.Add($r.Text)
}
[IO.File]::WriteAllText($Out, ($parts -join ''), (New-Object System.Text.UTF8Encoding($false)))
"""
            )
        _ASR_SCRIPT = path
    return _ASR_SCRIPT


def local_asr(samples: np.ndarray) -> str:
    """用本机离线识别器转写一段 16 kHz 单声道音频。"""
    if samples.size < MIC_RATE // 2:
        return ""
    wav = os.path.join(OUT_DIR, "asr_in.wav")
    out = os.path.join(OUT_DIR, "asr_out.txt")
    write_wav(samples, wav)
    if os.path.exists(out):
        os.remove(out)
    try:
        subprocess.run(
            [
                "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                "-File", _asr_script(), wav, out,
            ],
            timeout=40,
            capture_output=True,
        )
    except Exception as exc:
        return f"(识别失败 {type(exc).__name__})"
    if not os.path.exists(out):
        return ""
    with open(out, "r", encoding="utf-8") as fp:
        return fp.read().strip()


# 播报文本里的「车型，价格 元」对：惊喜特价，29 元 / 六座专车，111 元_PRODUCT_PRICE = re.compile(r"([\u4e00-\u9fa5]{2,8})\s*[，,]?\s*(\d+(?:\.\d+)?)\s*元")
# 这些是券后价/说明文字，不是车型
_NOT_PRODUCT = ("券后", "约", "预估", "车型", "起点", "终点", "元")


_DIDI_ENV: dict[str, str] | None = None

PRICE_SYSTEM = (
    "你在替语音测试脚本做判断。输入是设备播报的语音转写（可能有识别错误）。"
    "任务：数一数文本里出现了几个不同的车型及价格。少于 3 个只输出 WAIT；"
    "达到 3 个及以上，只输出价格最低的那个车型名称（只输出车型名，不要标点或其他字）。"
)
CONFIRM_SYSTEM = (
    "你在替语音测试脚本做判断。输入是设备播报的语音转写（可能有识别错误）。"
    "任务：判断是否已经播报了本次打车的订单确认信息，需要同时出现起点、终点和已选车型。"
    "三项都出现只输出 CONFIRM，否则只输出 WAIT。"
)


def didi_env() -> dict[str, str]:
    """读滴滴服务的 .env，复用同一套大模型配置。"""
    global _DIDI_ENV
    if _DIDI_ENV is not None:
        return _DIDI_ENV
    values: dict[str, str] = {}
    path = r"C:\Users\admin\Trae\Didi\.env"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip('"').strip("'")
    _DIDI_ENV = values
    return values


def llm_text(system: str, user: str, timeout: float = 10.0) -> str:
    """调大模型判断语义（和滴滴打车用同一套 key）。"""
    env = didi_env()
    api_key = env.get("DIDI_LLM_API_KEY") or env.get("OPENAI_API_KEY") or ""
    if not api_key:
        print("  没有可用的 LLM key，跳过语义判断", flush=True)
        return ""
    base = (env.get("DIDI_LLM_BASE_URL") or "https://api.deepseek.com/v1").rstrip("/")
    model = env.get("DIDI_LLM_MODEL") or "deepseek-chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        # 这个模型是推理型：预算太小会被 reasoning_content 吃光，content 直接为空
        "max_tokens": 2048,
    }
    try:
        resp = httpx.post(
            f"{base}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        resp.raise_for_status()
        message = resp.json()["choices"][0]["message"]
        # 只认正式回答；这个模型会把推理塞在 reasoning_content 里，
        # 拿它当答案会把一大段思考内容念出来
        return (message.get("content") or "").strip()
    except Exception as exc:
        print(f"  LLM 判断失败：{type(exc).__name__}: {exc}", flush=True)
        return ""


# 播报文本里的「车型，价格 元」对：惊喜特价，29 元 / 六座专车，111 元
_PRODUCT_PRICE = re.compile(r"([\u4e00-\u9fa5]{2,8})\s*[，,]?\s*(\d+(?:\.\d+)?)\s*元")
# 这些是券后价/说明文字，不是车型
_NOT_PRODUCT = ("券后", "约", "预估", "车型", "起点", "终点", "元")


def parse_products(text: str) -> list[tuple[str, float]]:
    """从播报文本里解析出车型和对应价格。"""
    items: list[tuple[str, float]] = []
    for name, price in _PRODUCT_PRICE.findall(text):
        if any(bad in name for bad in _NOT_PRODUCT):
            continue
        items.append((name, float(price)))
    return items


def normalize_wav(path: str, target: float = 0.85) -> None:
    with wave.open(path, "rb") as fp:
        params = fp.getparams()
        raw = fp.readframes(fp.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    peak = float(np.max(np.abs(samples))) or 1.0
    gain = min(6.0, target * 32767 / peak)
    out = np.clip(samples * gain, -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as fp:
        fp.setparams(params)
        fp.writeframes(out.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--volume", type=int, default=55)
    parser.add_argument("--origin", default="东沙湖邻里中心", help="出发地（sandbox 用西二旗地铁站）")
    parser.add_argument("--destination", default="苏州站", help="目的地（sandbox 用北京西站）")
    parser.add_argument("--no-listen", action="store_true", help="只按日志卡点，不听设备")
    parser.add_argument(
        "--hold-seconds",
        type=int,
        default=0,
        help="下单后保持沉默的秒数，用于验证会话保活与提醒",
    )
    args = parser.parse_args()
    origin, destination = args.origin, args.destination

    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = time.strftime("%H%M%S")
    lines = {
        "wake": "你好百应",
        "call": f"帮我叫个车从{origin}到{destination}",
    }
    files = {}
    for key, text in lines.items():
        path = os.path.join(OUT_DIR, f"sc_{stamp}_{key}.wav")
        sapi_synth(text, path)
        normalize_wav(path)
        files[key] = path
    print(
        f"[{time.strftime('%H:%M:%S')}] 语音就绪，音量 {set_speaker_volume(args.volume) * 100:.0f}%",
        flush=True,
    )

    rec = Recorder()
    try:
        rec.start()
        print(f"麦克风：{sd.query_devices(kind='input')['name']}", flush=True)
    except Exception as exc:
        print(f"麦克风打不开（只做日志判读）：{exc}", flush=True)
        rec = None

    log = LogTail(args.log)

    def wait_playback_end(quiet: float = 3.0, start_grace: float = 8.0, timeout: float = 60.0) -> None:
        """等设备把当前这段播完（播报进度停止更新）再开口。

        原来只等“TTS 片段”（发送端发完），但设备队列里还有十几秒没播，
        插话正好压在设备自己的余音上，AEC 会吃掉开头（“取消订单”→“交订单”）。
        必须“先看到播报开始”再计静默，否则会在播报还没开始时提前返回。
        """
        begin = time.monotonic()
        deadline = begin + timeout
        last_change = None
        while time.monotonic() < deadline:
            got = False
            for entry in log.poll():
                if "播报进度：" in entry or "TTS 片段" in entry:
                    got = True
            now = time.monotonic()
            if got:
                last_change = now
            elif last_change is not None and now - last_change >= quiet:
                return
            elif last_change is None and now - begin >= start_grace:
                # 一直没有播报进度，说明这段本来没声音
                return
            time.sleep(0.2)

    def speak(key: str, note: str, volume: int | None = None) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] 说话：{note}", flush=True)
        if volume is not None:
            # 打断时设备自己正在出声，插话必须比常态更响才压得住
            set_speaker_volume(volume)
        try:
            play_file(files[key])
        finally:
            if volume is not None:
                set_speaker_volume(args.volume)

    def say(text: str, note: str, volume: int | None = None) -> None:
        """现场合成一句话再播（车型名是听出来的，不能预先合成）。"""
        if len(text) > 20:
            # 兜底保护：万一模型返回了一整段话，绝不能让电脑念出来
            print(f"  拒绝播放过长文本（{len(text)} 字）：{text[:20]}…", flush=True)
            return
        path = os.path.join(OUT_DIR, f"say_{stamp}_{abs(hash(text)) % 100000}.wav")
        sapi_synth(text, path)
        normalize_wav(path)
        print(f"[{time.strftime('%H:%M:%S')}] 说话：{note} → 「{text}」", flush=True)
        if volume is not None:
            set_speaker_volume(volume)
        try:
            play_file(path)
        finally:
            if volume is not None:
                set_speaker_volume(args.volume)

    try:
        # 唤醒成功的判据：新连接 / 设备开始聆听 / 设备听出唤醒词，任一命中都算
        WAKE_HIT = r"(设备已连接|设备开始聆听|本句识别结果.*(百应|百英|百音))"
        connected = False
        for attempt in range(3):
            for _ in range(2):
                speak("wake", f"唤醒词 你好百应（第 {attempt + 1} 轮）")
                time.sleep(0.6)
            if log.wait(WAKE_HIT, timeout=12):
                connected = True
                break
            print("  这次没唤醒，重试", flush=True)
        if not connected:
            # 自动唤醒叫不醒时给人工兜底：请人对设备说一句唤醒词，脚本继续往下跑
            print("自动唤醒没成功，请对着设备说一句「你好百应」，等你 60 秒……", flush=True)
            if log.wait(WAKE_HIT, timeout=60):
                connected = True
        if not connected:
            print("唤醒失败：设备没有连上网关", flush=True)
            return
        time.sleep(2)
        # 等星辰 ASR 会话真正就绪再开口：否则前几秒音频进不了识别，
        # 设备只能认出句子尾巴（"东沙湖邻里中心到苏州站"→"中心到州站"）
        if log.wait(r"星辰 ASR 会话已建立", timeout=10):
            print("  ASR 已就绪", flush=True)
        time.sleep(1.0)

        # 长句在 55% 音量下尾音容易丢（实测"东沙湖邻里中心到苏州站"被听成"中心到州站"），
        # 所以按真实说话习惯拆成两句短的，每句都确认设备听对了。
        def speak_checked(text: str, must: tuple[str, ...], note: str, tries: int = 2) -> bool:
            for attempt in range(tries):
                say(text, f"{note}（第 {attempt + 1} 次）")
                hit = log.wait(r"本句识别结果", timeout=15)
                if hit and any(word in hit for word in must):
                    print(f"  设备听对了：{hit.split('：')[-1].strip()}", flush=True)
                    return True
                if hit:
                    print(f"  设备听错了：{hit.split('：')[-1].strip()}，重说", flush=True)
                    time.sleep(1.0)
            return False

        if not speak_checked(
            f"打车到{destination}", (destination, destination[:2]), "叫车：目的地"
        ):
            print("目的地没被正确识别，放弃本次", flush=True)
            return
        broadcast = log.wait(r"开始播报：.*", timeout=30)
        if broadcast and any(word in broadcast for word in ("哪里", "出发", "起点")):
            if not speak_checked(
                f"从{origin}出发", (origin[:3], origin[-2:]), "叫车：出发地"
            ):
                print("出发地没被正确识别，放弃本次", flush=True)
                return
        first = broadcast or log.wait(r"开始播报：.*", timeout=45)
        if not first:
            print("没有等到任何播报", flush=True)
            return
        # 这一行本身就是第一条播报（常含最便宜的惊喜特价），不能丢掉
        seed = [first]

        # —— 报价阶段：LLM 从播报内容判定车型，等设备真正播到 3 秒才插话 ——
        price_start = time.monotonic()
        spoken = ""
        picked = ""
        progress = 0.0
        last_llm = 0.0
        fallback: dict[str, float] = {}
        for line in seed:
            if "开始播报：" in line and "元" in line:
                payload = line.split("开始播报：")[-1]
                spoken += payload
                for name, price in parse_products(payload):
                    fallback.setdefault(name, price)
        seed.clear()
        while time.monotonic() - price_start < 40:
            for line in log.poll():
                if "播报进度：本段已播" in line:
                    match = re.search(r"已播 ([\d.]+) 秒", line)
                    if match:
                        progress = float(match.group(1))
                elif "开始播报：" in line and "元" in line:
                    payload = line.split("开始播报：")[-1]
                    if payload not in spoken:
                        spoken += payload
                        progress = 0.0
                        print(f"  设备播报：{payload[:50]}", flush=True)
                elif "TTS 片段" in line:
                    # 本段已经发完，说明整段都播出过了
                    progress = 99.0
            now = time.monotonic()
            if spoken and now - last_llm >= 1.5:
                last_llm = now
                answer = llm_text(PRICE_SYSTEM, spoken.strip())
                if answer:
                    print(f"  LLM 判断：{answer[:40]}（本段已播 {progress:.1f}s）", flush=True)
                    known = {name for name, _ in parse_products(spoken)}
                    known.update(fallback)
                    hit = [name for name in known if name in answer]
                    picked = max(hit, key=len) if hit else ""
            # 三个车型基本在报价段前 3 秒内念完，播到 3 秒就打断
            if picked and progress >= 3.0:
                print(f"  设备已播到 {progress:.1f}s，现在打断", flush=True)
                break
            time.sleep(0.2)

        if not picked:
            for name, price in parse_products(spoken):
                fallback.setdefault(name, price)
            if fallback:
                picked = min(fallback, key=lambda name: fallback[name])
                print(f"  LLM 没给出结果，按播报文本取最低价：{fallback} → {picked}", flush=True)
            else:
                print("既没识别到报价，也没收到播报文本，放弃本次", flush=True)
                return
        say(f"选{picked}", "插话选最便宜车型", volume=BARGE_IN_VOLUME)

        # —— 确认阶段：播报文本里的 起点/终点/车型 齐了，就让 LLM 确认后立刻发单 ——
        confirm_line = log.wait(r"开始播报：.*(起点|终点|确认|发单)", timeout=60)
        if not confirm_line:
            print("没等到确认信息播报", flush=True)
            return
        confirm_start = time.monotonic()
        spoken = confirm_line.split("开始播报：")[-1]
        print(f"  设备播报：{spoken[:50]}", flush=True)
        confirmed = False
        progress = 0.0
        last_llm = 0.0
        while time.monotonic() - confirm_start < 20:
            for line in log.poll():
                if "播报进度：本段已播" in line:
                    match = re.search(r"已播 ([\d.]+) 秒", line)
                    if match:
                        progress = float(match.group(1))
                elif "开始播报：" in line and ("起点" in line or "终点" in line or "车型" in line):
                    payload = line.split("开始播报：")[-1]
                    if payload not in spoken:
                        spoken += payload
                        print(f"  设备播报：{payload[:50]}", flush=True)
                elif "TTS 片段" in line:
                    progress = 99.0
            now = time.monotonic()
            if now - last_llm >= 1.5:
                last_llm = now
                answer = llm_text(CONFIRM_SYSTEM, spoken.strip())
                if answer:
                    print(f"  LLM 判断：{answer}（本段已播 {progress:.1f}s）", flush=True)
                    if "CONFIRM" in answer.upper():
                        confirmed = True
            # 起点/终点在开头就念完，播到 1.5 秒即可判断；再等下去确认段就播完了，
            # 插话反而落在句子末尾（实测等到 21 秒，完全错开）
            if confirmed and progress >= 1.5:
                print(f"  设备已播到 {progress:.1f}s，现在打断确认", flush=True)
                break
            time.sleep(0.2)
        print(f"  确认依据：{'已听全起点/终点/车型' if confirmed else '未听全，按兜底时间确认'}", flush=True)
        say("确认发单", "插话确认发单", volume=BARGE_IN_VOLUME)

        # —— 订单阶段：等订单信息播完，再说取消 ——
        log.wait(r"开始播报：.*(订单|司机|车牌|已为您)", timeout=90)
        wait_playback_end()
        # 保活验证：下单后故意不说话干等，期间一旦出现“回待机”就判定失败
        if args.hold_seconds > 0:
            print(f"  保持沉默 {args.hold_seconds} 秒，验证会话保活/提醒", flush=True)
            started = time.monotonic()
            dropped = None
            while time.monotonic() - started < args.hold_seconds:
                for entry in log.poll():
                    if "让设备回待机" in entry or "结束本次对话" in entry:
                        dropped = entry.strip()
                if dropped:
                    break
                remain = args.hold_seconds - (time.monotonic() - started)
                if int(remain) % 60 == 0:
                    print(f"    已等待 {args.hold_seconds - remain:.0f}s…", flush=True)
                time.sleep(1.0)
            if dropped:
                print(f"  ✗ 会话被提前收尾：{dropped[:80]}", flush=True)
            else:
                print("  ✓ 沉默期间会话一直保持（未下发 end_session）", flush=True)
        say("取消订单", "插话取消订单", volume=BARGE_IN_VOLUME)

        # 一次等待覆盖三种回复：直接回“已取消”、旧行为先反问“确认取消？”，
        # 或者本轮根本没下单（滴滴回“已终止叫车流程”，status=aborted）。
        # 不能拆成两次 wait：LogTail.poll 会推进读取偏移，前一次没命中的行会被丢掉，
        # 取消结果那行正好被丢掉时脚本就会误报“没等到取消结果”。
        line = log.wait(r"(确认取消|已取消|取消成功|已经取消|已终止叫车流程)", timeout=90)
        if line and "确认取消" in line:
            print("  设备在问“确认取消订单？”，等它播 1.5 秒后回答", flush=True)
            progress = 0.0
            waited = time.monotonic()
            while time.monotonic() - waited < 6:
                for entry in log.poll():
                    match = re.search(r"播报进度：本段已播 ([\d.]+) 秒", entry)
                    if match:
                        progress = float(match.group(1))
                if progress >= 1.5:
                    break
                time.sleep(0.2)
            say("确认取消", "二次确认取消", volume=BARGE_IN_VOLUME)
            line = log.wait(r"(已取消|取消成功|已经取消|已终止叫车流程)", timeout=90)
        done = line
        if not done:
            print("  没等到取消结果", flush=True)
        elif "已终止" in done:
            print(f"  本轮没有创建订单，流程已终止：{done.strip()[:60]}", flush=True)
        else:
            print(f"  取消结果：{done.strip()[:60]}", flush=True)

    finally:
        if rec:
            rec.stop()
            path = os.path.join(OUT_DIR, f"listen_{stamp}.wav")
            rec.save(path)
            print(f"录音已保存：{path}", flush=True)


if __name__ == "__main__":
    main()





