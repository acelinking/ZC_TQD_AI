"""PCM 处理：能量判音、静音压缩、去爆音。

只处理 16bit 单声道 PCM，不关心谁在说话。从 app.py 原样搬出。
"""

import array

# 设备侧不做“说完自动停”，完全等星辰自己的静音判断又偏慢。这里用能量门限
# 做服务端 VAD：听到过说话后静音 2 秒，就主动给星辰发结束标记，让它立刻出终稿。
# 1.2 秒实测会把“从苏州园区东沙湖邻里中心到苏州站”从中间切断（前半句先送去
# 追问，后半句 12 秒后才到），所以保留 2 秒。
VAD_RMS_THRESHOLD = 600

# 每一段文字是独立合成、独立编码的，段与段接缝处的波形是硬切，
# 设备解码出来就是一声"啪"（两个字中间的爆音）。用 8 毫秒线性淡入淡出抹平。
FADE_MS = 8

# 播报刚结束时麦克风里还有回声残留，这段时间不参与 VAD 判断
VAD_ECHO_GUARD_SECONDS = 0.6
# 播报结束后额外再抑制这么久。4G 下设备侧残留回声更明显：
# 实测播报刚停 2.4 秒就冒出 RMS 660~833 的三次"检测到说话"，
# 把轮次顶到第 6 轮，导致后续识别全被当成新的一轮。
VAD_POST_PLAYBACK_GUARD_SECONDS = 0.8

# —— 播报卡顿/吃字取证（只统计、不改播报行为）——
# 合成音频里连续静音超过这么久，听感上就是一次"卡一下"
SILENCE_WINDOW_MS = 20
SILENCE_LEVEL = 200
SILENCE_GAP_MIN_MS = 300
# 句内静音压缩：合成音频里超过这个长度的内部停顿只保留这么长。
# 星辰实测会在句中留 0.42 秒空白，听起来就是"卡一下"，压到 0.2 秒既听不出
# 停顿又能省掉一半空等。
SILENCE_KEEP_MS = 200


def speech_seconds(pcm: bytes) -> float:
    """估算一段音频里真正有人声的总时长（60ms 一帧，RMS 过 VAD 门限）。"""

    samples = memoryview(pcm).cast("h")
    frame = 16000 * 60 // 1000
    total = 0
    for start in range(0, len(samples) - frame + 1, frame):
        chunk = samples[start : start + frame]
        rms = (sum(s * s for s in chunk) / frame) ** 0.5
        if rms >= VAD_RMS_THRESHOLD:
            total += 1
    return total * 0.06


def first_loud(pcm: bytes, rate: int, threshold: int = 200, margin_ms: int = 20) -> int | None:
    """返回第一个有声样本的位置（保留声响前 20ms 余量），整段静音时返回 None。"""
    samples = memoryview(pcm[: len(pcm) // 2 * 2]).cast("h")
    margin = rate * margin_ms // 1000
    for index, sample in enumerate(samples):
        if abs(sample) >= threshold:
            return max(0, index - margin)
    return None


def last_loud(pcm: bytes, rate: int, threshold: int = 200, margin_ms: int = 60) -> int | None:
    """返回最后一个有声样本之后的位置（保留 60ms 尾音），整段静音时返回 None。"""
    samples = memoryview(pcm[: len(pcm) // 2 * 2]).cast("h")
    margin = rate * margin_ms // 1000
    for index in range(len(samples) - 1, -1, -1):
        if abs(samples[index]) >= threshold:
            return min(len(samples), index + margin)
    return None


def fade_edges(pcm: bytes, samples: int, *, fade_in: bool) -> bytes:
    """给 16 bit 单声道 PCM 的头或尾做线性淡变，抹平拼接处的爆音。"""
    buf = bytearray(pcm)
    total = len(buf) // 2
    count = min(samples, total)
    if count <= 0:
        return bytes(buf)
    view = memoryview(buf).cast("h")
    for i in range(count):
        index = i if fade_in else total - count + i
        gain = (i / count) if fade_in else ((count - i) / count)
        view[index] = int(view[index] * gain)
    return bytes(buf)


class SilenceScan:
    """统计合成音频内部的静音段，用来区分卡顿来自"音频本身"还是"播放/网络"。

    只统计、不改音频：每 20ms 取窗口峰值，低于门限算静音，连续静音超过
    SILENCE_GAP_MIN_MS 记一处。用户听到卡顿时，如果这里也报"段内静音"，
    说明星辰回来的音频中间本来就是空的（我们没丢帧也救不回来）；
    如果这里是 0，卡顿就发生在下发/设备播放侧。
    """

    def __init__(self, rate: int):
        self.step = max(1, rate * SILENCE_WINDOW_MS // 1000)
        self.step_bytes = self.step * 2
        self.carry = b""
        self.run_ms = 0
        self.gaps: list[float] = []

    def feed(self, pcm: bytes) -> None:
        data = self.carry + pcm if self.carry else pcm
        usable = len(data) // self.step_bytes * self.step_bytes
        self.carry = bytes(data[usable:])
        view = memoryview(data[:usable]).cast("h")
        for start in range(0, len(view), self.step):
            window = view[start : start + self.step]
            if max(window) < SILENCE_LEVEL and min(window) > -SILENCE_LEVEL:
                self.run_ms += SILENCE_WINDOW_MS
                continue
            self._flush()

    def _flush(self) -> None:
        if self.run_ms >= SILENCE_GAP_MIN_MS:
            self.gaps.append(self.run_ms / 1000.0)
        self.run_ms = 0

    def result(self) -> tuple[int, float, float]:
        """返回（段内静音处数, 合计秒, 最长秒）。"""
        self._flush()
        if not self.gaps:
            return 0, 0.0, 0.0
        return len(self.gaps), sum(self.gaps), max(self.gaps)


class SilenceSqueeze:
    """把句子内部过长的静音压短。

    只压缩句中静音：每 20ms 取窗口峰值判断，一段静音只保留前 SILENCE_KEEP_MS，
    其余样本直接丢掉。句首句尾的静音由 first_loud/last_loud 负责，这里不动，
    否则会把整句开头切得太硬。
    """

    def __init__(self, rate: int, keep_ms: int = SILENCE_KEEP_MS):
        self.step = max(1, rate * SILENCE_WINDOW_MS // 1000)
        self.step_bytes = self.step * 2
        self.keep_steps = max(1, keep_ms // SILENCE_WINDOW_MS)
        self.carry = b""
        self.run = 0

    def process(self, pcm: bytes) -> bytes:
        data = self.carry + pcm if self.carry else pcm
        usable = len(data) // self.step_bytes * self.step_bytes
        self.carry = bytes(data[usable:])
        view = memoryview(data[:usable]).cast("h")
        out = bytearray()
        for start in range(0, len(view), self.step):
            window = view[start : start + self.step]
            if max(window) < SILENCE_LEVEL and min(window) > -SILENCE_LEVEL:
                self.run += 1
                if self.run > self.keep_steps:
                    continue
            else:
                self.run = 0
            out += window.tobytes()
        return bytes(out)

    def flush(self) -> bytes:
        rest, self.carry = self.carry, b""
        return bytes(rest)


class DeClicker:
    """抹平合成流内部的单点阶跃。

    星辰给长句自行拼接多个音块，接缝处波形不连续，解码出来就是“叭”的一声
    （实测出现在句中 8.25s / 11.61s，阶跃约 0.26）。这里逐样本检查相邻差值，
    超过门限就把其后的一小段从上一个样本线性过渡过去，把台阶变成斜坡。
    """

    def __init__(self, fade_samples: int, threshold: float = 0.25):
        self.fade = fade_samples
        self.threshold = threshold * 32768
        self.prev: int | None = None
        # 末尾留一小段不发出去，保证斜坡不会被块边界截断
        self.carry = bytearray()

    def process(self, pcm: bytes) -> bytes:
        buf = bytes(self.carry) + pcm
        samples = list(memoryview(buf).cast("h"))
        total = len(samples)
        emit = max(0, total - self.fade)
        out = samples[:emit]
        prev = self.prev
        for i in range(emit):
            sample = out[i]
            if prev is not None and abs(sample - prev) >= self.threshold:
                span = min(self.fade, emit - i)
                for k in range(span):
                    weight = (k + 1) / (span + 1)
                    out[i + k] = int(out[i + k] * weight + prev * (1 - weight))
            prev = out[i]
        self.prev = prev
        self.carry = bytearray(buf[emit * 2 :])
        return array.array("h", out).tobytes()

    def flush(self) -> bytes:
        rest = bytes(self.carry)
        self.carry.clear()
        return rest
