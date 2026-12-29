"""Kaldi 风格 fbank 特征。

必须和 CAM++(3D-Speaker) 训练时用的特征一致，否则算出来的 embedding 没意义：
16 kHz、25 ms 帧长 / 10 ms 帧移、povey 窗、预加重 0.97、80 维 mel（20~8000 Hz）。
这里不依赖 kaldi/torch，纯 numpy 实现，方便随网关一起部署。
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
FRAME_LENGTH = 400  # 25 ms
FRAME_SHIFT = 160  # 10 ms
FFT_SIZE = 512  # kaldi round_to_power_of_two(400)
NUM_BINS = 80
LOW_FREQ = 20.0
HIGH_FREQ = 8000.0
PREEMPH_COEFF = 0.97


def _mel(freq: np.ndarray | float):
    return 1127.0 * np.log(1.0 + np.asarray(freq) / 700.0)


def _mel_filterbank() -> np.ndarray:
    """kaldi 风格三角滤波器组，形状 (NUM_BINS, FFT_SIZE//2+1)。"""

    low = float(_mel(LOW_FREQ))
    high = float(_mel(HIGH_FREQ))
    points = np.linspace(low, high, NUM_BINS + 2)
    hz = 700.0 * (np.exp(points / 1127.0) - 1.0)
    bins = np.floor((FFT_SIZE + 1) * hz / SAMPLE_RATE).astype(int)
    filters = np.zeros((NUM_BINS, FFT_SIZE // 2 + 1), dtype=np.float32)
    for m in range(1, NUM_BINS + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if center > left:
            for k in range(left, min(center, filters.shape[1])):
                filters[m - 1, k] = (k - left) / (center - left)
        if right > center:
            for k in range(center, min(right, filters.shape[1])):
                filters[m - 1, k] = (right - k) / (right - center)
    return filters


_FILTERBANK = _mel_filterbank()
_POVEY = np.hanning(FRAME_LENGTH) ** 0.85


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def fbank(pcm: bytes) -> np.ndarray:
    """返回 (帧数, 80) 的 log-mel 特征；音频太短时返回空数组。"""

    samples = pcm16_to_float(pcm)
    if samples.size < FRAME_LENGTH:
        return np.zeros((0, NUM_BINS), dtype=np.float32)
    # 整段预加重：kaldi 是分帧后做的，差别只在帧边界的第一个样本，可忽略
    emphasized = np.empty_like(samples)
    emphasized[0] = samples[0] * (1.0 - PREEMPH_COEFF)
    emphasized[1:] = samples[1:] - PREEMPH_COEFF * samples[:-1]
    # snip_edges=True：只保留完整帧
    frames = 1 + (samples.size - FRAME_LENGTH) // FRAME_SHIFT
    index = np.arange(FRAME_LENGTH)[None, :] + FRAME_SHIFT * np.arange(frames)[:, None]
    blocked = emphasized[index]
    blocked = blocked - blocked.mean(axis=1, keepdims=True)  # 去直流
    blocked = blocked * _POVEY[None, :]
    spectrum = np.fft.rfft(blocked, n=FFT_SIZE, axis=1)
    power = (np.abs(spectrum) ** 2).astype(np.float32)
    mel = power @ _FILTERBANK.T
    return np.log(np.maximum(mel, 1e-10)).astype(np.float32)


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-8 else vector
