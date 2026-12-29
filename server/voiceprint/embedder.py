"""CAM++ 声纹 embedding 提取（onnxruntime，纯 CPU）。

模型是 3D-Speaker 的 CAM++ 中文通用版（16 kHz），输入 80 维 fbank，输出定长向量。
只做 embedding，不训练；比对与名册在 store.py。
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .features import fbank, l2_normalize

logger = logging.getLogger(__name__)


class SpeakerEmbedder:
    def __init__(self, model_path: str | Path, min_seconds: float = 0.8):
        import onnxruntime as ort

        self._min_samples = int(min_seconds * 16000)
        options = ort.SessionOptions()
        # 网关是多协程单进程，把线程数压到 1~2，避免一次比对把事件循环饿住
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0]
        self._shape = list(self._input.shape)
        logger.info(
            "声纹模型已加载：%s（输入 %s）", Path(model_path).name, self._shape
        )

    def embed(self, pcm: bytes) -> np.ndarray | None:
        """返回 L2 归一化后的 embedding；音频太短或异常时返回 None。"""

        if len(pcm) < self._min_samples * 2:
            return None
        feats = fbank(pcm)
        if feats.shape[0] < 50:
            return None
        # sherpa-onnx 默认 subtract_mean=True，与训练时的 CMVN 对齐
        feats = feats - feats.mean(axis=0, keepdims=True)
        tensor = self._shape_for(feats)
        try:
            out = self._session.run(
                None, {self._input.name: tensor.astype(np.float32)}
            )[0]
        except Exception:
            logger.exception("声纹推理失败（特征形状 %s / 模型输入 %s）", tensor.shape, self._shape)
            return None
        vector = np.asarray(out, dtype=np.float32).reshape(-1)
        if vector.size == 0:
            return None
        return l2_normalize(vector)

    def _shape_for(self, feats: np.ndarray) -> np.ndarray:
        shape = self._shape
        if len(shape) >= 3 and shape[2] == 80:
            return feats[None, :, :]
        if len(shape) >= 3 and shape[1] == 80:
            return feats.T[None, :, :]
        return feats[None, :, :]
