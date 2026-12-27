import os


def _load_opuslib():
    try:
        import opuslib
        return opuslib
    except Exception:
        pass

    # Windows 下借用 pyogg 自带的 opus.dll
    try:
        import pyogg

        os.add_dll_directory(os.path.dirname(pyogg.__file__))
        import opuslib
        return opuslib
    except Exception as exc:
        raise RuntimeError(
            "无法加载 opuslib，请安装原生 libopus（Linux: apt install libopus0，"
            "Windows: pip install pyogg）"
        ) from exc


opuslib = _load_opuslib()

# 设备上行固定 16 kHz / 单声道 / 60 ms
DEVICE_SAMPLE_RATE = 16000
DEVICE_FRAME_MS = 60


class OpusDecoder:
    def __init__(self, sample_rate: int = DEVICE_SAMPLE_RATE, frame_ms: int = DEVICE_FRAME_MS):
        self._decoder = opuslib.Decoder(sample_rate, 1)
        self._frame_size = sample_rate * frame_ms // 1000

    def decode(self, packet: bytes) -> bytes:
        """返回 16 bit 小端单声道 PCM。"""
        return self._decoder.decode(packet, self._frame_size)


class OpusStreamEncoder:
    def __init__(self, sample_rate: int = 24000, frame_ms: int = 60):
        self._encoder = opuslib.Encoder(sample_rate, 1, opuslib.APPLICATION_AUDIO)
        self._frame_bytes = sample_rate * 2 * frame_ms // 1000
        self._buffer = bytearray()

    def feed(self, pcm: bytes) -> list[bytes]:
        """把任意长度的 PCM 切成固定 60 ms 帧并编码。"""
        self._buffer.extend(pcm)
        frames: list[bytes] = []
        while len(self._buffer) >= self._frame_bytes:
            frame = bytes(self._buffer[: self._frame_bytes])
            del self._buffer[: self._frame_bytes]
            frames.append(self._encoder.encode(frame, self._frame_bytes // 2))
        return frames

    def flush(self) -> list[bytes]:
        """最后一帧不足 60 ms 时补静音，避免丢掉尾部。"""
        if not self._buffer:
            return []
        frame = bytes(self._buffer) + b"\x00" * (self._frame_bytes - len(self._buffer))
        self._buffer.clear()
        return [self._encoder.encode(frame, self._frame_bytes // 2)]