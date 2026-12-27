import json
import struct


def server_hello(session_id: str, sample_rate: int = 24000, frame_duration: int = 60) -> str:
    return json.dumps(
        {
            "type": "hello",
            "transport": "websocket",
            "session_id": session_id,
            "audio_params": {
                "format": "opus",
                "sample_rate": sample_rate,
                "channels": 1,
                "frame_duration": frame_duration,
            },
        },
        ensure_ascii=False,
    )


def stt_message(text: str, session_id: str) -> str:
    return json.dumps(
        {"type": "stt", "text": text, "session_id": session_id}, ensure_ascii=False
    )


def tts_message(
    state: str, session_id: str, text: str | None = None, reason: str | None = None
) -> str:
    payload = {"type": "tts", "state": state, "session_id": session_id}
    if text is not None:
        payload["text"] = text
    if reason is not None:
        payload["reason"] = reason
    return json.dumps(payload, ensure_ascii=False)


def system_message(command: str) -> str:
    return json.dumps({"type": "system", "command": command}, ensure_ascii=False)


def pack_audio(opus: bytes, version: int, timestamp: int = 0) -> bytes:
    if version == 3:
        return struct.pack(">BBH", 0, 0, len(opus)) + opus
    if version == 2:
        return struct.pack(">HHIII", 2, 0, 0, timestamp, len(opus)) + opus
    return opus


def unpack_audio(data: bytes, version: int) -> bytes:
    if version == 3 and len(data) >= 4:
        size = struct.unpack(">H", data[2:4])[0]
        return data[4 : 4 + size]
    if version == 2 and len(data) >= 16:
        size = struct.unpack(">I", data[12:16])[0]
        return data[16 : 16 + size]
    return data