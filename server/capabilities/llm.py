"""OpenAI 兼容的在线对话模型客户端，支持流式输出与多轮上下文。"""

import json
import logging
import os
from typing import AsyncIterator

import httpx

from config import Config

logger = logging.getLogger(__name__)

_client = httpx.AsyncClient(timeout=Config.CHAT_TIMEOUT)

# 按设备会话保存上下文，避免重新叫车时还带着上一单的信息
_history: dict[str, list[dict]] = {}

_DEFAULT_PROMPT = "你是一个简洁的语音助手，回答不超过 60 个字，不要使用 Markdown。"


def _system_prompt() -> str:
    path = Config.CHAT_SYSTEM_PROMPT_FILE
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fp:
            content = fp.read().strip()
        if content:
            return content
    if Config.CHAT_SYSTEM_PROMPT:
        return Config.CHAT_SYSTEM_PROMPT
    return _DEFAULT_PROMPT


def _build_messages(session_id: str, text: str, system: str = "") -> list[dict]:
    history = _history.setdefault(session_id, [])
    return (
        [{"role": "system", "content": system or _system_prompt()}]
        + history
        + [{"role": "user", "content": text}]
    )


def _remember(session_id: str, text: str, reply: str):
    history = _history.setdefault(session_id, [])
    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": reply})
    keep = max(Config.CHAT_HISTORY_TURNS, 0) * 2
    if len(history) > keep:
        del history[: len(history) - keep]


def reset(session_id: str):
    _history.pop(session_id, None)


def _endpoint() -> str:
    return Config.CHAT_BASE_URL.rstrip("/") + "/chat/completions"


def _headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {Config.CHAT_API_KEY}",
        "Content-Type": "application/json",
    }


def _payload(messages: list[dict], stream: bool, temperature: float | None = None) -> dict:
    payload = {
        "model": Config.CHAT_MODEL,
        "messages": messages,
        "stream": stream,
        "temperature": Config.CHAT_TEMPERATURE if temperature is None else temperature,
    }
    # 允许通过 .env 追加厂商私有参数，例如关闭推理模型的思考过程
    if Config.CHAT_EXTRA_BODY:
        payload.update(Config.CHAT_EXTRA_BODY)
    return payload


async def _stream_once(messages: list[dict]) -> AsyncIterator[str]:
    async with _client.stream(
        "POST", _endpoint(), json=_payload(messages, True), headers=_headers()
    ) as response:
        if response.status_code >= 400:
            body = (await response.aread())[:300]
            raise RuntimeError(
                f"对话模型返回 {response.status_code}: {body.decode('utf-8', 'ignore')}"
            )
        async for line in response.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}).get("content")
            if delta:
                yield delta


async def _complete_once(messages: list[dict], temperature: float | None = None) -> str:
    response = await _client.post(
        _endpoint(), json=_payload(messages, False, temperature), headers=_headers()
    )
    if response.status_code >= 400:
        raise RuntimeError(
            f"对话模型返回 {response.status_code}: {response.text[:300]}"
        )
    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    return (choices[0].get("message") or {}).get("content", "").strip()


async def complete(messages: list[dict], temperature: float = 0.0) -> str:
    """无状态补全：不读写会话历史，供意图分类这类一次性判断使用。"""

    return await _complete_once(messages, temperature)


async def stream_reply(session_id: str, text: str, system: str = "") -> AsyncIterator[str]:
    messages = _build_messages(session_id, text, system)
    collected: list[str] = []
    try:
        async for piece in _stream_once(messages):
            collected.append(piece)
            yield piece
    except RuntimeError:
        raise
    except Exception:
        logger.exception("流式调用失败，回退为非流式")
        collected.clear()
        answer = await _complete_once(messages)
        if answer:
            collected.append(answer)
            yield answer

    reply = "".join(collected).strip()
    if reply:
        _remember(session_id, text, reply)
    logger.info("对话模型回复 %s 字", len(reply))
