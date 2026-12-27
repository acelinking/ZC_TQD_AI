"""智能体路由：默认走 OpenAI 兼容的在线对话模型，也可切回自定义 HTTP 智能体。"""

import logging
from typing import AsyncIterator

from config import Config

from . import didi, llm

logger = logging.getLogger(__name__)


async def reply(
    text: str, device_id: str, session_id: str, intent_fp: str = ""
) -> AsyncIterator[str]:
    """统一输出接口，逐段产出待朗读文本。

    intent_fp 非空表示这句的意图已经提前解析过，滴滴侧可以去重、省一次 LLM。
    """
    if Config.AGENT_MOCK:
        logger.info("Mock 智能体收到: %s", text)
        yield Config.MOCK_AGENT_REPLY
        return

    if Config.AGENT_MODE == "llm":
        async for piece in llm.stream_reply(session_id, text):
            yield piece
        return

    answer = await didi.ask(text, device_id, session_id, intent_fp=intent_fp)
    if answer:
        yield answer


def reset(session_id: str):
    llm.reset(session_id)
    didi.reset(session_id)
