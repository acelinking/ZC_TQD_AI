"""会话编排：选技能、调技能、把技能状态交回网关。

对外只暴露 reply/reset/last_state 等几个函数，app.py 不再直接依赖具体智能体。
"""

import logging
from typing import AsyncIterator

from config import Config
from skills import NotUnderstood, SkillState, all_skills, get as get_skill

from . import context, router

logger = logging.getLogger(__name__)

# session_id -> 当前技能名。切技能只改这里，各技能自己的上下文按需保留
_active: dict[str, str] = {}


def _state(session_id: str) -> SkillState | None:
    name = _active.get(session_id)
    if not name:
        return None
    return get_skill(name).state(context.get(session_id))


async def reply(
    text: str, device_id: str, session_id: str, intent_fp: str = ""
) -> AsyncIterator[str]:
    if Config.AGENT_MOCK:
        logger.info("Mock 智能体收到: %s", text)
        yield Config.MOCK_AGENT_REPLY
        return

    ctx = context.get(session_id, device_id)
    current = _active.get(session_id, "")
    state = _state(session_id)
    sticky = current if state is not None and state.awaiting_input else ""
    decision = await router.pick(text, sticky)
    if decision.clarify:
        # 多技能都像就先问一句，不切换技能，等用户下一句
        logger.info("路由歧义先追问：%s（%.2f）", text[:20], decision.confidence)
        yield decision.clarify
        return
    if current != decision.skill:
        logger.info(
            "技能路由：%s -> %s（%s %.2f）",
            current or "无",
            decision.skill,
            decision.source,
            decision.confidence,
        )
    _active[session_id] = decision.skill

    # 预解析指纹是滴滴侧算出来的，别的技能用不上
    fingerprint = intent_fp if decision.skill == "taxi" else ""
    async for piece in get_skill(decision.skill).reply(text, ctx, intent_fp=fingerprint):
        yield piece


def last_state(session_id: str) -> dict:
    state = _state(session_id)
    return state.as_dict() if state is not None else {}


def awaiting_input(session_id: str) -> bool:
    return bool(last_state(session_id).get("awaiting_input"))


async def speculate(text: str, device_id: str, session_id: str):
    return await get_skill("taxi").speculate(text, context.get(session_id, device_id))


def conversation_id_of(session_id: str) -> str:
    return get_skill("taxi").conversation_id(context.get(session_id))


def subscribe_events(conversation_id: str, device_id: str, since: int = 0):
    return get_skill("taxi").events(conversation_id, device_id, since)


def reset(session_id: str):
    ctx = context.get(session_id)
    for _, skill in all_skills():
        skill.reset(ctx)
    _active.pop(session_id, None)
    context.reset(session_id)
