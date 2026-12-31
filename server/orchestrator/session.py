"""会话编排：选技能、调技能、把技能状态交回网关。

对外只暴露 reply/reset/last_state 等几个函数，app.py 不再直接依赖具体智能体。
"""

import logging
from typing import AsyncIterator

from config import Config
from skills import NotUnderstood, SkillState, all_skills, get as get_skill, supports

from . import context, router

logger = logging.getLogger(__name__)

# session_id -> 当前技能名。切技能只改这里，各技能自己的上下文按需保留
_active: dict[str, str] = {}
# conversation_id -> 技能名：长任务事件由开这个对话的技能负责收
_conversation_owner: dict[str, str] = {}


def _state(session_id: str) -> SkillState | None:
    name = _active.get(session_id)
    if not name:
        return None
    return get_skill(name).state(context.get(session_id))


def _skill_with(capability: str, prefer: str = ""):
    """挑一个实现了该可选能力的技能；优先当前会话正在用的那个。"""

    if prefer:
        candidate = get_skill(prefer)
        if supports(candidate, capability):
            return candidate
    for _, skill in all_skills():
        if supports(skill, capability):
            return skill
    return None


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


def current(session_id: str) -> str:
    """当前会话正在用的技能名；网关据此只对特定业务做专属处理。"""

    return _active.get(session_id, "")


def awaiting_input(session_id: str) -> bool:
    return bool(last_state(session_id).get("awaiting_input"))


async def speculate(text: str, device_id: str, session_id: str):
    skill = _skill_with("speculate", prefer=_active.get(session_id, ""))
    if skill is None:
        return None
    return await skill.speculate(text, context.get(session_id, device_id))


def conversation_id_of(session_id: str) -> str:
    for name, skill in all_skills():
        if not supports(skill, "conversation_id"):
            continue
        value = skill.conversation_id(context.get(session_id))
        if value:
            _conversation_owner[value] = name
            return value
    return ""


async def _no_events():
    """没有技能提供事件流时返回空迭代，调用方不必区别对待。"""

    if False:
        yield None


def subscribe_events(conversation_id: str, device_id: str, since: int = 0):
    owner = _conversation_owner.get(conversation_id, "")
    skill = get_skill(owner) if owner else None
    if skill is None or not supports(skill, "events"):
        skill = _skill_with("events")
    if skill is None:
        return _no_events()
    return skill.events(conversation_id, device_id, since)


def reset(session_id: str):
    ctx = context.get(session_id)
    for _, skill in all_skills():
        skill.reset(ctx)
    _active.pop(session_id, None)
    context.reset(session_id)


# ---------------------------------------------------------------- 长任务话术
# 主控不认识业务：事件怎么念、什么算结束、固定提示说什么，都由技能决定；
# 技能没实现这些可选能力时用通用兜底，主控照样能跑。
def _owner(session_id: str):
    name = _active.get(session_id, "")
    return get_skill(name) if name else None


def event_text(session_id: str, event: dict) -> str:
    skill = _owner(session_id)
    if skill is not None and supports(skill, "event_text"):
        return skill.event_text(event) or ""
    return str(event.get("text") or event.get("answer") or "").strip()


def event_terminal(session_id: str, event: dict) -> bool:
    skill = _owner(session_id)
    if skill is not None and supports(skill, "event_terminal"):
        return bool(skill.event_terminal(event))
    return False


def alive(session_id: str, state: dict) -> bool:
    skill = _owner(session_id)
    if skill is not None and supports(skill, "alive"):
        return bool(skill.alive(state))
    return bool(state.get("order_id"))


def notice(session_id: str, kind: str, default: str = "") -> str:
    skill = _owner(session_id)
    if skill is not None and supports(skill, "notice"):
        text = skill.notice(kind)
        if text:
            return text
    return default


# ---------------------------------------------------------------- 轮内槽位
# 一句话下发前、回复播报前的那几步判断（选候选、确认楼栋号、追问出发地、
# 订单查询改写、报价占位）都是业务知识，主控只调用、不解释。
def _capability(session_id: str, capability: str):
    skill = _owner(session_id)
    if skill is not None and supports(skill, capability):
        return skill
    return None


def intercept(session_id: str, text: str, clean: str):
    """下发前让当前技能先做本地判定；技能没这能力时返回 None。"""

    skill = _capability(session_id, "intercept")
    if skill is None:
        return None
    return skill.intercept(text, clean, context.get(session_id))


def prepare(session_id: str, clean: str) -> str:
    """下发前改写文本（例如订单类问句改成"查询订单"）；不改写返回空串。"""

    skill = _capability(session_id, "prepare")
    return skill.prepare(clean, context.get(session_id)) if skill else ""


def peek_reply(session_id: str, text: str) -> str:
    """技能回复进播报前的改写（例如"楼栋号"改成一句候选确认）。"""

    skill = _capability(session_id, "peek_reply")
    return skill.peek_reply(text, context.get(session_id)) if skill else text


def screen_hint(session_id: str, clean: str) -> str:
    """下发前先上屏的占位文字；没有就返回空串。"""

    skill = _capability(session_id, "screen_hint")
    return skill.screen_hint(clean, context.get(session_id)) if skill else ""


def post_turn(session_id: str, spoken: str, state: dict) -> None:
    """一轮结束后把"这一轮问了什么"记进技能的槽位状态。"""

    skill = _capability(session_id, "post_turn")
    if skill is not None:
        skill.post_turn(spoken, state, context.get(session_id))
