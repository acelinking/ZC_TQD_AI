"""按会话保存技能上下文；设备掉线重连后同一个 session 能接着用。"""

from skills import SkillContext

_contexts: dict[str, SkillContext] = {}


def get(session_id: str, device_id: str = "") -> SkillContext:
    ctx = _contexts.get(session_id)
    if ctx is None:
        ctx = SkillContext(session_id=session_id, device_id=device_id)
        _contexts[session_id] = ctx
    elif device_id and not ctx.device_id:
        ctx.device_id = device_id
    return ctx


def reset(session_id: str):
    _contexts.pop(session_id, None)
