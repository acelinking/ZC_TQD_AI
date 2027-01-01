"""进程内技能的契约入口。

类型定义已经收敛到 contracts 包（和独立技能进程共用一套）；这里只做转出，
历史导入路径（from .base import ...）保持不变。
"""

from contracts import (
    BusinessError,
    NotUnderstood,
    Skill,
    SkillContext,
    SkillState,
    TurnDecision,
    TurnReply,
    TurnRequest,
    Unavailable,
    WatchSpec,
    classify_error,
    error_payload,
    sse_line,
    supports,
)

__all__ = [
    "BusinessError",
    "NotUnderstood",
    "Skill",
    "SkillContext",
    "SkillState",
    "TurnDecision",
    "TurnReply",
    "TurnRequest",
    "Unavailable",
    "WatchSpec",
    "classify_error",
    "error_payload",
    "sse_line",
    "supports",
]
