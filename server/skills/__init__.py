"""技能注册表：新场景在这里挂一次，编排层即可路由。"""

from .base import NotUnderstood, SkillContext, SkillState, WatchSpec, supports
from .qa import KnowledgeSkill
from .taxi import TaxiSkill

_SKILLS = {skill.name: skill for skill in (TaxiSkill(), KnowledgeSkill())}


def get(name: str):
    return _SKILLS[name]


def all_skills():
    return _SKILLS.items()


__all__ = [
    "NotUnderstood",
    "SkillContext",
    "SkillState",
    "WatchSpec",
    "get",
    "all_skills",
    "supports",
]
