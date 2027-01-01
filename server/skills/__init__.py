"""技能注册表：新场景在这里挂一次，编排层即可路由。"""

from .base import (
    NotUnderstood,
    SkillContext,
    SkillState,
    TurnDecision,
    WatchSpec,
    supports,
)
from .courier import CourierSkill
from .express import ExpressSkill
from .marketplace import MarketplaceSkill
from .music import MusicSkill
from .qa import KnowledgeSkill
from .taxi import TaxiSkill
from .train import TrainSkill
from .travel import TravelSkill
from .weather import WeatherSkill

# 顺序即路由提示词里的展示顺序；问答放最后，它是兜底
_SKILLS = {
    skill.name: skill
    for skill in (
        TaxiSkill(),
        WeatherSkill(),
        ExpressSkill(),
        CourierSkill(),
        TravelSkill(),
        TrainSkill(),
        MarketplaceSkill(),
        MusicSkill(),
        KnowledgeSkill(),
    )
}


def get(name: str):
    return _SKILLS[name]


def all_skills():
    return _SKILLS.items()


__all__ = [
    "NotUnderstood",
    "SkillContext",
    "SkillState",
    "TurnDecision",
    "WatchSpec",
    "get",
    "all_skills",
    "supports",
]
