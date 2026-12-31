"""意图路由：词表优先，LLM 只接漏网的说法和多技能歧义。

判定顺序（越靠前越便宜）：
1. 只有一个技能命中词表 —— 直接走，零额外延迟；
2. 正在追问且这句很短 —— 归当前技能，不劳模型；
3. 命中接续词（确认/取消/订单/车型/序号）—— 归对应技能，零额外延迟；
4. 其余交给模型分类：多技能同时命中时消歧，什么都没命中时判断是不是问答；
5. 模型也不确定且确实有多个技能都像 —— 先追问一句，不猜。
"""

import asyncio
import json
import logging
import re
from dataclasses import dataclass

from capabilities import llm
from config import Config
from skills import all_skills

logger = logging.getLogger(__name__)

# 这么短的一句，几乎肯定是在回答上一句追问（"确认""第一个""从公司"）
ANSWER_CHARS = 12
# 模型给不出这个置信度就不硬猜
CONFIDENT_MIN = 0.6

CLASSIFY_PROMPT = (
    "你是语音助手的意图分类器。根据用户这句话，从候选技能里选一个。\n"
    "候选技能：\n{skills}\n"
    "当前正在进行的技能：{sticky}\n"
    '只输出一行 JSON，不要解释：{{"skill": "技能名", "confidence": 0.0 到 1.0}}'
)

_JSON = re.compile(r"\{.*\}", re.S)


@dataclass
class RouteDecision:
    skill: str
    confidence: float = 1.0
    source: str = "rule"        # rule / llm / fallback
    clarify: str = ""           # 非空：先播这句追问，暂不切换技能


def _hits(core: str) -> list[str]:
    return [name for name, skill in all_skills() if any(w in core for w in skill.triggers)]


def _follow_hits(core: str, only: str = "") -> list[str]:
    """命中接续词的技能：这类话是接着上一件事说的，不必再问模型。

    only 非空时只在该技能自己的接续词里找：别的技能不能靠"车站""出发"这种
    宽泛词把正在进行的流程抢走（实测叫车确认目的地时被火车票技能接走）。
    """

    return [
        name
        for name, skill in all_skills()
        if (not only or name == only)
        and any(w in core for w in getattr(skill, "follow_up_hints", ()))
    ]


# 流程进行中，像"回答上一句"的说法：短句，或带着地点/确认这类成分
_ANSWER_HINTS = ("从", "去", "到", "在", "门", "口", "站", "机场", "路", "楼", "小区")
ANSWER_MAX_CHARS = 20


def _looks_like_answer(core: str) -> bool:
    if len(core) <= ANSWER_MAX_CHARS:
        return True
    return any(word in core for word in _ANSWER_HINTS)


def _brief() -> str:
    return "\n".join(
        f"- {skill.name}（{skill.label}）：{skill.description}"
        for _, skill in all_skills()
    )


def _clarify(hits: list[str]) -> str:
    labels = [next(s.label for n, s in all_skills() if n == name) for name in hits]
    if len(labels) == 2:
        return f"你是要{labels[0]}，还是{labels[1]}？"
    return "你是想" + "、".join(labels) + "？"


async def _classify(text: str, sticky: str) -> tuple[str, float]:
    """让模型选技能；超时、报错、格式不对一律当作"没判断出来"。"""

    prompt = CLASSIFY_PROMPT.format(skills=_brief(), sticky=sticky or "无")
    try:
        raw = await asyncio.wait_for(
            llm.complete(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": text},
                ]
            ),
            Config.ROUTE_TIMEOUT,
        )
    except Exception:
        logger.info("路由分类失败或超时：%s", text[:20])
        return "", 0.0

    match = _JSON.search(raw or "")
    if not match:
        return "", 0.0
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return "", 0.0
    name = str(data.get("skill") or "").strip()
    names = {n for n, _ in all_skills()}
    if name not in names:
        return "", 0.0
    try:
        confidence = float(data.get("confidence"))
    except (TypeError, ValueError):
        confidence = 0.0
    return name, max(0.0, min(1.0, confidence))


async def pick(text: str, sticky: str = "") -> RouteDecision:
    """返回这一句该交给哪个技能；sticky 是正在等用户补充的技能名。"""

    core = (text or "").replace(" ", "")
    hits = _hits(core)

    # "快递"两个技能都沾：去取件/送件是跑腿，查物流/运单号才是快递查询
    if "快递" in core and not any(
        word in core for word in ("查", "单号", "运单", "到哪", "物流", "寄")
    ):
        if any(word in core for word in ("取", "拿", "送")):
            return RouteDecision("courier", 0.9, "rule")

    if len(hits) == 1:
        return RouteDecision(hits[0], 0.9, "rule")
    if not hits and sticky:
        # 流程没结束、又没命中任何别的技能触发词：这句话就是在回答当前追问。
        # 不能因为它长了一点（"我要去的目的地是苏州火车站" 13 字）就交给模型，
        # 模型会被"火车站"带去找火车票技能。
        if _follow_hits(core, sticky) or _looks_like_answer(core):
            return RouteDecision(sticky, 0.9, "rule")

    # 接续词（确认/取消/订单/车型/序号）几乎总属于对应的那个技能。
    # 这类短指令是语音交互里最讲究响应速度的，不能为了路由多等一次模型。
    if not hits:
        follows = _follow_hits(core, sticky) if sticky else _follow_hits(core)
        if len(follows) == 1:
            return RouteDecision(follows[0], 0.85, "rule")

    name, confidence = await _classify(text, sticky)
    if name and confidence >= CONFIDENT_MIN:
        return RouteDecision(name, confidence, "llm")
    if len(hits) >= 2:
        # 两个以上技能都像，宁可按当前技能问一句
        return RouteDecision(sticky or hits[0], confidence, "llm", clarify=_clarify(hits))
    # 长尾说法交给问答：它能接住，不必打断用户
    return RouteDecision("qa", confidence, "fallback")
