"""二手交易技能：发布闲置、列出我的发布、下架、改价。

槽位流程用通用槽位机（skills/slotfill.py），本文件只声明字段、话术与存储。
数据落在 server/data/marketplace.json，按设备号归属，重启不丢。
"""

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field

from gateway.rules import option_index

from ..base import SkillContext, SkillState
from ..slotfill import FillState, Slot, SlotFiller

logger = logging.getLogger(__name__)

_STORE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
    "marketplace.json",
)
# 会话 -> 流程状态；超过半小时没动就当放弃（不会一直占着路由）
_FLOWS: dict[str, "Flow"] = {}
_FLOW_TTL_SECONDS = 1800.0
_LOCK = threading.Lock()

_PRICE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:元|块|块钱)?")
_REPRICE = re.compile(
    r"(?:改价|改成|改到|调成|调价)\s*(?:第)?\s*([一二三四五六七八九十\d]+)?.*?(\d+(?:\.\d+)?)"
)
# 开头这些是"我要卖"的意思，不是物品名本身
_TITLE_PREFIX = re.compile(
    r"^(帮我|我要|我想|想|要)?\s*(卖|发布|转让|出手|转卖)(个|一个|一下|闲置|二手)*\s*"
)


_CN_DIGITS = {
    "零": 0, "一": 1, "两": 2, "二": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}


def _cn_number(text: str) -> float | None:
    """把"三千二""一百五"这类口语数字换成数值（语音场景很常见）。"""

    total = 0
    section = 0
    number = 0
    last_unit = 0
    seen = False
    for char in text:
        if char in _CN_DIGITS:
            number = _CN_DIGITS[char]
            seen = True
        elif char in _CN_UNITS:
            unit = _CN_UNITS[char]
            seen = True
            if unit == 10000:
                section = (section + number) * unit
                total += section
                section = 0
            else:
                section += (number or 1) * unit
            last_unit = unit
            number = 0
    if not seen:
        return None
    # "三千二"=3200、"一百五"=150：结尾省略了下一级单位
    if number and last_unit >= 100:
        number *= last_unit // 10
    return float(total + section + number)


def _validate_price(text: str) -> str:
    if _number_of(text) is None:
        return "价格说个数字就行，卖多少元？"
    return ""


def _number_of(text: str) -> float | None:
    match = _PRICE.search(text or "")
    if match is not None:
        return float(match.group(1))
    return _cn_number(text or "")


def _price_of(text: str) -> str:
    value = _number_of(text)
    if value is None:
        return (text or "").strip()
    return f"{value:g} 元"


def _title_of(text: str) -> str:
    """去掉"帮我卖个"这类前缀，留下物品名。"""

    cleaned = _TITLE_PREFIX.sub("", (text or "").strip()).strip("，,。 ")
    return cleaned or (text or "").strip()


@dataclass
class Flow:
    filler_state: FillState
    stage: str = "fill"                      # fill / confirm / done
    prompt: str = ""
    touched_at: float = field(default_factory=time.monotonic)


_SLOTS = [
    Slot("title", "要卖什么？说一下东西的名字。", label="物品"),
    Slot("price", "打算卖多少钱？", validate=_validate_price, normalize=_price_of, label="价格"),
    Slot("condition", "成色怎么样？比如全新、九成新。", label="成色"),
    Slot("place", "在哪儿交易？说个小区或者地标就行。", label="地点"),
    Slot("contact", "留个联系方式，手机号或者微信号。", label="联系"),
]
_FILLER = SlotFiller(_SLOTS)


def _load() -> list[dict]:
    try:
        with open(_STORE_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def _save(items: list[dict]) -> None:
    os.makedirs(os.path.dirname(_STORE_PATH), exist_ok=True)
    with _LOCK:
        with open(_STORE_PATH, "w", encoding="utf-8") as handle:
            json.dump(items, handle, ensure_ascii=False, indent=1)


def _mine(device_id: str) -> list[dict]:
    return [item for item in _load() if item.get("owner") == device_id]


def _flow(session_id: str) -> Flow:
    now = time.monotonic()
    for key, flow in list(_FLOWS.items()):
        if now - flow.touched_at > _FLOW_TTL_SECONDS:
            _FLOWS.pop(key, None)
    flow = _FLOWS.get(session_id)
    if flow is None:
        flow = Flow(filler_state=FillState(slots=_SLOTS))
        _FLOWS[session_id] = flow
    flow.touched_at = now
    return flow


def _enough(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words)


def _ordinal(text: str) -> int | None:
    """把"第一个/第二件/1"换成从 1 开始的下标。"""

    index = option_index(text)
    if index is None:
        return None
    try:
        return int(index) + 1
    except (TypeError, ValueError):
        return None


class MarketplaceSkill:
    name = "marketplace"
    label = "二手"
    description = "二手闲置：帮我卖东西、发布转让信息，也能查看我的发布、下架、改价"
    triggers = (
        "二手", "闲置", "转让", "出手", "卖掉", "卖个", "转卖", "发布闲置",
    )
    follow_up_hints = (
        "发布", "下架", "改价", "我的发布", "确认", "价格", "成色", "联系",
        "第一个", "第二个", "第三个", "不发了",
    )

    async def reply(self, text: str, ctx: SkillContext, intent_fp: str = ""):
        raw = (text or "").strip()
        if not raw:
            yield "要发布什么闲置？说一下东西的名字。"
            return

        # 管理指令优先：任何阶段说了都算，而且不该为它们建发布流程
        if _enough(raw, ("我的发布", "我发布的", "我的闲置", "发布了哪些")):
            yield self._list(ctx.device_id)
            return
        if "下架" in raw:
            yield self._offline(ctx.device_id, raw)
            return
        if _REPRICE.search(raw) and ("改" in raw or "调" in raw):
            yield self._reprice(ctx.device_id, raw)
            return
        if _enough(raw, ("取消发布", "不发了", "算了")):
            _FLOWS.pop(ctx.session_id, None)
            yield "好的，这条先不发布了。"
            return

        flow = _flow(ctx.session_id)

        # 确认阶段：复述过就等一句确认
        if flow.stage == "confirm":
            verdict = _FILLER.confirm(flow.filler_state, raw)
            if verdict is True:
                yield self._publish(ctx.device_id, ctx.session_id, flow)
                return
            if verdict is False:
                _FILLER.drop_last(flow.filler_state)
                flow.stage = "fill"
                flow.prompt = flow.filler_state.pending
                yield "好，那您重新说一遍。"
                yield flow.prompt
                return
            yield f"信息是：{_FILLER.summary(flow.filler_state, 'title')}。确认发布吗？"
            return

        # 填槽：先把这句填进当前缺的字段，再看还缺什么
        if not flow.filler_state.values:
            raw = _title_of(raw)
        error = _FILLER.fill(flow.filler_state, raw)
        if error:
            flow.prompt = error
            yield error
            return
        question = _FILLER.next_question(flow.filler_state)
        if question:
            flow.prompt = question
            yield question
            return

        flow.stage = "confirm"
        flow.prompt = "确认发布吗？"
        yield f"信息是：{_FILLER.summary(flow.filler_state, 'title')}。确认发布吗？"

    def state(self, ctx: SkillContext) -> SkillState | None:
        flow = _FLOWS.get(ctx.session_id)
        if flow is None:
            return None
        return SkillState(
            stage=flow.stage,
            awaiting_input=flow.stage != "done",
            prompt=flow.prompt,
        )

    def reset(self, ctx: SkillContext):
        _FLOWS.pop(ctx.session_id, None)

    # ------------------------------------------------------------ 存储动作
    def _publish(self, device_id: str, session_id: str, flow: Flow) -> str:
        values = dict(flow.filler_state.values)
        values["price"] = _price_of(str(values.get("price") or ""))
        item = {
            "id": f"m{int(time.time())}",
            "owner": device_id,
            "status": "on",
            "created_at": int(time.time()),
            **values,
        }
        items = _load()
        items.append(item)
        _save(items)
        _FLOWS.pop(session_id, None)
        logger.info("二手发布：%s %s", device_id, item.get("title"))
        return (
            f"已经发布：{item.get('title')}，{item.get('price')}，"
            f"{item.get('condition')}，在{item.get('place')}交易。"
        )

    def _list(self, device_id: str) -> str:
        items = [item for item in _mine(device_id) if item.get("status") == "on"]
        if not items:
            return "您还没有在售的闲置，可以说发布闲置来卖东西。"
        parts = [
            f"第{index}件，{item.get('title')}，{item.get('price')}"
            for index, item in enumerate(items, start=1)
        ]
        return f"您有 {len(items)} 件在售：" + "；".join(parts) + "。要下架或改价说一声。"

    def _offline(self, device_id: str, raw: str) -> str:
        items = [item for item in _mine(device_id) if item.get("status") == "on"]
        if not items:
            return "您还没有在售的闲置。"
        order = _ordinal(raw)
        target = items[order - 1] if order and order <= len(items) else None
        if target is None:
            if len(items) == 1:
                target = items[0]
            else:
                return "要下架哪一件？可以说下架第一件。"
        all_items = _load()
        for item in all_items:
            if item.get("id") == target.get("id"):
                item["status"] = "off"
        _save(all_items)
        return f"已经把{target.get('title')}下架了。"

    def _reprice(self, device_id: str, raw: str) -> str:
        items = [item for item in _mine(device_id) if item.get("status") == "on"]
        if not items:
            return "您还没有在售的闲置。"
        match = _REPRICE.search(raw)
        order = _ordinal(raw)
        target = items[order - 1] if order and order <= len(items) else items[0]
        if match is None or not match.group(2):
            return f"{target.get('title')}现在{target.get('price')}，要改成多少？"
        new_price = f"{match.group(2)} 元"
        all_items = _load()
        for item in all_items:
            if item.get("id") == target.get("id"):
                item["price"] = new_price
        _save(all_items)
        return f"好的，{target.get('title')}已经改成{new_price}。"
