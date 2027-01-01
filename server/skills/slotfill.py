"""通用槽位机：外卖、二手、以及以后任何"填一张表"的场景共用。

只做四件与业务无关的事：
- 按顺序找下一个没填的槽位并给出追问
- 把用户这句话填进当前槽位（业务校验通过 validate 注入）
- 复述已填内容，等一句"确认/不对"
- 从候选列表里按序号或名称选一个

业务话术全部由调用方传入，这里不出现任何具体领域词，新增业务不用改这个文件。
"""

from dataclasses import dataclass, field
from typing import Callable

from gateway.rules import is_affirmative, looks_like_cancel, option_index

# 复述时用：用户说"不对/不是"，把刚填的那一项清掉重新问
_REJECT_WORDS = ("不对", "不是", "错了", "改一下", "修改", "重新说", "重填")


@dataclass
class Slot:
    """一个待填字段。"""

    key: str
    question: str                               # 缺失时的追问原话
    validate: Callable[[str], str] | None = None  # 返回错误话术；空串=接受
    normalize: Callable[[str], str] | None = None  # 写入前统一格式（价格、电话）
    label: str = ""                             # 复述时的中文名，空则用 key
    optional: bool = False                      # 可跳过（用户说"不用了"）


@dataclass
class FillState:
    """槽位机的跨轮状态，按会话存在技能里。"""

    slots: list[Slot]
    values: dict = field(default_factory=dict)
    # fill=继续追问 / confirm=已复述等确认 / done=填完
    stage: str = "fill"
    pending: str = ""                           # 最后一句追问（网关"没听懂"时重问）
    candidate: list = field(default_factory=list)  # 当前待选的候选（地点等）


class SlotFiller:
    """按 slots 顺序填值；调用方只关心 next_question / fill / confirm。"""

    def __init__(self, slots: list[Slot]) -> None:
        self.slots = list(slots)
        self._by_key = {slot.key: slot for slot in slots}

    # ------------------------------------------------------------ 追问
    def missing(self, state: FillState) -> Slot | None:
        for slot in self.slots:
            if state.values.get(slot.key):
                continue
            return slot
        return None

    def next_question(self, state: FillState) -> str | None:
        """下一个要问什么；全部填完返回 None（该去确认了）。"""

        slot = self.missing(state)
        if slot is None:
            return None
        state.pending = slot.question
        return slot.question

    # ------------------------------------------------------------ 填值
    def fill(self, state: FillState, text: str) -> str:
        """把这句话填进当前缺失的槽位。

        返回空串表示已写入；返回非空则是要播给用户的错误话术（并保留该槽位待填）。
        """

        slot = self.missing(state)
        if slot is None:
            return ""
        value = (text or "").strip()
        if not value:
            state.pending = slot.question
            return slot.question
        if slot.optional and looks_like_cancel(value):
            state.values[slot.key] = "-"
            return ""
        if slot.validate is not None:
            error = slot.validate(value) or ""
            if error:
                state.pending = error
                return error
        if slot.normalize is not None:
            value = slot.normalize(value) or value
        state.values[slot.key] = value
        return ""

    # ------------------------------------------------------------ 复述与确认
    def summary(self, state: FillState, item_key: str = "") -> str:
        """把已填内容念成一句：物品：X，价格：Y。"""

        parts: list[str] = []
        if item_key and state.values.get(item_key):
            parts.append(str(state.values[item_key]))
        for slot in self.slots:
            value = state.values.get(slot.key)
            if not value or slot.key == item_key or value == "-":
                continue
            parts.append(f"{slot.label or slot.key}：{value}")
        return "，".join(parts)

    def confirm(self, state: FillState, text: str) -> bool | None:
        """True=确认，False=要改，None=没表态（调用方重新复述）。"""

        raw = (text or "").strip()
        if not raw:
            return None
        if any(word in raw for word in _REJECT_WORDS):
            return False
        if looks_like_cancel(raw):
            return False
        if is_affirmative(raw) or "确认" in raw or "发布" in raw or "下单" in raw:
            return True
        return None

    def drop_last(self, state: FillState) -> None:
        """用户说"不对"：清掉最后填的一项，回到那个问题的追问。"""

        for slot in reversed(self.slots):
            if state.values.pop(slot.key, None):
                state.pending = slot.question
                break
        state.stage = "fill"

    # ------------------------------------------------------------ 候选选择
    def pick(self, state: FillState, text: str) -> int | None:
        """从候选里按序号（第一个/二）或名称挑一个，返回下标。"""

        if not state.candidate:
            return None
        index = option_index(text)
        if index is not None and 0 <= index < len(state.candidate):
            return index
        raw = (text or "").strip()
        for i, place in enumerate(state.candidate):
            name = getattr(place, "name", "") or ""
            if name and (name in raw or raw in name):
                return i
        return None
