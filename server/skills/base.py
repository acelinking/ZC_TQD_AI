"""技能契约：打车、跑腿、快递、天气、音乐、知识问答都实现同一套接口。

编排层只依赖这里的类型，不认识任何具体技能；新增场景时不用改 app.py。
"""

from dataclasses import dataclass
from typing import AsyncIterator, Protocol


class NotUnderstood(RuntimeError):
    """技能没听懂这句话（没认出操作意图）。

    这是正常对话分支，不是故障：网关会重问上一句，而不是播"服务不可用"。
    """


@dataclass
class SkillContext:
    """一次会话里跨轮共享的信息，由编排层维护。"""

    session_id: str
    device_id: str = ""


@dataclass
class WatchSpec:
    """长任务监听：编排层据此订阅事件并主动播报。

    目前由打车订单使用；跑腿进度、快递物流、定时提醒后续复用同一套。
    """

    topic: str                                  # 事件源类型，例如 "order"
    target: str                                 # 订阅所需标识（订单号/订阅地址）
    since: int = 0                              # 从哪个时刻开始收，避免重放历史
    max_seconds: float = 900.0                  # 最多盯多久
    silent_remind_seconds: float = 480.0        # 一直没有新事件时提醒一次
    terminal_words: tuple[str, ...] = ()        # 出现即收尾的状态词


@dataclass
class SkillState:
    """技能交给编排层的状态，替代各处散落的 state.get("stage") 判断。"""

    stage: str = ""
    awaiting_input: bool = False                # True=在等用户补充，短回答继续给本技能
    prompt: str = ""                            # 上一句追问原话，没听懂时重问用
    order_id: str = ""
    status: str = ""
    watch: WatchSpec | None = None

    @property
    def kind(self) -> str:
        """done / clarifying / watching 三态之一。"""
        if self.watch is not None:
            return "watching"
        return "clarifying" if self.awaiting_input else "done"

    def as_dict(self) -> dict:
        """兼容旧的流程状态字典（网关的追问与保留期逻辑还在读它）。"""

        data = {"stage": self.stage, "awaiting_input": self.awaiting_input}
        if self.order_id:
            data["order_id"] = self.order_id
        if self.status:
            data["status"] = self.status
        return data


class Skill(Protocol):
    """一个应用场景。新增技能只要实现这三件事。"""

    name: str
    label: str                                  # 中文名，追问"你是要打车还是寄快递"时用
    description: str                            # 一句话说明，拼进路由分类的提示词
    triggers: tuple[str, ...]                   # 规则快路由用的词表

    def reply(
        self, text: str, ctx: SkillContext, intent_fp: str = ""
    ) -> AsyncIterator[str]:
        """处理一句话，逐段产出可朗读文本。"""

    def state(self, ctx: SkillContext) -> SkillState | None:
        """当前流程状态；返回 None 表示本技能没有跨轮状态（一问一答）。"""

    def reset(self, ctx: SkillContext) -> None:
        """丢弃本技能的上下文（用户换了话题，或连续没听懂）。"""
