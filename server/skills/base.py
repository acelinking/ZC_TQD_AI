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
class TurnDecision:
    """技能对"这句话接下来怎么办"的本地判定，主控照此执行。

    主控不再认识任何业务槽位：选候选、确认楼栋号、追问出发地、重报新行程
    这些判断都由技能自己做，结论放在这里。
    """

    text: str = ""                              # 改写后要下发的文本，空表示原样
    say: str = ""                               # 本地消化的话术，直接播报
    handled: bool = False                       # True=本轮到此为止，不再下发
    reset: bool = False                         # 先丢掉本技能的流程再下发
    watch_touched: bool = False                 # 刚回答了长任务的"要继续等吗"，
                                                # 盯单提醒计时重新开始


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
    """一个应用场景。新增技能只要实现这三件事。

    契约分两层：
    - 必选：reply / state / reset
    - 可选能力：speculate（终稿前预解析）、conversation_id、events（长任务事件流）、
      event_text / event_terminal（长任务事件怎么播、怎么算结束）、
      alive（当前状态是否还有在途任务）、notice（长任务过程中的固定话术）。
      编排层用 supports() 探测，没有就跳过，不会因为缺能力报错。
    - 可选能力（轮内槽位）：intercept（下发前本地判定，返回 TurnDecision）、
      prepare（下发前改写文本）、peek_reply（回复入播报前改写）、
      screen_hint（下发前上屏占位）、post_turn（一轮结束后记录槽位状态）。
      主控只按返回的结论执行，具体判断留在技能里。

    技能跑在独立进程里时，这套契约对应一组 HTTP 端点，实现方照这个形状返回即可：
    - POST /turn      {text, device_id, session_id, intent_fp} -> {"speech": "..."}
    - GET  /state     ?session_id=                            -> {"stage", "awaiting_input", "order_id", "status"}
    - POST /reset     {session_id}                            -> {}
    - POST /speculate {text, device_id, session_id}           -> {"intent_fp": "..."}
    - GET  /events    ?conversation_id=&device_id=&since=      -> SSE，每行一个事件对象
    打车技能（agent/didi.py）就是按这个形状走的 HTTP 客户端。
    """

    name: str
    label: str                                  # 中文名，追问"你是要打车还是寄快递"时用
    description: str                            # 一句话说明，拼进路由分类的提示词
    triggers: tuple[str, ...]                   # 规则快路由用的词表
    follow_up_hints: tuple[str, ...]            # 接续词：命中即认为在继续本技能

    def reply(
        self, text: str, ctx: SkillContext, intent_fp: str = ""
    ) -> AsyncIterator[str]:
        """处理一句话，逐段产出可朗读文本。"""

    def state(self, ctx: SkillContext) -> SkillState | None:
        """当前流程状态；返回 None 表示本技能没有跨轮状态（一问一答）。"""

    def reset(self, ctx: SkillContext) -> None:
        """丢弃本技能的上下文（用户换了话题，或连续没听懂）。"""


def supports(skill, capability: str) -> bool:
    """技能是否实现了某个可选能力（speculate / conversation_id / events）。"""

    return callable(getattr(skill, capability, None))
