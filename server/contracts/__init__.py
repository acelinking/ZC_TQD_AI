"""技能进程协议：网关与各业务进程之间只认这里的类型和线格式。

一个技能进程（打车、跑腿、以后的外卖/二手）实现同一组端点：

    POST /turn      {"text","session_id","device_id","intent_fp"}
                    -> {"speech": "...", "state": {...}, "conversation_id": "..."}
    POST /reset     {"session_id"} -> {}
    GET  /state     ?session_id=   -> {"stage","awaiting_input","order_id","status"}
    POST /speculate {"text","session_id","device_id"} -> {"intent_fp","action"}
    GET  /events    ?conversation_id=&device_id=&since= -> SSE，每行一个事件对象

错误语义只有三类，服务端用 HTTP 400 + {"code","message"} 表达：

    not_understood  没听懂（正常对话分支）-> 网关重问上一句
    business        业务错误（有原因可说）-> 直接播 message
    unavailable     服务不可用            -> 播兜底话术，记日志

进程内的技能不需要走 HTTP，但同样用这里的异常类型，主控的处理逻辑只有一份。
"""

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

# ---------------------------------------------------------------- 错误语义
ERROR_NOT_UNDERSTOOD = "not_understood"
ERROR_BUSINESS = "business"
ERROR_UNAVAILABLE = "unavailable"


class NotUnderstood(RuntimeError):
    """技能没听懂这句话（没认出操作意图）。

    这是正常对话分支，不是故障：网关会重问上一句，而不是播"服务不可用"。
    """


class BusinessError(RuntimeError):
    """业务上不允许或必须告诉用户原因（预估过期、参数不对、配额不足）。

    message 会原样播给用户，所以必须是口语，不能带技术细节。
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class Unavailable(RuntimeError):
    """技能进程连不上或返回 5xx：播兜底话术，不打断用户接下来能做的事。"""

    def __init__(self, message: str = "") -> None:
        super().__init__(message)
        self.message = message


def error_payload(kind: str, message: str) -> dict:
    """服务端返回的错误体。"""

    return {"code": kind, "message": message, "status": 400}


def classify_error(status: int, body: Any) -> Exception:
    """把 HTTP 响应翻成上面的三类异常（客户端共用一份映射）。

    兼容老的滴滴错误体：业务码藏在 message 里（"-32021"、"未能识别操作意图"），
    没有 code 字段时按文本兜底识别。
    """

    payload = body if isinstance(body, dict) else {}
    code = str(payload.get("code") or "").strip().lower()
    message = str(payload.get("message") or payload.get("detail") or "").strip()
    if code == ERROR_NOT_UNDERSTOOD or "未能识别" in message:
        return NotUnderstood(message or "没听懂")
    if status >= 500:
        return Unavailable(message or "服务不可用")
    if code == ERROR_UNAVAILABLE:
        return Unavailable(message or "服务不可用")
    if "-32021" in message or ("预估" in message and "过期" in message):
        # 预估过期：原话重送一次就能重新报价，不能当成没听懂去重问
        return BusinessError(message or "预估结果已过期")
    if code == ERROR_BUSINESS or status == 400:
        return BusinessError(message or "服务出错了")
    return Unavailable(message or "服务不可用")


# ---------------------------------------------------------------- 会话与轮次
@dataclass
class SkillContext:
    """一次会话里跨轮共享的信息，由编排层维护。"""

    session_id: str
    device_id: str = ""


@dataclass
class TurnRequest:
    """一句话进技能进程：网关只填这四个字段。"""

    text: str
    session_id: str
    device_id: str = ""
    intent_fp: str = ""

    def as_dict(self) -> dict:
        data = {"text": self.text, "session_id": self.session_id}
        if self.device_id:
            data["device_id"] = self.device_id
        if self.intent_fp:
            data["intent_fp"] = self.intent_fp
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "TurnRequest":
        return cls(
            text=str(data.get("text") or ""),
            session_id=str(data.get("session_id") or ""),
            device_id=str(data.get("device_id") or ""),
            intent_fp=str(data.get("intent_fp") or ""),
        )


@dataclass
class TurnReply:
    """技能进程回一句话：可播文本 + 最新状态 + 会话标识。"""

    speech: str = ""
    state: dict = field(default_factory=dict)
    conversation_id: str = ""

    def as_dict(self) -> dict:
        data: dict = {"speech": self.speech, "state": self.state}
        if self.conversation_id:
            data["conversation_id"] = self.conversation_id
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "TurnReply":
        state = data.get("state")
        return cls(
            speech=str(data.get("speech") or ""),
            state=state if isinstance(state, dict) else {},
            conversation_id=str(data.get("conversation_id") or ""),
        )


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


# ---------------------------------------------------------------- 技能契约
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

    技能跑在独立进程里时（skills/*/service.py），这组方法对应上面那组 HTTP 端点。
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


def sse_line(payload: dict) -> str:
    """SSE 单行：服务端推事件、客户端按行解析都用这个格式。"""

    import json

    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


__all__ = [
    "ERROR_BUSINESS",
    "ERROR_NOT_UNDERSTOOD",
    "ERROR_UNAVAILABLE",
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
