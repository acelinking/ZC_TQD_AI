"""打车技能：包一层滴滴智能体客户端，把它的状态翻成统一契约。"""

from agent import didi
from gateway.rules import announce_key as _announce_key
from gateway.text import speakable as _speakable

from .base import NotUnderstood, SkillContext, SkillState, WatchSpec

# 订单事件里这些状态代表这一单已经结束，播完最后一句就收尾。
# 注意不要加 aborted：那是"这轮对话流程被中止"的流程状态，不是订单终态，
# 实测 aborted 之后订单仍在正常等待接单。
_ORDER_TERMINAL_WORDS = (
    "已完成", "已取消", "已支付", "已到达", "行程结束", "订单完成", "closed", "finished",
    "cancelled",
)
# 长任务各阶段的固定话术：主控只报"现在该说哪一句"，不关心具体措辞
_NOTICES = {
    "wait_screen": "正在等候司机接单，请稍候…",
    "order_ended": "这一单已经结束了，我先不盯着了。",
    "watch_timeout": "订单还没结束，这单我先不盯着了，可以说查询订单继续查看。",
    "no_driver": "司机还没接单，要继续等吗？",
}


class TaxiSkill:
    name = "taxi"
    label = "打车"
    description = "叫车、打车、网约车：确认起终点与车型，报价、下单并跟踪司机"
    triggers = (
        "打车", "打的", "叫车", "叫个车", "叫辆车", "叫一部", "派车",
        "网约车", "出租车", "快车", "专车", "滴滴",
    )
    # 这些词是接着打车流程说的，命中就直接给打车，不必再问模型
    follow_up_hints = (
        "确认", "确定", "取消", "不要了", "不用了", "订单", "车型", "司机",
        "接单", "序号", "第一个", "第二个", "第三个", "我的车", "到了",
    )

    async def reply(self, text: str, ctx: SkillContext, intent_fp: str = ""):
        try:
            answer = await didi.ask(
                text, ctx.device_id, ctx.session_id, intent_fp=intent_fp
            )
        except didi.NotUnderstood as exc:
            # 换成本层异常：编排层和网关不必知道底下是滴滴
            raise NotUnderstood(str(exc)) from exc
        if answer:
            yield answer

    def state(self, ctx: SkillContext) -> SkillState | None:
        raw = didi.last_state(ctx.session_id)
        if not raw:
            return None
        stage = raw.get("stage") or ""
        order_id = raw.get("order_id") or ""
        return SkillState(
            stage=stage,
            awaiting_input=bool(raw.get("awaiting_input")),
            order_id=order_id,
            status=raw.get("status") or "",
            # 下单成功转入长任务：等司机接单、到达
            watch=WatchSpec(topic="order", target=order_id)
            if stage == "ordered" and order_id
            else None,
        )

    async def speculate(self, text: str, ctx: SkillContext):
        """只解释意图、不执行动作，供网关在终稿前预解析。"""

        return await didi.speculate(text, ctx.device_id, ctx.session_id)

    def reset(self, ctx: SkillContext):
        didi.reset(ctx.session_id)

    def conversation_id(self, ctx: SkillContext) -> str:
        return didi.conversation_id_of(ctx.session_id)

    def events(self, conversation_id: str, device_id: str, since: int = 0):
        """订单事件流（SSE），订单在途时由网关订阅。"""

        return didi.subscribe_events(conversation_id, device_id, since)

    # ------------------------------------------------------ 长任务话术契约
    def alive(self, state: dict) -> bool:
        """订单是否还在途：有单号，且状态不是订单终态。"""
        if not state.get("order_id"):
            return False
        status = str(state.get("status") or "").lower()
        return not (status and any(word in status for word in _ORDER_TERMINAL_WORDS))

    def event_text(self, event: dict) -> str:
        return _speakable(str(event.get("answer") or ""))

    def event_terminal(self, event: dict) -> bool:
        text = str(event.get("answer") or "")
        status = str(event.get("status") or "")
        return any(word in text or word in status for word in _ORDER_TERMINAL_WORDS)

    def notice(self, kind: str) -> str:
        return _NOTICES.get(kind, "")
