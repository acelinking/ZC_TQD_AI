"""打车技能：包一层滴滴智能体客户端，把它的状态翻成统一契约。"""

from agent import didi

from .base import NotUnderstood, SkillContext, SkillState, WatchSpec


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
