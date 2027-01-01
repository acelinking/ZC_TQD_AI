"""打车技能：包一层滴滴智能体客户端，把它的状态翻成统一契约。"""

import logging
import re
import time
from dataclasses import dataclass, field

from agent import didi
from gateway.rules import (
    CHOICE_PROMPT_WORDS,
    LIST_CHOICE,
    ORIGIN_CHOICE,
    WAIT_REPLY,
    WAIT_REFUSE_WORDS,
    announce_key as _announce_key,
    extract_candidates,
    has_building_number,
    is_affirmative,
    looks_like_cancel,
    looks_like_full_trip,
    looks_like_incomplete_place,
    looks_like_new_trip,
    looks_like_order_query,
    option_index,
    pick_candidate,
    pick_closest_candidate,
    trim_candidates,
)
from gateway.text import speakable as _speakable

from .base import (
    BusinessError,
    NotUnderstood,
    SkillContext,
    SkillState,
    TurnDecision,
    WatchSpec,
)

logger = logging.getLogger(__name__)

# 从滴滴回复里扒出起终点，用于"报价前先上屏"的占位文字
_TRIP_ORIGIN = re.compile(r"起点[:：]?\s*([^，,。；;、]{2,30})")
_TRIP_DEST = re.compile(r"终点[:：]?\s*([^，,。；;、]{2,30})")
# 槽位状态按会话（设备）存：4G 掉线重连后还能接着说"第一个/确认"。
# 超过这个时长的一律当过期，免得重连后拿上一单的候选套新的一句话。
_SLOT_TTL_SECONDS = 600.0
_SLOTS: dict[str, "_Slots"] = {}


@dataclass
class _Slots:
    """一次叫车流程里跨句的槽位记忆（原来散在网关 DeviceSession 上）。"""

    asked_origin: bool = False                  # 上一轮问的是"从哪里出发"
    awaiting_choice: bool = False                # 上一轮让用户在候选里挑一个
    choice_candidates: list[str] = field(default_factory=list)
    confirm_candidate: str = ""                  # 网关挑好、正在等用户说"对"的候选
    confirm_alternatives: list[str] = field(default_factory=list)
    suppress_choice_tail: bool = False           # 已改成一句确认，丢掉回复尾巴里的追问
    trip_origin: str = ""                        # 最近一次扒到的起终点：上屏占位用
    trip_destination: str = ""
    last_utterance: str = ""                     # 最近一句用户原话（判断楼栋号用）
    last_reply: str = ""                         # 最近一句播报（确认阶段兜底用）
    touched_at: float = 0.0


def _slots(ctx: SkillContext) -> _Slots:
    now = time.monotonic()
    slots = _SLOTS.get(ctx.session_id)
    if slots is None or now - slots.touched_at > _SLOT_TTL_SECONDS:
        slots = _Slots()
        _SLOTS[ctx.session_id] = slots
    slots.touched_at = now
    return slots


def _looks_like_truncated_no(clean: str) -> bool:
    """只回"不/现在不/不发"这类缺宾语的否定：多半是"发单"被识别吞了字。

    带明确放弃词的（不叫了/不要了/取消/退单）不算截断，照常交给滴滴收尾。
    """

    if not clean or len(clean) > 4 or "不" not in clean:
        return False
    # 带动作宾语的（不发单/别下单）用户说清楚了，交给滴滴按拒绝处理
    if any(word in clean for word in ("发", "单", "下")):
        return False
    return not any(word in clean for word in WAIT_REFUSE_WORDS)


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
        except didi.AgentError as exc:
            # 业务原因（预估过期、参数不对）要播给用户，不能当成"没听懂"重问
            raise BusinessError(exc.message) from exc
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
        slots = _SLOTS.get(ctx.session_id)
        if slots is not None:
            slots.asked_origin = False
            slots.awaiting_choice = False
            slots.choice_candidates = []
            slots.confirm_candidate = ""
            slots.confirm_alternatives = []

    def conversation_id(self, ctx: SkillContext) -> str:
        return didi.conversation_id_of(ctx.session_id)

    def events(self, conversation_id: str, device_id: str, since: int = 0):
        """订单事件流（SSE），订单在途时由网关订阅。"""

        return didi.subscribe_events(conversation_id, device_id, since)

    # ------------------------------------------------------ 轮内槽位契约
    def intercept(self, text: str, clean: str, ctx: SkillContext) -> TurnDecision:
        """下发前先自己判一遍：等待回答、候选确认、序号选位置、出发地含糊、重报新行程。"""

        slots = _slots(ctx)
        slots.last_utterance = text
        # 用户开口了：上一段回复的候选追问尾巴不再抑制
        slots.suppress_choice_tail = False
        decision = TurnDecision()
        # 上一句问的是"现在发单吗？"：这里是语音最容易出错的一步。实测用户说
        # "现在发单"，识别成"现在不在""现在不"，滴滴一次就终止了整轮叫车。
        ask, slots.last_reply = slots.last_reply, ""
        if "发单吗" in ask:
            wants = any(word in clean for word in ("发单", "下单", "发吧"))
            refuted = any(
                word in clean for word in ("不", "别", "取消", "算了", "改天")
            )
            if wants and not refuted:
                logger.info("确认阶段按发单处理，固定成确认：%s", text)
                decision.text = "确认发单"
                return decision
            if _looks_like_truncated_no(clean):
                logger.info("确认阶段收到截断的否定（%s），先追问一句，不收尾", text)
                decision.say = "您是要现在发单，还是先不叫了？说“发单”我就下单。"
                decision.handled = True
                return decision
        # 用户对"要继续等吗"的回答：本地直接消化，不要发给滴滴。
        # 滴滴流程里没有"继续等待"这一步，发过去只会回"没听懂"，
        # 紧接着网关又把同一句问一遍——实测 19 秒内问了两次。
        # 但"不等了/不要车了"是拒绝等待（要取消），不能当"继续等"处理。
        if self._order_alive(ctx) and (
            looks_like_cancel(clean) or WAIT_REPLY.search(clean)
        ):
            decision.watch_touched = True
            if looks_like_cancel(clean) or any(
                word in clean for word in WAIT_REFUSE_WORDS
            ):
                logger.info("用户不想再等（%s），转成取消订单", clean)
                text = "取消订单"
                clean = "取消订单"
                decision.text = text
            else:
                decision.say = "好，我继续盯着，有司机接单马上告诉您。"
                decision.handled = True
                return decision
        # 上一轮替用户从"附近有多个位置"里挑好了最相近的一个并问"对吗"：
        # 用户说"对/是/可以"就直接把这个候选名发给滴滴，不再重复列候选。
        confirmed = slots.confirm_candidate
        alternatives = slots.confirm_alternatives
        slots.confirm_candidate = ""
        slots.confirm_alternatives = []
        if confirmed:
            if is_affirmative(text):
                logger.info("按确认候选：%s -> %s", text, confirmed)
                text = confirmed
                decision.text = confirmed
            elif has_building_number(text):
                # 用户改口给了另一个楼栋号：在同批候选里重新挑，再确认一次
                repicked = pick_closest_candidate(text, alternatives)
                if repicked and repicked != confirmed:
                    logger.info("用户改口（%s），重新确认候选：%s", text, repicked)
                    slots.confirm_candidate = repicked
                    slots.confirm_alternatives = alternatives
                    decision.say = f"请问是{repicked}吗？"
                    decision.handled = True
                    return decision
        # 上一轮在问"选哪个位置"，这句又带"第一个/序号2"：直接按序号取候选。
        # 这句往往是"就是第一个收集部人啊…"这种粘了一堆噪声的识别结果，
        # 原样送滴滴只会被当成新的目的地或"没听清"。
        if slots.awaiting_choice:
            slots.awaiting_choice = False
            index = option_index(text)
            if index:
                logger.info("按序号选候选：%s -> %s", text, index)
                text = index
                decision.text = index
            else:
                picked = pick_candidate(text, slots.choice_candidates)
                if picked:
                    # 用户说的是候选里的一个（"我从白塘景苑商业街上车"），
                    # 直接把候选全名发过去。原来把原句发过去，滴滴会拿
                    # "白糖景苑商业街"重新做地图搜索，又列出一批位置，来回打转。
                    logger.info("按候选名确认：%s -> %s", text, picked)
                    text = picked
                    decision.text = picked
                elif looks_like_full_trip(clean):
                    # 滴滴正在等"选哪个候选"，用户却在完整重报一趟新行程：原样
                    # 送过去只会得到"没听清说的是哪一个"，几次就把流程 aborted 掉。
                    # 只有在同时给出起点和终点时才当新行程重置。
                    logger.info("等候选时用户重报起终点（%s），重置流程后重新解析", text)
                    slots.asked_origin = False
                    decision.reset = True
        # 上一轮问的是"从哪里出发"，这句却只有一个 2~3 字的泛称（"苏州""园区"）：
        # 送去滴滴会被当成起点做地图搜索，"苏州"就搜出"苏州站"当出发地。
        if slots.asked_origin and looks_like_incomplete_place(clean):
            logger.info("出发地太含糊（%s），追问一次", text)
            decision.say = "你从哪里出发？"
            decision.handled = True
            return decision
        # 上一轮停在追问，但这句明显是在说新的目的地（"去苏州园区站"）：先把旧流程
        # 丢掉，否则滴滴会把它当成对"从哪里出发"的回答，起点终点都变成用户没提过的。
        # 只在"确实在问开放式出发地"时重置："您是从A出发吗？"这种确认句不算。
        if slots.asked_origin and looks_like_new_trip(clean):
            logger.info("这句是新目的地（%s），丢弃上一轮未完成的流程", text)
            slots.asked_origin = False
            decision.reset = True
        return decision

    def prepare(self, clean: str, ctx: SkillContext) -> str:
        """订单类问句统一改成"查询订单"：换会话/重连后本地上下文没了，
        原句发过去会被当成新行程、反问出发地。取消/退单不是查询，不能改写。"""

        if looks_like_cancel(clean) or not looks_like_order_query(clean):
            return ""
        _slots(ctx).asked_origin = False
        logger.info("识别为订单查询，改为向滴滴查询当下订单：%s", clean)
        return "查询订单"

    def screen_hint(self, clean: str, ctx: SkillContext) -> str:
        """起终点都确认好、真正发去报价之前，先在屏幕上给一句占位。"""

        if not clean or self._order_alive(ctx):
            return ""
        # 取消、查询订单、问司机这类不会重新报价，不要乱推
        if any(word in clean for word in ("取消", "查询", "订单", "司机", "多久")):
            return ""
        if not any(word in clean for word in ("到", "去", "从", "出发", "选", "号")):
            return ""
        slots = _slots(ctx)
        # 用户这句如果自带"从A到B"，直接用，比缓存新
        origin, destination = slots.trip_origin, slots.trip_destination
        matched = re.match(r".*?从(.{2,20}?)(?:到|去)(.{2,20})$", clean)
        if matched:
            origin, destination = matched.group(1).strip(), matched.group(2).strip()
        # 起终点缺一个都不推：还在追问出发地/目的地时就上屏"正在查询价格"，
        # 用户会以为已经在报价下单了（实测只说了一句目的地就弹这句）。
        if not (origin and destination):
            logger.info("起终点还没确认，先不推报价占位：%s", clean[:20])
            return ""
        hint = f"起点{origin}，终点{destination}，正在查询价格…"
        logger.info("报价前占位：%s", hint)
        return hint

    def peek_reply(self, text: str, ctx: SkillContext) -> str:
        """回复进播报前改写：用户已说到具体楼栋号时改一句确认，并记下起终点与候选。"""

        slots = _slots(ctx)
        text = self._confirm_closest(text, slots)
        if not text:
            return ""
        # 这轮在让用户挑候选位置（"附近有多个位置：X、Y"）：记下来，下一句
        # "第一个"才能映射成序号，用户直接说候选名时也不必让滴滴重新搜一遍。
        # 播报时只念前两个候选，所以这里按同样的裁剪结果记。
        announcement = trim_candidates(text)
        candidates = extract_candidates(announcement)
        if candidates:
            slots.choice_candidates = candidates
            slots.awaiting_choice = True
        elif any(word in announcement for word in CHOICE_PROMPT_WORDS):
            slots.awaiting_choice = True
        matched = _TRIP_ORIGIN.search(text)
        if matched:
            slots.trip_origin = matched.group(1).strip()
        matched = _TRIP_DEST.search(text)
        if matched:
            slots.trip_destination = matched.group(1).strip()
        # 记下这一句：确认阶段（"现在发单吗？"）要据此兜底识别丢字
        slots.last_reply = text
        return text

    def post_turn(self, spoken: str, state: dict, ctx: SkillContext) -> None:
        """记下这一轮问的是不是出发地，下一句太含糊时先追问。

        "您是从A出发吗？"这种确认句不算：用户回"到XXX"是在补目的地，
        不能当新行程把流程清掉。
        """

        _slots(ctx).asked_origin = (
            bool(state.get("awaiting_input")) and "出发" in spoken and "吗" not in spoken
        )

    def _confirm_closest(self, text: str, slots: _Slots) -> str:
        """用户已经说到具体楼栋号时，不再让他从"附近有多个位置"里挑：

        直接从候选里挑最相近的一个，改成一句确认（"请问是XXX吗？"），
        用户说"对/是"就把这个候选名发给滴滴。挑不出来就保持原样。
        """
        if not text:
            return text
        if slots.suppress_choice_tail:
            # 已经改成一句确认了，同一段回复后面拖的"你要选哪个位置？/请说名称或序号："
            # 不要再播，否则用户听完确认问句又听到一句"请说名称或序号"，不知道答什么。
            if (
                any(word in text for word in CHOICE_PROMPT_WORDS)
                or "哪个位置" in text
                or "名称或序号" in text
            ):
                logger.info("候选已改确认，跳过原候选追问：%s", text)
                return ""
            slots.suppress_choice_tail = False
        if not (LIST_CHOICE.search(text) or ORIGIN_CHOICE.search(text)):
            return text
        utterance = slots.last_utterance
        if not utterance or not has_building_number(utterance):
            return text
        candidates = extract_candidates(text)
        picked = pick_closest_candidate(utterance, candidates)
        if not picked:
            return text
        slots.confirm_candidate = picked
        slots.confirm_alternatives = list(candidates)
        slots.awaiting_choice = False
        slots.choice_candidates = []
        slots.suppress_choice_tail = True
        logger.info("用户已说到具体楼栋（%s），直接确认最相近候选：%s", utterance, picked)
        return f"请问是{picked}吗？"

    def _order_alive(self, ctx: SkillContext) -> bool:
        state = self.state(ctx)
        return bool(state and self.alive(state.as_dict()))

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
