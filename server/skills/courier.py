"""UU 跑腿技能：一句话下单跑腿（取件送达 / 帮帮服务）。

地点确认和打车域同一套规矩：绝不默认取地图搜索第一条。有楼栋号就从候选里
挑最合适的单句回读，一片模糊地方就列前两个候选让用户选，最多追问 2 轮，
仍不明确就终止本次下单，不猜点位。

流程只问缺的那一项：取件地址 → 收件地址 → 收件人手机号 → 询价 → 确认 → 下单。
询价是只读的，可以直接做；下单前必须让用户明确确认一次。
"""

import asyncio
import logging
import re
import time

from agent import uupt
from capabilities import geo, places
from config import Config
from gateway.rules import is_affirmative as _affirm
from gateway.rules import option_index as _option

from .base import SkillContext, SkillState, WatchSpec

logger = logging.getLogger(__name__)

# 流程保留多久：设备掉线重连后还能接着答，别让用户从头说一遍
FLOW_TTL_SECONDS = 30 * 60
# 地点最多追问几轮；两轮还说不清就终止，避免无限循环
MAX_ROUNDS = 2

# 订单状态里出现这些词就算这一单结束了
_TERMINAL_WORDS = ("已完成", "已取消", "已关闭", "已撤单", "已退回", "已失效")

# 说这些就是"不下了"
_CANCEL_WORDS = ("取消", "不下了", "不用了", "算了", "别下了", "不要了")
_QUERY_WORDS = ("订单", "到哪", "进度", "骑手", "配送员", "查一下", "查询")
_RESTART_WORDS = ("重新来", "重来", "重新下单", "再叫一单", "换一单")
# 用户纠正"我不是叫车，是跑腿"：这句话要重开跑腿流程，不能当地址去搜
_RESTART_HINTS = ("不是叫车", "不是打车", "是跑腿不是", "用的是跑腿", "我要跑腿")

# 确认下单：is_affirmative 只认"是/好的/可以"，"确认/确定/下单"要单独认
_YES_WORDS = ("确认", "确定", "下单", "下吧", "没问题", "可以", "好的", "行")
_NO_WORDS = ("取消", "不下", "算了", "不要", "别")

# 配送（送东西）vs 帮帮（帮买帮排队）
_HELP_WORDS = ("帮买", "代买", "帮排队", "帮取号", "帮我跑一趟", "帮帮忙")

# "我这儿/这里"这类指代，用设备定位逆地理成地址
_HERE_WORDS = ("我这里", "我这儿", "这边", "当前位置", "我现在的位置", "我这儿取")

_PHONE = re.compile(r"1[3-9]\d{9}")
_FROM_TO = re.compile(r"从(?P<start>.+?)(?:送到|寄到|发到|到|去)(?P<end>.+)")
# "帮我送个文件到园区"这种中间夹着物品的说法也要能取到目的地
_SEND_TO = re.compile(
    r"(?:送到|寄到|送去|发到|拿去|送(?:个|份|一)?[^，,。]{0,10}?到)(?P<end>.+)"
)
# "从白塘景苑3幢送份文件到…"里的"送份文件"是动作不是地名，取起点时剥掉
_FROM_NOISE = re.compile(r"(?:送|寄|带)(?:个|份|一)?[^到去]{0,6}$")
_BUILDING = re.compile(r"(?:[0-9]+|[一二三四五六七八九十百零]+)\s*(?:号楼|号院|幢|栋|单元|室)")

# key 用 device_id：设备掉线重连能接上原来的流程（和打车域的绑定键一致）
_FLOWS: dict[str, dict] = {}


def _key(ctx: SkillContext) -> str:
    return ctx.device_id or ctx.session_id


def _flow(ctx: SkillContext) -> dict:
    key = _key(ctx)
    now = time.monotonic()
    flow = _FLOWS.get(key)
    if flow is not None and now - flow.get("at", now) > FLOW_TTL_SECONDS:
        flow = None
    if flow is None:
        flow = {"stage": "from", "round": 0, "miss": 0, "at": now}
        _FLOWS[key] = flow
    flow["at"] = now
    return flow


def _drop(ctx: SkillContext):
    _FLOWS.pop(_key(ctx), None)


def _clean(text: str) -> str:
    return (text or "").strip().strip("。！？!?，,、 ").replace(" ", "")


def _yes(text: str) -> bool:
    """确认下单的肯定判断：先排否定，再认"确认/确定/下单"这类词。"""

    core = _clean(text)
    if not core:
        return False
    if core.startswith("不") or any(word in core for word in _NO_WORDS):
        return False
    return _affirm(core) or any(word in core for word in _YES_WORDS)


def _money(fen: object) -> str:
    """分转成口语金额：1800 → 18，1850 → 18.5。"""

    try:
        value = float(fen) / 100.0
    except (TypeError, ValueError):
        return ""
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _kilometers(meter: object) -> str:
    try:
        value = float(meter) / 1000.0
    except (TypeError, ValueError):
        return ""
    return f"{value:.1f}"


def _terminal(status: str) -> bool:
    return any(word in (status or "") for word in _TERMINAL_WORDS)


def _city_of(ctx: SkillContext, flow: dict) -> str:
    """订单城市：配置优先，其次设备定位城市，最后取候选自带城市。"""

    city = Config.UUPT_CITY.strip() or flow.get("city") or Config.AGENT_CITY.strip()
    if city:
        return city
    info = geo.get(ctx.device_id) if ctx.device_id else None
    return (info.city if info else "") or ""


class CourierSkill:
    name = "courier"
    label = "跑腿"
    description = "UU 跑腿：帮我取东西、送东西、帮买帮排队，需要收寄地址与收件人电话"
    triggers = (
        "跑腿", "帮我取", "帮我送", "送个东西", "送份", "送文件", "取个快递",
        "取快递", "同城送", "帮买", "代买", "帮我买",
    )
    follow_up_hints = (
        "确认", "确定", "下单", "取消", "订单", "骑手", "配送员", "送到", "取件",
        "收件", "手机号", "电话", "第一个", "第二个", "第三个", "还没到",
    )

    # ------------------------------------------------------------ 主流程
    async def reply(self, text: str, ctx: SkillContext, intent_fp: str = ""):
        if not uupt.configured():
            yield "跑腿服务还没配置，暂时下不了单。"
            return
        if not uupt.authorized():
            yield "跑腿账号还没授权，需要先做一次手机号授权。"
            return

        raw = _clean(text)
        flow = _flow(ctx)
        stage = str(flow.get("stage") or "from")

        # 指令优先：取消 / 重来 / 在途查询，任何时候说了都算
        if any(word in raw for word in _CANCEL_WORDS):
            async for piece in self._cancel(ctx, flow):
                yield piece
            return
        if any(word in raw for word in _RESTART_WORDS) or any(
            hint in raw for hint in _RESTART_HINTS
        ):
            _drop(ctx)
            flow = _flow(ctx)
            yield "好的，重新来。"
            question = "要从哪儿取件？"
            flow["prompt"] = question
            yield question
            return
        if stage == "ordered":
            if any(word in raw for word in _QUERY_WORDS):
                async for piece in self._query(ctx, flow):
                    yield piece
            else:
                yield "跑腿单还在进行中，可以说查询订单，或者说取消订单。"
            return

        # 报价已给出：这一句只可能是确认或放弃
        if stage == "quoted":
            if _yes(raw) or "下单" in raw:
                async for piece in self._create(flow):
                    yield piece
            else:
                _drop(ctx)
                yield "好的，这一单先不下。需要的话再说重新下单。"
            return

        # 候选确认阶段：用户的回答优先按"选第几个/是/不是"解释
        if stage == "confirm" and flow.get("pending"):
            async for piece in self._confirm(ctx, flow, raw):
                yield piece
            return

        phone = _PHONE.search(raw)
        if phone:
            flow["phone"] = phone.group(0)
            raw = _PHONE.sub("", raw).strip("，,。 ")

        if stage == "city" and raw:
            flow["city"] = raw.rstrip("市")
            raw = ""

        # 一句话里同时说了起终点（"从公司送到家"），或只说目的地（"送份文件到园区"）
        whole = _FROM_TO.search(raw)
        if whole and not flow.get("from_place") and not flow.get("to_place"):
            start = _FROM_NOISE.sub("", _clean(whole.group("start"))) or whole.group("start")
            flow["from_keyword"] = start
            flow["to_keyword"] = whole.group("end")
            raw = ""
        else:
            sent = _SEND_TO.search(raw)
            if sent and not flow.get("from_place") and not flow.get("to_place"):
                # 只说了送到哪儿：先把目的地记下，再问他从哪儿取件
                flow["to_keyword"] = sent.group("end")
                raw = ""
            elif sent and flow.get("from_place") and not flow.get("to_place"):
                flow["to_keyword"] = sent.group("end")
                raw = ""

        if any(word in (text or "") for word in _HELP_WORDS):
            flow["mode"] = "HELP"
            flow.setdefault("note", _clean(text))

        if raw and not flow.get("from_place") and flow.get("from_keyword") is None:
            flow["from_keyword"] = raw
        elif raw and flow.get("from_place") and not flow.get("to_place"):
            if flow.get("to_keyword") is None:
                flow["to_keyword"] = raw

        for slot in ("from", "to"):
            if flow.get(f"{slot}_place") or flow.get(f"{slot}_keyword") is None:
                continue
            # 取件地址没定之前不问收件地址：用户先说了目的地也得先补起点
            if slot == "to" and not flow.get("from_place"):
                continue
            keyword = flow[f"{slot}_keyword"]
            # 关键词用完就清掉：用户改口时不能被上一次的旧地名带着走
            flow.pop(f"{slot}_keyword", None)
            async for piece in self._resolve(ctx, flow, slot, keyword):
                yield piece
            # 需要用户挑候选、或没查到要重说：这一轮到此为止
            if flow.get("stage") == "confirm" or not flow.get(f"{slot}_place"):
                return

        if not flow.get("from_place"):
            question = "要从哪儿取件？"
            flow["stage"] = "from"
            flow["prompt"] = question
            yield question
            return
        if not flow.get("to_place"):
            question = "要送到哪儿？"
            flow["stage"] = "to"
            flow["prompt"] = question
            yield question
            return

        phone = flow.get("phone") or Config.UUPT_RECEIVER_PHONE.strip()
        if not phone:
            question = "收件人手机号是多少？"
            flow["stage"] = "phone"
            flow["prompt"] = question
            yield question
            return
        flow["phone"] = phone

        async for piece in self._quote(ctx, flow):
            yield piece

    # ------------------------------------------------------------ 地点确认
    async def _resolve(self, ctx: SkillContext, flow: dict, slot: str, keyword: str):
        """把一个地名换成确定点位；不确定就装进 pending 追问用户。"""

        label = "取件地址" if slot == "from" else "收件地址"
        keyword = _clean(keyword)
        if not keyword:
            flow["stage"] = slot
            question = f"{label}是哪儿？"
            flow["prompt"] = question
            yield question
            return

        city = _city_of(ctx, flow)
        info = geo.get(ctx.device_id) if ctx.device_id else None
        near = (info.lng, info.lat) if info and info.has_coord else None

        # 太长或带明显闲聊词的句子不是地址：直接追问，别拿去地图搜出一堆无关点位
        if len(keyword) > 22 or any(
            word in keyword for word in ("叫车", "打车", "跑腿", "为什么", "怎么", "什么")
        ):
            flow["stage"] = slot
            question = f"这句没听出{label}，请直接说地方，比如小区名加几幢。"
            flow["prompt"] = question
            yield question
            return

        if any(keyword.startswith(word) for word in _HERE_WORDS) or keyword in _HERE_WORDS:
            found = await places.reverse(info.lng, info.lat) if info and info.has_coord else None
            if found is None:
                flow["stage"] = slot
                question = "定位没拿到，请直接说地址，比如小区名加几幢。"
                flow["prompt"] = question
                yield question
                return
            candidates = [found]
        else:
            candidates = await places.search(keyword, city, near)

        if not candidates:
            flow["miss"] = int(flow.get("miss") or 0) + 1
            if flow["miss"] > MAX_ROUNDS:
                _drop(ctx)
                yield f"{keyword}一直没找到，这次先不下了。"
                return
            flow["stage"] = slot
            question = f"没查到{keyword}，能说得具体点吗，比如小区名加几幢。"
            flow["prompt"] = question
            yield question
            return

        # 楼栋号能钉死点位：直接选最接近的一个，不列候选
        if _BUILDING.search(keyword):
            index = places.pick(keyword, candidates)
            if index is not None:
                chosen = candidates[index]
                flow[f"{slot}_place"] = chosen.as_dict()
                flow["city"] = flow.get("city") or chosen.city
                flow["stage"] = "to" if slot == "from" else "phone"
                yield f"{label}是{chosen.label}。"
                return

        # 名字完全对上（"东沙湖邻里中心"）且不是一片区域：直接用，不再列候选
        exact = next((item for item in candidates if item.name == keyword), None)
        if exact is not None and not places.is_vague(keyword):
            flow[f"{slot}_place"] = exact.as_dict()
            flow["city"] = flow.get("city") or exact.city
            flow["stage"] = "to" if slot == "from" else "phone"
            yield f"{label}是{exact.label}。"
            return

        if len(candidates) == 1 and not places.is_vague(keyword):
            chosen = candidates[0]
            flow[f"{slot}_place"] = chosen.as_dict()
            flow["city"] = flow.get("city") or chosen.city
            flow["stage"] = "to" if slot == "from" else "phone"
            yield f"{label}是{chosen.label}。"
            return

        # 多个候选：列前两个，第三个也保留可点选
        top = candidates[:3]
        flow["pending"] = {
            "slot": slot,
            "candidates": [item.as_dict() for item in top],
        }
        flow["round"] = int(flow.get("round") or 0) + 1
        flow["stage"] = "confirm"
        if len(top) == 1:
            question = f"{label}是{top[0].label}，对吗？"
        else:
            spoken = "；".join(
                f"{'一二三'[position]}，{item.label}" for position, item in enumerate(top[:2])
            )
            question = f"找到两个地点：{spoken}。是哪个？"
        flow["prompt"] = question
        yield question

    async def _confirm(self, ctx: SkillContext, flow: dict, raw: str):
        pending = flow.get("pending") or {}
        candidates = [places.Place.from_dict(item) for item in pending.get("candidates") or []]
        slot = pending.get("slot") or "from"
        label = "取件地址" if slot == "from" else "收件地址"
        if not candidates:
            flow.pop("pending", None)
            flow["stage"] = slot
            return

        choice = _option(raw)
        chosen: places.Place | None = None
        if choice and choice.isdigit() and 1 <= int(choice) <= len(candidates):
            chosen = candidates[int(choice) - 1]
        elif _yes(raw) and len(candidates) == 1:
            chosen = candidates[0]
        elif raw and not _yes(raw):
            # 用户在改口：当作新的地名重新查，别把新说法当成"选第一个"
            flow["round"] = int(flow.get("round") or 0) + 1
            flow.pop("pending", None)
            if flow["round"] > MAX_ROUNDS + 1:
                _drop(ctx)
                yield "地点一直没说清，这次先不下了。"
                return
            async for piece in self._resolve(ctx, flow, slot, raw):
                yield piece
            # 改口后直接钉到了点位：接着问下一项，不再重复回读
            resolved = flow.get(f"{slot}_place")
            if resolved and flow.get("stage") != "confirm":
                chosen = places.Place.from_dict(resolved)
                async for piece in self._advance(ctx, flow, slot, chosen, echo=False):
                    yield piece
            return
        else:
            question = flow.get("prompt") or f"{label}是哪个？"
            yield question
            return

        async for piece in self._advance(ctx, flow, slot, chosen, echo=True):
            yield piece

    async def _advance(
        self, ctx: SkillContext, flow: dict, slot: str, chosen: places.Place, echo: bool
    ):
        """点位确定后的共同收尾：回读 → 问下一项 → 都齐了就去询价。"""

        label = "取件地址" if slot == "from" else "收件地址"
        flow[f"{slot}_place"] = chosen.as_dict()
        flow["city"] = flow.get("city") or chosen.city
        flow.pop("pending", None)
        flow["stage"] = "to" if slot == "from" else "phone"
        if echo:
            yield f"好的，{label}是{chosen.label}。"

        if not flow.get("to_place"):
            question = "要送到哪儿？"
            flow["stage"] = "to"
            flow["prompt"] = question
            yield question
            return
        if not flow.get("phone") and not Config.UUPT_RECEIVER_PHONE.strip():
            question = "收件人手机号是多少？"
            flow["stage"] = "phone"
            flow["prompt"] = question
            yield question
            return
        flow["phone"] = flow.get("phone") or Config.UUPT_RECEIVER_PHONE.strip()
        async for piece in self._quote(ctx, flow):
            yield piece

    # ------------------------------------------------------------ 报价与下单
    async def _quote(self, ctx: SkillContext, flow: dict):
        start = places.Place.from_dict(flow["from_place"])
        end = places.Place.from_dict(flow["to_place"])
        city = _city_of(ctx, flow) or start.city or end.city
        if not city:
            question = "你在哪个城市？"
            flow["stage"] = "city"
            flow["prompt"] = question
            yield question
            return
        flow["city"] = city
        try:
            body = await uupt.price(start.full, end.full, city, flow.get("mode") or "SEND")
        except uupt.UuptError as exc:
            logger.warning("跑腿询价失败：%s", exc)
            yield str(exc)
            return
        token = str(body.get("priceToken") or "").strip()
        price = body.get("needPayMoney", body.get("totalMoney"))
        if not token or price is None:
            yield "这次没拿到报价，稍后再试。"
            return
        flow.update(
            price_token=token,
            price=price,
            distance=body.get("distance"),
            stage="quoted",
        )
        amount = _money(price)
        span = _kilometers(body.get("distance"))
        summary = f"从{start.label}到{end.label}"
        if span:
            summary += f"，距离{span}公里"
        question = f"{summary}，大约{amount}元。确认下单吗？"
        flow["prompt"] = question
        yield question

    async def _create(self, flow: dict):
        try:
            body = await uupt.create_order(
                flow["price_token"], flow["phone"], flow.get("note") or ""
            )
        except uupt.UuptError as exc:
            logger.warning("跑腿下单失败：%s", exc)
            yield str(exc)
            return
        order_code = str(body.get("orderCode") or "").strip()
        if not order_code:
            yield "下单没有返回订单号，请稍后说查询订单确认一下。"
            return
        flow.update(stage="ordered", order_code=order_code, status="待接单")
        flow.pop("price_token", None)
        tail = order_code[-4:] if len(order_code) >= 4 else order_code
        yield f"跑腿单已经下了，订单号后四位{tail}。骑手接单后我会告诉你。"

    # ------------------------------------------------------------ 指令
    async def _cancel(self, ctx: SkillContext, flow: dict):
        if flow.get("stage") == "ordered" and flow.get("order_code"):
            try:
                body = await uupt.cancel(flow["order_code"])
            except uupt.UuptError as exc:
                logger.warning("跑腿取消失败：%s", exc)
                yield f"取消没成功：{exc}"
                return
            _drop(ctx)
            fee = _money(body.get("deductFee") or 0)
            if fee and fee != "0":
                yield f"订单已取消，扣了{fee}元。"
            else:
                yield "订单已取消。"
            return
        _drop(ctx)
        yield "好的，这次先不下了。"

    async def _query(self, ctx: SkillContext, flow: dict):
        order_code = flow.get("order_code")
        if not order_code:
            yield "现在没有正在进行的跑腿单。"
            return
        try:
            body = await uupt.detail(order_code)
        except uupt.UuptError as exc:
            yield str(exc)
            return
        status = str(body.get("statusTxt") or "").strip() or "状态未知"
        flow["status"] = status
        if _terminal(status):
            _drop(ctx)
            yield f"订单{status}，这一单已经结束了。"
            return
        span = _kilometers(body.get("distance"))
        pieces = [f"订单{status}。"]
        if span:
            pieces.append(f"距离{span}公里。")
        yield "".join(pieces)

    # ------------------------------------------------------------ 长任务契约
    def state(self, ctx: SkillContext) -> SkillState | None:
        flow = _FLOWS.get(_key(ctx))
        if not flow:
            return None
        stage = str(flow.get("stage") or "from")
        order_code = str(flow.get("order_code") or "")
        return SkillState(
            stage=stage,
            awaiting_input=True,
            prompt=str(flow.get("prompt") or ""),
            order_id=order_code,
            status=str(flow.get("status") or ""),
            watch=WatchSpec(topic="order", target=order_code)
            if stage == "ordered" and order_code
            else None,
        )

    def reset(self, ctx: SkillContext):
        _drop(ctx)

    def conversation_id(self, ctx: SkillContext) -> str:
        flow = _FLOWS.get(_key(ctx)) or {}
        if flow.get("stage") in ("ordered", "quoted"):
            return str(flow.get("order_code") or "")
        return ""

    async def events(self, conversation_id: str, device_id: str, since: int = 0):
        """轮询订单状态，状态变化时推一条事件（网关负责去重与播报节奏）。"""

        order_code = conversation_id
        last = ""
        deadline = time.monotonic() + 15 * 60
        while order_code and time.monotonic() < deadline:
            await asyncio.sleep(20)
            try:
                body = await uupt.detail(order_code)
            except uupt.UuptError:
                continue
            status = str(body.get("statusTxt") or "").strip()
            if not status or status == last:
                continue
            last = status
            yield {
                "answer": self._status_text(status),
                "status": status,
                "created_at": int(time.time()),
            }
            if _terminal(status):
                return

    def _status_text(self, status: str) -> str:
        if "待接单" in status or "待派单" in status:
            return "正在等待骑手接单。"
        if "接单" in status:
            return "骑手已经接单，正在赶过去。"
        if "取件" in status or "取货" in status:
            return "骑手已经取到件，正在配送。"
        if "配送" in status or "途中" in status:
            return "骑手正在配送路上。"
        if "完成" in status:
            return "这一单已经送达，订单完成。"
        if "取消" in status or "关闭" in status:
            return "这一单已经取消了。"
        return f"订单{status}。"

    def alive(self, state: dict) -> bool:
        if not state.get("order_id"):
            return False
        status = str(state.get("status") or "")
        return not (status and _terminal(status))

    def event_text(self, event: dict) -> str:
        return str(event.get("answer") or "").strip()

    def event_terminal(self, event: dict) -> bool:
        return _terminal(str(event.get("status") or event.get("answer") or ""))

    def notice(self, kind: str) -> str:
        return {
            "wait_screen": "正在等候骑手接单，请稍候…",
            "order_ended": "这一单已经结束了，我先不盯着了。",
            "watch_timeout": "订单还没结束，这单我先不盯着了，可以说查询订单继续查看。",
            "no_driver": "骑手还没接单，要继续等吗？",
        }.get(kind, "")
