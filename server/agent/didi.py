"""滴滴打车智能体客户端：对接 Dify 风格 /v1/chat-messages 接口。"""

import json
import logging
import re
from urllib.parse import urlsplit

import httpx

from capabilities import geo
from config import Config

logger = logging.getLogger(__name__)

# 智能体的 answer 里混着终端用的流程日志（[1/7] 起点：…、- 车型：价格），
# 语音只保留可朗读的内容：车型列表要念出来，品类代码和序号要去掉。
_STAGE_PREFIX = re.compile(r"^\[\d+/\d+\]\s*")
_CATEGORY_CODE = re.compile(r"（[^）]*品类代码[^）]*）")
_COORD = re.compile(r"（\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*）")
_ITEM_LINE = re.compile(r"^\d+[.、]\s*(?P<name>[^约]+?)\s*约\s*(?P<rest>.+)$")

# trust_env=False：Windows 系统代理会劫持到 127.0.0.1 的请求
_client = httpx.AsyncClient(timeout=Config.AGENT_TIMEOUT, trust_env=False)

# 本网关的会话 -> 滴滴侧的 conversation_id，多轮对话必须原样带回
_conversations: dict[str, str] = {}
# 会话 -> 智能体最近一次返回的流程状态（stage / awaiting_input / order_id / status）
_states: dict[str, dict] = {}

FAIL_REPLY = "抱歉，叫车服务暂时不可用，请稍后再试。"
# 智能体对听不清的输入会返回 400，这属于正常对话分支，不能报成"服务不可用"
RETRY_REPLY = "抱歉，我没听清，请再说一次。"


class NotUnderstood(RuntimeError):
    """智能体没能从这句话里认出操作意图（HTTP 400）。

    这和“服务不可用”不是一回事：多半是上下文丢了或者用户在答非所问，
    网关应该结合本地流程重问上一句，而不是干巴巴播一句“抱歉我没听清”。
    """


class EstimateExpired(RuntimeError):
    """预估结果已过期（-32021）。

    不是"没听懂"：同一句话重送一次，滴滴会按当前价格重新预估。
    当成没听懂去重问上一句，会把已经确认好的起终点整段拖回起点。
    """


class AgentError(RuntimeError):
    """滴滴返回了业务错误（不是没听懂），message 可以直接播给用户。"""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


# 车型列表播报上限：7 档全念实测 126 字 / 24 秒，用户光听报价就要等半分钟，
# 真正想听的价格还被排在后半段。只念前 5 档，其余用一句提示带过。
CAR_MODELS = (
    "惊喜特价", "特惠快车", "滴滴轻享", "六座专车", "出租车", "豪华车", "快车", "专车",
)
CAR_MODEL_KEEP = 5
# 长名优先，避免"特惠快车"里的"快车"被单独匹配出来
CAR_MODEL_PATTERN = re.compile("|".join(sorted(CAR_MODELS, key=len, reverse=True)))
# 追问句常黏在最后一个车型后面（"豪华车，90 元请说你要哪种车："），
# 截断时要把这句话捡回来，否则用户听完列表不知道该干什么。
CAR_TAIL_HINTS = ("请说你要哪种车", "请问你要哪种车", "想选哪一款", "请选择")


def _trim_models(line: str) -> str:
    """车型报价只保留前几档，避免一次播报二十多秒。

    判据是"车型名超过上限且有价格"，不再找"车型"这两个字：整行式报价
    （"惊喜特价，10 元 特惠快车，15 元…"）里根本没有"车型"，旧门禁会让它整段念完。
    """

    hits = list(CAR_MODEL_PATTERN.finditer(line))
    if len(hits) <= CAR_MODEL_KEEP or "元" not in line:
        return line
    cut = hits[CAR_MODEL_KEEP].start()
    kept = line[:cut].rstrip("，,、 ")
    dropped = line[cut:]
    # 追问句常黏在最后一档后面，截断时把它单独捡回来，否则用户听完不知道该干什么
    hint = ""
    for word in CAR_TAIL_HINTS:
        pos = dropped.find(word)
        if pos >= 0:
            hint = dropped[pos:]
            break
    trimmed = f"{kept}\n{hint}" if hint else kept
    logger.info("报价共 %d 档车型，只播前 %d 档：%s", len(hits), CAR_MODEL_KEEP, kept)
    return trimmed


def _trim_model_lines(lines: list[str]) -> list[str]:
    """车型一档一行的格式（"1. 特惠快车 约 18 元"）按行裁剪。"""
    picked = [i for i, line in enumerate(lines) if any(line.startswith(n) for n in CAR_MODELS)]
    if len(picked) <= CAR_MODEL_KEEP:
        return lines
    keep = set(picked[:CAR_MODEL_KEEP])
    # 超出上限的档位直接丢掉，不再补"其他车型可以说车型名。"：
    # 原文本来就带"您选哪种车？"，两句意思重复，白白多念一秒半。
    out: list[str] = []
    for i, line in enumerate(lines):
        if i in picked and i not in keep:
            continue
        out.append(line)
    logger.info("报价共 %d 档车型（每档一行），只播前 %d 档", len(picked), CAR_MODEL_KEEP)
    return out


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if Config.AGENT_TOKEN:
        headers["Authorization"] = f"Bearer {Config.AGENT_TOKEN}"
    return headers


def _inputs(device_id: str = "") -> dict:
    inputs: dict = {
        "env": Config.AGENT_ENV,
        "auto": Config.AGENT_AUTO,
        "dry_run": Config.AGENT_DRY_RUN,
        "yes": Config.AGENT_YES,
    }
    if Config.AGENT_DEVICE_LOCATION:
        inputs["device_location"] = Config.AGENT_DEVICE_LOCATION
    else:
        # 设备端用 CAT1 基站/公网 IP 算出来的位置，用来预填起点和城市；
        # 用户只说目的地时，滴滴会问"您是从这里出发吗"，而不是从头追问
        info = geo.get(device_id)
        if info is not None:
            # 只有基站定位成功才给坐标；IP 定位只预填城市，不能当起点
            if info.coord:
                inputs["device_location"] = info.coord
            if info.city and not Config.AGENT_CITY:
                inputs["city"] = info.city
    if Config.AGENT_CITY:
        inputs["city"] = Config.AGENT_CITY
    return inputs


async def _post(
    query: str, user: str, conversation_id: str, intent_fp: str = ""
) -> dict:
    inputs = _inputs(user)
    # 带指纹只是告诉滴滴“这句我已经提前解析过”，它自己还会再校验一次
    if intent_fp:
        inputs["intent_fingerprint"] = intent_fp
    payload = {
        "query": query,
        "inputs": inputs,
        "response_mode": "blocking",
        "conversation_id": conversation_id,
        "user": user,
    }
    response = await _client.post(
        Config.AGENT_URL, json=payload, headers=_headers()
    )
    if response.status_code == 404:
        # 滴滴侧会话已过期（服务重启或超时），需要新建会话
        raise LookupError("滴滴侧会话不存在")
    response.raise_for_status()
    return response.json()


def _fuse_model_price(line: str) -> str:
    """车型和它的价格必须连在一起念，档与档之间用逗号断开。

    原来的输出是"惊喜特价，10 元 特惠快车，15 元"：名字和价格中间那一刀会让
    TTS 停顿，用户听到"惊喜特价"（停）"10 元"，分不清价格属于哪一档；
    档与档之间反而只是换行，念出来没有停顿。这里统一成
    "惊喜特价10 元，特惠快车15 元，券后约 12 元，……"。
    """

    text = (line or "").strip()
    match = CAR_MODEL_PATTERN.match(text)
    if match is None or "元" not in text:
        return line
    rest = text[match.end() :].lstrip("，,、：: ").strip()
    if not rest:
        return line
    fused = f"{match.group(0)}{rest}"
    if not fused.endswith(("，", "。", "！", "？", "；")):
        fused += "，"
    return fused


def _clean(answer: str) -> str:
    """把终端风格的 answer 转成适合朗读的文本。"""

    # 有编号行就用编号行（车型和价格已合在一起、品类代码也去掉了）；
    # 同一份报价里 "- " 列表与编号行并存时，两份都念会重复念第一档
    has_numbered = any(
        _ITEM_LINE.match(_STAGE_PREFIX.sub("", raw.strip()))
        for raw in answer.splitlines()
        if raw.strip()
    )
    lines: list[str] = []
    for raw in answer.splitlines():
        line = _STAGE_PREFIX.sub("", raw.strip())
        if not line:
            continue
        if line.startswith("- "):
            if has_numbered:
                continue
            # 改终点重新报价这条路，answer 里只有 "- " 列表、没有编号行；
            # 以前整行丢掉，结果车型和价格一个字都没念出去。剥掉前缀继续清洗。
            line = line[2:].strip()
            if not line:
                continue
        if "预估流程ID" in line:
            continue
        if "车型与预估价" in line and len(line) <= 10:
            # 小标题，念出来只会和"正在查询价格"叠在一起
            continue
        # 占位语已经单独上屏，报价紧随其后，这句不用再念一遍
        line = line.replace("，正在查询价格", "。").replace("正在查询价格", "")
        line = _COORD.sub("", line)
        line = _CATEGORY_CODE.sub("", line)
        item = _ITEM_LINE.match(line)
        if item:
            # "1. 特惠快车 约 18 元" -> "特惠快车约 18 元"（名字和价格不分开）
            lines.append(f"{item.group('name').strip()}约 {item.group('rest').strip()}")
            continue
        line = line.replace("（可输入序号、车型名称，或用任何说法描述你的偏好）", "")
        line = line.replace("请输入你的选择", "请说你要哪种车")
        if line.startswith("请选择车型"):
            continue
        lines.append(_trim_models(line))
    kept = _trim_model_lines([line for line in lines if line])
    # 裁剪时可能把"价格 + 捡回来的追问"塞进同一个元素，这里先摊平再逐行处理
    flat = [part for line in kept for part in line.splitlines() if part.strip()]
    # "您要坐哪种车？"和"您选哪种车？"是同一句追问，报价前后各出现一次，
    # 只留最后一句，别念两遍
    car_lines = [index for index, text in enumerate(flat) if "哪种车" in text]
    if len(car_lines) > 1:
        drop = set(car_lines[:-1])
        flat = [text for index, text in enumerate(flat) if index not in drop]
    return "\n".join(_fuse_model_price(line) for line in flat)


def _business_message(body: str) -> str:
    """从 400 响应里抠一句能播报的原因，别把 JSON 念给用户。"""

    try:
        payload = json.loads(body)
    except Exception:
        payload = {}
    message = str(payload.get("message") or "").strip()
    message = re.sub(r"\s*\(code=[^)]*\)", "", message).strip("。 ")
    lowered = message.lower()
    # 上游配额/限流是英文技术话术，不能直接念给用户听
    if "rate limit" in lowered or "quota" in lowered:
        return "地图服务暂时不可用，请稍后再试"
    return message or "叫车服务出错了"


async def _ask_once(text: str, user: str, session_id: str, intent_fp: str) -> dict:
    """发一次请求，把 400 按业务码分成三类抛出去。"""

    conversation_id = _conversations.get(session_id, "")
    try:
        try:
            return await _post(text, user, conversation_id, intent_fp)
        except LookupError:
            _conversations.pop(session_id, None)
            return await _post(text, user, "", intent_fp)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        body = exc.response.text[:300]
        logger.error("滴滴智能体返回 %s: %s", status, body)
        if status != 400:
            raise AgentError(FAIL_REPLY) from exc
        # 业务码分流：只有"未能识别操作意图"才是没听懂，其余的要把原因播给用户，
        # 不能一律重问上一句——预估过期重问发单，用户重复说也没用。
        if "-32021" in body or ("预估" in body and "过期" in body):
            raise EstimateExpired("预估结果已过期") from exc
        if "未能识别" in body:
            raise NotUnderstood("智能体未能识别操作意图") from exc
        raise AgentError(f"叫车服务出错：{_business_message(body)}") from exc


async def ask(text: str, device_id: str, session_id: str, intent_fp: str = "") -> str:
    """把一句话交给滴滴智能体，返回可以直接朗读的回复。"""
    if Config.AGENT_MOCK:
        logger.info("Mock 智能体收到: %s", text)
        return Config.MOCK_AGENT_REPLY

    user = device_id or "device"
    try:
        try:
            data = await _ask_once(text, user, session_id, intent_fp)
        except EstimateExpired:
            # 预估过期：同一句话再送一次，滴滴会按当前价格重新预估后再回答
            logger.info("预估结果已过期，重送一次让滴滴重新预估")
            data = await _ask_once(text, user, session_id, intent_fp)
    except EstimateExpired as exc:
        logger.error("重送后仍然报预估过期")
        raise AgentError("价格信息过期了，麻烦您再说一次发车单") from exc
    except AgentError:
        raise
    except NotUnderstood:
        # 没听懂要交给网关决定重问哪一句，不能在这里被当成调用失败吞掉
        raise
    except Exception:
        logger.exception("滴滴智能体调用失败")
        return FAIL_REPLY

    new_id = (data.get("conversation_id") or "").strip()
    if new_id:
        _conversations[session_id] = new_id

    didi = (data.get("metadata") or {}).get("didi") or {}
    _states[session_id] = didi
    logger.info(
        "滴滴智能体: 阶段=%s 待输入=%s 订单=%s 状态=%s",
        didi.get("stage"),
        didi.get("awaiting_input"),
        didi.get("order_id"),
        didi.get("status"),
    )

    answer = _clean(data.get("answer") or "")
    return answer or FAIL_REPLY


async def speculate(text: str, device_id: str, session_id: str) -> dict | None:
    """只让滴滴解析意图、不执行任何动作，返回 {"intent_fp": ..., "action": ...}。

    失败一律返回 None：提前解析只是省时间，不能影响正常链路。
    """
    if Config.AGENT_MOCK or Config.AGENT_MODE == "llm":
        return None
    conversation_id = _conversations.get(session_id, "")
    if not conversation_id:
        # 首轮还没有会话，预解析会让滴滴白建一个会话（还会丢掉订单上下文）
        return None
    inputs = _inputs()
    inputs["speculative"] = True
    payload = {
        "query": text,
        "inputs": inputs,
        "response_mode": "blocking",
        "conversation_id": conversation_id,
        "user": device_id or "device",
    }
    try:
        response = await _client.post(Config.AGENT_URL, json=payload, headers=_headers())
        response.raise_for_status()
        data = response.json()
    except Exception:
        logger.info("提前解析请求失败：%s", text)
        return None
    # 刻意不更新 _states：预解析不带流程状态，写进去会把上一轮的状态冲掉
    didi = (data.get("metadata") or {}).get("didi") or {}
    fingerprint = (didi.get("intent_fp") or "").strip()
    if not fingerprint:
        return None
    return {"intent_fp": fingerprint, "action": didi.get("action")}


def conversation_id_of(session_id: str) -> str:
    """本网关会话对应的滴滴 conversation_id（订单在途时订阅事件要用）。"""
    return _conversations.get(session_id, "")


def _events_url(conversation_id: str, user: str, since: int) -> str:
    parts = urlsplit(Config.AGENT_URL)
    base = f"{parts.scheme}://{parts.netloc}"
    return (
        f"{base}/v1/conversations/{conversation_id}/events"
        f"?user={user}&since={int(since)}"
    )


async def subscribe_events(
    conversation_id: str, device_id: str, since: int = 0
):
    """订阅滴滴的订单事件流（SSE），逐条产出司机接单/到达等口语文本。

    read=None：这条连接会长期挂着，不能设读超时；连不上由调用方退避重试。
    """
    if not conversation_id:
        return
    timeout = httpx.Timeout(connect=5.0, read=None, write=10.0, pool=5.0)
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        async with client.stream(
            "GET", _events_url(conversation_id, device_id or "device", since)
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                try:
                    yield json.loads(raw)
                except ValueError:
                    continue


def last_state(session_id: str) -> dict:
    """智能体最近一次返回的流程状态；awaiting_input=False 表示这单已经走完。"""
    return _states.get(session_id) or {}


def reset(session_id: str):
    _conversations.pop(session_id, None)
    _states.pop(session_id, None)


def awaiting_input(session_id: str) -> bool:
    """上一轮是否停在追问状态：是的话用户这一句通常很短，可以更快收口。"""

    return bool((_states.get(session_id) or {}).get("awaiting_input"))
