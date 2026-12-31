"""天气技能：腾讯位置服务 /ws/weather/v1，和地图搜索共用同一把 key。

腾讯天气只认行政区划代码（adcode），不认城市名，所以先过 /ws/district/v1/search
把"苏州"换成 320500。两件事都吃同一个 WebService key，key 开了签名校验，
所以每次请求都要按参数名升序拼串算 sig（和 tencent_places.py 同一套规则）。

城市来源按顺序取：这句话里说的城市 → 设备定位城市 → 配置里的固定城市。
未配置 key 时一个请求都不发，直接播一句"天气服务还没配置"。
"""

import hashlib
import logging
import re

import httpx

from capabilities import geo
from config import Config

from .base import SkillContext

logger = logging.getLogger(__name__)

_BASE = "https://apis.map.qq.com"
_WEATHER_PATH = "/ws/weather/v1"
_DISTRICT_PATH = "/ws/district/v1/search"

# 国内接口，但仍强制直连：Windows 系统代理会劫持请求
_client = httpx.AsyncClient(timeout=3.0, trust_env=False)

# "今天天气""外面气温"里的时间/方位/口头词不是城市名，拼出城市后再剔一遍
_NOT_CITY = (
    "今天", "明天", "后天", "现在", "当前", "外面", "这里", "那里", "当地",
    "这边", "那边", "请问", "帮我", "查一下", "看看", "一下", "怎么样", "多少度",
)
_CITY_TEXT = re.compile(
    r"([\u4e00-\u9fa5]{2,6})(?:今天|明天|后天|现在)?(?:的)?"
    r"(?:天气|气温|下雨|冷不冷|热不热)"
)

# 天气现象里带这些字就是要下雨/下雪，提醒带伞
_WET_WORDS = ("雨", "雪")

# 城市名 → adcode，省一次行政区查询；同城多轮对话也一样
_ADCODE_CACHE: dict[str, tuple[str, str]] = {}


def _key() -> str:
    return Config.TENCENT_LBS_KEY.strip()


def _sig(path: str, params: dict, sk: str) -> str:
    raw = "&".join(f"{key}={params[key]}" for key in sorted(params))
    return hashlib.md5(f"{path}?{raw}{sk}".encode("utf-8")).hexdigest()


async def _call(path: str, params: dict) -> dict:
    """发一次腾讯 WebService 请求；失败返回空字典。"""

    key = _key()
    if not key:
        return {}
    ordered = {param: value for param, value in params.items()}
    ordered["key"] = key
    ordered = {name: ordered[name] for name in sorted(ordered)}
    sk = Config.TENCENT_LBS_SK.strip()
    if sk:
        ordered["sig"] = _sig(path, ordered, sk)
    try:
        response = await _client.get(_BASE + path, params=ordered)
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.warning("腾讯天气请求失败：%s（%s）", path, exc)
        return {}
    if not isinstance(data, dict) or data.get("status") != 0:
        logger.warning(
            "腾讯天气返回异常：%s status=%s %s",
            path,
            (data or {}).get("status"),
            (data or {}).get("message"),
        )
        return {}
    return data


def _city_in_text(text: str) -> str:
    """从"苏州天气怎么样"里取出"苏州"；取不到返回空串。"""

    match = _CITY_TEXT.search((text or "").replace(" ", ""))
    if not match:
        return ""
    name = match.group(1)
    for word in _NOT_CITY:
        name = name.replace(word, "")
    # "苏州会下雨吗"里的"会不会""要"是语气词，不是地名的一部分
    trimmed = True
    while trimmed:
        trimmed = False
        for tail in ("会不会", "会", "要", "有", "的"):
            if name.endswith(tail) and len(name) - len(tail) >= 2:
                name = name[: -len(tail)]
                trimmed = True
    return name if len(name) >= 2 else ""


async def _adcode_of(city: str) -> tuple[str, str]:
    """城市名换 (adcode, 规范地名)；查不到返回空串。"""

    name = city.rstrip("市").strip()
    if not name:
        return "", ""
    cached = _ADCODE_CACHE.get(name)
    if cached:
        return cached
    data = await _call(_DISTRICT_PATH, {"keyword": name})
    groups = data.get("result") or []
    for group in groups:
        for entry in group or []:
            adcode = str(entry.get("id") or "").strip()
            # level 1/2 才是省/市，再往下是区县和开发区，天气接口只吃到市级
            if adcode and int(entry.get("level") or 9) <= 2:
                fullname = str(entry.get("fullname") or entry.get("name") or name)
                _ADCODE_CACHE[name] = (adcode, fullname.rstrip("市"))
                return _ADCODE_CACHE[name]
    return "", ""


async def _resolve(text: str, ctx: SkillContext) -> tuple[str, str]:
    """返回 (播报用的地名, adcode)；地名取到但代码查不到时返回 (地名, "")。"""

    city = _city_in_text(text)
    if city:
        adcode, name = await _adcode_of(city)
        return name or city, adcode
    info = geo.get(ctx.device_id) if ctx.device_id else None
    city = (info.city if info else "") or Config.AGENT_CITY
    if city:
        adcode, name = await _adcode_of(city)
        return name or city, adcode
    return "", ""


def _day_offset(text: str) -> int:
    if "后天" in text:
        return 2
    if "明天" in text:
        return 1
    return 0


def _hint(desc: str, temp: int) -> str:
    if any(word in desc for word in _WET_WORDS):
        return "记得带伞。"
    if temp >= 30:
        return "有点热，注意防晒。"
    if temp <= 5:
        return "挺冷的，多穿点。"
    return "出门不用带伞。"


async def _now(adcode: str) -> dict:
    data = await _call(_WEATHER_PATH, {"adcode": adcode, "type": "now"})
    realtime = (data.get("result") or {}).get("realtime") or []
    entry = realtime[0] if realtime else {}
    infos = entry.get("infos") or {}
    return infos if isinstance(infos, dict) else {}


async def _future(adcode: str, offset: int) -> dict:
    data = await _call(_WEATHER_PATH, {"adcode": adcode, "type": "future"})
    forecast = (data.get("result") or {}).get("forecast") or []
    infos = (forecast[0] if forecast else {}).get("infos") or []
    if len(infos) <= offset:
        return {}
    entry = infos[offset]
    return entry if isinstance(entry, dict) else {}


class WeatherSkill:
    name = "weather"
    label = "天气"
    description = "查天气、气温、要不要带伞：某个城市现在冷不冷、下不下雨"
    triggers = ("天气", "气温", "下雨", "带伞", "冷不冷", "热不热")
    # 一问一答，没有"接着上一句说"的接续词
    follow_up_hints = ()

    async def reply(self, text: str, ctx: SkillContext, intent_fp: str = ""):
        if not _key():
            yield "天气服务还没配置，暂时查不了。"
            return
        name, adcode = await _resolve(text, ctx)
        if not name:
            yield "请告诉我城市，比如苏州。"
            return
        if not adcode:
            yield "天气暂时查不到，稍后再试。"
            return
        offset = _day_offset(text)
        if offset:
            entry = await _future(adcode, offset)
            day = entry.get("day") or {}
            night = entry.get("night") or {}
            desc = str(day.get("weather") or "").strip()
            try:
                high = int(day.get("temperature"))
                low = int(night.get("temperature"))
            except (TypeError, ValueError):
                high = low = None
            if not desc or high is None or low is None:
                yield "天气暂时查不到，稍后再试。"
                return
            when = "后天" if offset == 2 else "明天"
            yield f"{name}{when}{desc}，{low}到{high}度。"
            yield _hint(desc, high)
            return
        infos = await _now(adcode)
        desc = str(infos.get("weather") or "").strip()
        try:
            temp: int | None = int(infos.get("temperature"))
        except (TypeError, ValueError):
            temp = None
        if not desc or temp is None:
            yield "天气暂时查不到，稍后再试。"
            return
        yield f"{name}现在{desc}，{temp}度。"
        yield _hint(desc, temp)

    def state(self, ctx: SkillContext):
        # 一问一答：不留跨轮状态，免得网关把会话挂在"等输入"上
        return None

    def reset(self, ctx: SkillContext):
        # 本技能没有缓存，这里什么都不用清
        return None
