"""天气技能：查某个城市此刻的天气，再补一句穿衣带伞的提示。

和风天气（QWeather）的 /v7/weather/now 只认 LocationID 或"经度,纬度"，
所以说了城市名的要先过 /v2/city/lookup 换成 id。设备自己不带定位时，
location 的来源按顺序取：这句话里说的城市 → 配置里的固定坐标 → 配置里的城市。
没配 QWEATHER_KEY 时一个请求都不发，直接播一句"天气服务还没配置"。
"""

import logging
import re

import httpx

from config import Config

from .base import SkillContext

logger = logging.getLogger(__name__)

# 国内接口，但仍强制直连：Windows 系统代理会劫持请求
_client = httpx.AsyncClient(timeout=3.0, trust_env=False)

# 配置里没写域名时用的官方地址
_DEFAULT_BASE = "https://devapi.qweather.com"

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


def _base() -> str:
    return (Config.QWEATHER_API_BASE or _DEFAULT_BASE).rstrip("/")


def _city_in_text(text: str) -> str:
    """从"苏州天气怎么样"里取出"苏州"；取不到返回空串。"""

    match = _CITY_TEXT.search((text or "").replace(" ", ""))
    if not match:
        return ""
    name = match.group(1)
    for word in _NOT_CITY:
        name = name.replace(word, "")
    return name if len(name) >= 2 else ""


async def _city_id(city: str) -> str:
    """城市名换和风的 LocationID；查不到返回空串。"""

    try:
        response = await _client.get(
            f"{_base()}/v2/city/lookup",
            params={"location": city, "key": Config.QWEATHER_KEY, "number": 1},
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.warning("和风城市查询失败：%s（%s）", city, exc)
        return ""
    locations = data.get("location") if isinstance(data, dict) else None
    if not locations:
        return ""
    return str(locations[0].get("id") or "").strip()


async def _resolve(text: str) -> tuple[str, str]:
    """返回 (播报用的地名, 接口用的 location)。

    地名取到了但换不到 location（城市查不到、接口挂了），返回 (地名, "")，
    由调用方播"查不到"而不是再问一遍城市。
    """

    city = _city_in_text(text)
    if city:
        return city, await _city_id(city)
    coord = Config.AGENT_DEVICE_LOCATION.strip()
    if coord:
        # 配置里的固定坐标，和风直接吃"经度,纬度"，不用再查城市
        return Config.AGENT_CITY.strip() or "你这边", coord
    city = Config.AGENT_CITY.strip()
    if city:
        return city, await _city_id(city)
    return "", ""


async def _now(location: str) -> dict:
    """当前天气；失败返回空字典。"""

    try:
        response = await _client.get(
            f"{_base()}/v7/weather/now",
            params={"location": location, "key": Config.QWEATHER_KEY},
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.warning("和风天气查询失败：%s（%s）", location, exc)
        return {}
    if not isinstance(data, dict):
        return {}
    now = data.get("now")
    return now if isinstance(now, dict) else {}


def _hint(desc: str, temp: int) -> str:
    if any(word in desc for word in _WET_WORDS):
        return "记得带伞。"
    if temp >= 30:
        return "有点热，注意防晒。"
    if temp <= 5:
        return "挺冷的，多穿点。"
    return "出门不用带伞。"


class WeatherSkill:
    name = "weather"
    label = "天气"
    description = "查天气、气温、要不要带伞：某个城市现在冷不冷、下不下雨"
    triggers = ("天气", "气温", "下雨", "带伞", "冷不冷", "热不热")
    # 一问一答，没有"接着上一句说"的接续词
    follow_up_hints = ()

    async def reply(self, text: str, ctx: SkillContext, intent_fp: str = ""):
        if not Config.QWEATHER_KEY:
            yield "天气服务还没配置，暂时查不了。"
            return
        name, location = await _resolve(text)
        if not name:
            yield "请告诉我城市，比如苏州。"
            return
        if not location:
            yield "天气暂时查不到，稍后再试。"
            return
        now = await _now(location)
        desc = str(now.get("text") or "").strip()
        try:
            temp: int | None = int(now.get("temp"))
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
