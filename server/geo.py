"""把 CAT1 基站信息换算成城市/坐标，供起点预填使用。

固件在 websocket hello 里带上了 ML307 的板级信息（cereg 的 tac/ci、csq、imei），
这里调高德「智能硬件定位」接口换成经纬度：
    https://apilocate.amap.com/position
该接口需要在高德控制台给 Key 开通"智能硬件定位"服务，否则返回
INSUFFICIENT_PRIVILEGES(10012)。

设备公网 IP 定位默认关闭：实测 4G 出口 IP 在合肥，设备却在苏州，会把城市预填错。
定位结果只用于"预填城市"和"问一句是不是从这出发"，绝不直接当成具体上车点。
"""

import logging
import time
from dataclasses import dataclass, field

import httpx

from config import Config

logger = logging.getLogger(__name__)

# 设备位置缓存多久（秒）。设备重连一次 hello 就会刷新
LOCATION_TTL_SECONDS = 30 * 60
# Windows 系统代理会劫持请求，这里强制直连
_client = httpx.AsyncClient(timeout=6.0, trust_env=False)


@dataclass
class GeoInfo:
    city: str = ""
    lng: float = 0.0
    lat: float = 0.0
    # 只有基站定位成功才带坐标；IP 定位只给城市，不能当起点坐标用
    has_coord: bool = False
    source: str = ""
    at: float = field(default=0.0)

    @property
    def coord(self) -> str:
        if not self.has_coord:
            return ""
        return f"{self.lng:.6f},{self.lat:.6f}"


_DEVICE_GEO: dict[str, GeoInfo] = {}


def get(device_id: str) -> GeoInfo | None:
    info = _DEVICE_GEO.get(device_id)
    if info is None:
        return None
    if time.monotonic() - info.at > LOCATION_TTL_SECONDS:
        return None
    return info


def _result_of(data: dict) -> dict:
    """高德返回的 result 可能是对象也可能是数组，统一取第一个有效结果。"""

    result = data.get("result")
    if isinstance(result, list):
        for item in result:
            if isinstance(item, dict):
                return item
        return {}
    return result if isinstance(result, dict) else {}


def _parse_pair(location: str) -> tuple[float, float] | None:
    try:
        lng_text, lat_text = str(location).split(",")[:2]
        lng, lat = float(lng_text), float(lat_text)
    except (ValueError, TypeError):
        return None
    if lng == 0 and lat == 0:
        return None
    return lng, lat


def _signal_dbm(csq: object) -> int:
    """CSQ(0~31) 换成 bts 需要的 dBm：正信号强度 * 2 - 113。"""

    try:
        value = int(csq)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -75
    if value < 0:
        return -75
    return max(-113, min(-51, value * 2 - 113))


def _bts_of(board: dict) -> str:
    cereg = board.get("cereg") or {}
    tac = str(cereg.get("tac") or "").strip()
    ci = str(cereg.get("ci") or "").strip()
    if not tac or not ci:
        return ""
    # 中国移动 mnc=0（ML307 是中移模组），联通才是 1
    mnc = "1" if "UNICOM" in str(board.get("carrier") or "").upper() else "0"
    return f"460,{mnc},{tac},{ci},{_signal_dbm(board.get('csq'))}"


async def _city_of(lng: float, lat: float) -> str:
    """用高德逆地理把坐标换成城市（模组 LBS 只给经纬度，没有城市）。"""

    key = Config.AMAP_KEY
    if not key:
        return ""
    params = {"key": key, "location": f"{lng:.6f},{lat:.6f}", "extensions": "base"}
    try:
        response = await _client.get(
            "https://restapi.amap.com/v3/geocode/regeo", params=params
        )
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError):
        return ""
    component = ((data.get("regeocode") or {}).get("addressComponent") or {})
    city = component.get("city")
    if isinstance(city, list) or not city:
        city = component.get("province")
    return str(city or "").strip()


async def _locate_by_lbs(board: dict) -> GeoInfo | None:
    """优先用模组自带的 AT+MLBSLOC 结果（method=40 走中移 OneOs，免 key）。"""

    lbs = board.get("lbs") or {}
    try:
        lng = float(lbs.get("lng"))
        lat = float(lbs.get("lat"))
    except (TypeError, ValueError):
        return None
    if lng == 0 and lat == 0:
        return None
    return GeoInfo(lng=lng, lat=lat, has_coord=True, source="模组 LBS")


async def _locate_by_cell(board: dict) -> GeoInfo | None:
    key = Config.AMAP_KEY
    bts = _bts_of(board)
    if not key or not bts:
        return None
    params = {
        "key": key,
        "accesstype": "0",  # 0 = 移动网络，1 = WiFi
        "cdma": "0",
        "network": "LTE",
        "bts": bts,
        "output": "JSON",
    }
    imei = str(board.get("imei") or "").strip()
    if imei:
        params["imei"] = imei
    try:
        response = await _client.get(
            "https://apilocate.amap.com/position", params=params
        )
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("基站定位请求失败：%s", exc)
        return None
    if str(data.get("status")) != "1":
        logger.warning(
            "基站定位未取到结果：%s(%s)", data.get("info"), data.get("infocode")
        )
        return None
    result = _result_of(data)
    pair = _parse_pair(result.get("location"))
    if pair is None:
        logger.info("基站定位结果没有坐标：%s", str(result)[:120])
        return None
    lng, lat = pair
    city = str(result.get("city") or result.get("province") or "").strip()
    return GeoInfo(
        city=city,
        lng=lng,
        lat=lat,
        has_coord=True,
        source=f"CAT1 基站（精度 {result.get('radius') or '?'} 米）",
    )


def _is_private(ip: str) -> bool:
    return (
        not ip
        or ip.startswith("127.")
        or ip.startswith("10.")
        or ip.startswith("192.168.")
        or ip.startswith("172.16.")
        or ip in ("::1", "localhost")
    )


async def _locate_by_ip(ip: str) -> GeoInfo | None:
    """兜底：设备公网 IP 归属地。只给城市，坐标为 0，不能当起点。

    默认关闭（GEO_ALLOW_IP=1 才启用）：4G 出口 IP 常和实际所在地跨省，
    实测设备在苏州、出口 IP 却落在合肥，预填错了比不填更糟。
    """

    if not Config.GEO_ALLOW_IP or _is_private(ip):
        return None
    try:
        response = await _client.get(
            f"http://ip-api.com/json/{ip}",
            params={"lang": "zh-CN", "fields": "status,lat,lon,city"},
        )
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.info("IP 定位失败：%s", exc)
        return None
    if data.get("status") != "success":
        return None
    return GeoInfo(
        city=str(data.get("city") or "").strip(),
        source="IP 定位（仅城市，可信度低）",
    )


async def resolve(device_id: str, board: dict | None, client_ip: str = "") -> GeoInfo | None:
    """设备连上来时算一次位置，结果按 device_id 缓存。"""

    if not device_id:
        return None
    info = await _locate_by_lbs(board or {})
    if info is None:
        info = await _locate_by_cell(board or {})
    if info is None:
        info = await _locate_by_ip(client_ip)
    if info is None:
        # 这次没定位成功（模组 LBS 返回 stat=-1、基站接口又没权限）：
        # 沿用该设备上次成功的位置，别让起点预填凭空消失。
        cached = get(device_id)
        if cached is not None:
            logger.info(
                "本次定位失败，沿用上次位置：%s（来源 %s）", cached.city or "未知", cached.source
            )
            return cached
        return None
    if not info.city:
        info.city = await _city_of(info.lng, info.lat)
    info.at = time.monotonic()
    _DEVICE_GEO[device_id] = info
    logger.info(
        "设备定位：%s（%s，来源 %s）",
        info.city or "未知城市",
        info.coord or "无坐标",
        info.source,
    )
    return info
