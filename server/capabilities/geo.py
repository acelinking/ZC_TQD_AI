"""把设备上报的定位信息换成城市/坐标，供起点预填使用。

按精度依次尝试：
1. 腾讯「智能硬件定位」：hello 里的 wifi_scan（周边 AP 的 BSSID+RSSI），
   精度几十米，比基站准一个数量级；AP 少于 3 个时不值得试；
2. 模组 LBS：4G 模式下 ML307 注册到网络后，hello 里的 lbs 字段（经纬度），
   基站定位误差通常 400 米左右，作为 WiFi 定不出来时的兜底；
3. 公网 IP：只给城市，不取坐标，不能当起点。

高德的服务一律不调用（智能硬件定位和逆地理都没开通）。有坐标时城市可能为空，
起点候选交给滴滴自己的 tools 反查——它给出的位置列表就是发单可用的点位。
"""

import hashlib
import json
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


async def _locate_by_lbs(board: dict) -> GeoInfo | None:
    """只认模组自带的 AT+MLBSLOC 结果（method=40 走中移 OneOs，免 key）。"""

    lbs = board.get("lbs") or {}
    try:
        lng = float(lbs.get("lng"))
        lat = float(lbs.get("lat"))
    except (TypeError, ValueError):
        return None
    if lng == 0 and lat == 0:
        return None
    return GeoInfo(lng=lng, lat=lat, has_coord=True, source="模组 LBS")


def _tencent_sig(path: str, params: dict, sk: str) -> str:
    """腾讯 WebService POST 签名：md5(路径 + "?" + 按字段名升序的 body + SK)。

    规则来自官方「签名校验方法」：一级字段名按 a-z 排序，拼成 k=v&k=v，
    值用未编码的原始数据（数组/对象按紧凑 JSON 文本），最后拼 SK 做 md5。
    签名只放 URL 的 sig 参数，body 还是原样的 JSON。
    """

    parts = []
    for name in sorted(params):
        value = params[name]
        if isinstance(value, (list, dict)):
            text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        else:
            text = str(value)
        parts.append(f"{name}={text}")
    raw = f"{path}?{'&'.join(parts)}{sk}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _wifi_infos(board: dict) -> list[dict]:
    """把 hello 里的 wifi_scan 转成腾讯接口要的 [{"mac","rssi"}]。"""

    infos: list[dict] = []
    for item in (board.get("wifi_scan") or [])[:20]:
        mac = str(item.get("mac") or "").replace(":", "").replace("-", "").strip().lower()
        if len(mac) != 12:
            continue
        try:
            rssi = int(item.get("rssi"))
        except (TypeError, ValueError):
            continue
        infos.append({"mac": mac, "rssi": rssi})
    return infos


async def _locate_by_wifi(
    device_id: str, board: dict, infos: list[dict] | None = None
) -> GeoInfo | None:
    """腾讯位置服务「智能硬件定位」：周边 AP 的 BSSID+信号强度换坐标。

    单个 AP 定不了位，至少要几个（手机热点在家也够用）。4G 模式下模组没扫
    周边 AP 时这里返回 None，由调用方回退到基站定位。
    """

    key = Config.TENCENT_LBS_KEY
    wifi = _wifi_infos(board) if infos is None else infos
    if not key or not wifi:
        return None
    infos = wifi
    # 不要传 get_poi=1：它会额外查周边 POI，实测在这个 key 上直接返回
    # 121「每日调用量已达到上限」，把整个定位请求也一起判失败。
    # 地址和候选上车点本来就由滴滴的 tools 反查，这里只要坐标。
    body = {"key": key, "device_id": device_id, "wifiinfo": infos}
    url = "https://apis.map.qq.com/ws/location/v1/network"
    sk = Config.TENCENT_LBS_SK
    if sk:
        # key 开了签名校验：sig 只放 URL，body 保持原样
        url += "?sig=" + _tencent_sig("/ws/location/v1/network", body, sk)
    try:
        response = await _client.post(url, json=body)
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("腾讯 WiFi 定位请求失败：%s", exc)
        return None
    raw_status = data.get("status")
    status = -1 if raw_status is None else int(raw_status)
    if status != 0:
        hint = ""
        if status == 121:
            hint = (
                "；key 当日额度已用尽或为 0（个人开发者「智能硬件定位」默认 0 次/天，"
                "需企业认证/技术公益额度或在控制台→配额管理分配）"
            )
        elif status in (110, 111):
            hint = "；签名或来源校验未通过，检查 TENCENT_LBS_KEY / TENCENT_LBS_SecretKey"
        elif status == 347:
            hint = "；周边 AP 不在腾讯指纹库里，换个位置或等更多热点"
        elif status == 375:
            hint = "；请求过频，稍后再试"
        logger.warning(
            "腾讯 WiFi 定位未取到结果：%s(%s)%s", data.get("message"), status, hint
        )
        return None
    result = data.get("result") or {}
    location = result.get("location") or {}
    try:
        lng = float(location.get("longitude"))
        lat = float(location.get("latitude"))
    except (TypeError, ValueError):
        return None
    if lng == 0 and lat == 0:
        return None
    ad = result.get("ad_info") or {}
    return GeoInfo(
        city=str(ad.get("city") or ad.get("province") or "").strip(),
        lng=lng,
        lat=lat,
        has_coord=True,
        source=f"腾讯 WiFi 定位（精度 {location.get('accuracy') or '?'} 米）",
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


async def _locate_by_ip(ip: str, force: bool = False) -> GeoInfo | None:
    """兜底：设备公网 IP 归属地。只给城市，坐标为 0，不能当起点。

    默认关闭（GEO_ALLOW_IP=1 才启用）：4G 出口 IP 常和实际所在地跨省，
    实测设备在苏州、出口 IP 却落在合肥，预填错了比不填更糟。
    force=True 用于"模组没注册、设备在走 Wi-Fi"的场景：这时 IP 来自家里的
    宽带，和实际城市一致，用它兜个城市比让滴滴反问"在哪个城市"好。
    """

    if not (force or Config.GEO_ALLOW_IP) or _is_private(ip):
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


# WiFi 定位至少要有这么多个 AP 才值得试：一两个热点基本定不出位置
WIFI_MIN_APS = 3


async def resolve(device_id: str, board: dict | None, client_ip: str = "") -> GeoInfo | None:
    """设备连上来时算一次位置，结果按 device_id 缓存。"""

    if not device_id:
        return None
    board = board or {}
    wifi_infos = _wifi_infos(board)
    info: GeoInfo | None = None
    # WiFi 定位精度几十米，基站 400 米：AP 够多就先走 WiFi，定不出来再回退基站
    if len(wifi_infos) >= WIFI_MIN_APS:
        info = await _locate_by_wifi(device_id, board, wifi_infos)
        if info is None:
            logger.info(
                "WiFi 定位没结果（周边 %d 个 AP），回退基站定位", len(wifi_infos)
            )
    if info is None:
        info = await _locate_by_lbs(board)
    if info is None:
        # 模组没注册（cereg 里没有 tac/ci）通常是设备在走 Wi-Fi：4G 出口 IP
        # 跨省那套误判不成立，家里的宽带 IP 和实际城市一致，用它兜个城市，
        # 免得滴滴连"在哪个城市"都要反问一遍。
        info = await _locate_by_ip(client_ip, force=not _bts_of(board or {}))
    if info is None:
        # 这次没定位成功：沿用该设备上次成功的位置，别让起点预填凭空消失。
        cached = get(device_id)
        if cached is not None:
            logger.info(
                "本次定位失败，沿用上次位置：%s（来源 %s）", cached.city or "未知", cached.source
            )
            return cached
        # 定位来源全没结果时要说清楚缺什么，否则日志里只有"没找到起点所在的城市"
        logger.warning(
            "设备定位失败：lbs=%s wifi 列表=%d 个 cereg=%s ip 定位=%s",
            bool((board or {}).get("lbs")),
            len((board or {}).get("wifi_scan") or []),
            bool((board or {}).get("cereg")),
            "开启" if Config.GEO_ALLOW_IP else "仅 Wi-Fi 模式兜底",
        )
        return None
    info.at = time.monotonic()
    _DEVICE_GEO[device_id] = info
    logger.info(
        "设备定位：%s（%s，来源 %s）",
        info.city or "未知城市",
        info.coord or "无坐标",
        info.source,
    )
    return info
