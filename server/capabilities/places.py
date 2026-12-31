"""地点能力：把用户说的地名换成可选的具体点位，供跑腿等技能确认地址。

和打车域同一套规矩：绝不默认取地图搜索第一条，先按名称/楼栋号挑，
挑不出来就把候选念给用户选，选完再回读确认。候选只播前两个，第三个仍可点选。
"""

import logging
import re
from dataclasses import dataclass

from taxi_rules import places as rules

from . import tencent

logger = logging.getLogger(__name__)

# 播报里带上路名门牌就够了，省市区一路念下来太啰嗦。
# 只在地址末尾一段里找路名，并取最后一个匹配：避免把"苏州工业园区金鸡湖街道"
# 这种片区名当成路名。找不到就不带路名，只念地点名称。
_ROAD = re.compile(
    r"([^市省区县道街巷弄\d\s]{2,8}(?:大道|路|街|巷|弄)\d{0,5}号?)"
)


def _road_of(address: str) -> str:
    matches = list(_ROAD.finditer((address or "")[-30:]))
    return matches[-1].group(1) if matches else ""

# 这些词本身是"一片地方"，搜索结果通常是一组门/口/馆，必须让用户挑具体点位
_HUB_WORDS = (
    "火车站", "高铁站", "火车北站", "火车南站", "汽车站", "客运站", "机场",
    "医院", "商场", "广场", "大学", "公园", "景区", "小区", "大厦",
)


@dataclass
class Place:
    name: str
    address: str
    city: str = ""
    lng: float = 0.0
    lat: float = 0.0

    @property
    def label(self) -> str:
        """播报用：名称 + 路名门牌，念起来短一点，回读时也不至于一长串。"""

        address = (self.address or "").strip()
        if not address:
            return self.name
        road = _road_of(address)
        if road and road not in self.name:
            return f"{self.name}，{road}"
        if self.name and self.name in address:
            return address
        return f"{self.name}（{address}）" if self.name else address

    @property
    def full(self) -> str:
        """下单用：优先完整地址，没有地址就退回名称。"""

        return (self.address or self.name).strip()

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "address": self.address,
            "city": self.city,
            "lng": self.lng,
            "lat": self.lat,
        }

    @classmethod
    def of(cls, data: dict) -> "Place":
        location = data.get("location") or {}
        info = data.get("ad_info") or {}
        return cls(
            name=str(data.get("title") or "").strip(),
            address=str(data.get("address") or "").strip(),
            city=str(info.get("city") or "").strip(),
            lng=float(location.get("lng") or 0.0),
            lat=float(location.get("lat") or 0.0),
        )

    @classmethod
    def from_dict(cls, data: dict) -> "Place":
        return cls(
            name=str(data.get("name") or ""),
            address=str(data.get("address") or ""),
            city=str(data.get("city") or ""),
            lng=float(data.get("lng") or 0.0),
            lat=float(data.get("lat") or 0.0),
        )


def is_vague(keyword: str) -> bool:
    """只说到一片地方（小区、医院、火车站），没钉到门牌或具体点位。"""

    core = (keyword or "").strip()
    if not core:
        return True
    if rules.has_building_number(core):
        return False
    # 带门牌号（"苏站路27号"）或点位词（进站口/落客平台）已经够具体
    if any(core.endswith(word) for word in ("门", "口", "出入口", "进站口", "出站口", "落客平台")):
        return False
    if any(char.isdigit() for char in core) and core.endswith("号"):
        return False
    return any(word in core for word in _HUB_WORDS) or len(core) <= 6


def pick(text: str, candidates: list[Place]) -> int | None:
    """按楼栋号/名称从候选里挑一个；挑不出来返回 None，交给"列候选"流程。"""

    if not candidates:
        return None
    index = rules.pick_closest(text, [item.name for item in candidates])
    if index is not None:
        return index
    core = (text or "").strip().strip("。！？!?，,、 ")
    for position, item in enumerate(candidates):
        if not core:
            break
        if core == item.name or core in item.name or core == item.address:
            return position
    return None


def dedupe(items: list[Place]) -> list[Place]:
    """同名同址的候选只留一个，避免"第一个第二个"念的是同一处。"""

    seen: set[tuple[str, str]] = set()
    result: list[Place] = []
    for item in items:
        key = (item.name, item.address)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


async def search(
    keyword: str,
    city: str = "",
    near: tuple[float, float] | None = None,
    limit: int = 6,
) -> list[Place]:
    """关键词搜地点；有城市就按城市搜，否则按坐标附近搜。"""

    keyword = (keyword or "").strip()
    if not keyword:
        return []
    params: dict = {"keyword": keyword, "page_size": limit}
    if city:
        params["boundary"] = f"region({city.rstrip('市')},0)"
    elif near:
        params["boundary"] = f"nearby({near[1]:.6f},{near[0]:.6f},3000)"
    else:
        params["boundary"] = "region(全国,0)"
    data = await tencent.get("/ws/place/v1/search", params)
    items = [Place.of(entry) for entry in (data.get("data") or []) if entry.get("title")]
    return dedupe(items)


async def reverse(lng: float, lat: float) -> Place | None:
    """坐标反查地址：用户说"就我这儿"时当取件地址。"""

    if not lng or not lat:
        return None
    data = await tencent.get("/ws/geocoder/v1", {"location": f"{lat:.6f},{lng:.6f}"})
    result = data.get("result") or {}
    address = str(result.get("address") or "").strip()
    if not address:
        return None
    component = result.get("address_component") or {}
    street = str(component.get("street") or "").strip()
    number = str(component.get("street_number") or "").strip()
    name = f"{street}{number}" or address
    return Place(
        name=name,
        address=address,
        city=str(component.get("city") or "").strip(),
        lng=float(lng),
        lat=float(lat),
    )
