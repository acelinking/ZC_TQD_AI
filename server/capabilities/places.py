"""地点能力：把用户说的地名换成可选的具体点位，供跑腿等技能确认地址。

和打车域同一套规矩：绝不默认取地图搜索第一条，先按名称/楼栋号挑，
挑不出来就把候选念给用户选，选完再回读确认。候选只播前两个，第三个仍可点选。
"""

import logging
import math
import re
from dataclasses import dataclass

from taxi_rules import places as rules
from taxi_rules import place_match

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
        """播报用：名称 + 路名门牌；找不到路名就只念名称，别把省市区一路念完。"""

        address = (self.address or "").strip()
        if not self.name:
            return address
        if not address:
            return self.name
        road = _road_of(address)
        if road and road not in self.name:
            return f"{self.name}，{road}"
        return self.name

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
    """关键词搜地点；有城市就按城市搜，否则按坐标附近搜。

    这里是所有"确认地址"场景（打车、UU 跑腿、快递，以后的外卖）共用的唯一入口：
    模糊匹配只在这一处做，各技能的分支里不要再各写一遍。
    """

    keyword = (keyword or "").strip()
    if not keyword:
        return []
    items = await _search_once(keyword, city, near, limit)
    if not items:
        # 用户口述的地名很少和地图 POI 逐字一致（"橘子酒店问津路店"、
        # "白塘景苑127的山庄"）：零结果时按"归一化 → 地名主干 → 分店路名"
        # 逐级改写重搜，而不是直接把空列表丢回给技能去说"没找到"。
        for variant in place_match.search_variants(keyword):
            items = await _search_once(variant, city, near, limit)
            if items:
                logger.info("地址改写重搜：%s -> %s（%d 条）", keyword, variant, len(items))
                break
    if not items:
        return []
    # 按与用户说法的贴合度重排：同音字、楼栋写法、分店限定词都在这里算，
    # 排在最前面的才可能是用户说的那个点（原顺序是地图的相关度，不认口音）
    items.sort(
        key=lambda place: place_match.score_place(
            keyword, place.name, getattr(place, "address", "") or ""
        ),
        reverse=True,
    )
    return items


async def _search_once(
    keyword: str,
    city: str = "",
    near: tuple[float, float] | None = None,
    limit: int = 6,
) -> list[Place]:
    """单次地图检索（不做改写、不排序），供 search() 内部复用。"""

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


CONFIRM_DIRECT = 0.78
CONFIRM_ASK = 0.45


async def resolve(
    keyword: str,
    candidates: list[Place],
    constraints: str = "",
    last_question: str = "",
) -> tuple[Place | None, str]:
    """地址确认的唯一入口：够像就直接给，模糊区让 LLM 裁决，都不行返回追问话术。

    ≥0.78 直接认（同音字、楼栋写法），0.45~0.78 交给共用消歧（约 0.6 秒），
    <0.45 交给调用方按原来的方式追问。跑腿、快递、以后的技能都调这一个。
    """

    if not candidates:
        return None, ""
    scores = [
        place_match.score_place(keyword, item.name, getattr(item, "address", "") or "")
        for item in candidates
    ]
    best = max(range(len(scores)), key=lambda index: scores[index])
    if scores[best] >= CONFIRM_DIRECT:
        return candidates[best], ""
    if scores[best] < CONFIRM_ASK:
        return None, ""
    return await disambiguate(keyword, candidates, constraints, last_question)


async def disambiguate(
    keyword: str,
    candidates: list[Place],
    constraints: str = "",
    last_question: str = "",
) -> tuple[Place | None, str]:
    """候选和用户说法对不齐时，让 LLM 在候选里挑一个。

    提示词与解析都在 shared/taxi_rules/place_match，和打车链路是同一份；
    跑腿、快递、以后的技能都调这一个入口，不用在各自的分支里重写。
    返回 (选中的地点, 追问话术)：选中时追问为空；没把握时地点为 None。
    """

    if not candidates:
        return None, ""
    from .llm import complete

    try:
        raw = await complete(
            [
                {"role": "system", "content": place_match.CHOOSE_PLACE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": place_match.choice_payload(
                        keyword, candidates, constraints, last_question
                    ),
                },
            ]
        )
    except Exception:
        logger.warning("LLM 地址消歧调用失败，退回候选列表", exc_info=True)
        return None, ""
    index, ask = place_match.parse_choice(
        place_match.parse_json_reply(raw), len(candidates)
    )
    if index is None:
        if ask:
            logger.info("地址消歧需要追问：%s", ask)
        return None, ask
    logger.info(
        "地址消歧选中：%s -> %s", keyword, getattr(candidates[index - 1], "label", "")
    )
    return candidates[index - 1], ""


async def reverse(lng: float, lat: float) -> Place | None:
    """坐标反查地址：用户说"就我这儿"时当取件地址。"""

    if not lng or not lat:
        return None
    data = await tencent.get("/ws/geocoder/v1", {"location": f"{lat:.6f},{lng:.6f}"})
    result = data.get("result") or {}
    return _place_of(result, lng, lat)


def _place_of(result: dict, lng: float, lat: float) -> Place | None:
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


# 点位名称越"钉得住"越该当选：楼栋号 > 门/出入口 > 小区/大厦这类面状名
_DETAIL_SUFFIX = (
    "号楼", "号院", "幢", "栋", "单元", "室", "户",
    "出入口", "进站口", "出站口", "大门", "南门", "北门", "东门", "西门",
    "门", "口", "停车场", "上车点", "落客平台",
)
_AREA_WORDS = ("小区", "广场", "大厦", "中心", "花园", "苑", "家园", "公寓", "里", "城")


def _specific(name: str) -> int:
    """具体度打分：能不能直接指到一栋楼、一个门。"""

    name = name or ""
    score = 0
    if rules.has_building_number(name):
        score += 3
    if any(name.endswith(word) or word in name for word in _DETAIL_SUFFIX):
        score += 2
    if any(word in name for word in _AREA_WORDS):
        score += 1
    return score


def _meters(lng: float, lat: float, other_lng: float, other_lat: float) -> float:
    """两点距离（米），够排序用，不做大地测量级别的精度。"""

    if not other_lng or not other_lat:
        return 9999.0
    radius = 6371000.0
    phi1, phi2 = math.radians(lat), math.radians(other_lat)
    d_phi = phi2 - phi1
    d_lambda = math.radians(other_lng - lng)
    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    return 2 * radius * math.asin(min(1.0, math.sqrt(a)))


async def precise(
    lng: float, lat: float, city: str = "", radius: float = 300.0
) -> list[Place]:
    """把设备坐标换成"越具体越好"的点位：楼栋/门/出入口优先，其次是小区名。

    跑腿和打车不一样：取件地址要能直接指到一栋楼或一个门，光有"白塘路"这条街
    骑手到了还得再打电话问。所以这里先用逆地理拿到街道与周边地标名，再用地标名
    做一次就近搜索，按「具体度 × 距离」排序，把最像"这栋楼这个门"的排前面。
    """

    if not lng or not lat:
        return []
    data = await tencent.get("/ws/geocoder/v1", {"location": f"{lat:.6f},{lng:.6f}"})
    result = data.get("result") or {}
    base = _place_of(result, lng, lat)
    items: list[Place] = [base] if base else []

    reference = result.get("address_reference") or {}
    component = result.get("address_component") or {}
    keywords: list[str] = []
    for key in ("landmark_l2", "landmark_l1"):
        title = str((reference.get(key) or {}).get("title") or "").strip()
        if title and title not in keywords:
            keywords.append(title)
    street = str(component.get("street") or "").strip()
    if street and street not in keywords:
        keywords.append(street)

    for keyword in keywords[:2]:
        items.extend(await search(keyword, "", (lng, lat), limit=8))

    scored: list[tuple[float, Place]] = []
    for item in dedupe(items):
        distance = _meters(lng, lat, item.lng, item.lat)
        if distance > radius:
            continue
        scored.append((_specific(item.name) * 1000.0 - distance, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:3]]


_DETAIL_TOKEN = re.compile(
    r"[0-9一二三四五六七八九十百千零两]+\s*(?:号楼|号院|幢|栋|单元)"
)


def distance(lng: float, lat: float, place: Place) -> float:
    """设备坐标到某个点位的距离（米）：判断候选是不是"就在用户身边"。"""

    if place is None:
        return 9999.0
    return _meters(lng, lat, place.lng, place.lat)


def with_detail(place: Place, detail: str) -> Place:
    """把用户补的楼栋/房号并进地址：UU 下单用的是完整地址，越具体越不容易送错。

    定位给的点位自带楼栋（"白塘景苑一2期-11幢"）时，用户说的楼栋要**替换**掉它，
    不能往后拼成"11幢20幢"这种自相矛盾的地址。
    """

    detail = (detail or "").strip()
    if not detail or detail in (place.name or "") or detail in (place.address or ""):
        return place
    name = place.name or ""
    if name and _DETAIL_TOKEN.search(name):
        name = _DETAIL_TOKEN.sub(detail, name, count=1)
    else:
        name = f"{name}{detail}" if name else detail
    address = f"{place.address}{detail}" if place.address else detail
    return Place(
        name=name,
        address=address,
        city=place.city,
        lng=place.lng,
        lat=place.lat,
    )
