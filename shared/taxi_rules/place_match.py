"""口述地名与地图 POI 的模糊匹配（L1 归一化 + L3 打分）。

用户嘴里说的地名几乎不可能和腾讯/滴滴里的 POI 名称逐字一致，实测典型两例：

    "橘子酒店问津路店"  vs  "桔子酒店(苏州山塘街石路地铁站店)"   同音字 + 分店限定词
    "白塘景苑127的山庄" vs  "白塘景苑1273幢"                   语音把"1273幢"听成"127的山庄"

之前的比对只有"整串包含 + 字符集合重合率"（engine._name_score），这两种都过不了：
要么直接报"没找到"，要么把十几公里外的另一家分店当成答案。这里补三件事——
同音/形近归并、拼音比对、分店限定词校验——都还是纯规则，不额外加延迟。
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata

try:  # 拼音比对用；没装就退化成纯字面相似度，不影响主流程
    from pypinyin import Style, lazy_pinyin
except ImportError:  # pragma: no cover
    Style = None  # type: ignore[assignment]
    lazy_pinyin = None  # type: ignore[assignment]

# 口述时多出来的尾巴，检索和比对前都该去掉
_TAIL_NOISE = (
    "里面的",
    "里面",
    "里头",
    "那边儿",
    "那边",
    "这里",
    "这儿",
    "那里",
    "门口",
    "附近",
)

# 只归并"一定会写错"的字：橘/桔 是典型的同音异形，栋/幢 是楼栋写法；
# 不敢做"院→苑"这类替换，会把"医院"变成"医苑"。
_ALIAS = str.maketrans({"橘": "桔", "栋": "幢", "的": ""})

# 分店限定词：X路/X街 常常是"到底哪一家店"的唯一线索。
# 只收 2~4 个汉字 + 道路后缀，"桔子酒店问津路"要靠 _strip_branch_noise 去掉前面的店名。
_BRANCH_PATTERN = re.compile(r"([\u4e00-\u9fa5]{2,3})(大道|路|街|巷|弄)")
# 路名前常被带上的店招/建筑词："店问津路""场白塘路"
_BRANCH_NOISE = "店司场区楼厦馆厅院心城市村园苑栋幢层"

# "就是在东沙湖邻里中心里面的" -> 东沙湖邻里中心
_LANDMARK_PATTERN = re.compile(
    r"(?:在|是|就是)([\u4e00-\u9fa5A-Za-z0-9]{2,12}?)(?:里面|里头|内|附近|旁边|对面|隔壁|门口)"
)

# 地名主干：截到第一个"像地址"的后缀，用来做降级检索
_TRUNK_PATTERN = re.compile(
    r"^[\u4e00-\u9fa5A-Za-z0-9]{1,12}?"
    r"(?:花园|小区|新村|公寓|苑|院|园|城|广场|中心|大厦|酒店|宾馆|车站|火车站|机场|地铁站|路|街|道|镇|村)"
)


def normalize(text: str) -> str:
    """全角转半角、去标点空格、去口语尾巴、同音归并。"""

    if not text:
        return ""
    out = unicodedata.normalize("NFKC", text).strip().lower()
    out = re.sub(r"[\s,，。、；;：:'\"“”‘’()（）\[\]【】!！?？~～]+", "", out)
    for noise in _TAIL_NOISE:
        if out.endswith(noise):
            out = out[: -len(noise)]
    return out.translate(_ALIAS)


def _pinyin(text: str) -> str:
    if not lazy_pinyin:
        return ""
    return "".join(lazy_pinyin(text, errors="ignore"))


def _initials(text: str) -> str:
    if not lazy_pinyin or Style is None:
        return ""
    return "".join(lazy_pinyin(text, style=Style.FIRST_LETTER, errors="ignore"))


def similarity(a: str, b: str) -> float:
    """0~1 相似度：字面、全拼、首字母三种取最大。

    字面对不上但读音一致（"橘子"/"桔子"、"山庄"/"三幢"）时靠拼音救回来。
    """

    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    best = difflib.SequenceMatcher(None, a, b).ratio()
    py_a, py_b = _pinyin(a), _pinyin(b)
    if py_a and py_b:
        best = max(best, difflib.SequenceMatcher(None, py_a, py_b).ratio())
    in_a, in_b = _initials(a), _initials(b)
    if in_a and in_b:
        best = max(best, difflib.SequenceMatcher(None, in_a, in_b).ratio() * 0.95)
    return best


def branch_hint(query: str) -> str:
    """取出"X路/X街"这类分店限定词，没有就返回空串。

    "桔子酒店问津路" -> "问津路"：正则只能切到"店问津路"，再把前面的店招字去掉。
    """

    found = _BRANCH_PATTERN.findall(normalize(query))
    if not found:
        return ""
    road, suffix = found[-1]
    road = road.lstrip(_BRANCH_NOISE)
    return f"{road}{suffix}" if len(road) >= 2 else ""


def extract_landmark(text: str) -> str:
    """从"就是在东沙湖邻里中心里面的"里取出地标，用于改写检索。"""

    match = _LANDMARK_PATTERN.search((text or "").strip())
    return match.group(1).lstrip("在于") if match else ""


def place_trunk(query: str) -> str:
    """取地名主干（"白塘景苑127的山庄" -> "白塘景苑"）。"""

    match = _TRUNK_PATTERN.match(normalize(query))
    return match.group(0) if match else ""


def search_variants(keywords: str) -> list[str]:
    """一次搜不到时的改写顺序，去重后返回（不含原词本身）。"""

    raw = (keywords or "").strip()
    ordered: list[str] = []
    for candidate in (
        normalize(keywords),
        place_trunk(keywords),
        branch_hint(keywords),
    ):
        if candidate and candidate != raw and candidate not in ordered:
            ordered.append(candidate)
    return ordered


def score_place(query: str, name: str, address: str = "") -> float:
    """候选与用户说法的贴合度 0~1（≥0.75 基本可以认定是同一个点）。"""

    q_norm, n_norm = normalize(query), normalize(name)
    if not q_norm or not n_norm:
        return 0.0
    score = similarity(q_norm, n_norm)
    if q_norm in n_norm or n_norm in q_norm:
        score = max(score, 0.85)
    hint = branch_hint(query)
    if hint and hint not in n_norm + normalize(address):
        # 用户点名"问津路店"，候选里却没有"问津路"：名字再像也多半是另一家分店
        score *= 0.45
    return round(min(1.0, score), 3)


# ---------------------------------------------------------------------------
# LLM 消歧：打车、跑腿、快递共用同一套提示词与解析，各进程只注入自己的模型调用
# ---------------------------------------------------------------------------

CHOOSE_PLACE_SYSTEM_PROMPT = """你在帮用户确认地点（叫车或下单跑腿）。地图按用户口述的词搜出了几个候选，需要判断用户指的是哪一个。

规则：
- 只能用候选里真实存在的"名称/地址"，不要编造地点；
- 用户提到的分店限定词（如"问津路店"）、方位（如"在东沙湖邻里中心里面"）能在某个候选的名称或地址里对上时，选它；
- 用户说的城市/区域与候选明显不符，或候选里缺少用户点名的分店，不要硬选：pick 给 null，用一句口语化追问，可以带上最接近的那个（如"只找到山塘街那家，是这家吗"）；
- 拿不准就 pick 给 null，宁可问一句也别选错，选错会真的发单到错的地方。

只输出 JSON：{"pick": 候选序号（从 1 开始）或 null, "ask": "追问的一句话，pick 不为 null 时留空"}"""


def choice_payload(
    utterance: str,
    candidates: list,
    constraints: str = "",
    last_question: str = "",
) -> str:
    """把候选整理成模型输入。candidates 里可以是对象（有 name/address/city）也可以是 dict。"""

    payload = []
    for index, item in enumerate(candidates):
        if isinstance(item, dict):
            name = item.get("name") or item.get("名称") or ""
            address = item.get("address") or item.get("地址") or ""
            city = item.get("city") or item.get("城市") or ""
        else:
            name = getattr(item, "name", "") or ""
            address = getattr(item, "address", "") or ""
            city = getattr(item, "city", "") or ""
        payload.append(
            {"序号": index + 1, "名称": name, "地址": address, "城市": city}
        )
    return json.dumps(
        {
            "user_said": utterance,
            "last_question": last_question,
            "known_constraints": constraints,
            "candidates": payload,
        },
        ensure_ascii=False,
    )


def parse_json_reply(text: str) -> dict:
    """模型回复可能包着 ```json 或带前后缀，这里抽出 JSON 对象。"""

    if not text:
        return {}
    body = text.strip()
    if body.startswith("```"):
        body = re.sub(r"^```[a-zA-Z]*\s*", "", body)
        body = re.sub(r"\s*```$", "", body)
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(body[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def parse_choice(data: dict, count: int) -> tuple[int | None, str]:
    """解析模型的裁决：返回 (序号 1 起 或 None, 追问话术)。"""

    if not isinstance(data, dict):
        return None, ""
    pick = data.get("pick")
    index: int | None = None
    if isinstance(pick, (int, float)) and not isinstance(pick, bool):
        index = int(pick)
    elif isinstance(pick, str) and pick.strip().isdigit():
        index = int(pick.strip())
    if index is not None and not 1 <= index <= count:
        index = None
    ask = str(data.get("ask") or "").strip()
    return (index, "" if index is not None else ask)


def choose_place(
    utterance: str,
    candidates: list,
    call_json,
    constraints: str = "",
    last_question: str = "",
) -> tuple[int | None, str]:
    """同步版的消歧入口：call_json(system, user) 由各进程注入（返回 dict）。

    只在规则分数落在模糊区时才该调用（打车侧 0.45~0.78），一次约 0.6 秒。
    """

    if not candidates:
        return None, ""
    try:
        data = call_json(
            CHOOSE_PLACE_SYSTEM_PROMPT,
            choice_payload(utterance, candidates, constraints, last_question),
        )
    except Exception:  # 模型不可用时不阻断主流程，退回规则/追问
        return None, ""
    return parse_choice(data, len(candidates))

