"""地点规则：网关与打车域服务共用同一份实现。

这两条规则原本在两边各写了一遍（正则、权重、阈值完全一致），
调一处忘另一处就会漂移，所以收到这里。

只放纯函数：不依赖网络、不依赖具体类型，候选只按名字取值。
"""

import re

# 具体楼栋号：用户已经说到"3幢""20幢""12栋""5号楼"这种能钉死到一栋楼的说法
BUILDING_TOKEN = re.compile(
    r"(?:[0-9]+|[一二三四五六七八九十百零]+)\s*(?:号楼|号院|单元|幢|栋|室)"
)
# 楼栋号对上要明显加分、对不上要明显扣分：说 20 幢绝不能挑成 29 幢
BUILDING_HIT = 0.6
BUILDING_MISS = -0.4
# 低于这个分就当作没挑出来，交给"列候选让用户自己选"的流程兜底
MIN_SCORE = 0.6


def norm_building(token: str) -> str:
    """统一写法：去空格，栋/号楼都按幢处理。"""

    return re.sub(r"\s+", "", token or "").replace("栋", "幢").replace("号楼", "幢")


def has_building_number(text: str) -> bool:
    return bool(BUILDING_TOKEN.search(text or ""))


def overlap(left: str, right: str) -> float:
    """字重合度，按较长的一边归一，0~1。

    故意不按短边归一：用户只说"白塘景苑"时，按短边归一和"白塘景苑商业街"
    也是 1.0，等于把没说清的点位当成确定点位。
    """

    if not left or not right:
        return 0.0
    pool = list(right)
    hit = 0
    for char in left:
        if char in pool:
            pool.remove(char)
            hit += 1
    return hit / max(len(left), len(right))


def pick_closest(text: str, names: list[str]) -> int | None:
    """用户说的是"地名+楼栋号"时，从候选里挑最相近的一个，返回下标。

    楼栋号必须对上；挑不出来返回 None，让调用方走"列候选让用户选"的兜底流程。
    """

    if not names:
        return None
    core = (text or "").strip().strip("。！？!?，,、 ").replace(" ", "")
    if not core:
        return None

    user_building = BUILDING_TOKEN.search(core)
    user_token = norm_building(user_building.group(0)) if user_building else ""
    user_base = BUILDING_TOKEN.sub("", core) if user_building else core

    best_index: int | None = None
    best_score = 0.0
    for index, name in enumerate(names):
        raw = name or ""
        if not raw:
            continue
        candidate_building = BUILDING_TOKEN.search(raw)
        candidate_token = norm_building(candidate_building.group(0)) if candidate_building else ""
        # 候选常带后缀（"…-江浙菜""（北广场）"），比较前先砍掉
        base = raw.split("-")[0].split("(")[0].split("（")[0]
        base = BUILDING_TOKEN.sub("", base)

        score = overlap(user_base, base) if user_base and base else 0.0
        if user_token and candidate_token:
            score += BUILDING_HIT if user_token == candidate_token else BUILDING_MISS
        if score > best_score:
            best_index, best_score = index, score
    return best_index if best_score >= MIN_SCORE else None
