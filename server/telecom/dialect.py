"""方言识别与音色映射。

数据来自方言对话项目实测可用的 DIALECT_VOICES / DIALECT_RULES（导出在
dialect_map.json 里，运行时不再依赖那个项目）：
- 优先用 ASR 返回的语言标签（实测多数是 unk，作兼容入口）；
- 其次用高置信方言特征词判断；
- 都判不出来就沿用上一轮，首轮默认普通话音色。
"""
import json
import os

from config import Config

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dialect_map.json")
with open(_PATH, encoding="utf-8") as _fp:
    _DATA = json.load(_fp)

DIALECT_VOICES: dict[str, str] = _DATA["voices"]
DIALECT_RULES: dict[str, list[str]] = _DATA["rules"]
# 原词表偏"书面特征词"，实测漏了苏州话最常用的口语词（"勿是""诶搭点"），
# 导致一整段苏州话一句都没判出来，这里补一版高频口语词。
_EXTRA_RULES = {
    "suzhou": [
        "勿是", "勿要", "勿会", "勿晓得", "倷", "俚", "吾", "奴", "偶", "哪能",
        "搿搭", "诶搭", "迭搭", "此地", "白相", "辰光", "阿要", "交关", "结棍",
        "灵光", "覅", "汏", "困觉", "吃饭了伐",
    ],
    "shanghai": ["勿是", "搿搭", "伊拉", "哪能", "白相", "覅", "交关", "适意"],
}
for _dialect_name, _extra_words in _EXTRA_RULES.items():
    _bucket = DIALECT_RULES.setdefault(_dialect_name, [])
    _bucket.extend(w for w in _extra_words if w not in _bucket)
# 人称代词/特有虚词是最硬的信号；只命中一个地名（"苏州""杭州"）不能算方言
_STRONG: dict[str, set[str]] = {
    dialect: set(markers) for dialect, markers in _DATA["pronouns"].items()
}
# 特征词表里混着城市/地标名，普通话里出现这些地名很常见（"去苏州火车站"），
# 命中它们不能说明用户说的是方言，一律忽略。
_PLACE_MARKERS = {
    "苏州", "杭州", "上海", "成都", "广州", "南京", "宁波", "温州", "合肥", "黄山",
    "长沙", "湘潭", "衡阳", "南昌", "沈阳", "郑州", "西安", "厦门", "潮州", "汕头",
    "潮汕", "福州", "闽侯", "海口", "海南", "重庆", "武汉", "天津", "北京", "青岛",
    "济南", "大连", "长春", "哈尔滨", "太原", "兰州", "昆明", "贵阳", "南宁",
    "春熙路", "中环", "陆家嘴", "西湖", "外滩", "宽窄巷子", "锦里",
}


def detect(text: str, lang: str | None = None) -> str:
    """返回方言标签；判不出来返回空串，由调用方沿用上一轮。"""
    label = (lang or "").strip().lower()
    if label and label != "unk" and label in DIALECT_VOICES:
        return label
    value = (text or "").strip()
    if len(value) < 3:
        return ""
    scores: dict[str, tuple[int, int]] = {}
    for dialect, markers in DIALECT_RULES.items():
        matched = [marker for marker in markers if marker in value]
        if not matched:
            continue
        strong = [marker for marker in matched if marker in _STRONG.get(dialect, ())]
        # 剩下的特征词里剔掉地名；剔完还有剩余才算方言特征
        weak = [marker for marker in matched if marker not in _PLACE_MARKERS]
        if not strong and not weak:
            continue
        scores[dialect] = (len(weak) + len(strong), max(len(m) for m in matched))
    if not scores:
        return ""
    return max(scores, key=lambda item: scores[item])


def voice_of(dialect: str | None) -> str:
    """方言 → 音色；没识别出方言就用普通话音色。"""
    if dialect and dialect in DIALECT_VOICES:
        return DIALECT_VOICES[dialect]
    return Config.TELEAI_TTS_VOICE
