"""文本切分与清洗：纯字符串处理，不依赖任何会话状态。

从 app.py 原样搬出。app.py 用下划线别名导入，调用点不用改。
"""

import re

# 句末标点：流式文本按这些字符切句
SENTENCE_ENDS = "。！？!?；;\n"
# 没有标点但已经攒到这么长，就在逗号处切一段，避免干等
STREAM_FLUSH_CHARS = 80

# 智能体的订单事件里带 emoji 和项目符号（"💡 温馨提示：• 退款将原路返回"），
# 送去合成会被念成“灯泡”“圆点”，直接抹掉。
_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF"
    "\U0001F000-\U0001F0FF\uFE0F\u20E3\u2022\u00B7]"
)


def take_sentences(buffer: str) -> tuple[list[str], str]:
    """从流式文本中切出可立即朗读的完整句子。"""
    chunks: list[str] = []
    start = 0
    for index, char in enumerate(buffer):
        if char in SENTENCE_ENDS:
            piece = buffer[start : index + 1].strip()
            if piece:
                chunks.append(piece)
            start = index + 1

    rest = buffer[start:]
    # 没有标点但已经很长，就在逗号处切一段，避免干等
    while len(rest) >= STREAM_FLUSH_CHARS:
        window = rest[:STREAM_FLUSH_CHARS]
        cut = max(window.rfind("，"), window.rfind(","), window.rfind("、"))
        if cut > STREAM_FLUSH_CHARS // 2:
            chunks.append(rest[: cut + 1].strip())
            rest = rest[cut + 1 :]
        else:
            chunks.append(window.strip())
            rest = rest[STREAM_FLUSH_CHARS:]
    return [c for c in chunks if c], rest


def speakable(text: str) -> str:
    """把订单事件文本清成适合朗读的一句：去 emoji、去项目符号。"""
    cleaned = _EMOJI.sub("", text or "")
    cleaned = cleaned.replace("•", " ").replace("|", "，")
    return " ".join(cleaned.split())


def char_overlap(a: str, b: str) -> float:
    sa = {ch for ch in a if ch.strip("。！？，、()（）- ")}
    sb = {ch for ch in b if ch.strip("。！？，、()（）- ")}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def same_utterance(final: str, earlier: str) -> bool:
    """终稿是否就是刚才预解析的那一句（允许长一点/短一点）。"""
    a = final.strip().strip("。！？!?，,、 ").replace(" ", "")
    b = earlier.strip().strip("。！？!?，,、 ").replace(" ", "")
    if not a or not b:
        return False
    return a == b or a.startswith(b) or b in a or a in b


def split_question(text: str) -> tuple[str, str]:
    """把结尾的问句从长播报里拆出来单独合成。

    只在"前面有完整句号、结尾是问句"这种稳妥情况下拆：长播报被打断时，
    用户至少能听到"要选哪个"这句；拆不准就不拆，避免把话截断。
    """
    value = (text or "").strip()
    if len(value) < 12 or not value.endswith(("？", "?")):
        return value, ""
    start = value.rfind("。") + 1
    info, question = value[:start].strip(), value[start:].strip()
    if len(info) < 6 or not question or len(question) > 30:
        return value, ""
    return info, question
