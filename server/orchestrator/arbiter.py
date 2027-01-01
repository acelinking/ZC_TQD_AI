"""对话仲裁：方言判定规则先行，规则判不出时才问一次模型。

设计约束（都是实测踩出来的）：
- 规则命中就零延迟返回，绝大多数回合不调用模型；
- 模型只在"还没有方言标签 + 文本够长"时兜底，一次会话最多一次，
  避免每句普通话都多花一轮调用；
- 模型超时、报错、输出不合法，一律退回规则结果（空标签 = 沿用上一轮）。
"""
import asyncio
import json
import logging
import re

from capabilities import llm
from telecom.dialect import DIALECT_VOICES
from telecom.dialect import detect as detect_rules

logger = logging.getLogger(__name__)

# 方言兜底只给首轮用：已经有一个方言标签后，规则说的算
MODEL_TIMEOUT = 1.0
MIN_MODEL_CHARS = 4

_JSON = re.compile(r"\{[^{}]*\}")

_PROMPT = """判断下面这句话最可能属于哪种方言。根据用词和语法特征判断，例如：
侬/阿拉/好伐 → shanghai；倷/俚/勿是/该搭 → suzhou；咩/唔该/嘅/佢 → yueyu；
啥子/巴适/要得 → sichuan；俺/中不中/弄啥 → henan；咋整/老铁/唠嗑 → dongbei。
只输出一个 JSON，不要输出任何其他内容，格式：{{"dialect": "标签"}}
可选标签：{labels}
若是普通话或特征不足，输出 {{"dialect": ""}}

句子："{text}"
"""


def _normalize(value: str) -> str:
    """把模型输出清洗成合法标签：去标点、取首行、允许被引号或说明包裹。"""
    label = (value or "").strip().lower().splitlines()
    label = (label[0] if label else "").strip(" ，。.,；;:：()（）`'\" ")
    if label in DIALECT_VOICES:
        return label
    for allowed in DIALECT_VOICES:
        if allowed and allowed in label:
            return allowed
    return ""


async def _ask_model(text: str) -> str:
    prompt = _PROMPT.format(
        labels=" / ".join(sorted(DIALECT_VOICES)), text=text[:200]
    )
    try:
        answer = await asyncio.wait_for(
            llm.complete([{"role": "user", "content": prompt}], temperature=0.0),
            timeout=MODEL_TIMEOUT,
        )
    except asyncio.TimeoutError:
        logger.warning("方言兜底模型超时 %.1fs，沿用规则结果", MODEL_TIMEOUT)
        return ""
    except Exception:
        logger.warning("方言兜底模型调用失败，沿用规则结果", exc_info=True)
        return ""
    match = _JSON.search(answer or "")
    if match:
        try:
            return _normalize(str(json.loads(match.group(0)).get("dialect", "")))
        except ValueError:
            pass
    return _normalize(answer)


async def judge(text: str, lang: str = "", current: str = "", allow_model: bool = True) -> str:
    """返回方言标签；空串表示"没判出来"，由调用方沿用上一轮。

    text 必须是 ASR 的原始文本（raw_text）：smart_text 已经翻成普通话，
    方言特征词全被抹掉，用它判定永远判不出来。

    allow_model=False 时只跑规则、不问模型：调用方用它保证一次会话里
    最多只付一次模型延迟（实测超时 1 秒，且每次重连都会重来一遍）。
    """
    label = detect_rules(text, lang)
    if label:
        return label
    if not allow_model:
        return ""
    value = (text or "").strip()
    if current or len(value) < MIN_MODEL_CHARS:
        return ""
    label = await _ask_model(value)
    if label:
        logger.info("方言兜底模型判定：%s -> %s", value[:20], label)
    return label
