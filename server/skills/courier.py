"""UU 跑腿技能：接住"帮我取/送点东西"，说清要哪些信息，不假装能下单。

UU 开放平台的真实下单接口要 appid + 时间戳 + 随机串 + 签名，字段和签名规则
没拿到验证前不填，免得发一个必然报错的请求出去。所以：
- 没配 UU_OPEN_API_URL / UU_OPEN_API_KEY：直接播"跑腿服务还没配置"，不发请求；
- 配了也只走一个最小骨架，请求失败或返回认不出来一律按"暂时不可用"播。
"""

import logging

import httpx

from config import Config

from .base import SkillContext

logger = logging.getLogger(__name__)

_client = httpx.AsyncClient(timeout=3.0, trust_env=False)


async def _submit(text: str) -> bool:
    """下单骨架：只发原始需求文本，其余字段等接口确认后再补。"""

    url = Config.UU_OPEN_API_URL.rstrip("/") + "/orders"
    # TODO(UU 跑腿开放平台)：真实下单还要 appid/timestamp/nonce/sign 签名头，
    # 以及收寄地址、物品重量、期望取件时间等字段；文档确认前不补这些，
    # 否则发出去只会换回一个参数错误，还容易把地址记错地方。
    payload = {"order_text": (text or "").strip()}
    try:
        response = await _client.post(
            url,
            json=payload,
            headers={"Authorization": f"Bearer {Config.UU_OPEN_API_KEY}"},
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.warning("跑腿下单请求失败：%s", exc)
        return False
    if not isinstance(data, dict):
        return False
    return bool(data.get("order_id") or data.get("orderId") or data.get("success"))


class CourierSkill:
    name = "courier"
    label = "跑腿"
    description = "UU 跑腿：帮我取东西、送东西，需要收寄地址与物品信息，暂不自动下单"
    triggers = ("跑腿", "帮我取", "帮我送", "送个东西", "取个快递")
    follow_up_hints = ("寄到", "送到", "取件", "收件", "物品", "多重")

    async def reply(self, text: str, ctx: SkillContext, intent_fp: str = ""):
        if not (Config.UU_OPEN_API_URL and Config.UU_OPEN_API_KEY):
            yield "跑腿服务还没配置，暂时下不了单。"
            yield "下单要收寄地址和物品信息。"
            return
        if await _submit(text):
            yield "跑腿单已经提交，等骑手接单。"
            yield "地址或时间有变随时告诉我。"
            return
        yield "跑腿服务暂时不可用，稍后再试。"
        yield "下单要收寄地址和物品信息。"

    def state(self, ctx: SkillContext):
        return None

    def reset(self, ctx: SkillContext):
        return None
