"""顺丰快递技能：按运单号查物流进度；寄快递只做引导。

查物流必须有运单号：没给就先追问一句，并记住"这个会话在等运单号"，
用户下一句短回答（一串 12 位单号）会继续落到本技能。
没配 SF_EXPRESS_API_URL / SF_EXPRESS_KEY 时一个请求都不发，直接播提示。

状态只记在内存里：网关重启就丢，但丢了的后果只是再问一遍运单号。
"""

import logging
import re

import httpx

from config import Config

from .base import SkillContext, SkillState

logger = logging.getLogger(__name__)

_client = httpx.AsyncClient(timeout=3.0, trust_env=False)

# session_id -> 待查运单号。空串表示"在等用户报单号"，还没拿到号
_PENDING: dict[str, str] = {}

# 运单号是 10~20 位字母数字，且至少一大半是数字；
# 这样"帮我查快递"里的英文单词不会被当成单号
_WAYBILL = re.compile(r"[A-Za-z0-9]{10,20}")
# 说到这些词是在寄件，不是查在途
_SEND_WORDS = ("寄快递", "寄件", "寄个", "我要寄", "帮我寄", "发件")
# 返回体里这些字段可能装着进度，按顺序取第一个非空的
_STATUS_KEYS = ("status", "progress", "state", "description")


def _waybill(text: str) -> str:
    for match in _WAYBILL.finditer(text or ""):
        value = match.group(0)
        if sum(char.isdigit() for char in value) >= 8:
            return value
    return ""


async def _query(waybill: str) -> str:
    """查物流进度；查不到返回空串。"""

    url = Config.SF_EXPRESS_API_URL.rstrip("/") + "/query"
    # TODO(顺丰开放平台)：正式查询接口要 appId/code 的签名与业务字段，
    # 签名规则没接通前这里只带一个查询参数，失败就按"查不到"播。
    try:
        response = await _client.get(
            url,
            params={"waybill": waybill},
            headers={"Authorization": f"Bearer {Config.SF_EXPRESS_KEY}"},
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.warning("快递查询请求失败：%s（%s）", waybill, exc)
        return ""
    if not isinstance(data, dict):
        return ""
    for key in _STATUS_KEYS:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            # 长进度念出来太啰嗦，只念开头一段
            return value.strip()[:24]
    return ""


class ExpressSkill:
    name = "express"
    label = "快递"
    description = "顺丰快递：按运单号查物流到哪了；寄快递要去顺丰官方渠道"
    triggers = ("快递", "运单", "顺丰", "寄件")
    follow_up_hints = ("运单号", "单号", "到哪了", "物流", "查一下")

    async def reply(self, text: str, ctx: SkillContext, intent_fp: str = ""):
        waybill = _waybill(text)
        if not waybill and any(word in (text or "") for word in _SEND_WORDS):
            _PENDING.pop(ctx.session_id, None)
            yield "寄快递要在顺丰官方渠道下单，我暂时不能代寄。"
            return
        if not (Config.SF_EXPRESS_API_URL and Config.SF_EXPRESS_KEY):
            _PENDING.pop(ctx.session_id, None)
            yield "快递查询服务还没配置。"
            return
        if not waybill:
            # 记住"在等单号"：下一句短回答会继续给本技能
            _PENDING.setdefault(ctx.session_id, "")
            yield "请告诉我运单号。"
            return
        _PENDING[ctx.session_id] = waybill
        status = await _query(waybill)
        _PENDING.pop(ctx.session_id, None)
        if not status:
            yield "这个运单暂时查不到，稍后再试。"
            return
        yield f"运单最新进度是{status}。"

    def state(self, ctx: SkillContext):
        if ctx.session_id not in _PENDING:
            return None
        prompt = "请告诉我运单号。"
        return SkillState(stage="ask_tracking", awaiting_input=True, prompt=prompt)

    def reset(self, ctx: SkillContext):
        _PENDING.pop(ctx.session_id, None)
