"""机票酒店技能：只给预订渠道，不查票价、不代下单。

没有可用的比价/下单接口，硬接一个只会编出假航班号和假价格，
所以这里做成"信息 + 引导"：说清去哪儿订，别的一概不编。
"""

from .base import SkillContext

# 说到这些词是在订酒店，其余按机票/航班处理
_HOTEL_WORDS = ("酒店", "住宿", "订房", "民宿")


class TravelSkill:
    name = "travel"
    label = "机票酒店"
    description = "机票、航班、订酒店：说明该去哪个平台预订，不查实时票价、不代下单"
    triggers = ("机票", "航班", "订酒店", "酒店预订", "订机票")
    follow_up_hints = ("出发", "返程", "几号", "哪天", "住几晚")

    async def reply(self, text: str, ctx: SkillContext, intent_fp: str = ""):
        core = text or ""
        if any(word in core for word in _HOTEL_WORDS):
            yield "订酒店要用携程或美团，我暂时不能下单。"
        elif "航班" in core and "机票" not in core:
            yield "查航班动态要用航旅纵横，我查不到实时信息。"
        else:
            yield "机票要用携程或航旅纵横订，我暂时不能下单。"
        yield "价格和时刻都以平台为准。"

    def state(self, ctx: SkillContext):
        return None

    def reset(self, ctx: SkillContext):
        return None
