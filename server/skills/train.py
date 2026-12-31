"""火车票技能：引导去 12306 买，不查车次、时刻与票价。

没有可用的 12306 余票接口，编一个车次出来比不说更糟，
所以这里只做引导：能买的地方说清楚，查不到的也直说查不到。
"""

from .base import SkillContext

# 说到这些词是在问实时信息（几点有车、还有票吗），要额外说明查不到
_REALTIME_WORDS = ("余票", "几点", "时刻", "车次", "票价", "多少钱", "还有票")


class TrainSkill:
    name = "train"
    label = "火车票"
    description = "火车票、高铁票、动车：引导去 12306 购买，不查实时车次与余票"
    triggers = ("火车票", "高铁票", "动车", "12306", "余票")
    # 只留真正属于"火车票"的追问词："车站""出发"太宽泛，
    # 用户说"我要去苏州火车站"会被当成买票追问，把叫车流程抢走
    follow_up_hints = ("几号", "哪天", "硬座", "卧铺")

    async def reply(self, text: str, ctx: SkillContext, intent_fp: str = ""):
        yield "买火车票要去 12306 上买。"
        if any(word in (text or "") for word in _REALTIME_WORDS):
            yield "实时余票和票价我查不到。"
        else:
            yield "车次和票价以 12306 为准。"

    def state(self, ctx: SkillContext):
        return None

    def reset(self, ctx: SkillContext):
        return None
