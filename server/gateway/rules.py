"""规则快通道：词表判定与"这句话像什么"的谓词。

从 app.py 原样搬出，全部是纯函数（输入一句话，输出布尔/候选/序号），
不持有会话状态，因此可以安全地独立演进。

注意：其中与打车槽位强相关的部分（候选挑选、楼栋号、新行程、订单查询）
最终应下沉到打车域服务，这里只是按"纯函数"先归位，避免继续堆在 app.py。
"""

import re

from taxi_rules import places as building

from .text import char_overlap

# 播报中识别到这些词，说明用户确实在下指令（选车型/确认/取消），
# 即使麦克风能量偏低（离得远、音量小）也应当立刻打断。
# 回声被误识别出来的碎片（"熠熠清""中心到州站"）不含这些词，不会误触发。
BARGE_IN_KEYWORDS = (
    "选", "确认", "发单", "取消", "订单", "车型", "特价", "快车", "专车", "轻享", "不要", "不用",
    # 订单在途阶段用户常说的几句：都要能在播司机信息时打断
    "司机", "还有多久", "到哪", "退单", "不用了",
)

# 这些词是对语音助手本身说的，不必转给叫车智能体。
# 英文按 ASR 常见结果收录（说 exit 常被识别成 Excite）。
EXIT_WORDS = {
    "退出", "再见", "拜拜", "不聊了", "关闭",
    "exit", "excite", "quit", "bye", "byebye", "goodbye",
}
# 唤醒词本身只是“叫我起来”，不该被当成叫车需求送去智能体（否则会播报“没听清”）
# 设备侧 WakeNet 已换成「你好百应」，小美同学留着兼容以后可能会换回来
WAKE_WORDS = {
    "你好百应", "百应", "小美同学", "小美", "你好小智", "小智", "你好小美",
    "阿拉丁", "阿拉丁神灯", "阿拉灯",
}


def looks_like_command(text: str) -> bool:
    return any(word in text for word in BARGE_IN_KEYWORDS)


def looks_like_wake(text: str) -> bool:
    """是否只是唤醒词（含一字之差的误识别）。

    ASR 把“小美同学”识别成“小北同学”、把“阿拉丁”识别成“阿拉灯”这类结果时，
    精确匹配会漏过去，这条残句送进智能体只会换来 400 和一句“抱歉，我没听清”。
    """
    if text in WAKE_WORDS:
        return True
    if "阿拉" in text and len(text) <= 6:
        return True
    if text.startswith("你好百") and len(text) <= 6:
        return True
    return len(text) <= 6 and text.startswith("小") and "同学" in text


# “取消”“确认”“选惊喜特价”这类短指令后面不会再有半句，等合并窗口和“等静音”纯属白等：
# 实测取消订单那句从开口到出文本 12.9 秒，其中最多 4 秒耗在这两段等待上。
SHORT_COMMAND_CHARS = 12


def looks_like_short_command(text: str) -> bool:
    core = text.strip().strip("。！？!?，,、 ")
    return len(core) <= SHORT_COMMAND_CHARS and looks_like_command(core)


# 句尾停在这些字上，几乎可以肯定后面还有半句被 ASR 切掉了
_CONTINUATION_TAILS = (
    "的", "地", "得", "在", "从", "到", "去", "和", "与", "或", "是",
    "把", "被", "给", "对", "向", "就", "也", "都", "还", "又",
    "然后", "因为", "所以", "如果", "那", "这",
)


def needs_continuation(text: str) -> bool:
    """终稿是不是半句话：句尾虚词或逗号，后面大概率还有内容。"""

    value = (text or "").strip()
    if not value:
        return False
    if value.endswith(("，", ",", "、", "：")):
        return True
    core = value.rstrip("。！？!?；; ")
    return core.endswith(_CONTINUATION_TAILS)


# 确认/取消这类话只有两三个字、且说完就不会再变，适合拿中间结果先去做预解析。
# 不催终稿了：实测催了 3 秒没拿到结果，反而把会话关掉重建，晚了 6.7 秒。
URGENT_COMMAND_WORDS = ("确认", "确定", "发单", "就这个", "取消", "不要了", "退单")
URGENT_COMMAND_CHARS = 8


def looks_like_urgent_command(text: str) -> bool:
    """是否是“已经说完、不会再补半句”的确认/取消类短指令。"""
    core = text.strip().strip("。！？!?，,、 ").replace(" ", "")
    if not core or len(core) > URGENT_COMMAND_CHARS:
        return False
    return any(word in core for word in URGENT_COMMAND_WORDS)


# 地名“说完整了”的判据。只听到“东沙湖”这种半截地名不能预解析——
# 中间结果还会继续长（东沙湖 → 东沙湖邻里中心），预解析出来的指纹必然对不上。
# 判据：出现门牌号、楼宇/设施名、出入口、道路，或“从/到/去/在 + 三字以上地名”。
PLACE_WORDS = (
    "大厦", "大楼", "广场", "中心", "园区", "小区", "公寓", "花园", "酒店", "宾馆",
    "饭店", "商场", "超市", "医院", "学校", "大学", "银行", "机场", "车站", "地铁",
    "科技园", "工业园", "写字楼", "会所", "停车场", "车库", "码头", "服务区",
    "大堂", "正门", "南门", "北门", "东门", "西门", "后门", "侧门", "门口", "入口", "出口",
    "路", "街", "巷", "大道", "弄", "桥", "隧道", "站",
)
PLACE_NUMBER = re.compile(r"\d+\s*(号|栋|幢|楼|层|室)")
PLACE_ASKS = ("哪里", "在哪", "什么", "怎么", "多少", "吗")
PLACE_PREFIXES = ("从", "到", "去", "在", "回")


def looks_like_specific_place(text: str) -> bool:
    """中间结果是否已经把地点说成“可定位的点位”。"""
    core = text.strip().strip("。！？!?，,、 ")
    if len(core) < 3:
        return False
    if any(word in core for word in PLACE_ASKS):
        return False
    if PLACE_NUMBER.search(core):
        return True
    if any(word in core for word in PLACE_WORDS):
        return True
    return any(
        core.startswith(prefix) and len(core) >= len(prefix) + 3
        for prefix in PLACE_PREFIXES
    )


# 这几个两三字的俗称其实足以当起点（"家""公司"是常用说法），不能追问
VAGUE_PLACE_OK = ("家", "公司", "单位", "学校", "机场", "火车站", "地铁站", "门口", "楼下")


def looks_like_incomplete_place(text: str) -> bool:
    """只有两三个字又没有地名特征的短词（"苏州""园区"），不足以当起点。"""
    core = text.strip().strip("。！？!?，,、 ")
    if not core or len(core) > 3:
        return False
    if any(word in core for word in VAGUE_PLACE_OK):
        return False
    return not looks_like_specific_place(core)


def looks_like_new_trip(text: str) -> bool:
    """这句是不是在讲一趟新的行程（"去苏州园区站""打车到九龙医院"）。

    只认"去/到/往/回 + 地名"，且不含"从/出发"——含"从"的是在回答出发地。
    """
    if any(word in text for word in ("从", "出发", "起点")):
        return False
    return bool(re.search(r"(去|到|往|回)[\u4e00-\u9fa5]{2,}", text))


# 用户回答候选位置时爱说"第一个/第二个"，语音识别会把它粘在一长串里
# （"就是第一个收集部人啊"），直接送滴滴只换来一句"没听清"。
_CHINESE_DIGITS = {
    "一": "1", "二": "2", "两": "2", "三": "3", "四": "4",
    "五": "5", "六": "6", "七": "7", "八": "8", "九": "9",
}
_ORDINAL = re.compile(r"(?:第|序号|选)\s*([一二两三四五六七八九1-9])")
# 这些词一出现，说明上一轮是在让用户从多个候选里挑一个
CHOICE_PROMPT_WORDS = ("选哪个位置", "请说名称或序号", "选一个")


def option_index(text: str) -> str:
    """从"第一个/序号2/选三"里取出候选序号；取不到返回空串。"""
    match = _ORDINAL.search(text or "")
    if not match:
        return ""
    value = match.group(1)
    return _CHINESE_DIGITS.get(value, value if value.isdigit() else "")


# 滴滴一次会报三个候选点位，方言场景下名字长、识别又容易错，
# 念三个既费时又难挑，按起点候选的做法只念前两个（第三个仍可报序号选）。
_CANDIDATE_LIST = re.compile(r"(附近有多个位置：)([^。]+)")


def trim_candidates(text: str, keep: int = 2) -> str:
    match = _CANDIDATE_LIST.search(text or "")
    if not match:
        return text
    items = [item for item in match.group(2).split("、") if item.strip()]
    if len(items) <= keep:
        return text
    return text[: match.start(2)] + "、".join(items[:keep]) + text[match.end(2) :]


# 从"您是从A还是B上车吗"和"附近有多个位置：X、Y"里把候选抽出来，
# 用户回答时优先按候选名确认，而不是让滴滴拿这句原文重新做地图搜索
ORIGIN_CHOICE = re.compile(r"您是从(.+?)还是(.+?)上车吗")
LIST_CHOICE = re.compile(r"附近有多个位置：([^。]+)")


def extract_candidates(text: str) -> list[str]:
    match = ORIGIN_CHOICE.search(text or "")
    if match:
        return [match.group(1).strip(), match.group(2).strip()]
    match = LIST_CHOICE.search(text or "")
    if match:
        return [item.strip() for item in match.group(1).split("、") if item.strip()]
    return []


def pick_candidate(text: str, candidates: list[str]) -> str:
    """用户这句话是不是在指某个候选（"我从XX上车"）；是就返回该候选全名。"""
    if not candidates:
        return ""
    core = text.strip().strip("。！？!?，,、 ").replace(" ", "")
    for word in ("我从", "从", "我要", "我", "就", "选", "要", "在", "那个", "这个", "这边", "那边", "出发", "上车", "是"):
        core = core.replace(word, "")
    if len(core) < 2:
        return ""
    best, best_score = "", 0.0
    for candidate in candidates:
        name = candidate.split("(")[0].split("（")[0].split("-")[0].strip()
        if core == candidate:
            score = 2.2
        elif name and core == name:
            # 名字对上了但候选还带后缀（"…-江浙菜"），让完全一致的那个优先
            score = 1.8
        elif core in candidate or (name and core in name):
            # 用户说得短、候选更长（"白塘景苑商业街" vs "…-江浙菜"）：越短越贴切
            score = 1.5 - (len(candidate) - len(core)) / 100.0
        elif candidate in core or (name and name in core):
            score = 1.4
        else:
            score = char_overlap(core, candidate)
            if score >= 0.8:
                # 长度越接近越可信：用户只说"白塘景苑商业街"，不该选成
                # "白塘景苑商业街-江浙菜"
                span = max(len(candidate), len(core), 1)
                score -= abs(len(candidate) - len(core)) / span * 0.8
        if score > best_score:
            best, best_score = candidate, score
    # 只按字面重合度兜底时要更严：用户说"白塘景苑东门"、候选是"白塘景苑商业街"，
    # 共享"白塘景苑"四个字也能凑到 0.6 以上，会把明确说的门错认成商业街。
    if len(core) < 6 and sum(1 for c in candidates if core in c) > 1:
        # 只说了小区名（"白塘景苑"），几个候选都含它：哪一侧没说清，交给智能体再问
        return ""
    return best if best_score >= 0.8 else ""


def has_building_number(text: str) -> bool:
    """是否说到具体楼栋号（"3幢""20幢""5号楼"）。规则在 shared/taxi_rules，两边共用。"""

    return building.has_building_number(text)


def pick_closest_candidate(text: str, candidates: list[str]) -> str:
    """用户说的是"地名+楼栋号"时，从候选里挑最相近的一个；挑不出来返回空串。"""

    index = building.pick_closest(text, candidates)
    return candidates[index] if index is not None else ""


# 上一轮网关替用户从候选里挑了一个并问"对吗"时，用户这些回答算同意
_AFFIRM_WORDS = ("对", "是", "可以", "好的", "好", "行", "嗯", "没错", "就这个", "这个")
_NEGATE_WORDS = ("不对", "不是", "不可以", "不行", "不要", "不用", "错了", "别", "不")


def is_affirmative(text: str) -> bool:
    core = (text or "").strip().strip("。！？!?，,、 ").replace(" ", "")
    if not core or any(word in core for word in _NEGATE_WORDS):
        return False
    return any(word in core for word in _AFFIRM_WORDS)


def looks_like_full_trip(text: str) -> bool:
    """是不是完整重报了一趟行程（同时有起点和终点："从A到B"）。"""
    return bool(re.search(r"从.{1,}(?:到|去|往).{1,}", text or ""))


# 车牌（苏EBZ3889 这类）。同一车牌 + 同一状态只播一次：
# 实测滴滴会连推两条“已为您匹配到倪师傅…1.3 公里”“…1.1 公里”，
# 文案不同但信息相同，全播出来等于让用户听两遍。
CAR_PLATE = re.compile(
    r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼]"
    r"[A-Z][A-Z0-9]{4,6}"
)


def announce_key(text: str, status: str) -> tuple[str, str] | None:
    """同一司机同一状态只播一次的键；没车牌（例如找车阶段）返回 None。"""
    match = CAR_PLATE.search(text or "")
    if not match:
        return None
    return (match.group(0), (status or "").strip())


# 对"要继续等吗"的回答：本地消化，不发给滴滴（滴滴流程里没有"继续等待"这一步）
WAIT_REPLY = re.compile(r"(继续等|继续等待|再等|等着|等一下|等等|不等了|不用等)")
# "不等了/不要车了"这类回答其实是要取消，不能和"继续等"混在一起处理
WAIT_REFUSE_WORDS = (
    "不等", "不要等", "不用等", "别等", "不需要等", "不继续等", "不要继续等",
    "不坐了", "不叫了", "不要车", "不要了", "取消", "退单", "不想要了",
)
# 明确要取消订单的说法。问句（"司机取消了吗"）不能算，见 looks_like_cancel。
_CANCEL_WORDS = (
    "取消", "退单", "不要车", "不坐了", "不叫了", "别叫了", "不要了", "不想要了",
)


def looks_like_cancel(text: str) -> bool:
    """这句是不是要取消订单；"取消了吗/司机到了吗"这类问句不算。"""

    core = (text or "").strip().strip("。！？!?，,、 ")
    if not core or len(core) > 16:
        return False
    if any(word in core for word in ("吗", "么", "没", "到哪", "多久", "查询", "还有", "怎么")):
        return False
    return any(word in core for word in _CANCEL_WORDS)


def looks_like_order_query(text: str) -> bool:
    """问"我的订单/司机接单/取消了没"：必须去查滴滴，不能重新问出发地。"""

    if not text:
        return False
    # "帮我叫个车""叫辆快车"是新下单，不是查询
    if any(word in text for word in ("叫车", "打车", "帮我叫", "叫一辆", "叫个车", "叫辆")):
        return False
    return any(
        word in text
        for word in (
            "订单", "接单", "司机", "我的车", "刚才的车", "取消了",
            "还有没有单", "车到", "还没到", "到哪了",
        )
    )
