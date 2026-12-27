import array
import asyncio
import json
import logging
import logging.handlers
import os
import re
import time
import uuid

import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect

import xiaozhi_protocol as xp
from agent import reply as agent_reply
from agent import reset as agent_reset
from agent.didi import NotUnderstood as AgentNotUnderstood
import geo
from agent.didi import awaiting_input as agent_awaiting_input
from agent.didi import last_state as agent_last_state
from agent.didi import speculate as agent_speculate
from agent.didi import conversation_id_of as agent_conversation_id
from agent.didi import subscribe_events as agent_subscribe_events
from audio.opus_codec import DEVICE_FRAME_MS, OpusDecoder, OpusStreamEncoder
from config import Config
from telecom.asr import TelecomAsrSession
from telecom.mock import MockAsrSession, MockTtsClient
from telecom.tts import shared_client

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
# 日志自己落到 gateway.log（UTF-8 追加、按大小滚动）：启动脚本的重定向每次
# 重启都会清空文件，真机测试的证据一重启就没了，没法复盘卡顿。
_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gateway.log")
_file_handler = logging.handlers.RotatingFileHandler(
    _LOG_PATH, maxBytes=20 * 1024 * 1024, backupCount=4, encoding="utf-8"
)
_file_handler.setFormatter(
    logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
)
# 同一条记录不要写两遍：模块被导入两次（python app.py 又 uvicorn 按字符串导入）
# 时会各加一个 handler，日志里每行都重复出现一次，复盘时很容易被当成两次事件。
if not any(
    isinstance(handler, logging.handlers.RotatingFileHandler)
    and getattr(handler, "baseFilename", "") == os.path.abspath(_LOG_PATH)
    for handler in logging.getLogger().handlers
):
    logging.getLogger().addHandler(_file_handler)
logger = logging.getLogger("server")

app = FastAPI(title="xiaozhi-telecom-gateway")

SENTENCE_ENDS = "。！？!?；;\n"
STREAM_FLUSH_CHARS = 80
# 这些词是对语音助手本身说的，不必转给叫车智能体。
# 英文按 ASR 常见结果收录（说 exit 常被识别成 Excite）。
EXIT_WORDS = {
    "退出", "再见", "拜拜", "不聊了", "关闭",
    "exit", "excite", "quit", "bye", "byebye", "goodbye",
}
# 唤醒词本身只是“叫我起来”，不该被当成叫车需求送去智能体（否则会播报“没听清”）
WAKE_WORDS = {
    "小美同学", "小美", "你好小智", "小智", "你好小美",
}
# 播报中识别到这些词，说明用户确实在下指令（选车型/确认/取消），
# 即使麦克风能量偏低（离得远、音量小）也应当立刻打断。
# 回声被误识别出来的碎片（"熠熠清""中心到州站"）不含这些词，不会误触发。
BARGE_IN_KEYWORDS = (
    "选", "确认", "发单", "取消", "订单", "车型", "特价", "快车", "专车", "轻享", "不要", "不用",
    # 订单在途阶段用户常说的几句：都要能在播司机信息时打断
    "司机", "还有多久", "到哪", "退单", "不用了",
)


def _looks_like_command(text: str) -> bool:
    return any(word in text for word in BARGE_IN_KEYWORDS)


def _looks_like_wake(text: str) -> bool:
    """是否只是唤醒词（含一字之差的误识别）。

    ASR 把“小美同学”识别成“小北同学”这类结果时，精确匹配会漏过去，
    这条残句送进智能体只会换来 400 和一句“抱歉，我没听清”。
    """
    if text in WAKE_WORDS:
        return True
    return len(text) <= 6 and text.startswith("小") and "同学" in text


# “取消”“确认”“选惊喜特价”这类短指令后面不会再有半句，等合并窗口和“等静音”纯属白等：
# 实测取消订单那句从开口到出文本 12.9 秒，其中最多 4 秒耗在这两段等待上。
SHORT_COMMAND_CHARS = 12


def _looks_like_short_command(text: str) -> bool:
    core = text.strip().strip("。！？!?，,、 ")
    return len(core) <= SHORT_COMMAND_CHARS and _looks_like_command(core)


# 句尾停在这些字上，几乎可以肯定后面还有半句被 ASR 切掉了
_CONTINUATION_TAILS = (
    "的", "地", "得", "在", "从", "到", "去", "和", "与", "或", "是",
    "把", "被", "给", "对", "向", "就", "也", "都", "还", "又",
    "然后", "因为", "所以", "如果", "那", "这",
)


def _needs_continuation(text: str) -> bool:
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


def _looks_like_urgent_command(text: str) -> bool:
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


def _looks_like_specific_place(text: str) -> bool:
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


def _looks_like_incomplete_place(text: str) -> bool:
    """只有两三个字又没有地名特征的短词（"苏州""园区"），不足以当起点。"""
    core = text.strip().strip("。！？!?，,、 ")
    if not core or len(core) > 3:
        return False
    if any(word in core for word in VAGUE_PLACE_OK):
        return False
    return not _looks_like_specific_place(core)


def _looks_like_new_trip(text: str) -> bool:
    """这句是不是在讲一趟新的行程（"去苏州园区站""打车到九龙医院"）。

    只认"去/到/往/回 + 地名"，且不含"从/出发"——含"从"的是在回答出发地。
    """
    if any(word in text for word in ("从", "出发", "起点")):
        return False
    return bool(re.search(r"(去|到|往|回)[\u4e00-\u9fa5]{2,}", text))


def _same_utterance(final: str, earlier: str) -> bool:
    """终稿是否就是刚才预解析的那一句（允许长一点/短一点）。"""
    a = final.strip().strip("。！？!?，,、 ").replace(" ", "")
    b = earlier.strip().strip("。！？!?，,、 ").replace(" ", "")
    if not a or not b:
        return False
    return a == b or a.startswith(b) or b in a or a in b


# 智能体的订单事件里带 emoji 和项目符号（"💡 温馨提示：• 退款将原路返回"），
# 送去合成会被念成“灯泡”“圆点”，直接抹掉。
_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF"
    "\U0001F000-\U0001F0FF\uFE0F\u20E3\u2022\u00B7]"
)


def _speakable(text: str) -> str:
    """把订单事件文本清成适合朗读的一句：去 emoji、去项目符号。"""
    cleaned = _EMOJI.sub("", text or "")
    cleaned = cleaned.replace("•", " ").replace("|", "，")
    return " ".join(cleaned.split())


# 车牌（苏EBZ3889 这类）。同一车牌 + 同一状态只播一次：
# 实测滴滴会连推两条“已为您匹配到倪师傅…1.3 公里”“…1.1 公里”，
# 文案不同但信息相同，全播出来等于让用户听两遍。
CAR_PLATE = re.compile(
    r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼]"
    r"[A-Z][A-Z0-9]{4,6}"
)


def _announce_key(text: str, status: str) -> tuple[str, str] | None:
    """同一司机同一状态只播一次的键；没车牌（例如找车阶段）返回 None。"""
    match = CAR_PLATE.search(text or "")
    if not match:
        return None
    return (match.group(0), (status or "").strip())


# 中间结果要稳定这么久才值得送去预解析（星辰会逐字往外吐，一直在变）
SPECULATE_STABLE_SECONDS = 0.25
# 预解析结果的复用时限，超过就当作过期
SPECULATE_TTL_SECONDS = 8.0
# 短句合并后再送 TTS：车型列表这类碎片句逐个请求会被星辰限流，
# 合并到 60 字左右既能保证首包快，也能把一轮的请求数压到 1~2 次
TTS_MERGE_CHARS = 60
# ASR 就绪前最多缓存 1.5 秒 16 kHz 单声道音频。
# 4G 下 ASR 会话建立要 7 秒以上，原来缓存 10 秒会把这 7 秒旧音频一次性补推，
# 旧内容被当成新话重新识别（同一句话被判成 3 轮）。只补最后 1.5 秒足够接上。
MAX_PENDING_PCM = 16000 * 2 * 3 // 2
# 缓存音频最多补推这么久以前录的。超过就直接丢掉：实测通道重试期间攒下的旧话
# （16.7 秒前的"苏州"）被补推后当成用户的最新回答，滴滴据此把"苏州站"当成出发地。
PENDING_REPLAY_MAX_AGE_SECONDS = 3.0
# 一轮对话彻底结束后静默多久收尾（秒）。叫车流程中用户可能要思考/看手机，
# 期间 ASR 没有新文本，所以留足余量，收尾后仍可用唤醒词重新开始。
IDLE_END_SECONDS = 20.0
# 智能体停在追问（等用户选车型、确认目的地）时，用户要看报价、要思考，
# 不能 20 秒就收尾回待机，否则话说到一半设备就退出本次对话了。
IDLE_END_AWAITING_SECONDS = 90.0
# 订单在途（等司机接单/车辆到达）时不能用上面两档：用户可能几分钟不说话，
# 会话一旦收尾，司机信息就再也播不出去，也没法再说“取消订单”。
IDLE_END_ORDER_SECONDS = 900.0
# 订单在途最长盯多久（秒）。滴滴侧监控上限是 30 分钟，这里取小，
# 避免设备麦克风被无限期占着。
ORDER_WATCH_MAX_SECONDS = 900.0
# 一直没有新事件时，提醒一次“司机还没接单”
ORDER_SILENT_REMIND_SECONDS = 480.0
# 定时检查间隔（秒）：提醒与盯单上限都靠它驱动
ORDER_TIMER_TICK_SECONDS = 5.0
# 主动播报前最多等用户安静多久（秒），等不到就只记日志不播
ANNOUNCE_WAIT_SECONDS = 30.0
# 主动播报前要求用户安静这么久（秒），避免和用户说话叠在一起
ANNOUNCE_QUIET_SECONDS = 0.6
# 订单事件里这些状态代表这一单已经结束，播完最后一句就收尾
ORDER_TERMINAL_WORDS = (
    "已完成", "已取消", "已支付", "已到达", "行程结束", "订单完成", "closed", "finished", "cancelled",
)
# 设备侧不做“说完自动停”，完全等星辰自己的静音判断又偏慢。这里用能量门限
# 做服务端 VAD：听到过说话后静音 2 秒，就主动给星辰发结束标记，让它立刻出终稿。
# 1.2 秒实测会把“从苏州园区东沙湖邻里中心到苏州站”从中间切断（前半句先送去
# 追问，后半句 12 秒后才到），所以保留 2 秒。
VAD_RMS_THRESHOLD = 600
# 连续多少帧（60ms/帧）超阈值才认作“用户开口”。取 3 帧 = 180ms：
# 实测用户说完话 1.7 秒后会有一帧 RMS 2834 的尾音，1 帧就推进轮次会把
# 滴滴刚返回、还没开播的回复整段作废（设备一声不响停在聆听中）。
VOICE_CONFIRM_FRAMES = 3
VAD_HANGOVER_SECONDS = 0.4
VAD_SILENCE_SECONDS = 2.0
# 中间结果已经稳定时不必等满 2 秒静音。实测「我从苏州工业园区管委会出发」：
# 说完后 2.1 秒才判静音、再等 2.7 秒终稿，而中间结果在说完 0.35 秒后就已完整。
EARLY_FINALIZE_QUIET_SECONDS = 0.8
EARLY_FINALIZE_STABLE_SECONDS = 1.2
EARLY_FINALIZE_MIN_CHARS = 6
# 收尾等终稿的时长：中间结果稳定时只需 1.5 秒，拿不到就用中间结果兜底
FINISH_TIMEOUT_STABLE = 1.5
FINISH_TIMEOUT_DEFAULT = 3.0
# 播报刚结束时麦克风里还有回声残留，这段时间不参与 VAD 判断
VAD_ECHO_GUARD_SECONDS = 0.6
# 播报结束后额外再抑制这么久。4G 下设备侧残留回声更明显：
# 实测播报刚停 2.4 秒就冒出 RMS 660~833 的三次"检测到说话"，
# 把轮次顶到第 6 轮，导致后续识别全被当成新的一轮。
VAD_POST_PLAYBACK_GUARD_SECONDS = 0.8
# 抢话判定：播报中收到 ASR 文本，且最近 2.5 秒内麦克风确实有声音，才中断播报。
# 星辰的中间结果比说话晚 1 秒以上，窗口太窄会永远判不中。
BARGE_IN_VOICE_WINDOW = 2.5
# 星辰会按标点把一句话拆成多个终稿（"帮我叫个车，从福田。" + "到绿景花园。"），
# 相邻终稿间隔小于该值视为同一句，合并后只请求一次滴滴
MERGE_GAP_SECONDS = 1.2
# 合并窗口：等这么久看后面还有没有半句
MERGE_DELAY_SECONDS = 0.45
# 上一轮停在追问时，用户回答很短，窗口收到 0.2 秒
MERGE_DELAY_ANSWER_SECONDS = 0.2
# 合并窗口到点后，若麦克风仍在拾到人声，就继续等（最多这么久），
# 避免把用户还没说完的半句提前送进流程。
MERGE_HOLD_QUIET_SECONDS = 0.35
MERGE_HOLD_MAX_SECONDS = 4.0
# 续句等待：终稿到齐后再等等看还有没有后半句。星辰给终稿比人说话快，
# 实测"我出发的地方是在苏州工业园区的。"之后 1.5 秒才吐出"东沙湖邻里"，
# 半句直接送进流程就会拿区级地名去搜上车点。
# 文本静默这么久才算说完；句尾是"的/在/去"这类虚词时至少等这么久。
SENTENCE_RESUME_QUIET_SECONDS = 0.4
SENTENCE_RESUME_HOLD_SECONDS = 1.2
# 播报中直接按能量打断：连续 300ms 超过该值即抢话。
# 实测说话峰值 784~5325，回声残留只有 263，门限取 650 即可区分。
BARGE_IN_RMS = 650
BARGE_IN_FRAMES = 5
# 音频推送节奏（相对实时帧时长的系数）。设备解码队列仅 40 帧（2.4 秒），
# 满了会丢帧；0.99 相当于每分钟多推约 0.6 秒，既不涨满队列也能吸收网络抖动。
AUDIO_PACE_FACTOR = 0.99
# 合成端与发送端之间的缓冲上限（帧数）。60ms 一帧，300 帧约 18 秒音频，
# 用来吸收“星辰合成忽快忽慢”的波动，内存约 0.9MB。
FRAME_QUEUE_MAX = 300
# 星辰 TTS 从收到文字到吐出首包音频的最长等待（秒）。合成长度越久首包越晚，
# 固定 5 秒会把正常但稍慢的整段播报直接丢掉（66 字实测首包就超过 5 秒），
# 所以按字数放宽：12 秒起，每 20 字加 1 秒，最多 20 秒。
TTS_FIRST_CHUNK_TIMEOUT = 12.0
TTS_FIRST_CHUNK_TIMEOUT_MAX = 20.0
TTS_FIRST_CHUNK_CHARS_PER_SECOND = 20
# 已经开始出声后，两包音频之间允许的最长间隔（秒），这才代表真的卡死。
# 星辰偶发卡顿实测约 5 秒（报价长句因此被丢掉半段），放宽到 8 秒续上，
# 真断连时最多多等 3 秒。
TTS_CHUNK_TIMEOUT = 8.0
# 开播前先攒这么多帧（60ms/帧，8 帧约 0.48 秒）。星辰合成实测约 0.95 倍实时，
# 长句播到尾声会差出 0.7 秒；不预缓冲就会在句子后段断一下。
# 原来取 15 帧（0.9 秒），实测首帧因此又多等 0.9 秒（距文字下发 1.75 秒才出声）；
# 报价文案压缩后单段变短，折中取 0.48 秒，首帧提前约 0.45 秒。
PREBUFFER_FRAMES = 8
# 预缓冲最长等多久（秒）：短句合成完就直接开播，不能被这个值拖住
PREBUFFER_MAX_WAIT = 2.0
# 进入播报后等第一帧音频的最长时间。星辰首包要 1 秒以上，这段时间队列是空的，
# 绝不能当成“播完了”去下发 tts stop，否则设备退回聆听态，随后到达的整段音频
# 会被设备丢弃（表现为开头好几句话没有声音）。
SPEAK_START_TIMEOUT = 15.0
# 识别通道“看着还在、其实已僵死”的判据（秒）。4G 空闲久了服务端会悄悄断开，
# 客户端收不到 close 帧；用户说话后通道长时间毫无回应就当它死了重建。
# 实测那次整整 58 秒没有回应，用户的一句话被完全吞掉，设备一直停在聆听中。
ASR_IDLE_REBUILD_SECONDS = 20.0
# 每一段文字是独立合成、独立编码的，段与段接缝处的波形是硬切，
# 设备解码出来就是一声"啪"（两个字中间的爆音）。用 8 毫秒线性淡入淡出抹平。
FADE_MS = 8
# —— 播报卡顿/吃字取证（只统计、不改播报行为）——
# 合成音频里连续静音超过这么久，听感上就是一次"卡一下"
SILENCE_WINDOW_MS = 20
SILENCE_LEVEL = 200
SILENCE_GAP_MIN_MS = 300
# 固定短话术的预合成缓存：第二次说同一句时直接用上次的 opus 帧，
# 屏幕显示文字的同时就能出声，不用再等 0.9 秒的星辰合成。
SPEECH_CACHE_MAX_CHARS = 40
SPEECH_CACHE_MAX_ENTRIES = 40
_SPEECH_CACHE: dict[str, list[bytes]] = {}
# 句内静音压缩：合成音频里超过这个长度的内部停顿只保留这么长。
# 星辰实测会在句中留 0.42 秒空白，听起来就是"卡一下"，压到 0.2 秒既听不出
# 停顿又能省掉一半空等。
SILENCE_KEEP_MS = 200
# 4G 掉线时如果正播到一半，按 device_id 记下这段文字；设备重连后补播一次。
# 链路断了没法凭空恢复，但至少别让用户漏掉已经报价的内容。
INTERRUPTED_SPEECH_TTL_SECONDS = 120.0
_INTERRUPTED_SPEECH: dict[str, tuple[str, float]] = {}
# 设备 -> 最近一次追问（"请告诉我你的出发位置："这类）。断线重连或智能体没听懂时，
# 按原话把问题重问一遍，而不是笼统说一句"抱歉，我没听清"。
PENDING_PROMPT_TTL_SECONDS = 600.0
PENDING_PROMPT_MAX_CHARS = 80
_PENDING_PROMPTS: dict[str, tuple[str, float]] = {}
# 两包合成音频间隔超过这么久，说明是星辰那一侧在憋音频（不是我们发得慢）
TTS_CHUNK_GAP_WARN = 1.0
# 相邻两帧 Opus 的下发间隔超过这么久，说明发送端被饿住了
SEND_STALL_WARN = 0.3


# 流程保留期：设备离开（回待机/掉线）后，叫车流程在滴滴侧保留这么久，
# 期间用户再唤醒可以接着说"选特惠快车"，不必从目的地重新讲。
FLOW_KEEP_SECONDS = 600.0
_FLOW_KEEP_UNTIL: dict[str, float] = {}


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


def _first_loud(pcm: bytes, rate: int, threshold: int = 200, margin_ms: int = 20) -> int | None:
    """返回第一个有声样本的位置（保留声响前 20ms 余量），整段静音时返回 None。"""
    samples = memoryview(pcm[: len(pcm) // 2 * 2]).cast("h")
    margin = rate * margin_ms // 1000
    for index, sample in enumerate(samples):
        if abs(sample) >= threshold:
            return max(0, index - margin)
    return None


def _last_loud(pcm: bytes, rate: int, threshold: int = 200, margin_ms: int = 60) -> int | None:
    """返回最后一个有声样本之后的位置（保留 60ms 尾音），整段静音时返回 None。"""
    samples = memoryview(pcm[: len(pcm) // 2 * 2]).cast("h")
    margin = rate * margin_ms // 1000
    for index in range(len(samples) - 1, -1, -1):
        if abs(samples[index]) >= threshold:
            return min(len(samples), index + margin)
    return None


def _fade_edges(pcm: bytes, samples: int, *, fade_in: bool) -> bytes:
    """给 16 bit 单声道 PCM 的头或尾做线性淡变，抹平拼接处的爆音。"""
    buf = bytearray(pcm)
    total = len(buf) // 2
    count = min(samples, total)
    if count <= 0:
        return bytes(buf)
    view = memoryview(buf).cast("h")
    for i in range(count):
        index = i if fade_in else total - count + i
        gain = (i / count) if fade_in else ((count - i) / count)
        view[index] = int(view[index] * gain)
    return bytes(buf)


class _SilenceScan:
    """统计合成音频内部的静音段，用来区分卡顿来自"音频本身"还是"播放/网络"。

    只统计、不改音频：每 20ms 取窗口峰值，低于门限算静音，连续静音超过
    SILENCE_GAP_MIN_MS 记一处。用户听到卡顿时，如果这里也报"段内静音"，
    说明星辰回来的音频中间本来就是空的（我们没丢帧也救不回来）；
    如果这里是 0，卡顿就发生在下发/设备播放侧。
    """

    def __init__(self, rate: int):
        self.step = max(1, rate * SILENCE_WINDOW_MS // 1000)
        self.step_bytes = self.step * 2
        self.carry = b""
        self.run_ms = 0
        self.gaps: list[float] = []

    def feed(self, pcm: bytes) -> None:
        data = self.carry + pcm if self.carry else pcm
        usable = len(data) // self.step_bytes * self.step_bytes
        self.carry = bytes(data[usable:])
        view = memoryview(data[:usable]).cast("h")
        for start in range(0, len(view), self.step):
            window = view[start : start + self.step]
            if max(window) < SILENCE_LEVEL and min(window) > -SILENCE_LEVEL:
                self.run_ms += SILENCE_WINDOW_MS
                continue
            self._flush()

    def _flush(self) -> None:
        if self.run_ms >= SILENCE_GAP_MIN_MS:
            self.gaps.append(self.run_ms / 1000.0)
        self.run_ms = 0

    def result(self) -> tuple[int, float, float]:
        """返回（段内静音处数, 合计秒, 最长秒）。"""
        self._flush()
        if not self.gaps:
            return 0, 0.0, 0.0
        return len(self.gaps), sum(self.gaps), max(self.gaps)


class _SilenceSqueeze:
    """把句子内部过长的静音压短。

    只压缩句中静音：每 20ms 取窗口峰值判断，一段静音只保留前 SILENCE_KEEP_MS，
    其余样本直接丢掉。句首句尾的静音由 _first_loud/_last_loud 负责，这里不动，
    否则会把整句开头切得太硬。
    """

    def __init__(self, rate: int, keep_ms: int = SILENCE_KEEP_MS):
        self.step = max(1, rate * SILENCE_WINDOW_MS // 1000)
        self.step_bytes = self.step * 2
        self.keep_steps = max(1, keep_ms // SILENCE_WINDOW_MS)
        self.carry = b""
        self.run = 0

    def process(self, pcm: bytes) -> bytes:
        data = self.carry + pcm if self.carry else pcm
        usable = len(data) // self.step_bytes * self.step_bytes
        self.carry = bytes(data[usable:])
        view = memoryview(data[:usable]).cast("h")
        out = bytearray()
        for start in range(0, len(view), self.step):
            window = view[start : start + self.step]
            if max(window) < SILENCE_LEVEL and min(window) > -SILENCE_LEVEL:
                self.run += 1
                if self.run > self.keep_steps:
                    continue
            else:
                self.run = 0
            out += window.tobytes()
        return bytes(out)

    def flush(self) -> bytes:
        rest, self.carry = self.carry, b""
        return bytes(rest)


class _DeClicker:
    """抹平合成流内部的单点阶跃。

    星辰给长句自行拼接多个音块，接缝处波形不连续，解码出来就是“叭”的一声
    （实测出现在句中 8.25s / 11.61s，阶跃约 0.26）。这里逐样本检查相邻差值，
    超过门限就把其后的一小段从上一个样本线性过渡过去，把台阶变成斜坡。
    """

    def __init__(self, fade_samples: int, threshold: float = 0.25):
        self.fade = fade_samples
        self.threshold = threshold * 32768
        self.prev: int | None = None
        # 末尾留一小段不发出去，保证斜坡不会被块边界截断
        self.carry = bytearray()

    def process(self, pcm: bytes) -> bytes:
        buf = bytes(self.carry) + pcm
        samples = list(memoryview(buf).cast("h"))
        total = len(samples)
        emit = max(0, total - self.fade)
        out = samples[:emit]
        prev = self.prev
        for i in range(emit):
            sample = out[i]
            if prev is not None and abs(sample - prev) >= self.threshold:
                span = min(self.fade, emit - i)
                for k in range(span):
                    weight = (k + 1) / (span + 1)
                    out[i + k] = int(out[i + k] * weight + prev * (1 - weight))
            prev = out[i]
        self.prev = prev
        self.carry = bytearray(buf[emit * 2 :])
        return array.array("h", out).tobytes()

    def flush(self) -> bytes:
        rest = bytes(self.carry)
        self.carry.clear()
        return rest


def ota_payload() -> dict:
    return {
        "websocket": {
            "url": Config.PUBLIC_WS_URL,
            "token": Config.WS_TOKEN,
            "version": Config.PROTOCOL_VERSION,
        },
        "server_time": {
            "timestamp": int(time.time() * 1000),
            "timezone_offset": 480,
        },
    }


@app.api_route("/xiaozhi/ota/", methods=["GET", "POST"])
@app.api_route("/xiaozhi/ota", methods=["GET", "POST"])
async def ota(_: Request):
    return ota_payload()


class DeviceSession:
    def __init__(self, websocket: WebSocket, device_id: str):
        self.ws = websocket
        self.device_id = device_id
        self.session_id = uuid.uuid4().hex
        # 设备↔滴滴流程的绑定键。必须用 device_id 而不是 session_id：
        # 4G 掉线后设备重连会拿到新的 session_id，用 session_id 绑定的话
        # 网关会以为这是全新对话，"等选车型/等出发地"的流程全丢，用户必须
        # 从头再说一遍目的地。
        self.flow_key = device_id or self.session_id
        self.version = 1
        self.decoder = OpusDecoder()
        self.tts = None
        self.asr: TelecomAsrSession | None = None
        self.asr_task: asyncio.Task | None = None
        self.tts_queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
        self.tts_worker: asyncio.Task | None = None
        self.send_worker: asyncio.Task | None = None
        self.agent_lock = asyncio.Lock()
        self.send_lock = asyncio.Lock()
        self.abort_event = asyncio.Event()
        self.speaking = False
        self.listening = False
        self.timestamp = 0
        # 音频按帧时长匀速下发的时间点（秒，monotonic）
        self._next_audio_at = 0.0
        self.pending_replies = 0
        # ASR 会话建立前收到的音频先缓存，就绪后补推，避免用户开口第一句被丢掉
        self.pending_pcm = bytearray()
        # 缓存里最后一帧的时间，用来丢弃过期音频（过期的补推会被当成新回答）
        self._pending_at = 0.0
        # 抢话补发保护期：设备本地打断时会先发 abort、紧接着补发播报期攒下的
        # 最后 1 秒麦克风音频，这批帧会早于 listen start 到达。到这个时间点之前
        # 不能按“新一轮开始”把 pending 缓存清掉，否则打断时说的话又丢了。
        self._pending_keep_until = 0.0
        # 上一轮是否在问用户“从哪里出发”
        self._asked_origin = False
        # 重连后是否已经检查过能否接回上一单
        self._resume_checked = False
        # 识别通道建立期间用户已经说完话，建好后要补一次收尾
        self._deferred_finalize = False
        # 最后一次有效对话活动（ASR 出文字 / 智能体回复 / 播报结束）。
        # 设备进入聆听态后会一直推麦克风音频，不能拿“收不到音频”当空闲依据。
        self.last_activity = time.monotonic()
        self.idle_task: asyncio.Task | None = None
        # 服务端 VAD：判断用户这一句是否已经说完
        self._vad_speaking = False
        self._vad_last_voice = 0.0
        self._utterance_has_speech = False
        self._utterance_finalized = False
        self._finalizing = False
        self._vad_ignore_until = 0.0
        self._utterance_peak = 0.0
        self._last_loud_at = 0.0
        # 最近一次中间结果的时间，用来判断“文本已稳定，可以提前收尾”
        self._partial_at = 0.0
        self._barging = False
        self._opening_asr = False
        self._asr_retry_at = 0.0
        # 识别通道最近一次“有动静”的时间（收到中间结果/终稿，或刚建立）。
        # 播报期间设备不上行，通道会闲置几十秒；星辰那边早已把连接关掉，
        # 但我们这边 recv 感知不到，用户一开口就是“推上去没任何回应”。
        self._asr_active_at = 0.0
        # 连续超阈值的帧数：满 VOICE_CONFIRM_FRAMES 才认作"用户开口"并推进轮次
        self._voice_frames = 0
        # 自愈重建的限流时刻（重建后 30 秒内不再因为"无回应"重建）
        self._asr_rebuild_at = 0.0
        self._speaking_frames = 0
        self._barge_frames = 0
        self._barge_peak = 0.0
        self._speak_peak_rms = 0.0
        # 同一句话被星辰拆成多个终稿时，先攒在这里合并
        self._pending_text = ""
        self._pending_turn = -1
        self._pending_at = 0.0
        self._pending_task: asyncio.Task | None = None
        # 最近一次收到 ASR 文本（中间结果或终稿）的时间：续句等待靠它判断说完没有
        self._asr_text_at = 0.0
        self._waiting_resume = False
        # 本轮回复已经下发过的各段文字，用于断线后补播
        self._reply_texts: list[str] = []
        self._replay_text = ""
        # 连续"智能体没听懂"的次数，用来判断流程是不是已经断了
        self._not_understood_streak = 0
        # 提前解析：中间结果先送一次“只解析、不执行”，终稿指纹一致才复用
        self._spec_text = ""
        self._spec_task: asyncio.Task | None = None
        self._spec_fp = ""
        self._spec_fp_at = 0.0
        self._spec_done_text = ""
        # 中间结果日志：只在文本变化时打，避免逐字刷屏
        self._logged_partial = ""
        # 订单在途：订阅司机信息、主动播报
        self._order_task: asyncio.Task | None = None
        self._order_timer: asyncio.Task | None = None
        self._order_since = 0
        self._order_started_at = 0.0
        self._order_event_at = 0.0
        self._order_reminded = False
        self._announced: set[tuple[int, str]] = set()
        self._announced_plates: set[tuple[str, str]] = set()
        # 是否已经匹配到司机（决定“还没接单”提醒要不要发）
        self._driver_seen = False
        # 设备播放进度比下发慢的那一截，用于收尾前等它播完
        self._device_lag = 0.0
        self._last_audio_end_at = 0.0
        # 统计：本片段实际下发的帧数与因轮次变化被丢弃的帧数
        self._frames_sent = 0
        self._frames_dropped = 0
        # 取证：本片段的发送停顿（相邻两帧下发间隔超标）次数与合计时长
        self._send_stalls = 0
        self._send_stall_total = 0.0
        self._last_audio_sent_at = 0.0
        # 本段文字下发时刻，用来量"屏幕出字 → 第一帧音频"这一段
        self._text_sent_at = 0.0
        self.reply_tasks: set[asyncio.Task] = set()
        self.reply_turns: dict[asyncio.Task, int] = {}
        # 用户每说一句（每条 ASR 会话）就是一轮节点，用来丢弃上一轮没播完的回复
        self.turn_id = 0
        # 最近一次入队的回复属于哪一轮；新一轮开始时据此判断要不要丢弃旧队列
        self._last_reply_turn: int | None = None
        self.send_failed = False
        # 播报代号：打断时自增，正在播的那一段会立刻退出
        self._playback_id = 0
        # 合成与发送解耦：合成（星辰约 0.94~1.17 倍实时）先攒进这里，
        # 发送端按帧速匀速取用，避免“合成慢于播放”时中途断粮出现停顿
        self.frame_queue: asyncio.Queue[tuple] = asyncio.Queue(maxsize=FRAME_QUEUE_MAX)
        # 本段播报是否已经开始下发音频（开始前要先攒一小段预缓冲）
        self._playback_started = False
        # 进入播报的时间，用来判断“还在等首包”而不是“已经播完”
        self._speak_started_at = 0.0
        # 合成端当前是否有句子正在合成（预缓冲据此判断“攒不够也能开播”）
        self._tts_busy = False
        # 本轮对话是否已收尾（设备回待机，但连接保留）
        self.ended = False
        # 智能体说这一单已经走完（awaiting_input=False），播完最后一句就收尾
        self.conversation_done = False
        self.keepalive_task: asyncio.Task | None = None

    async def run(self):
        hello = json.loads(await asyncio.wait_for(self.ws.receive_text(), timeout=10))
        if hello.get("type") != "hello":
            raise RuntimeError("首条消息不是 hello")

        self.version = int(hello.get("version") or 1)
        self.device_id = self.device_id or hello.get("client_id", "")
        logger.info("设备已连接: device=%s version=%s", self.device_id, self.version)
        # 固件在 hello 里带上了 CAT1 的 cereg（tac/ci）与 csq/imei，换算成城市/坐标
        board = hello.get("board") or {}
        try:
            forwarded = self.ws.headers.get("x-forwarded-for", "")
        except Exception:
            forwarded = ""
        if forwarded:
            # 走反向代理时真实公网 IP 只在 X-Forwarded-For 里
            client_ip = forwarded.split(",")[0].strip()
        else:
            try:
                client_ip = self.ws.client.host if self.ws.client else ""
            except Exception:
                client_ip = ""
        asyncio.create_task(geo.resolve(self.device_id, board, client_ip))

        self.tts = (
            MockTtsClient(Config.TELECOM_TTS_SAMPLE_RATE)
            if Config.TELECOM_MOCK
            else shared_client()
        )
        # 下发给设备的输出采样率需与 TTS 保持一致，避免设备端重采样
        await self.send_json(
            xp.server_hello(
                self.session_id, sample_rate=Config.TELECOM_TTS_SAMPLE_RATE
            )
        )
        self.tts_worker = asyncio.create_task(self._tts_loop())
        self.send_worker = asyncio.create_task(self._send_loop())
        self.idle_task = asyncio.create_task(self._idle_watchdog())
        self.keepalive_task = asyncio.create_task(self._keepalive())

        while True:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                await self._on_audio(message["bytes"])
            elif message.get("text") is not None:
                await self._on_json(message["text"])

    async def _on_audio(self, data: bytes):
        opus = xp.unpack_audio(data, self.version)
        try:
            pcm = self.decoder.decode(opus)
        except Exception:
            logger.warning("Opus 解码失败，丢弃一帧")
            return
        if self.asr is not None:
            self.asr.push_pcm(pcm)
        elif self.listening or time.monotonic() < self._pending_keep_until:
            # 只保留最新的 1.5 秒。原来缓存满了就不再追加，留下的反而是最早的
            # 那段音频，通道重建后补推时等于把十几秒前的旧话当成新回答。
            # 设备抢话时会先发 abort、再把打断前的 1 秒补发上来，这批帧在保护
            # 窗口内即使还没有识别通道也要先收下（否则被打断时说的话直接丢）。
            self.pending_pcm.extend(pcm)
            del self.pending_pcm[:-MAX_PENDING_PCM]
            self._pending_at = time.monotonic()
        self._track_speech(pcm)
        if self.speaking:
            self._speaking_frames += 1

    def _track_speech(self, pcm: bytes):
        """按帧能量做简易 VAD：静音满 2 秒结束本句；播报中则判断是否被用户打断。"""
        samples = memoryview(pcm).cast("h")
        if not samples:
            return
        now = time.monotonic()
        rms = (sum(s * s for s in samples) / len(samples)) ** 0.5
        if rms >= VAD_RMS_THRESHOLD:
            self._last_loud_at = now
            # 用户已经在说话，只是星辰还没出文本。不刷活动时间的话，空闲巡检
            # 会在 20 秒到点直接收尾，把还没识别完的这一句连同会话一起掐掉
            # （实测 21:42:11 说话、21:42:18 被判空闲结束，一个字都没返回）。
            self.last_activity = now

        # 播报中用户的说话只能通过 ASR 文本触发打断，这里记下“刚才确实有声音”
        if self.speaking:
            # 播报中检测持续语音（AEC 已开启，回声很低）：不等 ASR 文本，
            # 连续 300ms 高能量就判定抢话，否则要等星辰出中间结果，慢 1 秒以上
            self._speak_peak_rms = max(self._speak_peak_rms, rms)
            if rms >= BARGE_IN_RMS:
                # 这里只累计帧数，确认是抢话后再由 _barge_in 作废本节点。
                # 之前在这里就自增 turn_id，一帧回声/噪声就把整段播报判死，
                # 后续音频全被当作旧节点丢弃（表现为设备一声不响、也不收尾）。
                if self._barge_frames == 0:
                    self._barge_peak = 0.0
                self._barge_frames += 1
                self._barge_peak = max(self._barge_peak, rms)
                if self._barge_frames >= BARGE_IN_FRAMES and not self._barging:
                    self._barge_frames = 0
                    asyncio.create_task(self._barge_in())
            else:
                self._barge_frames = 0
            return
        if self._finalizing:
            return
        if now < self._vad_ignore_until:
            return

        if rms >= VAD_RMS_THRESHOLD:
            self._voice_frames += 1
            if self._voice_frames == VOICE_CONFIRM_FRAMES:
                # 用户开口 = 新的一个节点，上一节点没播完的回复要作废。
                # 必须连续 180ms 才认：实测用户说完出发地后 1.7 秒内有一帧
                # RMS 2834 的尾音，旧逻辑立刻把轮次推上去，滴滴刚返回的
                # 报价回复被当成上一节点直接丢弃，一句都不播，设备就干等。
                self.turn_id += 1
                logger.info("检测到说话（RMS %.0f），进入第 %s 轮", rms, self.turn_id)
            self._vad_speaking = True
            self._vad_last_voice = now
            if not self._utterance_has_speech:
                self._utterance_peak = 0.0
            self._utterance_peak = max(self._utterance_peak, rms)
            self._utterance_has_speech = True
            self._utterance_finalized = False
            return

        if self._vad_speaking and now - self._vad_last_voice >= VAD_HANGOVER_SECONDS:
            self._vad_speaking = False
            self._voice_frames = 0

        # 中间结果已经完整且稳定：不用等满 2 秒静音，直接收尾（省 1~2 秒）
        if (
            self._utterance_has_speech
            and not self._utterance_finalized
            and not self._finalizing
            and now - self._vad_last_voice >= EARLY_FINALIZE_QUIET_SECONDS
            and self.asr is not None
            and self.asr.has_unemitted()
            and len(self.asr.last_partial) >= EARLY_FINALIZE_MIN_CHARS
            and now - self._partial_at >= EARLY_FINALIZE_STABLE_SECONDS
        ):
            self._utterance_has_speech = False
            logger.info(
                "VAD：中间结果已稳定（静音 %.1f 秒，%d 字），提前收尾",
                now - self._vad_last_voice,
                len(self.asr.last_partial),
            )
            asyncio.create_task(self._finalize_utterance())
            return

        if (
            self._utterance_has_speech
            and not self._vad_speaking
            and not self._utterance_finalized
            and now - self._vad_last_voice >= VAD_SILENCE_SECONDS
        ):
            self._utterance_has_speech = False
            # 星辰会按语义断句（res_status=3），这里只在它没断干净时补一刀。
            # 每次停顿都强制收尾会重建会话（实测 5.9 秒空窗）并把句子切成碎片。
            if self.asr is not None and self.asr.has_unemitted():
                asyncio.create_task(self._finalize_utterance())
            else:
                logger.debug("静音 %.1fs，星辰已出终稿，保持会话不重建", VAD_SILENCE_SECONDS)

    def _should_barge_in(self) -> bool:
        """播报中是否该让用户打断：要求刚才 0.5 秒内麦克风确实有声音。

        只看 ASR 文本会误伤——上一句的迟到结果也会在这时到达。
        """
        return (
            self.speaking
            and not self._barging
            and not self.abort_event.is_set()
            and time.monotonic() - self._last_loud_at < BARGE_IN_VOICE_WINDOW
        )

    async def _barge_in(self):
        """用户抢话：立刻掐掉当前播报和还没播的句子，不用等整段播完。"""
        if not self.speaking or self._barging:
            return
        self._barging = True
        try:
            logger.info("检测到用户抢话，立即停止播报（播报期峰值 RMS %.0f）", self._speak_peak_rms)
            self.turn_id += 1
            self._playback_id += 1
            for task in list(self.reply_tasks):
                task.cancel()
            self._drain_tts_queue()
            if self.speaking:
                self.speaking = False
                await self.send_json(
                    xp.tts_message("stop", self.session_id, reason="interrupt")
                )
            # 打断的这句话按新的一句重新计静音
            self._vad_speaking = False
            self._utterance_has_speech = False
            self._utterance_finalized = False
        finally:
            self._barging = False

    async def _finalize_utterance(self):
        """用户停顿时主动收尾这一句：给星辰发 rec_status=2，逼它立刻出终稿。

        星辰同一设备只允许一条识别连接，所以必须等旧会话彻底关掉再建新的，
        否则新连接会被 1002 拒绝。
        """
        session = self.asr
        if session is None or self._finalizing:
            if session is None and self._opening_asr:
                # 用户说完了、但识别通道还在建：记下来，建好后立刻补收尾。
                # 否则这一句会被静默丢掉，表现就是"说完话没有任何回应"。
                self._deferred_finalize = True
                logger.info("识别通道建立中，等建好后再收尾")
            return
        # 中间结果已稳定的句子，终稿一般 0.5 秒内就到，不必等满 3 秒
        stable = (
            session.has_unemitted()
            and len(session.last_partial) >= EARLY_FINALIZE_MIN_CHARS
            and time.monotonic() - self._partial_at >= EARLY_FINALIZE_STABLE_SECONDS
        )
        logger.info("VAD：静音收尾，主动结束本句识别（峰值 RMS %.0f）", self._utterance_peak)
        self._finalizing = True
        self.asr = None
        try:
            await session.finish(
                timeout=FINISH_TIMEOUT_STABLE if stable else FINISH_TIMEOUT_DEFAULT
            )
        finally:
            self._finalizing = False
        if self.listening:
            self.asr_task = asyncio.create_task(self._open_asr())

    async def _on_json(self, text: str):
        message = json.loads(text)
        message_type = message.get("type")
        if message_type == "listen":
            state = message.get("state")
            # 自动化测试用：device-id 以 debug- 开头的连接可以直接注入一句用户话，
            # 跳过 ASR 但完整走"智能体 → TTS → Opus 下发"的下行链路
            injected = (message.get("text") or "").strip()
            if injected and self.device_id.startswith("debug-"):
                logger.info("调试注入用户语句：%s", injected)
                self.turn_id += 1
                self.listening = True
                await self._on_sentence(injected)
                return
            if state == "start":
                logger.info("设备开始聆听：mode=%s", message.get("mode"))
                await self._start_listening()
            elif state == "stop":
                await self._stop_listening()
        elif message_type == "abort":
            await self._abort()
        elif message_type == "mcp":
            logger.info("收到设备 MCP 消息，当前网关未使用设备工具")

    async def _start_listening(self):
        self.abort_event.clear()
        self.listening = True
        self.ended = False
        self.last_activity = time.monotonic()
        # 设备抢话补发的音频紧跟在 abort 之后到达，可能比这条 listen start 更早，
        # 已经进了 pending 缓存；保护期内不清，交给识别通道建好后补推。
        if time.monotonic() >= self._pending_keep_until:
            self.pending_pcm.clear()
        self.turn_id += 1
        # 用户抢话：停止当前播报。只有真的在播报时才断开 TTS 连接，
        # 正常多轮对话要复用这条连接（星辰新建连接约一半概率被 1002 拒绝）
        if self.speaking:
            self.speaking = False
            self._playback_id += 1
            self._vad_ignore_until = time.monotonic() + VAD_ECHO_GUARD_SECONDS
            await self.send_json(
                xp.tts_message("stop", self.session_id, reason="interrupt")
            )
            if self.tts is not None:
                asyncio.create_task(self.tts.close())
        self._drain_tts_queue()
        self._vad_speaking = False
        self._utterance_has_speech = False
        self._utterance_finalized = False

        if self.asr is not None:
            await self.asr.close()
            self.asr = None
        self.asr_task = asyncio.create_task(self._open_asr())
        self._reply_texts.clear()
        # 上一轮如果被 4G 断线掐在播报中途，这里拿到那段文字，接回来先说一遍
        self._replay_text = self._take_interrupted_speech()
        await self._resume_flow_if_any()
        if self._replay_text:
            text = self._replay_text
            self._replay_text = ""
            logger.info("断线补播：%s", text[:30])
            await self.tts_queue.put(
                (self.turn_id, f"刚才网络断了，我再说一遍。{text}")
            )

    def _take_interrupted_speech(self) -> str:
        item = _INTERRUPTED_SPEECH.pop(self.device_id, None)
        if not item:
            return ""
        text, at = item
        if time.monotonic() - at > INTERRUPTED_SPEECH_TTL_SECONDS:
            return ""
        return text

    def _remember_prompt(self, text: str):
        """记下最近一次追问，断线重连或没听懂时按原话再问一遍。"""

        value = (text or "").strip()
        if not value or len(value) > PENDING_PROMPT_MAX_CHARS:
            return
        if not value.endswith(("：", ":", "？", "?")):
            return
        _PENDING_PROMPTS[self.device_id] = (value, time.monotonic())

    def _pending_prompt(self, consume: bool = False) -> str:
        item = _PENDING_PROMPTS.get(self.device_id)
        if not item:
            return ""
        text, at = item
        if time.monotonic() - at > PENDING_PROMPT_TTL_SECONDS:
            _PENDING_PROMPTS.pop(self.device_id, None)
            return ""
        if consume:
            _PENDING_PROMPTS.pop(self.device_id, None)
        return text

    async def _resume_flow_if_any(self):
        """设备重连后把没走完的叫车流程接回来。

        4G 掉线时设备会回待机、重连后拿到新的 session_id。流程本身存在滴滴那边
        （按 device_id 绑定），所以这里只要认出“上一单还没结束”，就能让用户
        接着说“选特惠快车”，不必从目的地重新讲一遍。
        """
        if self._resume_checked:
            return
        self._resume_checked = True
        if self._replay_text:
            # 已经要补播被掐断的那段内容了，别再叠一句"我们接着刚才的叫车"
            return
        if time.monotonic() >= _FLOW_KEEP_UNTIL.get(self.flow_key, 0.0):
            # 流程已过期（或本来就没有未完成的单），不做任何提示
            return
        state = agent_last_state(self.flow_key)
        stage = state.get("stage")
        if stage == "ordered":
            logger.info("重连恢复：订单在途，重新订阅司机信息")
            await self._start_order_watch()
            await self.tts_queue.put((self.turn_id, "你的订单还在进行中，有司机接单我会告诉你。"))
        elif stage == "awaiting_input" and state.get("awaiting_input"):
            prompt = self._pending_prompt(consume=True)
            if prompt:
                # 断线时最后问的是"你在哪个城市"，用户下一句"我在苏州"就是回答它。
                # 不把原问题重播出来，用户根本不知道自己该说什么。
                logger.info("重连恢复：重播上一轮追问「%s」", prompt[:20])
                await self.tts_queue.put(
                    (self.turn_id, f"刚才网络断了，我再说一遍。{prompt}")
                )
            else:
                logger.info("重连恢复：流程停在追问，等用户接着说")
                await self.tts_queue.put((self.turn_id, "我们接着刚才的叫车，你想选哪种车？"))

    async def _pause_asr_for_playback(self):
        """进入播报时关掉识别通道。

        设备播报期间不上行音频（固件侧 SetUploadPaused），通道会空转几十秒。
        实测一轮 25 秒的报价播报里，星辰把通道关了两次（"星辰 ASR 连接已关闭"）；
        重建出来的新通道又在随后 58 秒空窗里失效，但这次我们感知不到，
        用户开口后音频推上去一句回应都没有，设备就一直停在“聆听中”。
        播报结束会由 _maybe_finish_playback 立刻重建，用户开口前通道已就绪。
        """
        session = self.asr
        self.asr = None
        task = self.asr_task
        self.asr_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if session is not None:
            asyncio.create_task(session.close())
            logger.info("播报开始，关闭识别通道（播报期间没有上行音频）")

    async def _open_asr(self):
        # 星辰对新连接不稳定（常以 1002 拒绝握手），失败必须换连接重试；
        # 否则聆听期间没有识别通道，用户说的话只会堆在缓存里，表现为“没拾音”。
        if self._opening_asr:
            return
        self._opening_asr = True
        holder: dict[str, object] = {}

        async def _on_session_end() -> None:
            await self._on_asr_end(holder.get("s"))

        try:
            for attempt in range(6):
                if not self.listening or self.asr is not None:
                    return
                if Config.TELECOM_MOCK:
                    session = MockAsrSession(
                        on_partial=self._on_partial,
                        on_sentence=self._on_sentence,
                        on_end=_on_session_end,
                    )
                else:
                    session = TelecomAsrSession(
                        on_partial=self._on_partial,
                        on_sentence=self._on_sentence,
                        on_end=_on_session_end,
                        device_uuid=self.device_id,
                    )
                holder["s"] = session
                t_attempt = time.monotonic()
                try:
                    await session.start()
                except Exception as exc:
                    logger.warning(
                        "星辰 ASR 会话建立失败（耗时 %.1f 秒，%s），重试 %s/6",
                        time.monotonic() - t_attempt,
                        exc,
                        attempt + 1,
                    )
                    await asyncio.sleep(0.2 * (attempt + 1))
                    continue
                if not self.listening or self.asr is not None or self.speaking:
                    # 收尾过程中用户又开始说话，或者已经进入播报（播报期不上行），
                    # 多开的那条会话直接丢掉
                    await session.close()
                    return
                self.asr = session
                # 把会话建立期间缓存的音频补进去。
                # 但缓存音频如果已经过期（通道重试期间攒的旧话），补推进去会被
                # 当成用户的最新回答：实测 16.7 秒前的"苏州"被当成出发地，
                # 滴滴据此搜出"苏州站"当起点。过期的直接丢掉。
                if self.pending_pcm:
                    age = time.monotonic() - self._pending_at
                    if age > PENDING_REPLAY_MAX_AGE_SECONDS:
                        logger.info("补推跳过：缓存音频已过期 %.1f 秒", age)
                        self.pending_pcm.clear()
                    else:
                        logger.info(
                            "补推识别通道缓存音频：%.1f 秒", len(self.pending_pcm) / 32000
                        )
                        session.push_pcm(bytes(self.pending_pcm))
                        self.pending_pcm.clear()
                logger.info("星辰 ASR 会话已建立")
                self._asr_active_at = time.monotonic()
                if self._deferred_finalize:
                    # 建连期间用户已经说完，补做一次收尾，别把这一句丢掉
                    self._deferred_finalize = False
                    logger.info("识别通道已就绪，补做本句收尾")
                    asyncio.create_task(self._finalize_utterance())
                return
        finally:
            self._opening_asr = False
        # 四次都失败：交给空闲巡检每 2 秒重试，保证聆听期间总能恢复识别
        self._asr_retry_at = time.monotonic() + 2.0
        logger.error("星辰 ASR 连续建立失败，2 秒后自动重试")

    async def _stop_listening(self):
        self.listening = False
        if self.asr is not None:
            session = self.asr
            self.asr = None
            asyncio.create_task(session.finish())

    async def _abort(self):
        """设备判定用户抢话（本地已停播），服务端要把这一轮彻底作废。

        注意不能设 abort_event：设备停播后仍停在聆听态，不会再发 listen start，
        粘滞的 abort 会把后续所有回复拦掉。
        """
        logger.info("设备本地打断播报，作废本轮回复")
        self.turn_id += 1
        self._playback_id += 1
        for task in list(self.reply_tasks):
            task.cancel()
        self._drain_tts_queue()
        if self.speaking:
            self.speaking = False
            self._vad_ignore_until = time.monotonic() + VAD_ECHO_GUARD_SECONDS
            await self.send_json(
                xp.tts_message("stop", self.session_id, reason="interrupt")
            )
        # 打断的这句话按新的一句重新计静音
        self._vad_speaking = False
        self._utterance_has_speech = False
        self._utterance_finalized = False
        # 设备紧接着会补发打断前 1 秒的预录音频。保护窗口内既不清 pending 缓存，
        # 也要把这段音频收下来（哪怕设备还没来得及发 listen start），
        # 识别通道建好后一起补推，否则用户打断时说的那半句就丢了。
        self._pending_keep_until = time.monotonic() + 3.0

    def _drain_tts_queue(self):
        while not self.tts_queue.empty():
            self.tts_queue.get_nowait()
            self.tts_queue.task_done()
        while not self.frame_queue.empty():
            self.frame_queue.get_nowait()
            self.frame_queue.task_done()
        # 打断/收尾后，下一段播报要重新攒预缓冲
        self._playback_started = False

    async def _on_partial(self, text: str):
        self.last_activity = time.monotonic()
        self._asr_active_at = self.last_activity
        if text:
            self._partial_at = time.monotonic()
            self._asr_text_at = self._partial_at
            if self.speaking:
                logger.info(
                    "播报中收到识别中间结果：%s（距最近有声 %.1fs）",
                    text,
                    time.monotonic() - self._last_loud_at,
                )
            elif text != self._logged_partial:
                # 非播报态也记一行，用来量“中间结果比终稿早多少秒”
                logger.info(
                    "识别中间结果：%s（距最近有声 %.1fs）",
                    text,
                    time.monotonic() - self._last_loud_at,
                )
            self._logged_partial = text
            await self._maybe_speculate(text)
            if self._should_barge_in():
                await self._barge_in()
        await self.send_json(xp.stt_message(text, self.session_id))

    async def _maybe_speculate(self, text: str):
        """中间结果一到就先问滴滴“你听懂什么了”，但不执行。

        取消/查询这类话在订单阶段还需要一次意图解析（实测 1.45 秒），
        提前解析能把这 1.45 秒省掉；流程停在追问时用户的话由流程直接消化，
        不会再调解析，所以那种状态不预解析。
        """
        if self._spec_task is not None and not self._spec_task.done():
            self._spec_task.cancel()
        self._spec_text = text.strip()
        self._spec_task = asyncio.create_task(self._speculate_later())

    async def _speculate_later(self):
        try:
            await asyncio.sleep(SPECULATE_STABLE_SECONDS)
        except asyncio.CancelledError:
            return
        text = self._spec_text
        if not text or text == self._spec_done_text:
            return
        if agent_awaiting_input(self.flow_key) and (
            agent_last_state(self.flow_key).get("stage") == "awaiting_input"
        ):
            # 只有“停在流程追问”时才由流程直接消化用户回答，不再调意图解析。
            # 订单阶段（stage=ordered）虽然 awaiting_input 也是 True，但取消/查询
            # 仍要走一次 parse_intent，那正是最该提前解析的时候。
            return
        if not (_looks_like_specific_place(text) or _looks_like_urgent_command(text)):
            return
        self._spec_done_text = text
        started = time.monotonic()
        result = await agent_speculate(text, self.device_id, self.flow_key)
        if not result:
            return
        self._spec_fp = result.get("intent_fp") or ""
        self._spec_fp_at = time.monotonic()
        logger.info(
            "提前解析完成：%s → %s（%.2fs）",
            text,
            result.get("action"),
            time.monotonic() - started,
        )

    # ---------------------------------------------------------- 订单在途
    def _order_in_flight(self) -> bool:
        """是否处于“已下单、还没结束”的阶段。"""
        state = agent_last_state(self.flow_key)
        return state.get("stage") == "ordered" and bool(state.get("order_id"))

    async def _start_order_watch(self):
        """下单后开始订阅司机信息；同一时刻只保留一条订阅。"""
        if self._order_task is not None and not self._order_task.done():
            return
        if not self._order_in_flight():
            return
        self._order_since = int(time.time())
        self._order_started_at = time.monotonic()
        self._order_event_at = time.monotonic()
        self._order_reminded = False
        self._driver_seen = False
        self._order_task = asyncio.create_task(self._order_watch_loop())
        # 定时检查必须独立成任务：SSE 一旦连上就长期不返回，
        # 把“提醒/上限”放在订阅循环里，会永远等不到执行（实测 240 秒一次都没触发）。
        self._order_timer = asyncio.create_task(self._order_timer_loop())
        logger.info("订单在途：开始订阅司机信息")

    async def _stop_order_watch(self):
        current = asyncio.current_task()
        tasks = [self._order_task, self._order_timer]
        self._order_task = None
        self._order_timer = None
        for task in tasks:
            if task is not None and task is not current and not task.done():
                task.cancel()
        await asyncio.gather(
            *(t for t in tasks if t is not None and t is not current),
            return_exceptions=True,
        )

    async def _order_timer_loop(self):
        """每 5 秒做一次定时判断：长时间无事件提醒、盯单上限收尾。"""
        while not self.ended:
            await asyncio.sleep(ORDER_TIMER_TICK_SECONDS)
            if self.ended:
                return
            if time.monotonic() - self._order_started_at > ORDER_WATCH_MAX_SECONDS:
                logger.info("订单在途已超过 %.0f 秒，停止盯单", ORDER_WATCH_MAX_SECONDS)
                await self._announce(
                    "订单还没结束，这单我先不盯着了，可以说查询订单继续查看。",
                    force=True,
                )
                await asyncio.sleep(1.0)
                await self._end_session(force=True)
                return
            if (
                not self._order_reminded
                and not self._driver_seen
                and time.monotonic() - self._order_event_at
                > ORDER_SILENT_REMIND_SECONDS
            ):
                # 已经匹配到司机还问“司机还没接单”会显得很蠢（实测触发过）
                self._order_reminded = True
                await self._announce("司机还没接单，要继续等吗？")

    async def _order_watch_loop(self):
        """SSE 订阅 + 断线重连 + 事件去重。"""
        backoff = 1.0
        try:
            while not self.ended:
                conversation_id = agent_conversation_id(self.flow_key)
                if not conversation_id:
                    break
                try:
                    async for event in agent_subscribe_events(
                        conversation_id, self.device_id, self._order_since
                    ):
                        backoff = 1.0
                        if not await self._on_order_event(event):
                            return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.info(
                        "司机信息订阅中断（%s），%.0f 秒后重连",
                        type(exc).__name__,
                        backoff,
                    )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
        finally:
            logger.info("司机信息订阅结束")

    async def _on_order_event(self, event: dict) -> bool:
        """处理一条订单事件；返回 False 表示这单已终结，不用再订阅。"""
        text = _speakable(event.get("answer") or "")
        created = int(event.get("created_at") or 0)
        status = (event.get("status") or "").strip()
        if created:
            self._order_since = max(self._order_since, created)
        if not text:
            return True
        key = (created, text)
        if key in self._announced:
            return True
        self._announced.add(key)
        plate_key = _announce_key(text, status)
        if plate_key is not None:
            self._driver_seen = True
            if plate_key in self._announced_plates:
                logger.info("同一司机同一状态已播报过，跳过：%s", text)
                return True
            self._announced_plates.add(plate_key)
        self._order_event_at = time.monotonic()
        logger.info("司机信息：%s（状态 %s）", text, status or "-")
        await self._announce(text)
        if any(word in text or word in status for word in ORDER_TERMINAL_WORDS):
            logger.info("订单已终结，停止盯单")
            await asyncio.sleep(1.0)
            await self._end_session(force=True)
            return False
        return True

    async def _announce(self, text: str, force: bool = False):
        """在“用户没说话、设备没播报”的空档里主动播报司机信息。

        抢话会给用户带来很大干扰，所以默认宁可排队等；30 秒等不到就只记日志。
        """
        if self.ended or not text:
            return
        deadline = time.monotonic() + ANNOUNCE_WAIT_SECONDS
        ready = force
        while not ready:
            ready = (
                not self.speaking
                and not self.pending_replies
                and not self._vad_speaking
                and self.tts_queue.empty()
                and self.frame_queue.empty()
                and time.monotonic() - self._last_loud_at >= ANNOUNCE_QUIET_SECONDS
            )
            if ready or time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.3)
        if not ready:
            logger.info("用户一直在说话/设备在播报，这条先不播：%s", text)
            return
        self.turn_id += 1
        self.abort_event.clear()
        self.last_activity = time.monotonic()
        logger.info("主动播报：%s", text)
        await self.tts_queue.put((self.turn_id, text))
        self._last_reply_turn = self.turn_id

    async def _on_sentence(self, text: str):
        self.last_activity = time.monotonic()
        self._asr_active_at = self.last_activity
        self._asr_text_at = self.last_activity
        if text and self.speaking and not self._barging:
            # 播报中收到终稿：只有“刚刚确实有人在说话”才算抢话。
            # 设备常把一句话切成两段，第二段的终稿会迟到几秒甚至十几秒
            # （日志里见过"距最近有声 15.2s"），把它当抢话会让每次播报
            # 刚开口就被自己的残句打断，用户只能听到"抱歉"两个字。
            quiet_for = time.monotonic() - self._last_loud_at
            if quiet_for > BARGE_IN_VOICE_WINDOW and not _looks_like_command(text):
                logger.info(
                    "播报中收到 %.1fs 前那段话的迟到终稿，忽略：%s", quiet_for, text
                )
                self._utterance_finalized = True
                return
            logger.info("播报中收到终稿句子，按抢话处理：%s", text)
            await self._barge_in()
        # 打断后旧回复已经取消，这里放行新的一句
        self.abort_event.clear()
        # 星辰自己已经给出终稿，就不用再靠静音计时补一刀
        self._utterance_finalized = True

        core = text.strip().strip("。！？!?，,、 ")
        if len(core) <= 1 and core not in {"是", "好", "对", "行", "要"}:
            # 会话切换/噪声会产生"吃"这类单字残句，送进去只会让滴滴多问一轮
            logger.info("忽略过短的识别结果：%s", text)
            return

        # 同一轮里相邻的终稿先合并：星辰常把一句话按标点拆成两段
        now = time.monotonic()
        if (
            self._pending_text
            and self._pending_turn == self.turn_id
            and now - self._pending_at <= MERGE_GAP_SECONDS
        ) or (
            # 前半句还压在续句等待里没送出去，此时轮次被"检测到说话"推进了
            # 也要拼回去，否则会把前半句整段丢掉
            self._pending_text
            and self._waiting_resume
            and now - self._pending_at <= MERGE_GAP_SECONDS
        ):
            self._pending_text += text.strip()
            self._pending_turn = self.turn_id
            logger.info("合并同一句的后半句：%s", self._pending_text)
        else:
            self._pending_text = text.strip()
            self._pending_turn = self.turn_id
        self._pending_at = now
        # 短指令（"取消""确认""选惊喜特价"）不会再有下半句，合并窗口直接跳过
        fast = _looks_like_short_command(self._pending_text)
        if fast:
            delay = 0.0
        else:
            # 上一轮智能体停在追问状态时，用户这一句通常是短回答（"绿景花园""确认"），
            # 合并窗口收紧到 0.2 秒，让追问的回答更快接上
            delay = (
                MERGE_DELAY_ANSWER_SECONDS
                if agent_awaiting_input(self.flow_key)
                else MERGE_DELAY_SECONDS
            )
        if self._pending_task is not None and not self._pending_task.done():
            self._pending_task.cancel()
        self._pending_task = asyncio.create_task(self._flush_sentence(delay, fast))

    async def _flush_sentence(self, delay: float, command: bool = False):
        """等一个合并窗口，再把这轮已经听清的句子整体交给滴滴。"""
        if delay > 0:
            await asyncio.sleep(delay)
        # 星辰常把一句话拆成两段终稿（"帮我叫个车从" + "苏州工业园区…"）。
        # 如果麦克风此刻还有声音，说明用户没说完：先不发，等真正静下来再合并，
        # 否则智能体会拿着半句去追问，用户的后半句反倒成了"打断"被丢掉。
        # 短指令不受这条约束：用户说"取消"时麦克风里的尾音不该拖住整单流程。
        if not command:
            # 续句等待：句尾是虚词（"…苏州工业园区的"）说明后半句还没到。
            # 后续的中间结果/终稿会刷新 _asr_text_at，把等待一直顺延到说完为止，
            # 上限仍是 MERGE_HOLD_MAX_SECONDS，不能把整轮无限扣住。
            incomplete = _needs_continuation(self._pending_text)
            min_hold_until = time.monotonic() + (
                SENTENCE_RESUME_HOLD_SECONDS if incomplete else 0.0
            )
            if incomplete:
                logger.info("句尾像是没说完，续句等待：%s", self._pending_text)
            self._waiting_resume = incomplete
            try:
                deadline = time.monotonic() + MERGE_HOLD_MAX_SECONDS
                while time.monotonic() < deadline:
                    now = time.monotonic()
                    if (
                        now >= min_hold_until
                        and now - self._last_loud_at >= MERGE_HOLD_QUIET_SECONDS
                        and now - self._asr_text_at >= SENTENCE_RESUME_QUIET_SECONDS
                    ):
                        break
                    await asyncio.sleep(0.1)
            finally:
                self._waiting_resume = False
        text = self._pending_text
        self._pending_text = ""
        if not text:
            return
        await self._spawn_reply(text)

    async def _spawn_reply(self, text: str):
        turn = self.turn_id
        # 上一轮（节点）的回复还没播完/还没排队播：直接作废，不能和新一轮叠着播
        old_running = any(self.reply_turns.get(task, turn) != turn for task in self.reply_tasks)
        if old_running or (self._last_reply_turn is not None and self._last_reply_turn != turn):
            await self._drop_previous_reply()
        task = asyncio.create_task(self._handle_sentence(turn, text))
        self.reply_tasks.add(task)
        self.reply_turns[task] = turn
        task.add_done_callback(self._on_reply_done)

    def _on_reply_done(self, task: asyncio.Task):
        self.reply_tasks.discard(task)
        self.reply_turns.pop(task, None)

    async def _drop_previous_reply(self):
        """丢弃上一节点的回复：停掉正在播的、清掉排队的、取消还在生成的。"""
        logger.info("进入下一个节点，丢弃上一节点未播完的回复")
        self._playback_id += 1
        for task in list(self.reply_tasks):
            task.cancel()
        self.reply_tasks.clear()
        self.reply_turns.clear()
        self._last_reply_turn = None
        self._drain_tts_queue()
        if self.speaking:
            self.speaking = False
            await self.send_json(
                xp.tts_message("stop", self.session_id, reason="interrupt")
            )

    async def _on_asr_end(self, session=None):
        """识别会话结束（正常收尾，或星辰以 4003 推理资源不足主动断开）。

        必须把死掉的会话丢掉，否则 self.asr 永远非空，空闲巡检不会再重建，
        设备就会一直停在“聆听中”却再也没有识别结果。
        """
        logger.info("星辰 ASR 本次识别结束")
        if session is not None and self.asr is session:
            self.asr = None
            if self.listening and not self._finalizing:
                # 星辰在 TTS 忙碌时会以 4003 掐断识别通道，等一秒再建就可能
                # 把用户正在说的插话整句丢掉。这里立刻重建，断线期间的麦克风
                # 音频会在 _on_audio 里缓存，新会话建成后补推。
                logger.info("识别通道已失效，立即重建")
                self._asr_retry_at = 0.0
                if not self._opening_asr:
                    self.asr_task = asyncio.create_task(self._open_asr())
            else:
                self._asr_retry_at = time.monotonic() + 1.0
                logger.info("识别通道已失效，1 秒后自动重建")

    async def _handle_sentence(self, turn: int, text: str):
        async with self.agent_lock:
            logger.info("本句识别结果（第 %s 轮）：%s", turn, text)
            await self.send_json(xp.stt_message(text, self.session_id))
            clean = text.strip().strip("。！？!?，, ").lower().replace(" ", "")
            if _looks_like_wake(clean):
                # 只唤醒了设备，没有实际需求：静默忽略，避免播报“抱歉没听清”
                return
            if clean in EXIT_WORDS:
                await self.tts_queue.put((turn, "好的，再见。"))
                return
            # 上一轮问的是"从哪里出发"，这句却只有一个 2~3 字的泛称（"苏州""园区"）：
            # 送去滴滴会被当成起点做地图搜索，"苏州"就搜出"苏州站"当出发地。
            # 宁可追问一句，也不能凭一个城市名定起点。
            if self._asked_origin and _looks_like_incomplete_place(clean):
                logger.info("出发地太含糊（%s），追问一次", text)
                await self.tts_queue.put((turn, "你从哪里出发？"))
                return
            # 上一轮停在追问（等出发地/等选车型），但这句明显是在说新的目的地
            # （"去苏州园区站"）。必须先把旧流程丢掉，否则滴滴会把它当成对
            # "从哪里出发"的回答，结果起点和终点都变成用户没提过的地点。
            if (
                self._asked_origin
                or time.monotonic() < _FLOW_KEEP_UNTIL.get(self.flow_key, 0.0)
            ) and _looks_like_new_trip(clean):
                logger.info("这句是新目的地（%s），丢弃上一轮未完成的流程", text)
                agent_reset(self.flow_key)
                _FLOW_KEEP_UNTIL.pop(self.flow_key, None)
                self._asked_origin = False
            self.pending_replies += 1
            buffer = ""
            pending = ""
            spoken = ""
            # 终稿与提前解析的那句一致时带上指纹，让滴滴跳过重复的意图解析
            intent_fp = ""
            if (
                self._spec_fp
                and time.monotonic() - self._spec_fp_at <= SPECULATE_TTL_SECONDS
                and _same_utterance(text, self._spec_text)
            ):
                intent_fp = self._spec_fp
                logger.info("终稿与预解析一致，复用解析结果：%s", text)
            self._spec_fp = ""
            self._spec_done_text = ""
            self._logged_partial = ""
            try:
                async for piece in agent_reply(
                    text, self.device_id, self.flow_key, intent_fp=intent_fp
                ):
                    if self.abort_event.is_set() or turn != self.turn_id:
                        return
                    self.last_activity = time.monotonic()
                    buffer += piece
                    spoken += piece
                    sentences, buffer = take_sentences(buffer)
                    for sentence in sentences:
                        pending += sentence
                        if len(pending) >= TTS_MERGE_CHARS:
                            if turn != self.turn_id:
                                return
                            await self.tts_queue.put((turn, pending))
                            self._last_reply_turn = turn
                            pending = ""
                if buffer.strip() and not self.abort_event.is_set() and turn == self.turn_id:
                    pending += buffer.strip()
                if pending and not self.abort_event.is_set() and turn == self.turn_id:
                    await self.tts_queue.put((turn, pending))
                    self._last_reply_turn = turn
                self._not_understood_streak = 0
            except AgentNotUnderstood:
                # 滴滴没听懂：上下文丢了，或者用户在答非所问。先按本地记下的上一句
                # 追问原话重问一次；连着两次都不行就认定流程已断，让用户重说目的地。
                prompt = self._pending_prompt()
                if prompt and self._not_understood_streak < 1:
                    self._not_understood_streak += 1
                    logger.info("智能体没听懂，重新追问上一句：%s", prompt[:20])
                    if not self.abort_event.is_set() and turn == self.turn_id:
                        await self.tts_queue.put((turn, prompt))
                        self._last_reply_turn = turn
                else:
                    logger.info("连续没听懂，丢弃本地流程，让用户重新说目的地")
                    self._not_understood_streak = 0
                    agent_reset(self.flow_key)
                    _FLOW_KEEP_UNTIL.pop(self.flow_key, None)
                    _PENDING_PROMPTS.pop(self.device_id, None)
                    self._asked_origin = False
                    if not self.abort_event.is_set() and turn == self.turn_id:
                        await self.tts_queue.put(
                            (turn, "刚才的对话断了，我们重新来：请说帮我叫个车去哪里。")
                        )
                        self._last_reply_turn = turn
            except Exception:
                logger.exception("滴滴打车智能体调用失败")
            finally:
                self.pending_replies -= 1
            # 状态记录必须在 abort 判断之外：用户下一句打断时 abort_event 已被
            # 置位，写在 if 里会导致"流程保留期/出发地标记"整段被跳过，
            # 设备掉线重连后就认不出上一单还没走完（实测重连后没有恢复播报）。
            state = agent_last_state(self.flow_key)
            # 记下这一轮问的是不是出发地，下一句太含糊时先追问
            self._asked_origin = bool(state.get("awaiting_input")) and "出发" in spoken
            # 停在追问状态时把流程保留一段时间，供设备重连后接着用
            if state.get("awaiting_input"):
                _FLOW_KEEP_UNTIL[self.flow_key] = time.monotonic() + FLOW_KEEP_SECONDS
            else:
                _FLOW_KEEP_UNTIL.pop(self.flow_key, None)
            # 智能体把这一单走完了（已发单/已取消），播完最后一句就收尾回待机
            if not self.abort_event.is_set():
                if state.get("awaiting_input") is False:
                    self.conversation_done = True
                # 下单成功后转入“订单在途”：订阅司机接单/到达信息；
                # 取消或终结后立刻停掉订阅，避免白白挂着 SSE。
                if state.get("stage") == "ordered":
                    await self._start_order_watch()
                else:
                    await self._stop_order_watch()

    async def _tts_loop(self):
        """生产者：把待播文本合成成 Opus 帧放进 frame_queue。

        与发送端解耦后才能“边播边合成下一段”：星辰合成速度在 0.94~1.17 倍
        实时之间波动，同步合成+发送时只要某一刻慢于实时，播放就会断粮。
        """
        while True:
            turn, text = await self.tts_queue.get()
            try:
                if not self.abort_event.is_set() and turn == self.turn_id:
                    self._tts_busy = True
                    await self._synthesize(text, turn)
            except Exception:
                logger.exception("TTS 播放失败")
            finally:
                self._tts_busy = False
                self.tts_queue.task_done()

    async def _tts_stream(self, text: str):
        """给星辰合成加超时熔断：首包 5 秒、包间隔 5 秒，超时即放弃本段。

        上游 1002 时请求会挂死而不是报错，不设超时的话网关会一直等，设备端
        表现为“说完话后一直没声音、也不回到聆听”。超时后关掉连接，避免
        残留音频污染下一句。
        """

        first_timeout = min(
            TTS_FIRST_CHUNK_TIMEOUT_MAX,
            TTS_FIRST_CHUNK_TIMEOUT + len(text) / TTS_FIRST_CHUNK_CHARS_PER_SECOND,
        )
        iterator = self.tts.synthesize(text).__aiter__()
        first = True
        while True:
            timeout = first_timeout if first else TTS_CHUNK_TIMEOUT
            try:
                pcm = await asyncio.wait_for(iterator.__anext__(), timeout=timeout)
            except StopAsyncIteration:
                return
            except asyncio.TimeoutError:
                logger.warning(
                    "TTS 熔断：%s超时 %.1fs，放弃本段播报「%s」",
                    "首包" if first else "包间隔",
                    timeout,
                    text[:20],
                )
                await self.tts.close()
                return
            first = False
            yield pcm

    async def _synthesize(self, text: str, turn: int):
        playback_id = self._playback_id
        elapsed_from = asyncio.get_running_loop().time()
        encoder = OpusStreamEncoder(Config.TELECOM_TTS_SAMPLE_RATE, DEVICE_FRAME_MS)
        declick = _DeClicker(fade_samples=3 * Config.TELECOM_TTS_SAMPLE_RATE // 1000)
        squeeze = _SilenceSqueeze(Config.TELECOM_TTS_SAMPLE_RATE)
        pcm_bytes = 0
        interrupted = False

        def stale() -> bool:
            return (
                self.abort_event.is_set()
                or playback_id != self._playback_id
                or turn != self.turn_id
            )

        logger.info("开始播报：%s", text)
        # 记下这一轮到底说了什么：4G 断线时如果正播到一半，重连后要补播
        self._reply_texts.append(text)
        self._remember_prompt(text)
        # 文字立刻下发：屏幕上的即时反馈越早越好，音频随后按合成进度推
        await self.frame_queue.put(("text", text, turn, playback_id))
        # 预合成缓存：同一句固定话术（"请告诉我你的出发位置"）第二次出现时，
        # 直接推上次的 opus 帧——省掉一次合成等待。
        cached = _SPEECH_CACHE.get(text) if len(text) <= SPEECH_CACHE_MAX_CHARS else None
        if cached:
            for frame in cached:
                if stale():
                    return
                await self.frame_queue.put(("audio", frame, turn, playback_id))
            seconds = len(cached) * DEVICE_FRAME_MS / 1000.0
            logger.info("复用预合成语音：%d 帧 / %.2fs「%s」", len(cached), seconds, text)
            await self.frame_queue.put(
                ("end", (len(text), seconds, 0.0, 0, 0.0, 0.0, 0.0), turn, playback_id)
            )
            return
        # 段首段尾各留一小截不立即编码：开头等找到第一个有声样本再起，
        # 结尾等这一句真正结束再淡出。星辰每段自带上百毫秒静音，两段直接
        # 拼接会出现约 0.4 秒的停顿（听感就是播报中间卡一下）。
        fade = Config.TELECOM_TTS_SAMPLE_RATE * FADE_MS // 1000
        rate = Config.TELECOM_TTS_SAMPLE_RATE
        tail = bytearray()
        lead = bytearray()
        retain = max(fade * 4, rate * 600 // 1000 * 2)
        faded_in = False
        # 文字已经在上面下发过了，这里只负责收集本段帧（用于预合成缓存）
        text_sent = True
        produced: list[bytes] = []
        scan = _SilenceScan(rate)
        chunk_prev = 0.0
        chunk_max_gap = 0.0
        async for pcm in self._tts_stream(text):
            now_chunk = asyncio.get_running_loop().time()
            if chunk_prev:
                gap = now_chunk - chunk_prev
                if gap > chunk_max_gap:
                    chunk_max_gap = gap
                if gap >= TTS_CHUNK_GAP_WARN:
                    logger.info(
                        "合成间隙 %.2fs（本段已收 %.1fs 音频）「%s」",
                        gap,
                        pcm_bytes / 2 / rate,
                        text[:20],
                    )
            chunk_prev = now_chunk
            if stale():
                interrupted = True
                break
            if not faded_in:
                lead.extend(pcm)
                cut = _first_loud(bytes(lead), rate)
                if cut is None:
                    continue
                # _first_loud 返回的是样本下标，切片要换算回字节
                pcm = _fade_edges(bytes(lead[cut * 2 :]), fade, fade_in=True)
                lead.clear()
                faded_in = True
            pcm_bytes += len(pcm)
            tail.extend(pcm)
            # 尾部要多留 600ms 才剪得掉星辰自带的段末静音（否则数据早就送进
            # 编码器了，等发现是静音已经播出去了，两段之间就是那 0.4 秒停顿）
            if len(tail) > retain:
                cut = (len(tail) - retain) // 2 * 2
                block = bytes(tail[:cut])
                del tail[:cut]
                block = squeeze.process(block)
                scan.feed(block)
                for frame in encoder.feed(declick.process(block)):
                    if stale():
                        interrupted = True
                        break
                    if not text_sent:
                        await self.frame_queue.put(("text", text, turn, playback_id))
                        text_sent = True
                    produced.append(frame)
                    await self.frame_queue.put(("audio", frame, turn, playback_id))
            if interrupted:
                break
        if interrupted:
            # 合成流被迫中断，这条连接里还留着没读完的音频。不关掉的话，
            # 下一次合成会先读到上一句的残留，出现"17 字播 14 秒"这种错位。
            logger.info("播报被打断，关闭当前 TTS 连接以丢弃残留音频")
            await self.tts.close()
            return
        data = bytes(tail)
        end = _last_loud(data, rate)
        if end is not None:
            data = data[: end * 2]
        rest = _fade_edges(data, fade, fade_in=False)
        rest = squeeze.process(rest) + squeeze.flush()
        scan.feed(rest)
        for frame in encoder.feed(declick.process(rest)) + encoder.feed(declick.flush()) + encoder.flush():
            if stale():
                logger.info(
                    "播报收尾时已作废（第 %s 轮 → 当前第 %s 轮），丢弃尾部：%s",
                    turn,
                    self.turn_id,
                    text[:20],
                )
                return
            if not text_sent:
                await self.frame_queue.put(("text", text, turn, playback_id))
                text_sent = True
            produced.append(frame)
            await self.frame_queue.put(("audio", frame, turn, playback_id))
        audio_seconds = pcm_bytes / 2 / Config.TELECOM_TTS_SAMPLE_RATE
        cost = asyncio.get_running_loop().time() - elapsed_from
        gap_count, gap_total, gap_max = scan.result()
        # 短话术存下来，下次同一句直接复用（长句不缓存，避免占内存又不常复用）
        if (
            produced
            and text_sent
            and len(text) <= SPEECH_CACHE_MAX_CHARS
            and len(_SPEECH_CACHE) < SPEECH_CACHE_MAX_ENTRIES
        ):
            _SPEECH_CACHE[text] = produced
        await self.frame_queue.put(
            (
                "end",
                (
                    len(text),
                    audio_seconds,
                    cost,
                    gap_count,
                    gap_total,
                    gap_max,
                    chunk_max_gap,
                ),
                turn,
                playback_id,
            )
        )

    async def _send_loop(self):
        """消费者：按帧速把 frame_queue 里的音频匀速推给设备。"""
        while True:
            try:
                item = await asyncio.wait_for(self.frame_queue.get(), timeout=0.3)
            except asyncio.TimeoutError:
                if await self._maybe_finish_playback():
                    continue
                continue
            kind, payload, turn, playback_id = item
            try:
                if turn != self.turn_id or playback_id != self._playback_id:
                    if kind == "audio":
                        self._frames_dropped += 1
                    elif kind == "text":
                        logger.info(
                            "播报已作废（第 %s 轮 → 当前第 %s 轮），丢弃「%s」",
                            turn,
                            self.turn_id,
                            str(payload)[:20],
                        )
                    continue
                if kind == "text":
                    # 新的一段：发送侧的停顿取证从零开始
                    self._send_stalls = 0
                    self._send_stall_total = 0.0
                    self._last_audio_sent_at = 0.0
                    self._text_sent_at = time.monotonic()
                    if not self.speaking:
                        self.speaking = True
                        self._speak_started_at = time.monotonic()
                        await self._pause_asr_for_playback()
                        await self.send_json(
                            xp.tts_message("start", self.session_id)
                        )
                    await self.send_json(
                        xp.tts_message("sentence_start", self.session_id, payload)
                    )
                elif kind == "audio":
                    if not self._playback_started:
                        await self._wait_prebuffer()
                        if turn != self.turn_id or playback_id != self._playback_id:
                            continue
                        self._playback_started = True
                        logger.info(
                            "首帧音频待发：距文字下发 %.2fs",
                            time.monotonic() - self._text_sent_at,
                        )
                    await self._send_opus(payload)
                elif kind == "end":
                    (
                        chars,
                        audio_seconds,
                        cost,
                        gap_count,
                        gap_total,
                        gap_max,
                        chunk_max_gap,
                    ) = payload
                    # 音频全部下发完，设备还落后约 (1-节流系数) 的那一截没播
                    self._device_lag = audio_seconds * (1.0 - AUDIO_PACE_FACTOR)
                    self._last_audio_end_at = time.monotonic()
                    logger.info(
                        "TTS 片段 %d 字 / 音频 %.2fs / 合成耗时 %.2fs / %s / 已发 %d 帧 / 丢弃 %d 帧 / 播报期间收到麦克风 %d 帧 / 播报期峰值 RMS %.0f / 段内静音 %d 处共 %.2fs（最长 %.2fs） / 合成最大间隙 %.2fs / 下发停顿 %d 次共 %.2fs",
                        chars,
                        audio_seconds,
                        cost,
                        "合成慢于实时" if cost > audio_seconds else "合成快于实时",
                        self._frames_sent,
                        self._frames_dropped,
                        self._speaking_frames,
                        self._speak_peak_rms,
                        gap_count,
                        gap_total,
                        gap_max,
                        chunk_max_gap,
                        self._send_stalls,
                        self._send_stall_total,
                    )
                    self._frames_sent = 0
                    self._frames_dropped = 0
                    self._speaking_frames = 0
                    self._speak_peak_rms = 0.0
                    self._send_stalls = 0
                    self._send_stall_total = 0.0
                    self._last_audio_sent_at = 0.0
            except Exception:
                logger.exception("音频发送失败")
            finally:
                self.frame_queue.task_done()

    async def _wait_prebuffer(self):
        """开播前等合成端先攒够一小段音频。

        星辰合成速度比实时慢约 5%，边合成边播时缓冲只会越来越薄，播到长句
        后半段就断一下。先攒 0.9 秒再开，等于给这一段播报预留了等量的余量。
        短句合成完（_tts_busy 落回 False）就立刻开播，不额外拖慢首字。
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + PREBUFFER_MAX_WAIT
        while self.frame_queue.qsize() < PREBUFFER_FRAMES:
            if not self._tts_busy or self.abort_event.is_set():
                return
            if loop.time() >= deadline:
                return
            await asyncio.sleep(0.02)

    async def _maybe_finish_playback(self) -> bool:
        """队列空了就检查这一轮是否播完，播完则收尾。返回是否做了收尾动作。"""
        if not self.speaking or self._tts_busy or self.pending_replies != 0:
            return False
        if not self._playback_started:
            # 刚进入播报、第一帧音频还没发出去：星辰首包要 1 秒以上，这段空窗
            # 不能当成播完。否则 tts stop 会让设备退回聆听态，随后到达的整段
            # 音频被设备当作“非播报态”全部丢弃。
            if time.monotonic() - self._speak_started_at < SPEAK_START_TIMEOUT:
                return False
        if not self.frame_queue.empty() or not self.tts_queue.empty():
            return False
        # 设备端还有尾部缓冲没播完，立刻发 stop 会把最后几个字截断
        await asyncio.sleep(0.8)
        if (
            not self.frame_queue.empty()
            or not self.tts_queue.empty()
            or self._tts_busy
        ):
            return True
        self.speaking = False
        self._playback_started = False
        self._vad_ignore_until = (
            time.monotonic() + VAD_ECHO_GUARD_SECONDS + VAD_POST_PLAYBACK_GUARD_SECONDS
        )
        await self.send_json(xp.tts_message("stop", self.session_id))
        self.last_activity = time.monotonic()
        # 播报期间星辰的识别通道常被 TTS 抢占（4003）。只在通道确实已经不可用时
        # 才重建：无条件重建会让每轮播报都去抢一个新连接，撞上星辰握手超时，
        # 反而在用户开口时没有可用通道（实测 6 秒握手超时，整句丢失）。
        if self.listening and (self.asr is None or self.asr.is_closed()):
            stale = self.asr
            self.asr = None
            if stale is not None:
                asyncio.create_task(stale.close())
            self.asr_task = asyncio.create_task(self._open_asr())
        if self.conversation_done and not self.abort_event.is_set():
            # 这一单已经结束：再多等 1 秒让尾部播完，然后回待机
            self.conversation_done = False
            await asyncio.sleep(1.0)
            logger.info("本单流程结束，让设备回待机（保留连接）")
            await self._end_session()
        return True

    async def _keepalive(self):
        """定时给设备发一条空指令，刷新它的 120 秒通道超时，避免待机久了被判超时。
        """
        while True:
            await asyncio.sleep(50)
            try:
                await self.send_json(xp.system_message("ping"))
            except Exception:
                return

    async def _idle_watchdog(self):
        """一轮对话彻底结束后（不在播报、无待回复、队列空）静默一段时间就收尾。

        否则设备一直停在“聆听中”，麦克风常开，语音助手再也进不了待机。
        """
        while True:
            await asyncio.sleep(1.0)
            # 聆听期间必须有识别通道：被星辰拒绝后在这里持续补建。
            # 播报期间不补建：设备不上行，建了也只会闲置到被星辰关掉。
            if (
                self.listening
                and not self.speaking
                and self.asr is None
                and not self._finalizing
                and not self._opening_asr
                and time.monotonic() >= self._asr_retry_at
            ):
                self.asr_task = asyncio.create_task(self._open_asr())
            # 通道看着还在、实际已经僵死（4G 空闲久了服务端悄悄断开，我们收不到
            # close 帧）：用户已经在说话、音频也在推，通道却长时间没有任何回应，
            # 就当它死了重建一次，别让整句被吞掉。
            # 必须限流：星辰对长句的识别本身就可能要好几秒才吐结果，无节制重建
            # 会把正在识别的会话反复砍断（实测每 16 秒砍一次，越砍越没结果）。
            if (
                self.listening
                and not self.speaking
                and self.asr is not None
                and (self._vad_speaking or self._utterance_has_speech)
                and time.monotonic() - self._asr_active_at > ASR_IDLE_REBUILD_SECONDS
                and time.monotonic() >= self._asr_rebuild_at
            ):
                logger.warning(
                    "识别通道 %.0f 秒无任何回应（用户在说话），重建",
                    time.monotonic() - self._asr_active_at,
                )
                stale = self.asr
                self.asr = None
                asyncio.create_task(stale.close())
                self._asr_active_at = time.monotonic()
                # 30 秒内不再自愈，避免把新通道也砍掉
                self._asr_rebuild_at = time.monotonic() + 30.0
                self.asr_task = asyncio.create_task(self._open_asr())
            if self.ended:
                continue
            if (
                self.speaking
                or self.pending_replies
                or not self.tts_queue.empty()
                or not self.frame_queue.empty()
            ):
                self.last_activity = time.monotonic()
                continue
            # 订单在途期间的收尾由盯单任务负责（最长 15 分钟），
            # 这里直接跳过，否则会每秒打印一次“订单在途，暂不收尾”。
            if self._order_in_flight():
                continue
            idle = time.monotonic() - self.last_activity
            # 智能体正等着用户回答（选车型/确认目的地）时放宽上限：
            # 用户要听完报价再决定，20 秒收尾会把对话从中途掐断。
            limit = (
                IDLE_END_AWAITING_SECONDS
                if agent_awaiting_input(self.flow_key)
                else IDLE_END_SECONDS
            )
            if idle < limit:
                continue
            logger.info("空闲 %.0fs（上限 %.0fs），结束本次对话让设备回待机", idle, limit)
            await self._end_session()

    async def _end_session(self, force: bool = False):
        """让设备回待机，但保留 websocket。

        公网重新建连要走 DNS + TLS，实测 6 秒，所以不能断开；改为下发
        end_session 让固件自己回到待机，下次唤醒直接进入聆听。
        """
        if self.ended:
            return
        # 订单在途时绝不能收尾：agent_reset 会丢掉 conversation_id，
        # 之后既收不到司机信息、也没法再取消订单。
        if not force and self._order_in_flight():
            logger.info("订单在途，暂不收尾（继续等司机信息）")
            return
        await self._stop_order_watch()
        self.ended = True
        self.listening = False
        self._drain_tts_queue()
        # 收尾时仍然可能有一个回复在生成（滴滴那边刚返回），必须一并丢掉
        await self._drop_previous_reply()
        if self.asr is not None:
            session = self.asr
            self.asr = None
            asyncio.create_task(session.close())
        # 这轮叫车已经结束，下次唤醒要开新的对话。
        # 但如果流程停在追问（等选车型/等出发地），保留期内不能清：
        # 用户很可能只是暂时离开，回来后还要接着选车。
        if time.monotonic() < _FLOW_KEEP_UNTIL.get(self.flow_key, 0.0):
            logger.info("流程仍在保留期内，保留会话供下次唤醒接着用")
        else:
            agent_reset(self.flow_key)
        # 设备播放进度落后于下发，收尾前等它把缓冲播完，否则最后一句会被截断
        wait = self._device_lag - (time.monotonic() - self._last_audio_end_at)
        if wait > 0:
            await asyncio.sleep(min(wait, 5.0))
        try:
            await self.send_json(xp.system_message("end_session"))
        except Exception:
            logger.exception("下发 end_session 失败")
        self.last_activity = time.monotonic()

    async def _send_opus(self, frame: bytes):
        # 按帧时长匀速推送。固件侧解码队列是 240 帧（14.4 秒，
        # main/audio/audio_service.h 的 MAX_DECODE_PACKETS_IN_QUEUE），
        # 下行音频走 wait=true 入队，所以不会因队列满丢帧；真正的风险是
        # 队列被我们喂空——空了设备就没数据可播，听感就是"卡一下"。
        # 因此比实时略快一点（0.99 倍）持续累积缓冲。
        loop = asyncio.get_running_loop()
        now = loop.time()
        if self._next_audio_at < now - 0.5:
            self._next_audio_at = now
        delay = self._next_audio_at - now
        if delay > 0:
            await asyncio.sleep(delay)
        if self.send_failed:
            return
        # 取证：相邻两帧的下发间隔（正常 60ms）。超过 SEND_STALL_WARN 说明
        # 发送端被饿住了（队列没货），设备那边必然出现断音。
        sent_at = time.monotonic()
        if self._last_audio_sent_at:
            stall = sent_at - self._last_audio_sent_at
            if 0 < stall < 5.0 and stall > SEND_STALL_WARN:
                self._send_stalls += 1
                self._send_stall_total += stall
                logger.info(
                    "下发停顿 %.2fs（本段已发 %d 帧 / %.1fs 音频）",
                    stall,
                    self._frames_sent,
                    self._frames_sent * DEVICE_FRAME_MS / 1000.0,
                )
        self._last_audio_sent_at = sent_at
        async with self.send_lock:
            try:
                await self.ws.send_bytes(
                    xp.pack_audio(frame, self.version, self.timestamp)
                )
            except Exception:
                self.send_failed = True
                logger.warning("下行音频发送失败，后续帧全部丢弃")
                return
        self._frames_sent += 1
        # 每 25 帧（1.5 秒音频）报一次真实播出进度：测试脚本据此判断
        # "设备已经播到第几秒"，比"合成开始"那行日志准得多
        if self._frames_sent % 25 == 0:
            logger.info(
                "播报进度：本段已播 %.1f 秒（%d 帧）",
                self._frames_sent * DEVICE_FRAME_MS / 1000.0,
                self._frames_sent,
            )
        self.timestamp += DEVICE_FRAME_MS
        self._next_audio_at = (
            max(self._next_audio_at, now) + DEVICE_FRAME_MS * AUDIO_PACE_FACTOR / 1000.0
        )

    async def send_json(self, payload: str):
        if self.send_failed:
            return
        async with self.send_lock:
            try:
                await self.ws.send_text(payload)
            except Exception:
                # 设备已经断开，后续指令一律丢弃，避免刷屏异常栈
                self.send_failed = True

    async def close(self):
        logger.info("设备断开: device=%s", self.device_id)
        # 播报没播完就断了：把这段文字记下来，重连后补播（4G 掉线无法凭空续上）
        if self.speaking and self._reply_texts:
            text = "".join(self._reply_texts)
            if text:
                _INTERRUPTED_SPEECH[self.device_id] = (text, time.monotonic())
                logger.info("断线时播报未完成，待补播：%s", text[:30])
        # 掉线不等于用户放弃这一单：流程还停在追问、或订单在途时保留 conversation_id，
        # 否则重连后用户接的那句"我在苏州"会变成孤立请求，滴滴只能回 400。
        state = agent_last_state(self.flow_key)
        keep = (
            time.monotonic() < _FLOW_KEEP_UNTIL.get(self.flow_key, 0.0)
            or state.get("stage") == "ordered"
            or bool(state.get("awaiting_input"))
        )
        if keep:
            logger.info(
                "设备断开但叫车流程未结束，保留会话：stage=%s 待输入=%s",
                state.get("stage"),
                state.get("awaiting_input"),
            )
        else:
            agent_reset(self.flow_key)
        if self.keepalive_task is not None:
            self.keepalive_task.cancel()
            await asyncio.gather(self.keepalive_task, return_exceptions=True)
        if self.idle_task is not None:
            self.idle_task.cancel()
            await asyncio.gather(self.idle_task, return_exceptions=True)
        if self.tts_worker is not None:
            self.tts_worker.cancel()
            await asyncio.gather(self.tts_worker, return_exceptions=True)
        if self.send_worker is not None:
            self.send_worker.cancel()
            await asyncio.gather(self.send_worker, return_exceptions=True)
        if self.asr is not None:
            await self.asr.close()
            self.asr = None
        if self.asr_task is not None:
            self.asr_task.cancel()
        # 真实模式下的 TTS 是全进程共享的一条连接，不能随单个设备断开而关闭
        if self.tts is not None and Config.TELECOM_MOCK:
            await self.tts.close()


@app.websocket("/xiaozhi/v1/")
@app.websocket("/xiaozhi/v1")
async def device_websocket(websocket: WebSocket):
    await websocket.accept()
    session = DeviceSession(websocket, websocket.headers.get("device-id", ""))
    try:
        await session.run()
    except WebSocketDisconnect:
        pass
    except asyncio.TimeoutError:
        # 连上却不发 hello 的多半是探测/半开连接，不该打一整段 traceback
        logger.warning("设备连上后 10 秒内没发 hello，关闭这条连接")
    except RuntimeError as exc:
        if "hello" in str(exc):
            logger.warning("设备会话未开始：%s", exc)
        else:
            logger.exception("设备会话异常")
    except Exception:
        logger.exception("设备会话异常")
    finally:
        await session.close()


@app.on_event("startup")
async def check_config():
    if not Config.TELECOM_APP_ID or not Config.TELECOM_APP_KEY:
        logger.warning("TELECOM_APP_ID / TELECOM_APP_KEY 未配置，星辰接口将无法鉴权")


if __name__ == "__main__":
    # 直接传 app 对象：传 "app:app" 会让 uvicorn 再导入一次本模块，
    # 于是模块级状态（日志 handler、_FLOW_KEEP_UNTIL、话术缓存）各存两份。
    uvicorn.run(app, host=Config.HOST, port=Config.PORT)