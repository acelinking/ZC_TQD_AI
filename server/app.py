import asyncio
import json
import logging
import logging.handlers
import os
import re
import time
import uuid

import uvicorn
import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect

import xiaozhi_protocol as xp
from capabilities import geo
# 技能与具体智能体由编排层决定，网关这边只认这几个入口
from orchestrator import NotUnderstood as AgentNotUnderstood
# 业务错误（预估过期、参数不对等）和"没听懂"不是一回事：前者要把原因播给用户
from contracts import BusinessError as AgentBusinessError
from contracts import Unavailable as AgentUnavailable
from orchestrator import alive as agent_alive
from orchestrator import awaiting_input as agent_awaiting_input
from orchestrator import conversation_id_of as agent_conversation_id
from orchestrator import event_terminal as agent_event_terminal
from orchestrator import event_text as agent_event_text
from orchestrator import intercept as agent_intercept
from orchestrator import last_state as agent_last_state
from orchestrator import notice as agent_notice
from orchestrator import peek_reply as agent_peek_reply
from orchestrator import post_turn as agent_post_turn
from orchestrator import prepare as agent_prepare
from orchestrator import reply as agent_reply
from orchestrator import reset as agent_reset
from orchestrator import arbitrate as agent_arbitrate
from orchestrator import screen_hint as agent_screen_hint
from orchestrator import speculate as agent_speculate
from orchestrator import subscribe_events as agent_subscribe_events
from audio.opus_codec import OpusDecoder
from voiceprint import DENY_REPLY, SpeakerEmbedder, VoiceprintStore
from config import Config

# 语音通道层的纯函数拆到 gateway/：app.py 只留传输、状态机与队列节奏。
# 这里沿用原来的下划线名字，调用点不用改。
from gateway.dsp import (
    VAD_ECHO_GUARD_SECONDS,
    VAD_RMS_THRESHOLD,
    speech_seconds as _speech_seconds,
)
from gateway.rules import (
    EXIT_WORDS,
    announce_key as _announce_key,
    looks_like_command as _looks_like_command,
    looks_like_short_command as _looks_like_short_command,
    looks_like_specific_place as _looks_like_specific_place,
    looks_like_urgent_command as _looks_like_urgent_command,
    looks_like_wake as _looks_like_wake,
    needs_continuation as _needs_continuation,
)
from gateway.text import (
    char_overlap as _char_overlap,
    same_utterance as _same_utterance,
    split_question as _split_question,
    take_sentences,
)
from telecom.asr import TelecomAsrSession
from telecom.dialect import voice_of as dialect_voice
from telecom.mock import MockTtsClient
from voice import Listener, Outbound, Speaker
from voice.playback import FRAME_QUEUE_MAX
from telecom.asr_stream import StreamAsrSession

# 语音实现二选一：stream = 星辰 Xing-Audio4.0 方言版（能用方言说话/识别），
# telecom = 原来的星辰接口。两者接口一致，业务代码不用区分。
if Config.VOICE_PROVIDER == "stream":
    from telecom.tts_stream import shared_client as tts_shared_client
else:
    from telecom.tts import shared_client as tts_shared_client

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

# 中间结果要稳定这么久才值得送去预解析（星辰会逐字往外吐，一直在变）
SPECULATE_STABLE_SECONDS = 0.25
# 预解析结果的复用时限，超过就当作过期
SPECULATE_TTL_SECONDS = 8.0
# 短句合并后再送 TTS：车型列表这类碎片句逐个请求会被星辰限流，
# 合并到 60 字左右既能保证首包快，也能把一轮的请求数压到 1~2 次
TTS_MERGE_CHARS = 60
# 上行音频只留一份：解码后统一写进环形缓冲，送不送识别通道只由"已推送游标"决定。
# 打断、断线重连、通道重建、播报挂起都不再各自缓存音频，只把游标往回拨再重推。
# 留 6 秒：4G 下识别通道重建要几秒，句首在旧连接里，只补空窗等于永远只送半句尾巴。
UPLINK_KEEP_SECONDS = 6.0
UPLINK_KEEP_PCM = int(16000 * 2 * UPLINK_KEEP_SECONDS)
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
# 司机迟迟不接单时，每隔这么久问一次"要继续等吗"（用户要求 2 分钟一次）
ORDER_SILENT_REMIND_SECONDS = 120.0
# 订单在途期间，每隔这么久把状态刷到屏幕上（只上屏不播报）。
# 设备一回待命就会清空字幕，用户看不出这单还在等还是已经停了。
ORDER_SCREEN_REFRESH_SECONDS = 45.0
# 定时检查间隔（秒）：提醒与盯单上限都靠它驱动
ORDER_TIMER_TICK_SECONDS = 5.0
# 主动播报前最多等用户安静多久（秒），等不到就只记日志不播
ANNOUNCE_WAIT_SECONDS = 30.0
# 主动播报前要求用户安静这么久（秒），避免和用户说话叠在一起
ANNOUNCE_QUIET_SECONDS = 0.6
# 订单终态的判定与话术在技能侧（skills/taxi.py）：主控只关心"还在不在途"。
# 订单查询被上游限流（taxi_query_order quota exceeded）时，别继续按 1 秒重连，
# 否则会一直撞配额、整条订阅永远拿不到司机信息
ORDER_RATE_LIMIT_BACKOFF = 30.0

# 声纹：模型 27MB，别在网关启动时加载，第一次真正要用时再读
_EMBEDDER: SpeakerEmbedder | None = None
_VOICEPRINTS: VoiceprintStore | None = None
# 注册时要凑够的语音段数：一句样本太短，三次平均更稳
VOICEPRINT_ENROLL_SAMPLES = 3
# 单句音频最多留这么久，防止一直说话把内存撑爆
MAX_UTTERANCE_PCM = 16000 * 2 * 12
# 声纹管理口令：只认这几种说法，避免日常聊天误触发。
# 放宽到"登记…声音/声纹"，因为识别结果常带"一下""我的"这类插入词。
_ENROLL_OWNER = re.compile(r"^(登记|注册|录入).{0,6}(声音|声纹)")
_ENROLL_MEMBER = re.compile(r"^添加家人[，,]?\s*(?P<name>.*)$")
_ENROLL_DROP = re.compile(r"^删除家人[，,]?\s*(?P<name>.*)$")
_ENROLL_CANCEL = re.compile(r"^取消(登记|注册)$")
# 声纹复验时用户只会说“我是主人/是我/本人”，这类纯身份声明验证通过后
# 不该送进业务：实测被转给滴滴只会回 400「未能识别操作意图」，再触发一次重复追问。
_IDENTITY_ONLY = re.compile(r"^((我是|就是我|是本人|是我|本人|主人)[，,、。.\s]?)+$")

# 声纹要有足够长的人声才判得准：CAM++ 在 0.5 秒以下基本是随机分，
# "是的""可以"这种确认短语会被误判成"不是本人"（实测 0.49 / 0.27）。
# 低于这个时长不判定，改用本会话已经确认过的身份。
VOICEPRINT_MIN_JUDGE_SECONDS = 0.9
# 本会话身份的有效期：这么久内通过过长句，短回复可以直接沿用
VOICEPRINT_SESSION_TTL_SECONDS = 180.0
# 设备断线重连会新建一个连接对象，原来的"会话身份"跟着对象一起丢了。
# 实测重连后一句"不用车了"（人声 0.6 秒）又变成"未确认"，被要求重说。
# 所以按设备号记最近一次通过的时间，短回复在这个窗口内直接沿用。
VOICEPRINT_DEVICE_TRUST_SECONDS = 120.0
_TRUSTED_DEVICES: dict[str, tuple[str, float]] = {}


def _device_trust(device_id: str) -> str:
    """这台设备最近有没有通过过声纹（跨断线重连有效）。"""

    cached = _TRUSTED_DEVICES.get(device_id)
    if not cached:
        return ""
    name, at = cached
    return name if time.monotonic() - at <= VOICEPRINT_DEVICE_TRUST_SECONDS else ""


def _speaker_embedder() -> SpeakerEmbedder:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SpeakerEmbedder(Config.VOICEPRINT_MODEL)
    return _EMBEDDER


def _voiceprint_store() -> VoiceprintStore:
    global _VOICEPRINTS
    if _VOICEPRINTS is None:
        _VOICEPRINTS = VoiceprintStore(
            Config.VOICEPRINT_DIR,
            accept=Config.VOICEPRINT_ACCEPT,
            retry=Config.VOICEPRINT_RETRY,
        )
    return _VOICEPRINTS

# 连续多少帧（60ms/帧）超阈值才认作“用户开口”。取 3 帧 = 180ms：
# 实测用户说完话 1.7 秒后会有一帧 RMS 2834 的尾音，1 帧就推进轮次会把
# 滴滴刚返回、还没开播的回复整段作废（设备一声不响停在聆听中）。
VOICE_CONFIRM_FRAMES = 3
VAD_HANGOVER_SECONDS = 0.4
VAD_SILENCE_SECONDS = 2.0
# 说了话却一个字都没识别出来时，从开口算起最多等这么久就强制收尾。
# 星辰 ASR 挂死时既不吐中间结果也不吐终稿，而原来的逻辑把"没有未发送文本"
# 当成"已经出过终稿"，于是永远不收尾——实测卡了 45 秒以上，设备一直停在聆听。
NO_ASR_TEXT_GRACE_SECONDS = 3.0
# 中间结果已经稳定时不必等满 2 秒静音。实测「我从苏州工业园区管委会出发」：
# 说完后 2.1 秒才判静音、再等 2.7 秒终稿，而中间结果在说完 0.35 秒后就已完整。
EARLY_FINALIZE_QUIET_SECONDS = 0.8
EARLY_FINALIZE_STABLE_SECONDS = 1.2
EARLY_FINALIZE_MIN_CHARS = 6
# 收尾等终稿的时长：中间结果稳定时只需 1 秒。实测星辰在 3 秒窗口里也经常
# 不给终稿（日志里"未给终稿，用中间结果兜底"），那 3 秒纯属白等——VAD 收尾到
# 出声的 3~4 秒里有一大半耗在这里，所以压到 1.2 秒，拿不到就直接用中间结果。
FINISH_TIMEOUT_STABLE = 1.0
FINISH_TIMEOUT_DEFAULT = 1.2
# 抢话判定：播报中收到 ASR 文本，且最近 2.5 秒内麦克风确实有声音，才中断播报。
# 星辰的中间结果比说话晚 1 秒以上，窗口太窄会永远判不中。
BARGE_IN_VOICE_WINDOW = 2.5# 星辰会按标点把一句话拆成多个终稿（"帮我叫个车，从福田。" + "到绿景花园。"），
# 相邻终稿间隔小于该值视为同一句，合并后只请求一次滴滴。
# 实测一句话被切成 3 轮（第 13/15/16 轮），每轮都"丢弃上一节点未播完的回复"，
# 用户只能听到半句；窗口从 1.2 秒放宽到 2.2 秒，把碎句收拢再送流程。
MERGE_GAP_SECONDS = 2.2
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
# 4G 掉线时如果正播到一半，按 device_id 记下这段文字；设备重连后补播一次。
# 链路断了没法凭空恢复，但至少别让用户漏掉已经报价的内容。
INTERRUPTED_SPEECH_TTL_SECONDS = 120.0
_INTERRUPTED_SPEECH: dict[str, tuple[str, float]] = {}
# 设备 -> 最近一次追问（"请告诉我你的出发位置："这类）。断线重连或智能体没听懂时，
# 按原话把问题重问一遍，而不是笼统说一句"抱歉，我没听清"。
PENDING_PROMPT_TTL_SECONDS = 600.0
PENDING_PROMPT_MAX_CHARS = 80
_PENDING_PROMPTS: dict[str, tuple[str, float]] = {}


# 流程保留期：设备离开（回待机/掉线）后，叫车流程在滴滴侧保留这么久，
# 期间用户再唤醒可以接着说"选特惠快车"，不必从目的地重新讲。
FLOW_KEEP_SECONDS = 600.0
_FLOW_KEEP_UNTIL: dict[str, float] = {}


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
        self.asr: StreamAsrSession | TelecomAsrSession | None = None
        self.asr_task: asyncio.Task | None = None
        self.tts_queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
        # 语音通道层：下行协议/音频发送与播报管道，都不认识业务语义
        self.out = Outbound(websocket, self.session_id, self.version)
        self.speaker = Speaker(self, self.out)
        self.listener = Listener(self)
        self.agent_lock = asyncio.Lock()
        self.abort_event = asyncio.Event()
        self.speaking = False
        self.listening = False
        self.pending_replies = 0
        # 上行音频的唯一缓冲：解码后就写进来，"送不送识别通道"只由已推送游标决定。
        # 打断、断线重连、通道重建、播报挂起都只是"把游标往回拨再重推"，
        # 不再为每条分支各存一份缓存（那样每次修好一条分支，另一条还是会漏）。
        self._uplink = bytearray()
        self._uplink_end = 0                 # 累计写入字节数（绝对位置）
        self._uplink_sent = 0                # 已经推给识别通道的绝对位置
        self._uplink_sent_at = 0.0           # 游标上次推进的时间，用于丢弃过期旧话
        # 用户这次开口的第一个有声帧（绝对位置）：抢话时把游标拨回这里，
        # 打断句的首字不会丢，开口前的播报回声也不会被补进去
        self._voice_onset = -1
        # 叫车的槽位（等选位置/等确认候选/在问出发地/起终点）都在打车技能里，
        # 主控只按技能给的 TurnDecision 执行，这里不再保留业务状态。
        # 同一轮的重复终稿（星辰常把同一句吐两遍，只差几个字）：记下来过滤
        self._last_handled_turn = -1
        self._last_handled_clean = ""
        self._last_handled_at = 0.0
        # 重连后是否已经检查过能否接回上一单
        self._resume_checked = False
        # 识别通道建立期间用户已经说完话，建好后要补一次收尾
        self._deferred_finalize = False
        # 最后一次有效对话活动（ASR 出文字 / 智能体回复 / 播报结束）。
        # 设备进入聆听态后会一直推麦克风音频，不能拿“收不到音频”当空闲依据。
        self.last_activity = time.monotonic()
        self.idle_task: asyncio.Task | None = None
        # 最近一次收到设备上行音频的时间，以及"设备不上行"告警的限流时刻
        self._last_audio_at = 0.0
        self._no_audio_notice_at = 0.0
        # 上一拍的播报状态：播报结束（播完或被打断）时把上行计时归零，
        # 否则播报期本来就不推流的那十几秒会被算成"设备侧没在推流"
        self._was_speaking = False
        # 服务端 VAD：判断用户这一句是否已经说完
        self._vad_speaking = False
        self._vad_last_voice = 0.0
        self._utterance_has_speech = False
        self._utterance_finalized = False
        self._finalizing = False
        self._vad_ignore_until = 0.0
        self._utterance_peak = 0.0
        # 这一句开口的时刻，用来兜住"ASR 一个字都不吐"的卡死
        self._utterance_started_at = 0.0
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
        # 最近一次播出去、用户还没回答的问句：被打断或断线时靠它补播
        self._unanswered_question = ""
        self._question_replayed = 0
        # 播报期只挂起推流、不关连接：一条通道能跨播报复用，建连次数少一半
        self._asr_paused = False
        # 连续失败轮数，以及上次提示用户的时间（用于限制提示频率）
        self._asr_fail_rounds = 0
        self._asr_notice_at = 0.0
        # 连续"通道活着却一个字都不吐"的重建次数：够了就告诉用户别干等
        self._asr_rebuild_count = 0
        # 声纹：本句音频、本会话已确认的身份、注册中的临时状态
        self._utterance_pcm = bytearray()
        self._voiceprint_name = ""
        self._voiceprint_at = 0.0
        self._enroll: dict | None = None
        # 用户说过的方言（空 = 还没听出来，播报用普通话）
        self._dialect = ""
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
        # 方言兜底模型这次会话是否已经问过：问过一次就不再付第二次延迟
        self._dialect_model_tried = False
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
        self._order_rate_limited = False
        # 订阅被限流后状态未知：这时候不能再说"司机还没接单"
        self._order_degraded = False
        # 上一次问"要继续等吗"的时刻：每 2 分钟问一次，用户答"继续等"时也刷新它
        self._order_last_remind_at = 0.0
        # 上一次把在途状态刷到屏幕的时刻
        self._order_screen_at = 0.0
        self._announced: set[tuple[int, str]] = set()
        self._announced_plates: set[tuple[str, str]] = set()
        # 是否已经匹配到司机（决定“还没接单”提醒要不要发）
        self._driver_seen = False
        # 设备播放进度比下发慢的那一截，用于收尾前等它播完
        self._device_lag = 0.0
        self._last_audio_end_at = 0.0
        # 因轮次变化被丢弃的帧数（本段统计）
        self._frames_dropped = 0
        # 本段文字下发时刻，用来量"屏幕出字 → 第一帧音频"这一段
        self._text_sent_at = 0.0
        self.reply_tasks: set[asyncio.Task] = set()
        self.reply_turns: dict[asyncio.Task, int] = {}
        # 用户每说一句（每条 ASR 会话）就是一轮节点，用来丢弃上一轮没播完的回复
        self.turn_id = 0
        # 最近一次入队的回复属于哪一轮；新一轮开始时据此判断要不要丢弃旧队列
        self._last_reply_turn: int | None = None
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

    async def run(self):
        # 设备刚唤醒/刚重连时会先在本地做一堆事（开机扫 AP、TLS 握手、内存吃紧），
        # hello 偶尔会晚到；10 秒太短会把正常设备当成探测连接踢掉，放宽到 20 秒。
        hello = json.loads(await asyncio.wait_for(self.ws.receive_text(), timeout=20))
        if hello.get("type") != "hello":
            raise RuntimeError("首条消息不是 hello")

        self.version = int(hello.get("version") or 1)
        self.out.version = self.version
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
        # 定位一直取不到时，先看设备到底报了哪些字段：cereg 空说明模组没注册上
        # （设备走 Wi-Fi 时就是这样），lbs 空说明模组 LBS 没定出来。
        logger.info(
            "设备板级信息：carrier=%s csq=%s cereg=%s lbs=%s wifi_scan=%d 个 客户端 IP=%s",
            board.get("carrier"),
            board.get("csq"),
            json.dumps(board.get("cereg") or {}, ensure_ascii=False),
            json.dumps(board.get("lbs") or {}, ensure_ascii=False),
            len(board.get("wifi_scan") or []),
            client_ip or "未知",
        )
        asyncio.create_task(geo.resolve(self.device_id, board, client_ip))

        self.tts = (
            MockTtsClient(Config.TELECOM_TTS_SAMPLE_RATE)
            if Config.TELECOM_MOCK
            else tts_shared_client()
        )
        # 下发给设备的输出采样率需与 TTS 保持一致，避免设备端重采样
        await self.send_json(
            xp.server_hello(
                self.session_id, sample_rate=Config.TELECOM_TTS_SAMPLE_RATE
            )
        )
        self.speaker.start()
        self.idle_task = asyncio.create_task(self._idle_watchdog())
        self.out.start_keepalive()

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
        # 上行音频的唯一入口：先记账，再由"已推送游标"决定送不送识别通道。
        # 播报期只记账不推送，打断/重建/重连都用同一个游标补推——
        # 各分支不再各写一套缓存，"句首丢一两个字"就不会在别的分支上复发。
        self._keep_uplink(pcm)
        if self.listening and not self.speaking and not self._asr_paused:
            self._flush_uplink()
        self._track_speech(pcm)
        self._last_audio_at = time.monotonic()
        if self.speaking:
            self._speaking_frames += 1

    # ---------------------------------------------------------- 上行音频账本
    def _keep_uplink(self, pcm: bytes):
        """把上行音频记进唯一缓冲；不管在播报还是聆听，先记着。"""

        self._uplink.extend(pcm)
        self._uplink_end += len(pcm)
        overflow = len(self._uplink) - UPLINK_KEEP_PCM
        if overflow > 0:
            del self._uplink[:overflow]
            # 缓冲裁掉的头已经不可能再补推，游标跟着往前挪
            self._uplink_sent = max(self._uplink_sent, self._uplink_end - len(self._uplink))

    def _uplink_floor(self) -> int:
        """缓冲里还留得住的最早绝对位置。"""

        return self._uplink_end - len(self._uplink)

    def _flush_uplink(self) -> int:
        """把游标之后还没送出的音频推给识别通道，返回这次送出的字节数。"""

        session = self.asr
        if session is None or session.is_closed():
            return 0
        start = max(0, self._uplink_sent - self._uplink_floor())
        if start >= len(self._uplink):
            return 0
        data = bytes(self._uplink[start:])
        session.push_pcm(data)
        self._uplink_sent = self._uplink_end
        self._uplink_sent_at = time.monotonic()
        return len(data)

    def _rewind_uplink(self, seconds: float):
        """把游标往回拨：接下来会把这一段重新送一遍（整段重推用）。"""

        self._uplink_sent = max(
            self._uplink_floor(), self._uplink_end - int(16000 * 2 * seconds)
        )

    def _drop_stale_uplink(self, limit: float):
        """通道断了很久才重建：这段旧话不能再当用户的最新回答送进去。"""

        if self._uplink_sent_at and time.monotonic() - self._uplink_sent_at > limit:
            self._uplink_sent = self._uplink_end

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
            # 播报期的上行帧只记账不推送，但用户真开口的位置要记住：
            # 抢话确认后把游标拨回这里，打断句的首字才不会被"播报期"吃掉
            if rms >= VAD_RMS_THRESHOLD:
                if self._voice_onset < 0:
                    self._voice_onset = self._uplink_end - len(pcm)
            elif self._voice_onset >= 0 and now - self._last_loud_at > 0.6:
                # 停口超过 0.6 秒：这次开口已经结束，下一次开口重新记位置
                self._voice_onset = -1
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
                self._utterance_started_at = now
            self._vad_speaking = True
            self._vad_last_voice = now
            if not self._utterance_has_speech:
                self._utterance_peak = 0.0
                # 新的一句开始：声纹只认这一句的音频，不能混上一句
                self._utterance_pcm.clear()
            self._utterance_peak = max(self._utterance_peak, rms)
            self._utterance_has_speech = True
            self._utterance_finalized = False
            if len(self._utterance_pcm) < MAX_UTTERANCE_PCM:
                self._utterance_pcm.extend(pcm)
            return

        # 一句话里的弱音和停顿也要留下来：声纹必须用连续音频，
        # 只保留超过阈值的帧会拿到又碎又短的一段，长度不够就直接放弃判定
        # （实测"声纹完全不起作用"就是这个原因）。
        if self._vad_speaking and len(self._utterance_pcm) < MAX_UTTERANCE_PCM:
            self._utterance_pcm.extend(pcm)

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
            elif now - self._utterance_started_at >= NO_ASR_TEXT_GRACE_SECONDS:
                # 说了话却一个字都没吐出来（ASR 挂死/通道刚重建）：
                # 不能再当成"已经出过终稿"干等，否则这一轮永远收不了尾
                logger.warning(
                    "VAD：静音 %.1fs 但 ASR 未吐出任何文字，强制收尾",
                    now - self._vad_last_voice,
                )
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
            # 抢话后用户还在说：必须恢复推流，否则后面的话全被当成播报期回声丢掉
            self._asr_paused = False
            # 用户是在播报期开口的，那几帧没有送进识别通道：把游标拨回开口那一刻
            # 再整段补推。不补的话"啊不是，是白塘…"只剩后半句（实测识别成"白糖董"）
            onset = self._voice_onset
            self._voice_onset = -1
            if onset >= 0:
                self._uplink_sent = max(self._uplink_floor(), onset)
                pushed = self._flush_uplink()
                if pushed:
                    logger.info("抢话补入句首音频：%.1f 秒", pushed / 32000)
            # 播报这段静默不算“通道无回应”，恢复时把计时起点顺延
            self._asr_active_at = time.monotonic()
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
        self.turn_id += 1
        # 用户开口/抢话：恢复推流（播报期挂起过）
        self._asr_paused = False
        self._asr_active_at = time.monotonic()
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

        # 通道还活着就复用：播报期已经不关它了，这里再关一次等于把刚建好的
        # 连接扔掉重建，正是上游被限流的来源。只有通道已死、或者还挂着上一句
        # 没吐完的文本时才换一条。
        if self.asr is not None and (self.asr.is_closed() or self.asr.has_unemitted()):
            stale = self.asr
            self.asr = None
            asyncio.create_task(stale.close())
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
        state = agent_last_state(self.flow_key)
        if time.monotonic() >= _FLOW_KEEP_UNTIL.get(self.flow_key, 0.0):
            # 流程已过期（或本来就没有未完成的单）。但滴滴侧那条旧会话可能还留着
            # （断线时只要 awaiting_input 就保留）：隔了十几分钟重连还接着用，
            # 用户新说的目的地会被旧流程当成"选车型/选出发地"的回答（实测 19:04
            # 重连后滴滴回"现在是在选车型这一步哦"）。这里顺手把过期会话清掉。
            if state and state.get("stage") != "ordered":
                logger.info("重连时旧流程已过期（stage=%s），清空会话重新开始", state.get("stage"))
                agent_reset(self.flow_key)
                _FLOW_KEEP_UNTIL.pop(self.flow_key, None)
            return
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

    async def _open_asr(self, replay_recent: bool = False):
        """识别通道由语音通道层维护，这里只做转发。"""

        await self.listener.open(replay_recent)

    async def _pause_asr_for_playback(self):
        await self.listener.pause_for_playback()

    def _asr_notice_due(self) -> bool:
        return self.listener.notice_due()

    async def _stop_listening(self):
        await self.listener.stop()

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
        # 打断后重新开始：播报期的回声不该被当成新回答。设备紧接着会自己补发
        # 打断前 1 秒的预录，所以游标直接推到最新，避免同一段音频说两遍。
        self._uplink_sent = self._uplink_end
        self._voice_onset = -1
        # 设备已经停播：恢复推流，紧接着补发的 1 秒预录要能进识别通道
        self._asr_paused = False
        self._asr_active_at = time.monotonic()
        # 设备本地打断后会直接回到聆听态（AFE 一直开着，不会再发 listen start），
        # 网关这边必须把状态对齐，否则重建识别通道会被 listening=False 拦掉
        self.listening = True
        self.ended = False
        self.last_activity = time.monotonic()
        # 播报期设备不上行，星辰往往已经把识别通道关掉（播报结束日志里的
        # "通道需重建"就是这一路）。设备又不会再发 listen start，没人来重建，
        # 用户打断说的"可以/是"只会堆在缓存里，永远进不了 ASR——这里自己补建。
        if self.asr is None or self.asr.is_closed():
            stale = self.asr
            self.asr = None
            if stale is not None:
                asyncio.create_task(stale.close())
            self.asr_task = asyncio.create_task(self._open_asr())
        # 还没被回答的问句被打断就补播一次：否则用户只看到"聆听中"，
        # 根本不知道该说"确认"还是"取消"（长播报后半段被截掉的典型事故）。
        if self._unanswered_question and self._question_replayed < 1:
            self._question_replayed += 1
            logger.info("问句被打断，1.5 秒后补播：%s", self._unanswered_question)
            asyncio.create_task(self._replay_question(self._unanswered_question))

    async def _replay_question(self, question: str):
        await asyncio.sleep(1.5)
        # 用户已经开口（或又问出了新问题）就不再补播，避免抢话
        if self._unanswered_question != question or self._utterance_has_speech:
            return
        logger.info("补播被打断的问句：%s", question)
        await self.tts_queue.put((self.turn_id, question))
        self._last_reply_turn = self.turn_id

    async def _enqueue_reply(self, turn: int, text: str):
        """信息段和结尾问句分开入队：长播报被打断时，问句还能完整播出去。

        "楼栋号改一句确认"这类改写属于业务槽位，交给当前技能处理；
        技能没这能力时原样返回。
        """
        text = agent_peek_reply(self.flow_key, text)
        if not text:
            return
        info, question = _split_question(text)
        if info:
            await self.tts_queue.put((turn, info))
            self._last_reply_turn = turn
        if question:
            self._unanswered_question = question
            self._question_replayed = 0
            await self.tts_queue.put((turn, question))
            self._last_reply_turn = turn

    async def _push_text_only(self, turn: int, text: str):
        """只让屏幕上出字、不出声：等待类占位用，避免用户对着黑屏干等。

        用 "screen" 帧：播放侧只发字幕指令、不进 TTS。早先用 "text" 帧，
        占位语会被念出来、还和后面的报价粘成一句（"正在查询价格车型与预估价"）。
        """
        if not text or turn != self.turn_id:
            return
        await self.frame_queue.put(("screen", text, turn, self._playback_id))

    async def _push_screen_hint(self, text: str):
        """下发前先上屏一句占位（内容由技能给，例如报价前的"起点…终点…"）。

        这句是业务话术，主控只负责放到屏幕上：跑腿/其他技能不要借用。
        """

        hint = agent_screen_hint(self.flow_key, text)
        if not hint:
            return
        await self._push_text_only(self.turn_id, hint)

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
            # 通道在正常出字：重建计数归零，重推用的历史语音也没必要留了
            self._asr_rebuild_count = 0
            self._asr_notice_at = 0.0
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
    def _order_alive(self) -> bool:
        """订单是否还活着：有单号，且状态不是"订单真的结束"。

        两个坑都踩过：
        1. 不能看 stage == "ordered"——用户多说一句，滴滴就把 stage 退回
           awaiting_input，订单其实还是 created，订阅会被误停；
        2. 不能把 aborted 当终态——那是"这轮对话流程被中止"的流程状态，
           实测 aborted 之后订单 od0EnIbwdxeDy1 仍在正常等接单。
        真实终态只认订单事件里那些 cancelled/finished 之类的词。
        """
        return agent_alive(self.flow_key, agent_last_state(self.flow_key))

    def _order_in_flight(self) -> bool:
        """是否处于“已下单、还没结束”的阶段。"""
        return self._order_alive()

    async def _start_order_watch(self):
        """下单后开始订阅司机信息；同一时刻只保留一条订阅。"""
        if self._order_task is not None and not self._order_task.done():
            return
        if not self._order_in_flight():
            return
        self._order_since = int(time.time())
        self._order_started_at = time.monotonic()
        self._order_event_at = time.monotonic()
        self._order_screen_at = time.monotonic()
        # 只在首次进入盯单时起算；重连/重复调用不能把 2 分钟间隔清零，
        # 否则用户答一句"继续等"就会马上又被问一次
        if self._order_last_remind_at <= 0:
            self._order_last_remind_at = time.monotonic()
        self._driver_seen = False
        self._order_degraded = False
        self._order_task = asyncio.create_task(self._order_watch_loop())
        # 定时检查必须独立成任务：SSE 一旦连上就长期不返回，
        # 把“提醒/上限”放在订阅循环里，会永远等不到执行（实测 240 秒一次都没触发）。
        self._order_timer = asyncio.create_task(self._order_timer_loop())
        logger.info("订单在途：开始订阅司机信息")
        # 屏幕上先给一句"正在等候司机接单"，别让人对着黑屏等
        asyncio.create_task(self._push_driver_wait_hint())

    async def _push_driver_wait_hint(self):
        """下单后立刻上屏：让用户第一时间看到"正在等候司机接单"。

        这句必须排在"已下单"那句回复之后（_start_order_watch 在本轮回复
        入队后才调用），才会成为屏幕上的最后一条、在聆听中界面继续保留。
        设备端在聆听态会忽略新的聊天消息，所以只能趁播报中推。
        """

        await asyncio.sleep(0.2)
        if self._driver_seen or self._order_task is None:
            return
        await self._push_text_only(
            self.turn_id, agent_notice(self.flow_key, "wait_screen", "正在等候司机接单，请稍候…")
        )
        logger.info("已下单：上屏「正在等候司机接单」占位")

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
            # 订单已经终结（取消/完成/中止）但事件流没给出可播的文案：
            # 这里兜底收尾，否则会一直挂着订阅、反复撞上游配额。
            if not self._order_alive():
                state = agent_last_state(self.flow_key)
                logger.info(
                    "订单已不在途（状态 %s），停止盯单", state.get("status") or "未知"
                )
                await self._announce(
                    agent_notice(
                        self.flow_key,
                        "order_ended",
                        "这一单已经结束了，我先不盯着了。",
                    ),
                    force=True,
                )
                await asyncio.sleep(1.0)
                await self._end_session(force=True)
                return
            if time.monotonic() - self._order_started_at > ORDER_WATCH_MAX_SECONDS:
                logger.info("订单在途已超过 %.0f 秒，停止盯单", ORDER_WATCH_MAX_SECONDS)
                await self._announce(
                    agent_notice(
                        self.flow_key,
                        "watch_timeout",
                        "订单还没结束，这单我先不盯着了，可以说查询订单继续查看。",
                    ),
                    force=True,
                )
                await asyncio.sleep(1.0)
                await self._end_session(force=True)
                return
            if (
                not self._driver_seen
                and time.monotonic() - self._order_last_remind_at
                > ORDER_SILENT_REMIND_SECONDS
            ):
                # 已经匹配到司机还问“司机还没接单”会显得很蠢（实测触发过）。
                # 每隔 2 分钟问一次，而不是只问一次；用户答完"继续等"后重新计时。
                self._order_last_remind_at = time.monotonic()
                if self._order_degraded:
                    # 订阅被限流/中断，手里根本没有最新状态：这时说"还没接单"
                    # 就是瞎猜（实测司机已接单还问要不要继续等）。
                    logger.warning("司机信息订阅不可用，状态未知，跳过“还没接单”提醒")
                else:
                    await self._announce(
                        agent_notice(
                            self.flow_key, "no_driver", "司机还没接单，要继续等吗？"
                        )
                    )
            # 订单在途的"在等/已接单"状态每隔一会儿刷到屏幕上：
            # 设备一回待命就会清空字幕，不刷的话用户根本看不出这单还盯着没盯
            if time.monotonic() - self._order_screen_at >= ORDER_SCREEN_REFRESH_SECONDS:
                self._order_screen_at = time.monotonic()
                minutes = max(1, int((time.monotonic() - self._order_started_at) // 60))
                await self._push_text_only(
                    self.turn_id,
                    (
                        f"司机已接单 {minutes} 分钟"
                        if self._driver_seen
                        else f"等司机接单 {minutes} 分钟"
                    ),
                )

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
                        if self._order_rate_limited:
                            # 被限流：拉长间隔，别把配额撞穿
                            self._order_rate_limited = False
                            backoff = ORDER_RATE_LIMIT_BACKOFF
                            break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.info(
                        "司机信息订阅中断（%s），%.0f 秒后重连",
                        type(exc).__name__,
                        backoff,
                    )
                    # 订阅断了就等于状态未知：这期间不能再说"司机还没接单"
                    self._order_degraded = True
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)
        finally:
            logger.info("司机信息订阅结束")

    async def _on_order_event(self, event: dict) -> bool:
        """处理一条订单事件；返回 False 表示这单已终结，不用再订阅。"""
        text = agent_event_text(self.flow_key, event)
        created = int(event.get("created_at") or 0)
        status = (event.get("status") or "").strip()
        if created:
            self._order_since = max(self._order_since, created)
        # 上游把限流错误当成一条订单事件推回来了（taxi_query_order quota exceeded）。
        # 这不是给用户听的内容，也不能继续按 1 秒重连，否则永远撞配额。
        lowered = text.lower()
        if "rate limit" in lowered or "quota" in lowered:
            logger.warning("订单事件被上游限流，%.0f 秒后再试：%s", ORDER_RATE_LIMIT_BACKOFF, text)
            self._order_rate_limited = True
            # 限流期间状态未知：后面"司机还没接单，要继续等吗"那类提醒必须先闭嘴
            self._order_degraded = True
            return True
        if not text:
            return True
        self._order_degraded = False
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
        if agent_event_terminal(self.flow_key, event):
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
            # 用户在说话/设备在播报，插话会打断他：声音先不播，但必须上屏，
            # 否则司机接单、订单结束这类关键信息就这么静默丢了（实测连丢三次）。
            logger.info("用户一直在说话/设备在播报，这条改成上屏：%s", text)
            await self._push_text_only(self.turn_id, text)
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
        # 通道已经给出终稿：重建计数归零，历史语音不必再重推
        self._asr_rebuild_count = 0
        self._asr_notice_at = 0.0
        if text and self.speaking and not self._barging:
            # 刚刚已经处理过同一句（星辰把一句话吐两遍终稿，第二遍迟到 1~2 秒）：
            # 那不是抢话，是残句。不忽略的话，每次播报刚开口就被自己上一句掐掉，
            # 实测"已选择快车。订单确认：…"一个字都没播出去。
            core_now = text.strip().strip("。！？!?，, ").lower().replace(" ", "")
            if (
                core_now
                and core_now == self._last_handled_clean
                and time.monotonic() - self._last_handled_at <= 8.0
            ):
                logger.info("播报中收到刚处理过的重复终稿，忽略：%s", text)
                self._utterance_finalized = True
                return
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

        # 只有用户说方言时才换方言音色：判断要用原始识别文本，
        # smart_text 已经被翻成普通话，方言特征词全没了
        raw_for_dialect = getattr(self.asr, "last_raw", "") or text
        # 规则判不出时才问一次模型（首轮兜底），失败/超时不影响对话。
        # 一次会话最多问一次：模型超时 1 秒且异常时会反复超时（实测同一段对话
        # 里 23:00/23:02/23:04 各吃 1 秒），重连后 _dialect 被清空又会重来。
        label = await agent_arbitrate.judge(
            raw_for_dialect,
            lang=getattr(self.asr, "last_lang", ""),
            current=self._dialect,
            allow_model=not self._dialect_model_tried,
        )
        self._dialect_model_tried = True
        if label and label != self._dialect:
            self._dialect = label
            logger.info("用户说方言：%s，播报换用音色 %s", label, dialect_voice(label))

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
        await self.listener.on_end(session)

    # ---------------------------------------------------------- 声纹鉴权
    async def _ask_voiceprint(self, turn: int, text: str) -> None:
        """声纹复验提示不插播：设备正在播报时排队，等这一轮播完再说。"""

        if not self._asr_paused:
            await self._enqueue_reply(turn, text)
            return

        async def _later() -> None:
            deadline = time.monotonic() + 30
            while self._asr_paused and time.monotonic() < deadline:
                await asyncio.sleep(0.2)
            await self._enqueue_reply(turn, text)

        asyncio.create_task(_later())
        logger.info("声纹复验提示排队，等本轮播报结束再播")

    async def _voiceprint_gate(self, turn: int, text: str, pcm: bytes) -> bool:
        """身份闸门：返回 True 表示这句话已经被拦下，调用方不要再往下走。

        采用"先 ASR 后丢弃"：文本已经识别出来了，但名册外的人不把文本送进
        叫车流程，只回一句统一的无权提示。
        """
        if not Config.VOICEPRINT_ENABLED:
            return False
        store = _voiceprint_store()
        core = text.strip().strip("。！？!?，, ")
        if await self._voiceprint_command(turn, core, store):
            return True
        if self._enroll is not None:
            await self._voiceprint_collect(core, pcm, store)
            return True
        if not store.load(self.device_id):
            # 名册还空着：不拦，否则新设备连"登记我的声音"都说不出口
            return False
        # 先看这句子到底有多少人声：只说了"是的""可以"时，任何声纹模型都判不准，
        # 硬判只会把主人拒掉，还会顺手撤销整个会话的身份（后面每句都被拒）。
        speech = _speech_seconds(pcm)
        if speech < VOICEPRINT_MIN_JUDGE_SECONDS:
            fresh = ""
            if self._voiceprint_name and (
                time.monotonic() - self._voiceprint_at <= VOICEPRINT_SESSION_TTL_SECONDS
            ):
                fresh = self._voiceprint_name
            else:
                fresh = _device_trust(self.device_id)
            logger.info(
                "本句人声 %.2f 秒，不足以做声纹判定（会话身份：%s，本机信任：%s）",
                speech,
                self._voiceprint_name or "未确认",
                fresh or "无",
            )
            if fresh:
                logger.info("沿用已确认的身份：%s", fresh)
                return False
            await self._ask_voiceprint(turn, "请把刚才的话说完整一点，我要确认是主人。")
            return True
        vector = _speaker_embedder().embed(pcm)
        if vector is None:
            # 有人声却提不出特征（罕见）：身份还在就沿用，否则请他重说
            identity = self._voiceprint_name or _device_trust(self.device_id)
            logger.info(
                "本句人声 %.2f 秒但声纹特征提取失败（会话身份：%s）",
                speech,
                identity or "未确认",
            )
            if identity:
                return False
            await self._ask_voiceprint(turn, "没听清，请完整说一遍刚才的话，我要确认是主人。")
            return True
        match = store.identify(self.device_id, vector)
        # 每一句都记分数：排查"别人怎么进来的"时，没有分数只能猜
        logger.info(
            "声纹分数 %.2f（%s，会话身份：%s）",
            match.score,
            match.status,
            self._voiceprint_name or "未确认",
        )
        if match.status in ("owner", "member"):
            if not self._voiceprint_name:
                logger.info("声纹通过：%s（%.2f）", match.name, match.score)
            self._voiceprint_name = match.name
            self._voiceprint_at = time.monotonic()
            # 断线重连后新会话对象也能沿用，避免短回复又被当成"未确认"
            _TRUSTED_DEVICES[self.device_id] = (match.name, self._voiceprint_at)
            return False
        if match.status == "retry":
            if self._voiceprint_name and (
                time.monotonic() - self._voiceprint_at <= VOICEPRINT_SESSION_TTL_SECONDS
            ):
                # 会话身份已经确认过：中间档分数不足以推翻它。原来这里会插一句
                # "没听清…我要确认是主人"，正好打断叫车的下一步问答（15:24 实测）。
                logger.info(
                    "声纹分数 %.2f 中间档，会话身份已确认（%s），不打断本轮",
                    match.score,
                    self._voiceprint_name,
                )
                return False
            logger.info("声纹分数 %.2f 落在中间档，要求复验", match.score)
            await self._ask_voiceprint(turn, "没听清，请再说一遍刚才的话，我要确认是主人。")
            return True
        if self._voiceprint_name:
            logger.info("声纹分数 %.2f 明显不符，撤销本会话的声纹授权", match.score)
            self._voiceprint_name = ""
        # 长句都被判成别人，说明换了人：连本机信任一起清掉，
        # 不然他接着说一句短的就能凭旧信任混进来。
        _TRUSTED_DEVICES.pop(self.device_id, None)
        logger.info("声纹未通过（最高分 %.2f），拒绝本次输入：%s", match.score, text[:20])
        await self._enqueue_reply(turn, DENY_REPLY)
        return True

    async def _voiceprint_command(self, turn: int, core: str, store) -> bool:
        """登记/添加/删除口令；返回 True 表示这句话是管理指令，业务不要再处理。"""

        if not core:
            return False
        if _ENROLL_CANCEL.match(core):
            self._enroll = None
            await self._enqueue_reply(turn, "已经取消登记。")
            return True
        if _ENROLL_OWNER.match(core):
            self._enroll = {"role": "owner", "name": "主人", "vectors": []}
            await self._enqueue_reply(
                turn, f"好，请说{VOICEPRINT_ENROLL_SAMPLES}句话让我记住你的声音，第一句请说。"
            )
            return True
        matched = _ENROLL_MEMBER.match(core)
        if matched:
            if store.owner(self.device_id) is None:
                await self._enqueue_reply(turn, "这台设备还没有主人，请主人先说登记我的声音。")
                return True
            name = (matched.group("name") or "").strip()
            if not name:
                name = f"家人{len(store.members(self.device_id)) + 1}"
            self._enroll = {"role": "member", "name": name, "vectors": []}
            await self._enqueue_reply(
                turn,
                f"好，请让{name}说{VOICEPRINT_ENROLL_SAMPLES}句话，第一句请说。",
            )
            return True
        matched = _ENROLL_DROP.match(core)
        if matched:
            name = (matched.group("name") or "").strip()
            await self._enqueue_reply(turn, store.remove(self.device_id, name))
            return True
        return False

    async def _voiceprint_collect(self, core: str, pcm: bytes, store) -> None:
        """注册过程中：把每一句的声纹攒起来，凑够再求平均入库。"""

        enroll = self._enroll
        if enroll is None:
            return
        if core.startswith("取消"):
            self._enroll = None
            await self._enqueue_reply(self.turn_id, "已经取消登记。")
            return
        vector = _speaker_embedder().embed(pcm)
        if vector is None:
            await self._enqueue_reply(self.turn_id, "这句话太短了，请再多说几个字。")
            return
        enroll["vectors"].append(vector)
        left = VOICEPRINT_ENROLL_SAMPLES - len(enroll["vectors"])
        if left > 0:
            await self._enqueue_reply(self.turn_id, f"好，还有{left}句。")
            return
        averaged = np.mean(np.stack(enroll["vectors"]), axis=0)
        averaged = averaged / (float(np.linalg.norm(averaged)) + 1e-8)
        reply = store.enroll(self.device_id, enroll["name"], averaged, enroll["role"])
        role = enroll["role"]
        name = enroll["name"]
        self._enroll = None
        if role == "owner" and store.owner(self.device_id) is not None:
            self._voiceprint_name = name
            self._voiceprint_at = time.monotonic()
            _TRUSTED_DEVICES[self.device_id] = (name, self._voiceprint_at)
        logger.info("声纹登记完成：%s（%s）", name, role)
        await self._enqueue_reply(self.turn_id, reply)

    async def _handle_sentence(self, turn: int, text: str):
        async with self.agent_lock:
            logger.info("本句识别结果（第 %s 轮）：%s", turn, text)
            # 用户已经开口：之前那句没答完的问句不必再补播了
            self._unanswered_question = ""
            await self.send_json(xp.stt_message(text, self.session_id))
            clean = text.strip().strip("。！？!?，, ").lower().replace(" ", "")
            # 同一轮里星辰偶尔把同一句吐两遍终稿（"好的，就是这里从这边出发。" 与
            # "好的，就从这边出发。"）：第二遍不能再当新的一句处理，否则会按当时的
            # "等候选"状态把刚确认的起终点整个重置掉（实测反复问起点）。
            handled_at = time.monotonic()
            if (
                turn == self._last_handled_turn
                and handled_at - self._last_handled_at <= 8.0
                and clean
                and (
                    _same_utterance(clean, self._last_handled_clean)
                    or _char_overlap(clean, self._last_handled_clean) >= 0.8
                )
            ):
                logger.info("同一轮的重复终稿，忽略：%s", text)
                return
            self._last_handled_turn = turn
            self._last_handled_clean = clean
            self._last_handled_at = handled_at
            # 上一轮回复还没播完就来了新的一句（ASR 常把一句话拆成两段终稿）：
            # 旧轮必须作废，否则两段回复会叠在一起播——实测"起点改好了"和
            # "终点改好了"同时响，用户听到的是两条互相矛盾的确认。
            if self.pending_replies > 0 or self._tts_busy or not self.tts_queue.empty():
                self.turn_id += 1
                turn = self.turn_id
                logger.info("上一轮回复未播完，作废旧回复后按新的一句处理：%s", text[:20])
            # 声纹鉴权：名册外的人说到这里就停，不把文本送进叫车流程。
            # 优先用 VAD 切出来的这一句；打断后紧接着说的话 VAD 在回声保护期里
            # 不攒音频（实测"可以，可以"拿到 0.00 秒），这种句子退回最近 3 秒
            # 上行音频，否则等于拿着空音频把声纹判定整个跳过。
            sentence_pcm = bytes(self._utterance_pcm)
            self._utterance_pcm.clear()
            if len(sentence_pcm) < 16000:
                tail = bytes(self._uplink[-16000 * 2 * 3:])
                if len(tail) > len(sentence_pcm):
                    sentence_pcm = tail
            if await self._voiceprint_gate(turn, text, sentence_pcm):
                return
            # 声纹复验通过后的纯身份声明（"我是主人"）：本地消化，不外发给业务。
            # 不外发的同时把被打断的那个问题重问一遍，用户才知道接下来该答什么。
            if Config.VOICEPRINT_ENABLED and _IDENTITY_ONLY.match(clean):
                logger.info("声纹复验语句，本地消化不外发：%s", text)
                prompt = self._pending_prompt()
                await self._enqueue_reply(turn, prompt or "好的，请继续说。")
                return
            # 唤醒词/退出词是对语音助手本身说的，网关自己处理，不下发。
            if _looks_like_wake(clean):
                # 只唤醒了设备，没有实际需求：静默忽略，避免播报“抱歉没听清”
                return
            if clean in EXIT_WORDS:
                await self.tts_queue.put((turn, "好的，再见。"))
                self._last_reply_turn = turn
                return
            # 叫车槽位（对"要继续等吗"的回答、候选确认、序号选位置、出发地含糊、
            # 重报新行程）都是打车技能自己的知识：主控只按它给的结论执行。
            decision = agent_intercept(self.flow_key, text, clean)
            if decision is not None:
                if decision.watch_touched:
                    # 用户刚回答过"要继续等吗"：盯单提醒从这一刻重新计时
                    self._order_last_remind_at = time.monotonic()
                if decision.reset:
                    agent_reset(self.flow_key)
                    _FLOW_KEEP_UNTIL.pop(self.flow_key, None)
                if decision.text:
                    text = decision.text
                    clean = text.strip().strip("。！？!?，, ").lower().replace(" ", "")
                if decision.handled:
                    if decision.say:
                        await self.tts_queue.put((turn, decision.say))
                        self._last_reply_turn = turn
                    return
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
            # 滴滴要花近 1 秒才返回，先把起终点和"正在查询价格"上屏（技能给的占位话术）。
            # 这句是打车专用的，跑腿/其他技能不实现 screen_hint，不会借用。
            await self._push_screen_hint(clean)
            # 订单类问句：不管本地还记不记得这单，都先让滴滴查当下状态。
            # 换会话/重连后本地上下文没了，原句发过去会被当成新行程、反问出发地（实测）。
            # 取消/退单不是查询，不能改写成"查询订单"——那样永远取消不掉。
            rewritten = agent_prepare(self.flow_key, clean)
            if rewritten:
                text = rewritten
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
                            await self._enqueue_reply(turn, pending)
                            pending = ""
                if buffer.strip() and not self.abort_event.is_set() and turn == self.turn_id:
                    pending += buffer.strip()
                if pending and not self.abort_event.is_set() and turn == self.turn_id:
                    await self._enqueue_reply(turn, pending)
                self._not_understood_streak = 0
            except AgentNotUnderstood:
                # 滴滴没听懂：上下文丢了，或者用户在答非所问。先按本地记下的上一句
                # 追问原话重问一次；连着两次都不行就认定流程已断，让用户重说目的地。
                prompt = self._pending_prompt()
                if prompt and self._not_understood_streak < 1:
                    self._not_understood_streak += 1
                    logger.info("智能体没听懂，重新追问上一句：%s", prompt[:20])
                    if not self.abort_event.is_set() and turn == self.turn_id:
                        await self._enqueue_reply(turn, prompt)
                else:
                    logger.info("连续没听懂，丢弃本地流程，让用户重新说目的地")
                    self._not_understood_streak = 0
                    agent_reset(self.flow_key)
                    _FLOW_KEEP_UNTIL.pop(self.flow_key, None)
                    _PENDING_PROMPTS.pop(self.device_id, None)
                    if not self.abort_event.is_set() and turn == self.turn_id:
                        await self.tts_queue.put(
                            (turn, "刚才的对话断了，我们重新来：请说帮我叫个车去哪里。")
                        )
                        self._last_reply_turn = turn
            except AgentBusinessError as exc:
                # 业务错误要报具体原因，且不能计入"没听懂"的连击，否则会把已经
                # 走完一半的流程整段丢掉（实测预估过期被当成没听懂，退回到问起点）。
                logger.info("智能体业务错误，直接播报原因：%s", exc.message)
                self._not_understood_streak = 0
                if not self.abort_event.is_set() and turn == self.turn_id:
                    await self._enqueue_reply(turn, exc.message)
            except AgentUnavailable as exc:
                # 技能进程连不上/返回 5xx：播兜底，不按"没听懂"处理，
                # 否则用户复述一遍也还是同样失败，只会把流程越推越乱。
                logger.error("技能不可用：%s", exc.message or exc)
                self._not_understood_streak = 0
                if not self.abort_event.is_set() and turn == self.turn_id:
                    await self._enqueue_reply(turn, "这个功能暂时不可用，请稍后再试。")
            except Exception:
                logger.exception("滴滴打车智能体调用失败")
            finally:
                self.pending_replies -= 1
            # 状态记录必须在 abort 判断之外：用户下一句打断时 abort_event 已被
            # 置位，写在 if 里会导致"流程保留期/出发地标记"整段被跳过，
            # 设备掉线重连后就认不出上一单还没走完（实测重连后没有恢复播报）。
            state = agent_last_state(self.flow_key)
            # 记下这一轮问的是不是出发地（技能自己存），下一句太含糊时先追问
            agent_post_turn(self.flow_key, spoken, state)
            # 停在追问状态时把流程保留一段时间，供设备重连后接着用
            if state.get("awaiting_input"):
                _FLOW_KEEP_UNTIL[self.flow_key] = time.monotonic() + FLOW_KEEP_SECONDS
            else:
                _FLOW_KEEP_UNTIL.pop(self.flow_key, None)
            # 智能体把这一单走完了（已发单/已取消），播完最后一句就收尾回待机
            if not self.abort_event.is_set():
                if state.get("awaiting_input") is False:
                    self.conversation_done = True
                # 下单成功后转入“订单在途”：订阅司机接单/到达信息。
                # 这里用 _order_alive 而不是 stage == "ordered"：stage 会因为
                # 用户多说一句就退回 awaiting_input，订单其实还在途。
                # 订单真终结（取消/完成/中止）才停订阅，避免白白挂着 SSE。
                if self._order_alive():
                    await self._start_order_watch()
                else:
                    await self._stop_order_watch()

    async def _idle_watchdog(self):
        """一轮对话彻底结束后（不在播报、无待回复、队列空）静默一段时间就收尾。

        否则设备一直停在“聆听中”，麦克风常开，语音助手再也进不了待机。
        """
        while True:
            await asyncio.sleep(1.0)
            now = time.monotonic()
            # 播报刚结束（正常播完或被本地打断）：上行从这一刻重新计时。
            # 设备在播报期按设计不上行，不归零的话每轮长播报后都会误报
            # "聆听中已 18 秒没有收到设备上行音频"。
            if self._was_speaking and not self.speaking:
                self._last_audio_at = now
            self._was_speaking = self.speaking
            # 设备到底有没有在上行：聆听中却长时间一帧都没有，说明卡在设备侧
            # （麦克风没恢复/上行断了），跟识别通道无关，日志里必须能区分开。
            if (
                self.listening
                and not self.speaking
                and self._last_audio_at
                and now - self._last_audio_at > 8.0
                and now >= self._no_audio_notice_at
            ):
                self._no_audio_notice_at = now + 8.0
                logger.warning(
                    "聆听中已 %.0f 秒没有收到设备上行音频（设备侧没在推流）",
                    now - self._last_audio_at,
                )
                # 超过 20 秒一帧都没有，基本可以确定设备已经不在聆听（播完回待机、
                # 重连后没恢复等）。本地 listening 比设备旧就会一直去补建 ASR
                # 通道，白白占着星辰的连接。这里只修正本地标志，不下发指令。
                if now - self._last_audio_at > 20.0:
                    logger.info(
                        "连续 %.0f 秒无上行，判定设备已离开聆听，修正本地状态",
                        now - self._last_audio_at,
                    )
                    self.listening = False
            await self.listener.maintain()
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
            logger.info("已下发 end_session，设备应回待机")
        except Exception:
            logger.exception("下发 end_session 失败")
        # 4G 半开连接时这一条可能被丢在发送缓冲里（send 不报错、设备收不到），
        # 设备就会一直卡在"说话"。隔 300ms 补发一条，设备侧对 end_session 幂等。
        await asyncio.sleep(0.3)
        try:
            await self.send_json(xp.system_message("end_session"))
        except Exception:
            logger.exception("补发 end_session 失败")
        self.last_activity = time.monotonic()

    async def send_json(self, payload: str):
        """协议指令下发统一走语音通道层，调用点保持原样。"""

        await self.out.send_json(payload)

    async def close(self):
        logger.info("设备断开: device=%s", self.device_id)
        # 播报没播完就断了：把这段文字记下来，重连后补播（4G 掉线无法凭空续上）
        if self.speaking and self._reply_texts:
            # 只补最后 1~2 段：实测断线时积压 7 段，重连后连播成一大段十几秒的
            # "刚才网络断了，我再说一遍。您是从…出发吗？…您说名称或序号都行："，
            # 用户既听不清也接不上话。补播只负责把最近一次没说完的话收个尾。
            text = "".join(self._reply_texts[-2:])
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
        await self.out.stop()
        if self.idle_task is not None:
            self.idle_task.cancel()
            await asyncio.gather(self.idle_task, return_exceptions=True)
        await self.speaker.stop()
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
        logger.warning("设备连上后 20 秒内没发 hello，关闭这条连接（设备会自行重连）")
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