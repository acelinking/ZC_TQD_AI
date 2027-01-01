import json
import logging
import os

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def _json_env(name: str, default: dict) -> dict:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = json.loads(raw)
    except ValueError:
        logger.warning("%s 不是合法 JSON，已忽略：%r", name, raw)
        return default
    if not isinstance(value, dict):
        logger.warning("%s 必须是 JSON 对象，已忽略", name)
        return default
    return value


def _json_list(name: str, default: list) -> list:
    """解析通道池配置：JSON 数组，每项必须带 url（为空视为无效项）。"""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = json.loads(raw)
    except ValueError:
        logger.warning("%s 不是合法 JSON，已忽略：%r", name, raw)
        return default
    if not isinstance(value, list):
        logger.warning("%s 必须是 JSON 数组，已忽略", name)
        return default
    channels = [item for item in value if isinstance(item, dict) and item.get("url")]
    return channels or default


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "y", "on")


class Config:
    # 服务监听
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = _int("PORT", 8000)

    # 设备侧：OTA 返回给小智设备的 websocket 地址
    PUBLIC_WS_URL = os.getenv("PUBLIC_WS_URL", "wss://your-domain.example/xiaozhi/v1/")
    WS_TOKEN = os.getenv("WS_TOKEN", "")
    PROTOCOL_VERSION = _int("PROTOCOL_VERSION", 3)

    # 电信星辰 MaaS（天翼云）
    TELECOM_APP_ID = os.getenv("TELECOM_APP_ID", "")
    TELECOM_APP_KEY = os.getenv("TELECOM_APP_KEY", "")
    TELECOM_REGION = os.getenv("TELECOM_REGION", "QG")
    TELECOM_WS_BASE = os.getenv("TELECOM_WS_BASE", "wss://xirang-openapi.ctyun.cn")
    TELECOM_ASR_PATH = os.getenv("TELECOM_ASR_PATH","")
    TELECOM_TTS_PATH = os.getenv("TELECOM_TTS_PATH", "")
    TELECOM_TTS_VOICE = os.getenv("TELECOM_TTS_VOICE", "cixingnan")
    TELECOM_TTS_SAMPLE_RATE = _int("TELECOM_TTS_SAMPLE_RATE", 24000)
    TELECOM_TTS_SPEECH_RATE = _float("TELECOM_TTS_SPEECH_RATE", 1.0)
    TELECOM_TTS_VOLUME = _int("TELECOM_TTS_VOLUME", 50)
    TELECOM_AUTH_TTL = _int("TELECOM_AUTH_TTL", 300)
    # sign = AppID/AppKey 的 teleai-cloud-auth-v1 签名；bearer = Authorization: Bearer <key>
    TELECOM_AUTH_MODE = os.getenv("TELECOM_AUTH_MODE", "sign").strip().lower()
    # 两次 TTS 合成之间的最小间隔（秒）。实测服务端连接复用稳定，默认不额外等待
    TELECOM_TTS_MIN_INTERVAL = _float("TELECOM_TTS_MIN_INTERVAL", 0.0)

    # 语音实现：stream = 星辰 Xing-Audio4.0 方言版；telecom = 原星辰接口
    VOICE_PROVIDER = os.getenv("VOICE_PROVIDER", "stream").strip().lower()
    TELEAI_API_KEY = os.getenv(
        "TELEAI_API_KEY", "sk-SmR8HO5cF3o2tRBE09Cd9OcH64orYcBG9eao16Z0PPM5ne1mcSKj"
    )
    TELEAI_ASR_URL = os.getenv(
        "TELEAI_ASR_URL",
        "wss://api-maas.teleai.com.cn/aipaas/voice/v1/xingAsrStreaming/llm-asr",
    )
    TELEAI_TTS_URL = os.getenv(
        "TELEAI_TTS_URL",
        "wss://api-maas.teleai.com.cn/aipaas/voice/v1/xingTtsStreaming/llm-tts",
    )
    # 识别智能度 0=保守（只给原文）/ 1=轻度润色。必须为 1 才有段落级
    # smart_text——方言翻译成普通话就走这条；方言判定用的是 raw_text，不受影响
    TELEAI_ASR_SMART_LEVEL = _int("TELEAI_ASR_SMART_LEVEL", 1)
    TELEAI_ASR_DIALECT_TRANS = _bool("TELEAI_ASR_DIALECT_TRANS", True)
    # 默认普通话音色；识别到用户说方言时由 telecom.dialect 换成对应方言音色
    TELEAI_TTS_VOICE = os.getenv("TELEAI_TTS_VOICE", "xingyue")

    # ---------- 语音通道池：主通道 → 备1 → 备2，握手失败立刻切下一条 ----------
    # 每条通道字段：name 显示名 / url 接入点 / key / proto / sample_rate / voice
    #   proto=binary：专属二进制帧（4.0 的 llm-asr、llm-tts）
    #   proto=json  ：JSON 文本协议（asr 的 rec_status、tts 的 result.audio）
    #   sample_rate：该通道实际输出的采样率，与设备输出不同则网关内重采样
    #   voice      ：该通道是否支持 voice 音色参数（不支持的带上会直接报参数错误）
    _DEFAULT_ASR_CHANNEL = (
        {"name": "4.0", "url": TELEAI_ASR_URL, "key": TELEAI_API_KEY, "proto": "binary"}
        if VOICE_PROVIDER == "stream"
        else {"name": "telecom", "url": "", "key": "", "proto": "json"}
    )
    ASR_CHANNELS = _json_list("ASR_CHANNELS", [_DEFAULT_ASR_CHANNEL])
    TTS_CHANNELS = _json_list(
        "TTS_CHANNELS",
        [
            {
                "name": "4.0",
                "url": TELEAI_TTS_URL,
                "key": TELEAI_API_KEY,
                "proto": "binary",
                "sample_rate": TELECOM_TTS_SAMPLE_RATE,
                "voice": True,
            }
        ],
    )
    # 单条通道的握手超时：0.5 秒建不起来就立刻换下一条，而不是干等
    TTS_CHANNEL_TIMEOUT = _float("TTS_CHANNEL_TIMEOUT", 0.5)
    ASR_CHANNEL_TIMEOUT = _float("ASR_CHANNEL_TIMEOUT", 0.9)

    # 滴滴打车智能体：POST JSON，返回文本
    AGENT_URL = os.getenv("AGENT_URL", "http://127.0.0.1:8100/v1/chat-messages")
    # 技能进程协议的服务根地址（/turn /state /reset /speculate /events）。
    # 默认从 AGENT_URL 推出来，换协议端点不用改 .env。
    AGENT_BASE = os.getenv("AGENT_BASE", AGENT_URL.rsplit("/v1/", 1)[0])
    AGENT_TOKEN = os.getenv("AGENT_TOKEN", "")
    AGENT_TIMEOUT = _float("AGENT_TIMEOUT", 30.0)
    # 终端设备没有 GPS，由配置注入定位与城市；定位留空则由智能体在对话里追问
    AGENT_DEVICE_LOCATION = os.getenv("AGENT_DEVICE_LOCATION", "")
    AGENT_CITY = os.getenv("AGENT_CITY", "")
    # 腾讯位置服务 key：Wi-Fi 模式下用周边 AP 的 BSSID 列表换坐标（智能硬件定位）
    TENCENT_LBS_KEY = os.getenv("TENCENT_LBS_KEY", "")
    # key 开了签名校验时要填 SK（.env 里叫 TENCENT_LBS_SecretKey）
    TENCENT_LBS_SK = os.getenv("TENCENT_LBS_SecretKey", "") or os.getenv(
        "TENCENT_LBS_SK", ""
    )
    # 设备公网 IP 定位兜底，默认关闭：4G 出口 IP 常与实际所在地跨省
    GEO_ALLOW_IP = _bool("GEO_ALLOW_IP", False)
    # sandbox = 体验版 MCP（不产生真实订单），prod = 正式版
    AGENT_ENV = os.getenv("AGENT_ENV", "sandbox").strip().lower()
    AGENT_AUTO = _bool("AGENT_AUTO", True)
    AGENT_DRY_RUN = _bool("AGENT_DRY_RUN", True)
    AGENT_YES = _bool("AGENT_YES", False)

    # ---------- 增值服务：天气 / 音乐 / 跑腿 / 快递 ----------
    # 一律"配了才用"：留空时技能不发请求，只播一句"还没配置"
    # 天气走腾讯位置服务 /ws/weather/v1，和地图搜索共用 TENCENT_LBS_KEY，不另配 key
    # 音乐搜索：GET {base}/search?keywords=&limit=，只播歌名与歌手，不播放
    MUSIC_API_BASE = os.getenv("MUSIC_API_BASE", "")
    MUSIC_API_KEY = os.getenv("MUSIC_API_KEY", "")
    # UU 跑腿开放平台（V3）：appId/appSecret 在控制台「我的应用」取；
    # openId 不是 appId，要用手机号做一次短信授权换取（tools/uupt_auth.py）
    UUPT_APP_ID = os.getenv("UUPT_APP_ID", "")
    UUPT_APP_SECRET = os.getenv("UUPT_APP_SECRET", "")
    UUPT_OPEN_ID = os.getenv("UUPT_OPEN_ID", "")
    UUPT_API_BASE = os.getenv("UUPT_API_BASE", "https://api-open.uupt.com")
    # 订单城市与默认收件人电话：留空则在对话里追问
    UUPT_CITY = os.getenv("UUPT_CITY", "")
    UUPT_RECEIVER_PHONE = os.getenv("UUPT_RECEIVER_PHONE", "")
    # 跑腿技能进程（skills/courier/service.py）：布局与滴滴一致，
    # 网关只按 /turn /state /reset /events 说话，槽位状态机在那个进程里
    COURIER_URL = os.getenv("COURIER_URL", "http://127.0.0.1:8101")
    COURIER_TIMEOUT = _float("COURIER_TIMEOUT", 20.0)
    # 顺丰快递物流查询：GET {url}/query?waybill=
    SF_EXPRESS_API_URL = os.getenv("SF_EXPRESS_API_URL", "")
    SF_EXPRESS_KEY = os.getenv("SF_EXPRESS_KEY", "")

    # 智能体后端：llm 表示在线对话模型，http 表示自定义 HTTP 接口
    AGENT_MODE = os.getenv("AGENT_MODE", "llm")

    # 路由分类最多等多久（秒）：超时按词表/问答兜底，不能让用户干等
    ROUTE_TIMEOUT = _float("ROUTE_TIMEOUT", 1.2)

    # 在线聊天模型（OpenAI 兼容接口）
    CHAT_BASE_URL = os.getenv("CHAT_BASE_URL", "https://api.tokenplus.cn/v1")
    CHAT_MODEL = os.getenv("CHAT_MODEL", "teleai/xing4.0-29b-a4b")
    CHAT_API_KEY = os.getenv("CHAT_API_KEY", "")
    CHAT_TIMEOUT = _float("CHAT_TIMEOUT", 20.0)
    CHAT_TEMPERATURE = _float("CHAT_TEMPERATURE", 0.6)
    CHAT_HISTORY_TURNS = _int("CHAT_HISTORY_TURNS", 6)
    CHAT_SYSTEM_PROMPT_FILE = os.getenv(
        "CHAT_SYSTEM_PROMPT_FILE",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", "didi_agent.md"),
    )
    CHAT_SYSTEM_PROMPT = os.getenv("CHAT_SYSTEM_PROMPT", "")
    # 追加到请求体的厂商私有参数，例如关闭思考：
    # CHAT_EXTRA_BODY={"chat_template_kwargs":{"enable_thinking":false}}
    CHAT_EXTRA_BODY = _json_env("CHAT_EXTRA_BODY", {})

    # 本地联调：不调用真实星辰/智能体，用固定文本模拟
    TELECOM_MOCK = os.getenv("TELECOM_MOCK", "0") == "1"
    AGENT_MOCK = os.getenv("AGENT_MOCK", "0") == "1"
    MOCK_ASR_TEXT = os.getenv("MOCK_ASR_TEXT", "我要打车去火车站")
    MOCK_AGENT_REPLY = os.getenv(
        "MOCK_AGENT_REPLY", "好的，已为您叫车，司机大约三分钟后到达。"
    )

    # 服务端声纹鉴权（默认关闭）：一台设备 1 个主人 + 最多 2 个家人，
    # 名册外的人说话统一回一句无权提示，不把文本送进叫车流程。
    VOICEPRINT_ENABLED = os.getenv("VOICEPRINT_ENABLED", "0") == "1"
    _SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
    VOICEPRINT_MODEL = os.getenv(
        "VOICEPRINT_MODEL",
        os.path.join(_SERVER_DIR, "models", "3dspeaker_campplus_sv_zh_cn_16k.onnx"),
    )
    VOICEPRINT_DIR = os.getenv(
        "VOICEPRINT_DIR", os.path.join(_SERVER_DIR, "data", "voiceprints")
    )
    # 阈值双档：高于 accept 直接放行，低于 retry 直接拒，中间档复验一次
    VOICEPRINT_ACCEPT = _float("VOICEPRINT_ACCEPT", 0.72)
    VOICEPRINT_RETRY = _float("VOICEPRINT_RETRY", 0.55)