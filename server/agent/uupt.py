"""UU 跑腿开放平台（V3）客户端。

接口事实（以开放平台文档与官方 Skill 包为准）：
- 统一入口 POST {base}/openapi/v3/...，请求头带 X-App-Id；
- body 是 {openId, timestamp, biz, sign}，biz 为业务参数的 JSON 字符串；
- sign = MD5(biz + appSecret + timestamp)，取大写十六进制；
- openId 不是 appId，要先用手机号做一次短信授权换取（tools/uupt_auth.py），
  之后一直复用，丢了才需要重新授权。

关键业务接口：
- /openapi/v3/order/orderPrice  询价，返回 priceToken 与价格、距离
- /openapi/v3/order/addOrder    用 priceToken 下单，返回 orderCode
- /openapi/v3/order/orderDetail 查单
- /openapi/v3/order/cancelOrder 取消，可能产生扣费
- /openapi/v3/order/driverTrack 配送员实时位置
所有查询都不落盘，也不在本模块做重试：跑腿单有副作用，重试必须由上层判断。
"""

import hashlib
import json
import logging
import time

import httpx

from config import Config

logger = logging.getLogger(__name__)


class UuptError(RuntimeError):
    """上游业务错误：message 可以直接播给用户。"""


class UuptNotConfigured(UuptError):
    """没配 appId/appSecret。"""


class UuptNotAuthorized(UuptError):
    """没做短信授权，拿不到 openId。"""


# 国内接口，强制直连：Windows 系统代理会劫持请求
_client = httpx.AsyncClient(timeout=8.0, trust_env=False)

_PRICE_PATH = "/openapi/v3/order/orderPrice"
_ADD_PATH = "/openapi/v3/order/addOrder"
_DETAIL_PATH = "/openapi/v3/order/orderDetail"
_CANCEL_PATH = "/openapi/v3/order/cancelOrder"
_TRACK_PATH = "/openapi/v3/order/driverTrack"
_SMS_PATH = "/openapi/v3/user/unauthorized/sendSmsCode"
_AUTH_PATH = "/openapi/v3/user/unauthorized/auth"


def configured() -> bool:
    return bool(Config.UUPT_APP_ID.strip() and Config.UUPT_APP_SECRET.strip())


def authorized() -> bool:
    return bool(Config.UUPT_OPEN_ID.strip())


def sign(biz_json: str, timestamp: int, secret: str = "") -> str:
    """对外开放平台签名规则：biz + appSecret + 秒级时间戳，md5 后转大写。"""

    key = secret or Config.UUPT_APP_SECRET
    return hashlib.md5(f"{biz_json}{key}{timestamp}".encode("utf-8")).hexdigest().upper()


def _base() -> str:
    return (Config.UUPT_API_BASE or "https://api-open.uupt.com").rstrip("/")


async def _post(path: str, biz: dict, authorized: bool = True) -> dict:
    """发一次业务请求，返回 body；失败抛 UuptError（消息可直接播）。"""

    if not configured():
        raise UuptNotConfigured("跑腿服务还没配置")
    open_id = Config.UUPT_OPEN_ID.strip()
    if authorized and not open_id:
        raise UuptNotAuthorized("跑腿账号还没授权，需要先做一次手机号授权")

    biz_json = json.dumps(biz, ensure_ascii=False, separators=(",", ":"))
    timestamp = int(time.time())
    payload = {
        "timestamp": timestamp,
        "biz": biz_json,
        "sign": sign(biz_json, timestamp),
    }
    if authorized:
        payload["openId"] = open_id

    try:
        response = await _client.post(
            _base() + path,
            json=payload,
            headers={"X-App-Id": Config.UUPT_APP_ID.strip(), "Content-Type": "application/json"},
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.warning("UU 跑腿请求失败：%s（%s）", path, exc)
        raise UuptError("跑腿服务暂时连不上，稍后再试") from exc

    if not isinstance(data, dict):
        raise UuptError("跑腿服务返回异常")
    code = data.get("code")
    if str(code) != "1":
        message = str(data.get("msg") or "").strip() or "跑腿服务暂时不可用"
        logger.warning("UU 跑腿返回错误：%s code=%s %s", path, code, message)
        raise UuptError(message)
    body = data.get("body")
    return body if isinstance(body, dict) else {}


def _city(name: str) -> str:
    city = (name or "").strip()
    if city and not city.endswith("市"):
        city += "市"
    return city


async def price(
    from_address: str,
    to_address: str,
    city_name: str,
    send_type: str = "SEND",
) -> dict:
    """询价；返回 {priceToken, needPayMoney, distance, totalMoney, ...}。"""

    help_order = send_type.upper() == "HELP"
    biz = {
        "fromAddress": from_address,
        "toAddress": from_address if help_order else to_address,
        "sendType": "HELP" if help_order else "SEND",
        "cityName": _city(city_name),
        "specialChannel": 2,
    }
    if help_order:
        biz["goodsType"] = "ALLHELP"
    return await _post(_PRICE_PATH, biz)


async def create_order(
    price_token: str, receiver_phone: str, note: str = ""
) -> dict:
    """用询价拿到的 priceToken 下单；返回 {orderCode, ...}。"""

    biz = {
        "priceToken": price_token,
        "receiver_phone": receiver_phone,
        "pushType": "OPEN_ORDER",
        "payType": "BALANCE_PAY",
        "specialChannel": 2,
        "specialType": "NOT_NEED_WARM",
    }
    if note:
        biz["note"] = note
    return await _post(_ADD_PATH, biz)


async def detail(order_code: str) -> dict:
    return await _post(_DETAIL_PATH, {"order_code": order_code})


async def cancel(order_code: str, reason: str = "用户取消") -> dict:
    return await _post(_CANCEL_PATH, {"order_code": order_code, "reason": reason})


async def driver_track(order_code: str) -> dict:
    return await _post(_TRACK_PATH, {"order_code": order_code})


async def send_sms(phone: str, user_ip: str, image_code: str = "") -> dict:
    """授权第一步：给手机号发验证码（不需要 openId）。"""

    return await _post(
        _SMS_PATH,
        {"userMobile": phone, "userIp": user_ip, "imageCode": image_code},
        authorized=False,
    )


async def auth(phone: str, user_ip: str, sms_code: str, city_name: str) -> dict:
    """授权第二步：用验证码换 openId（不需要 openId）。"""

    return await _post(
        _AUTH_PATH,
        {
            "userMobile": phone,
            "userIp": user_ip,
            "smsCode": sms_code,
            "cityName": _city(city_name),
            "countyName": "",
        },
        authorized=False,
    )
