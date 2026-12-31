"""腾讯位置服务 WebService 调用：POI 搜索、逆地理、天气共用一套签名。

key 与 SK 都在 .env 的 TENCENT_LBS_KEY / TENCENT_LBS_SecretKey；key 开了签名校验，
签名规则是「参数名升序、未编码原始值拼串、末尾接 SK」取 md5，sig 放 query。
参数发送顺序也必须升序，乱序或放 header 一律 111 签名失败。
"""

import hashlib
import logging

import httpx

from config import Config

logger = logging.getLogger(__name__)

BASE = "https://apis.map.qq.com"

# 国内接口，但仍强制直连：Windows 系统代理会劫持请求
_client = httpx.AsyncClient(timeout=4.0, trust_env=False)


def available() -> bool:
    return bool(Config.TENCENT_LBS_KEY.strip())


def _sig(path: str, params: dict, sk: str) -> str:
    raw = "&".join(f"{key}={params[key]}" for key in sorted(params))
    return hashlib.md5(f"{path}?{raw}{sk}".encode("utf-8")).hexdigest()


async def get(path: str, params: dict) -> dict:
    """发一次腾讯 WebService 请求，成功返回整个响应，失败返回空字典。"""

    key = Config.TENCENT_LBS_KEY.strip()
    if not key:
        return {}
    merged = dict(params)
    merged["key"] = key
    ordered = {name: merged[name] for name in sorted(merged)}
    sk = Config.TENCENT_LBS_SK.strip()
    if sk:
        ordered["sig"] = _sig(path, ordered, sk)
    try:
        response = await _client.get(BASE + path, params=ordered)
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.warning("腾讯位置服务请求失败：%s（%s）", path, exc)
        return {}
    if not isinstance(data, dict) or data.get("status") != 0:
        logger.warning(
            "腾讯位置服务返回异常：%s status=%s %s",
            path,
            (data or {}).get("status"),
            (data or {}).get("message"),
        )
        return {}
    return data
