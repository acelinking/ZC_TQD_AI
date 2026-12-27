"""电信星辰 MaaS 签名。

严格对齐官方 Java 参考实现：
  prefix        = teleai-cloud-auth-v1/{appId}/{region}/{timestamp}/{ttl}
  signingKey    = hex(HMAC-SHA256(key=appKey,  data=prefix))
  canonicalURI  = urlencode(path, 空格转 +).replace("%2F", "/")
  canonicalReq  = method + "\\n" + uri + "\\n" + query + "\\n" + headers
  signature     = hex(HMAC-SHA256(key=signingKey, data=canonicalReq))
  Authorization = prefix + "/" + signedHeaders + "/" + signature
"""

import hashlib
import hmac
import time
from urllib.parse import quote_plus

from config import Config

ORIGIN_NAME = "teleai-cloud-auth-v1"
SIGNED_HEADERS = "x-app-id"


def _hmac_hex(data: str, key: str) -> str:
    return hmac.new(
        key.encode("utf-8"), data.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def _java_urlencode(value: str) -> str:
    """等价于 Java URLEncoder.encode(value, "UTF-8")。"""
    return quote_plus(value, safe="")


def canonical_uri(path: str) -> str:
    # Java 先整体编码，再把 %2F 还原成 /
    return _java_urlencode(path).replace("%2F", "/")


def canonical_query(query: dict[str, str] | None) -> str:
    if not query:
        return ""
    pairs = [
        f"{_java_urlencode(k)}={_java_urlencode(v or '')}"
        for k, v in query.items()
    ]
    pairs.sort()
    return "&".join(pairs)


def canonical_headers(headers: dict[str, str], signed_headers: str) -> str:
    lower = {k.lower(): v for k, v in headers.items()}
    items = []
    for name in signed_headers.split(";"):
        key = name.strip().lower()
        value = lower.get(key)
        if value:
            items.append(f"{key}:{_java_urlencode(value.strip()).strip()}")
    items.sort()
    return "\n".join(items)


def sign_request(
    method: str,
    path: str,
    app_id: str,
    app_key: str,
    region: str,
    timestamp: int,
    ttl: int,
    headers: dict[str, str],
    signed_headers: str = SIGNED_HEADERS,
    query: dict[str, str] | None = None,
) -> str:
    prefix = f"{ORIGIN_NAME}/{app_id}/{region}/{timestamp}/{ttl}"
    signing_key = _hmac_hex(prefix, app_key)
    canonical_request = "\n".join(
        [
            method.upper(),
            canonical_uri(path),
            canonical_query(query),
            canonical_headers(headers, signed_headers),
        ]
    )
    signature = _hmac_hex(canonical_request, signing_key)
    return f"{prefix}/{signed_headers}/{signature}"


def build_auth_headers(
    method: str, path: str, device_uuid: str = ""
) -> dict[str, str]:
    """生成星辰 WebSocket 握手所需的鉴权头。"""
    if Config.TELECOM_AUTH_MODE == "bearer":
        if not Config.TELECOM_APP_KEY:
            raise RuntimeError("缺少 TELECOM_APP_KEY")
        return {"Authorization": f"Bearer {Config.TELECOM_APP_KEY}"}

    if not Config.TELECOM_APP_ID or not Config.TELECOM_APP_KEY:
        raise RuntimeError("缺少 TELECOM_APP_ID / TELECOM_APP_KEY")

    timestamp = int(time.time())
    headers = {
        "X-APP-ID": Config.TELECOM_APP_ID,
        "Content-Type": "application/json",
    }
    if device_uuid:
        headers["Device-Uuid"] = device_uuid

    authorization = sign_request(
        method=method,
        path=path,
        app_id=Config.TELECOM_APP_ID,
        app_key=Config.TELECOM_APP_KEY,
        region=Config.TELECOM_REGION,
        timestamp=timestamp,
        ttl=Config.TELECOM_AUTH_TTL,
        headers=headers,
        signed_headers=SIGNED_HEADERS,
    )
    headers["Authorization"] = authorization
    return headers
