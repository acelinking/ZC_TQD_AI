from urllib.parse import urlsplit

import websockets


def resolve_url(base: str, path: str) -> tuple[str, str]:
    """允许 path 填纯路径或完整 URL。

    返回 (连接地址, 签名用的 path)。签名必须只用 path 部分，
    否则服务端会返回 500 / 鉴权失败。
    """
    if path.startswith(("ws://", "wss://")):
        return path, urlsplit(path).path or "/"
    return base + path, path


def describe_status(exc) -> str:
    """提取握手失败时的响应体，便于定位 401/500 的具体原因。"""
    try:
        body = exc.response.body
    except Exception:
        return ""
    if not body:
        return ""
    if isinstance(body, bytes):
        body = body.decode("utf-8", "replace")
    return " " + str(body)[:300]


async def connect_ws(url: str, headers: dict[str, str], open_timeout: float = 5.0):
    """兼容 websockets 12/13 的自定义请求头参数名。

    不要传 max_size：websockets 16 在该参数下会与服务端协商异常，
    表现为请求发出后无响应或 1002 protocol error。
    open_timeout 收紧到 5 秒：星辰握手偶发挂住，默认 10 秒会让
    “用户说完话时识别通道还没建好”，整句被丢掉。
    """
    try:
        return await websockets.connect(
            url, additional_headers=headers, open_timeout=open_timeout
        )
    except TypeError:
        return await websockets.connect(
            url, extra_headers=headers, open_timeout=open_timeout
        )
