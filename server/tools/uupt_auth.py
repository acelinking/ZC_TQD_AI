"""UU 跑腿 openId 一次性授权：用手机号短信验证码换 openId 并写进 .env。

openId 不是 appId，是"这个手机号在 UU 的账号"，必须由号主本人收短信确认一次。
跑这个脚本之前先在 https://open.uupt.com 控制台「我的应用」拿到 appId/appKey，
填进 server/.env 的 UUPT_APP_ID / UUPT_APP_SECRET。

用法（在 server 目录下）：
    python tools/uupt_auth.py --phone 13800000000
    python tools/uupt_auth.py --phone 13800000000 --city 苏州市 --ip 1.2.3.4

成功后 UUPT_OPEN_ID 会写回 server/.env，重启网关即可使用，不用再授权。
"""

import argparse
import asyncio
import os
import re
import sys

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import uupt  # noqa: E402
from config import Config  # noqa: E402

ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")


def mask(value: str) -> str:
    value = (value or "").strip()
    if len(value) <= 6:
        return "*" * len(value)
    return f"{value[:4]}***{value[-4:]}"


async def public_ip() -> str:
    """授权接口要求 userIp；取不到就让调用方用 --ip 手动指定。"""

    for url in ("https://api.ipify.org?format=json", "https://ipinfo.io/json"):
        try:
            response = await asyncio.to_thread(
                httpx.get, url, timeout=5.0, trust_env=False
            )
            data = response.json()
            value = data.get("ip") or data.get("origin") or ""
            if value:
                return value.split(",")[0].strip()
        except Exception:
            continue
    return ""


def save_open_id(open_id: str) -> bool:
    """把 UUPT_OPEN_ID 写回 .env：有就替换，没有就追加。"""

    line = f"UUPT_OPEN_ID={open_id}"
    try:
        existing = ""
        if os.path.exists(ENV_PATH):
            with open(ENV_PATH, "r", encoding="utf-8") as handle:
                existing = handle.read()
        if re.search(r"^UUPT_OPEN_ID=.*$", existing, re.M):
            updated = re.sub(r"^UUPT_OPEN_ID=.*$", line, existing, flags=re.M)
        else:
            updated = existing.rstrip("\n") + "\n" + line + "\n"
        with open(ENV_PATH, "w", encoding="utf-8") as handle:
            handle.write(updated)
        return True
    except Exception as exc:
        print(f"写 .env 失败：{exc}")
        return False


async def main() -> int:
    parser = argparse.ArgumentParser(description="UU 跑腿 openId 短信授权")
    parser.add_argument("--phone", required=True, help="接收短信的手机号")
    parser.add_argument("--city", default=Config.UUPT_CITY or "苏州市", help="订单城市")
    parser.add_argument("--ip", default="", help="本机公网 IP；留空自动获取")
    parser.add_argument("--no-write", action="store_true", help="只打印 openId，不写 .env")
    args = parser.parse_args()

    if not uupt.configured():
        print("先配置 UUPT_APP_ID / UUPT_APP_SECRET（server/.env）再授权")
        return 1

    ip = args.ip or await public_ip()
    if not ip:
        print("取不到公网 IP，请用 --ip 指定")
        return 1
    print(f"手机号 {mask(args.phone)}，公网 IP {ip}，城市 {args.city}")

    try:
        await uupt.send_sms(args.phone, ip)
    except uupt.UuptError as exc:
        print(f"发送验证码失败：{exc}")
        return 1
    print("验证码已发送，请查看手机短信")

    code = input("输入短信验证码：").strip()
    if not code:
        print("没有输入验证码")
        return 1

    try:
        body = await uupt.auth(args.phone, ip, code, args.city)
    except uupt.UuptError as exc:
        print(f"授权失败：{exc}")
        return 1
    open_id = str(body.get("openId") or "").strip()
    if not open_id:
        print(f"授权返回里没有 openId：{body}")
        return 1

    print(f"授权成功，openId = {mask(open_id)}")
    if args.no_write:
        print(open_id)
        return 0
    if save_open_id(open_id):
        print(f"已写入 {ENV_PATH}，重启网关后生效")
        return 0
    print(open_id)
    return 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
