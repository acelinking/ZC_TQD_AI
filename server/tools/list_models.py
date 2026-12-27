"""列出当前 API Key 可用的模型，用于确认 CHAT_MODEL 的正确写法。

用法（在 server 目录下）：
    python tools/list_models.py
"""

import argparse
import os
import sys

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="打印全部模型")
    args = parser.parse_args()

    if not Config.CHAT_API_KEY:
        print("FAIL: 请先在 .env 中填写 CHAT_API_KEY")
        return 2

    url = Config.CHAT_BASE_URL.rstrip("/") + "/models"
    print(f"GET {url}")

    try:
        response = httpx.get(
            url,
            headers={"Authorization": f"Bearer {Config.CHAT_API_KEY}"},
            timeout=20.0,
        )
    except httpx.HTTPError as exc:
        print(f"FAIL: 无法访问模型列表: {exc}")
        return 1

    if response.status_code >= 400:
        print(f"FAIL: {response.status_code} {response.text[:300]}")
        print("该网关可能不提供 /models，请到控制台查看可用模型名。")
        return 1

    payload = response.json()
    items = payload.get("data") or payload.get("models") or payload
    if not isinstance(items, list):
        print(f"FAIL: 返回结构无法识别: {str(payload)[:300]}")
        return 1

    ids = []
    for item in items:
        if isinstance(item, dict):
            ids.append(item.get("id") or item.get("name") or "")
        else:
            ids.append(str(item))
    ids = [i for i in ids if i]

    hits = [i for i in ids if "xing" in i.lower() or "teleai" in i.lower()]

    print(f"\n当前 Key 可用模型共 {len(ids)} 个。")
    if hits:
        print("与星辰相关的候选：")
        for name in hits:
            print(f"  {name}")
        print(f"\n把 .env 里的 CHAT_MODEL 改成上面某一个即可（当前值：{Config.CHAT_MODEL}）")
    else:
        print("没有找到含 xing / teleai 的模型。")

    if args.all:
        print("\n全部模型：")
        for name in ids:
            print(f"  {name}")
    elif ids and not hits:
        print("可加 --all 查看全部模型名。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
