"""在线对话模型连通性自检：验证 CHAT_* 配置、流式输出与首包延迟。

用法（在 server 目录下）：
    python tools/check_llm.py
    python tools/check_llm.py --text "我要打车去火车站"
"""

import argparse
import asyncio
import json
import os
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from capabilities import llm  # noqa: E402
from config import Config  # noqa: E402


async def trace_request(text: str) -> int:
    """打印每个 SSE 分片的到达时间，用于区分“思考慢”和“假流式”。"""
    messages = llm._build_messages("probe", text)
    payload = llm._payload(messages, True)
    endpoint = llm._endpoint()

    extra = {k: v for k, v in payload.items() if k not in ("messages",)}
    print(f"\nPOST {endpoint}")
    print(f"参数: {json.dumps(extra, ensure_ascii=False)}")

    started = time.time()
    first_content_at = None
    first_reasoning_at = None
    content_chars = 0
    reasoning_chars = 0

    async with httpx.AsyncClient(timeout=180.0) as client:
        async with client.stream(
            "POST", endpoint, json=payload, headers=llm._headers()
        ) as response:
            if response.status_code >= 400:
                body = (await response.aread())[:300]
                print(f"FAIL {response.status_code}: {body.decode('utf-8', 'ignore')}")
                return 1
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                elapsed = time.time() - started
                if data == "[DONE]":
                    print(f"{elapsed:7.2f}s  [DONE]")
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or ""
                if reasoning and first_reasoning_at is None:
                    first_reasoning_at = elapsed
                if content and first_content_at is None:
                    first_content_at = elapsed
                content_chars += len(content)
                reasoning_chars += len(reasoning)
                if content or reasoning:
                    kind = "content" if content else "reasoning"
                    size = len(content) or len(reasoning)
                    print(f"{elapsed:7.2f}s  {kind:9s} +{size} 字")

    think = f"{first_reasoning_at:.2f}s" if first_reasoning_at else "-"
    body = f"{first_content_at:.2f}s" if first_content_at else "未收到"
    print(f"\n思考首字: {think}")
    print(f"正文首字: {body}   ← 才是用户听到的延迟")
    print(f"正文字数: {content_chars}  思考字数: {reasoning_chars}")

    if reasoning_chars:
        print("结论: 推理型模型，思考阶段吃掉了首包延迟。")
        print("      运行 python tools\\probe_thinking.py 自动寻找关闭思考的参数。")
    elif first_content_at and first_content_at > 3:
        print("结论: 首个正文分片就很慢，多为网关未真流式或模型冷启动。")
    else:
        print("结论: 流式正常，首包延迟可接受。")
    return 0


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="我要打车去火车站")
    parser.add_argument("--session", default="probe")
    parser.add_argument("--trace", action="store_true", help="打印每个分片的到达时间")
    args = parser.parse_args()

    print("对话模型配置：")
    print(f"  BASE_URL = {Config.CHAT_BASE_URL}")
    print(f"  MODEL    = {Config.CHAT_MODEL}")
    print(f"  API_KEY  = {'(已配置)' if Config.CHAT_API_KEY else '(空)'}")
    print(f"  提示词   = {Config.CHAT_SYSTEM_PROMPT_FILE}")
    print(f"  记忆轮数 = {Config.CHAT_HISTORY_TURNS}")

    if not Config.CHAT_API_KEY:
        print("\nFAIL: 请先在 .env 中填写 CHAT_API_KEY")
        return 2

    if args.trace:
        return await trace_request(args.text)

    print(f"\n提问: {args.text}")
    started = time.time()
    first_at = None
    pieces: list[str] = []

    try:
        async for piece in llm.stream_reply(args.session, args.text):
            if first_at is None:
                first_at = time.time() - started
            pieces.append(piece)
            sys.stdout.write(piece)
            sys.stdout.flush()
    except Exception as exc:
        message = str(exc)
        print(f"\nFAIL: {message}")
        if "404" in message or "model_not_found" in message:
            print("提示: 该模型对当前 Key 不可用。")
            print("      运行 python tools\\list_models.py 查看可用模型，")
            print("      再把 .env 里的 CHAT_MODEL 改成列表中的值。")
        return 1

    elapsed = time.time() - started
    reply = "".join(pieces).strip()
    print()
    if not reply:
        print("FAIL: 模型返回空内容")
        return 1

    print(f"\nPASS: 首包 {first_at:.2f}s，总耗时 {elapsed:.2f}s，共 {len(reply)} 字")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
