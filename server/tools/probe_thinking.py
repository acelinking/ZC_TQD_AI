"""自动探测关闭推理思考的参数组合。

厂商开关命名不统一，本脚本会依次尝试常见的几种写法，
报告哪种能让 reasoning 消失且正文正常输出。

用法（在 server 目录下）：
    python tools/probe_thinking.py
"""

import asyncio
import json
import os
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from capabilities import llm  # noqa: E402
from config import Config  # noqa: E402

CANDIDATES = [
    ("baseline（不传参数）", {}),
    (
        "chat_template_kwargs.enable_thinking=false",
        {"chat_template_kwargs": {"enable_thinking": False}},
    ),
    ("reasoning_effort=none", {"reasoning_effort": "none"}),
    ("enable_thinking=false", {"enable_thinking": False}),
    ("thinking.type=disabled", {"thinking": {"type": "disabled"}}),
]

PROMPT = "从西湖到萧山机场，只回一句话"


async def try_once(label: str, extra: dict) -> dict:
    messages = [
        {"role": "system", "content": "你是打车助手，回答不超过 30 字。"},
        {"role": "user", "content": PROMPT},
    ]
    payload = {
        "model": Config.CHAT_MODEL,
        "messages": messages,
        "stream": True,
        "temperature": 0.6,
    }
    payload.update(extra)

    started = time.time()
    reasoning_chars = 0
    content_chars = 0
    content_first_at = None
    error = ""

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST", llm._endpoint(), json=payload, headers=llm._headers()
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread())[:200]
                    return {
                        "label": label,
                        "error": f"{response.status_code} {body.decode('utf-8', 'ignore')}",
                    }
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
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
                    reasoning_chars += len(reasoning)
                    if content:
                        content_chars += len(content)
                        if content_first_at is None:
                            content_first_at = time.time() - started
    except Exception as exc:
        error = str(exc)[:120]

    return {
        "label": label,
        "reasoning": reasoning_chars,
        "content": content_chars,
        "first": content_first_at,
        "total": time.time() - started,
        "error": error,
    }


async def main() -> int:
    if not Config.CHAT_API_KEY:
        print("FAIL: 请先在 .env 中填写 CHAT_API_KEY")
        return 2

    print(f"模型: {Config.CHAT_MODEL}")
    print(f"逐个尝试 {len(CANDIDATES)} 种参数组合，每次一条短请求\n")

    results = []
    for label, extra in CANDIDATES:
        print(f"测试: {label} ...", flush=True)
        results.append(await try_once(label, extra))

    print("\n结果：")
    header = f"{'参数':<42}{'思考字':>7}{'正文字':>7}{'正文首字':>10}"
    print(header)
    print("-" * len(header))

    winners = []
    for item in results:
        if item.get("error"):
            print(f"{item['label']:<42}{'ERROR':>7}  {item['error']}")
            continue
        first = f"{item['first']:.2f}s" if item["first"] else "-"
        print(
            f"{item['label']:<42}{item['reasoning']:>7}{item['content']:>7}{first:>10}"
        )
        if item["reasoning"] == 0 and item["content"] > 0:
            winners.append(item)

    print()
    if winners:
        best = min(winners, key=lambda x: x["first"] or 99)
        print(f"可用方案: {best['label']}")
        if best["label"].startswith("baseline"):
            print("该模型默认就不思考，无需额外参数。")
        else:
            print("把对应参数写进 .env：")
            for label, extra in CANDIDATES:
                if label == best["label"]:
                    print(f"  CHAT_EXTRA_BODY={json.dumps(extra, ensure_ascii=False)}")
        return 0

    print("所有组合都仍在思考。该模型可能不支持关闭思考，建议换非推理模型：")
    print("  python tools\\list_models.py --all")
    return 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
