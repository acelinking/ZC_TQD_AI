"""订单在途保活验证：用 debug 注入叫车（sandbox），然后沉默等待，看会话是否被收尾。

不发声、不走 ASR：gateway 只对 device-id 以 debug- 开头的连接接受 listen.text 注入，
注入的句子会完整走「智能体 → TTS → Opus 下发」链路。

用法：
    python tools/order_wait_check.py --hold 520
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time

import websockets

FRAME_MS = 60
DEVICE_SAMPLE_RATE = 16000

WATCH = (
    "订单在途",
    "司机信息",
    "主动播报",
    "司机还没接单",
    "停止盯单",
    "结束本次对话",
    "让设备回待机",
    "司机信息订阅结束",
    "本句识别结果",
    "开始播报：订单",
)


class LogTail:
    def __init__(self, path: str):
        self.path = path
        self.pending: list[str] = []
        with open(path, "rb") as fp:
            fp.seek(0, os.SEEK_END)
            self.pos = fp.tell()

    def poll(self) -> list[str]:
        lines, self.pending = self.pending, []
        with open(self.path, "rb") as fp:
            fp.seek(self.pos)
            data = fp.read()
            self.pos = fp.tell()
        lines += [l for l in data.decode("utf-8", "replace").splitlines() if l.strip()]
        return lines

    def push_back(self, lines: list[str]) -> None:
        """把一次匹配之后同批读到的行放回，避免被下一次 wait 永久漏掉。"""
        self.pending[0:0] = lines


async def drain(ws):
    """持续收包，防止服务端发送缓冲积压；音频帧直接丢弃。"""
    try:
        async for _ in ws:
            pass
    except Exception:
        return


async def inject(ws, text: str):
    await ws.send(json.dumps({"type": "listen", "state": "start", "mode": "auto", "text": text}))
    print(f"  注入：{text}", flush=True)


def connect(ws_url: str, device_id: str):
    """device-id 走 HTTP 头。

    websockets 14 起把 extra_headers 改名为 additional_headers；连接对象是惰性的，
    传错参数要到 await 时才报错，所以必须先按版本选参数名。
    """
    headers = {"device-id": device_id}
    try:
        major = int(str(getattr(websockets, "__version__", "0")).split(".")[0])
    except ValueError:
        major = 0
    key = "additional_headers" if major >= 14 else "extra_headers"
    return websockets.connect(ws_url, max_size=4 * 1024 * 1024, **{key: headers})


async def wait_log(log: LogTail, pattern: str, timeout: float) -> str | None:
    regex = re.compile(pattern)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        lines = log.poll()
        for index, line in enumerate(lines):
            if regex.search(line):
                print(f"  ← {line.strip()[:110]}", flush=True)
                # 同一批里排在后面的行（往往是紧接着发生的下半条事件）留到下次
                log.push_back(lines[index + 1 :])
                return line
        await asyncio.sleep(0.3)
    return None


async def main_async(args) -> int:
    log = LogTail(args.log)
    async with connect(args.ws, args.device_id) as ws:
        hello = {
            "type": "hello",
            "version": 3,
            "transport": "websocket",
            "features": {"mcp": False},
            "audio_params": {
                "format": "opus",
                "sample_rate": DEVICE_SAMPLE_RATE,
                "channels": 1,
                "frame_duration": FRAME_MS,
            },
        }
        await ws.send(json.dumps(hello))
        raw = await asyncio.wait_for(ws.recv(), timeout=10)
        server_hello = json.loads(raw)
        if server_hello.get("type") != "hello":
            print(f"FAIL 握手失败：{server_hello}")
            return 1
        print(f"  已连接 session={server_hello.get('session_id')}")
        asyncio.create_task(drain(ws))

        await ws.send(json.dumps({"type": "listen", "state": "start", "mode": "auto"}))
        await asyncio.sleep(1.5)

        await inject(ws, "从北京西二旗打车到中关村")
        if not await wait_log(log, r"调试注入用户语句", 10):
            print("FAIL 注入没生效：检查 device-id 头是否为 debug- 开头")
            return 1
        await wait_log(log, r"阶段=awaiting_input", 60)
        await asyncio.sleep(12)

        await inject(ws, "特惠快车")
        await asyncio.sleep(10)

        await inject(ws, "确认发单")
        if not await wait_log(log, r"阶段=ordered", 90):
            print("FAIL 订单没有创建（sandbox 调用失败）")
            return 1
        if not await wait_log(log, r"订单在途：开始订阅司机信息", 20):
            print("FAIL 没有进入订单在途订阅")
            return 1

        print(f"  沉默 {args.hold} 秒观察保活与提醒…", flush=True)
        started = time.monotonic()
        bad: str | None = None
        remind: str | None = None
        while time.monotonic() - started < args.hold:
            for line in log.poll():
                if any(word in line for word in WATCH):
                    print(f"  [{time.monotonic() - started:6.0f}s] {line.strip()[:110]}", flush=True)
                if "司机还没接单" in line:
                    remind = line
                if "让设备回待机" in line or "结束本次对话" in line:
                    bad = line
            if bad:
                break
            await asyncio.sleep(0.5)

        print(f"  沉默结束：{'出现收尾 ' + bad[:60] if bad else '会话保持'}", flush=True)
        if remind:
            print("  提醒已触发：司机还没接单", flush=True)

        await inject(ws, "取消订单")
        cancelled = await wait_log(log, r"阶段=completed", 90)
        print("结果：", "PASS" if (not bad and cancelled) else "FAIL", flush=True)
        return 0 if (not bad and cancelled) else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=r"c:\Users\admin\Trae\ZC_TQD_AI\server\gateway.log")
    parser.add_argument("--ws", default="ws://127.0.0.1:8000/xiaozhi/v1/")
    parser.add_argument("--hold", type=int, default=520)
    parser.add_argument("--device-id", default="debug-wait-1")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
