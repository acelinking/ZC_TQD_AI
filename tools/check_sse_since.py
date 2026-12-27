"""验证 /events?since= 不会回放历史事件（不连真实订单，直接注入假事件）。"""

import sys
import threading

sys.path.insert(0, r"C:\Users\admin\Trae\Didi")

from fastapi.testclient import TestClient  # noqa: E402

from didi_taxi import server  # noqa: E402


class FakeConversation:
    id = "conv_fake"
    user = "tester"
    order_id = "ORDER123"
    status = "created"
    events = [
        {"text": "司机已接单，车牌苏E12345", "created_at": 1000},
        {"text": "司机还有 3 分钟到", "created_at": 2000},
    ]
    lock = threading.RLock()


server._CONVERSATIONS[FakeConversation.id] = FakeConversation()
client = TestClient(server.app)


def collect(since: int, limit: int = 2) -> list[str]:
    lines: list[str] = []
    with client.stream(
        "GET",
        f"/v1/conversations/{FakeConversation.id}/events?user=tester&since={since}",
    ) as response:
        for line in response.iter_lines():
            if line.startswith("data:"):
                lines.append(line[5:].strip())
                if len(lines) >= limit:
                    break
    return lines


full = collect(0)
print(f"since=0    收到 {len(full)} 条：{full}")

cut = collect(1000, limit=1)
print(f"since=1000 收到 {len(cut)} 条：{cut}")

none = collect(9999, limit=1) if False else None
print("期望：since=0 两条；since=1000 只有“还有 3 分钟到”那一条")
