import json
import urllib.request

BASE = "http://127.0.0.1:8100/v1/chat-messages"


def send(query: str, cid: str | None = None):
    body = {
        "query": query,
        "response_mode": "blocking",
        "conversation_id": cid or "",
        "user": "probe",
    }
    req = urllib.request.Request(
        BASE, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    data = json.loads(urllib.request.urlopen(req, timeout=180).read())
    meta = data.get("metadata", {}).get("didi", {})
    answer = (data.get("answer") or "").replace("\n", " ")[:60]
    print(
        f"Q:{query[:14]:<16} 阶段={meta.get('stage')} 待输入={meta.get('awaiting_input')} "
        f"订单={meta.get('order_id')} 状态={meta.get('status')}\n    A: {answer}"
    )
    return data.get("conversation_id"), meta


if __name__ == "__main__":
    cid, meta = send("帮我叫个车从苏州园区东沙湖邻里中心到苏州站")
    replies = ["选特惠快车", "确认发单"]
    for _ in range(4):
        if meta.get("order_id"):
            break
        cid, meta = send(replies[0], cid)
        if meta.get("order_id"):
            break
        cid, meta = send(replies[1], cid)
    print("下单后仍继续聆听:", meta.get("awaiting_input"), "订单:", meta.get("order_id"))
    if meta.get("order_id"):
        cid, meta = send("取消订单", cid)
        print("取消后正常收尾:", not meta.get("awaiting_input"), "状态:", meta.get("status"))
