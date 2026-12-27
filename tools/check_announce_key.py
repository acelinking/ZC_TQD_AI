"""验证“同一司机同一状态只播一次”的判据（纯函数，不连服务）。"""

import sys

sys.path.insert(0, r"c:\Users\admin\Trae\ZC_TQD_AI\server")

from app import _announce_key, _speakable  # noqa: E402

cases = [
    ("已为您匹配到司机倪师傅，车牌苏EBZ3889，距离上车点1.3公里，约3分钟后到达。", "created", ("苏EBZ3889", "created")),
    ("已为您匹配到倪师傅（车牌 苏EBZ3889），司机正赶来接您，距上车点约1.1公里，预计3分钟到达。", "created", ("苏EBZ3889", "created")),
    ("司机苏EBZ3889已到达上车点，请尽快上车。", "arrived", ("苏EBZ3889", "arrived")),
    ("订单已进入匹配司机阶段，正在为您寻找附近司机，请耐心等待。", "created", None),
]

for text, status, expected in cases:
    got = _announce_key(text, status)
    flag = "OK " if got == expected else "FAIL"
    print(f"{flag} {status:8s} -> {got}")

print("去 emoji：", _speakable("订单取消成功。💡 温馨提示：• 退款将原路返回（预计 1 个工作日内）"))
