"""语音通道层：只认文本与音频，不碰业务。

- transport.Outbound：下行协议指令与 Opus 帧发送
- playback.Speaker：文本 → 合成 → 匀速播报 → 收尾
- listener.Listener：识别通道的建连、补推、降级与自愈

会话对象（DeviceSession）作为主控持有这三者，技能域的业务语义不进这里。
"""

from .listener import Listener
from .playback import Speaker
from .transport import Outbound

__all__ = ["Listener", "Outbound", "Speaker"]
