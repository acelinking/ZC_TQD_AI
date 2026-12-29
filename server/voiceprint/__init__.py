"""服务端声纹：注册、名册与鉴权。

放在网关而不是固件的理由：上行 16k PCM 本来就在网关手里，加声纹不用改固件，
换模型/调阈值也不用重新烧录。
"""

from .embedder import SpeakerEmbedder
from .store import (
    ACCEPT_SCORE,
    DENY_REPLY,
    MAX_MEMBERS,
    RETRY_SCORE,
    ROLE_MEMBER,
    ROLE_OWNER,
    Match,
    Profile,
    VoiceprintStore,
)

__all__ = [
    "SpeakerEmbedder",
    "VoiceprintStore",
    "Match",
    "Profile",
    "ACCEPT_SCORE",
    "RETRY_SCORE",
    "MAX_MEMBERS",
    "DENY_REPLY",
    "ROLE_OWNER",
    "ROLE_MEMBER",
]
