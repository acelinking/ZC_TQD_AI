"""声纹注册与鉴权：名册存储、embedding 比对、名额与阈值。

规则（按需求）：
- 一台设备只允许 1 个主人 + 最多 2 个副用户；
- 名册外的人说话统一拒绝，并回同一句无权提示；
- 主人有特权，可以添加/删除副用户。
名册按 device_id 存成 JSON，embedding 以 float 列表落盘。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

MAX_MEMBERS = 2
ROLE_OWNER = "owner"
ROLE_MEMBER = "member"

# 分数双档：高置信直接放行；中间档要求复验一次；低于拒绝线直接拒。
ACCEPT_SCORE = 0.72
RETRY_SCORE = 0.55

DENY_REPLY = "抱歉，这台设备只服务已经登记的主人，需要的话让主人添加我。"


@dataclass
class Profile:
    name: str
    role: str
    embedding: np.ndarray
    samples: int = 1
    updated_at: float = field(default_factory=time.time)


@dataclass
class Match:
    status: str  # owner / member / retry / unknown
    name: str = ""
    score: float = 0.0


class VoiceprintStore:
    """按设备维度的声纹名册，落盘到 data/voiceprints/{device_id}.json。"""

    def __init__(self, root: Path, accept: float = ACCEPT_SCORE, retry: float = RETRY_SCORE):
        self._root = Path(root)
        self._accept = float(accept)
        self._retry = float(retry)
        self._cache: dict[str, list[Profile]] = {}

    # ------------------------------------------------------------ 存取
    def _path(self, device_id: str) -> Path:
        safe = "".join(ch for ch in device_id if ch.isalnum() or ch in "._-") or "unknown"
        return self._root / f"{safe}.json"

    def load(self, device_id: str) -> list[Profile]:
        if device_id in self._cache:
            return self._cache[device_id]
        path = self._path(device_id)
        profiles: list[Profile] = []
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                for item in data.get("profiles", []):
                    profiles.append(
                        Profile(
                            name=item.get("name", ""),
                            role=item.get("role", ROLE_MEMBER),
                            embedding=np.asarray(item.get("embedding", []), dtype=np.float32),
                            samples=int(item.get("samples", 1)),
                            updated_at=float(item.get("updated_at", 0.0)),
                        )
                    )
            except Exception:
                logger.exception("声纹名册读取失败：%s", path)
        self._cache[device_id] = profiles
        return profiles

    def _save(self, device_id: str, profiles: list[Profile]) -> None:
        path = self._path(device_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device_id": device_id,
            "profiles": [
                {
                    "name": p.name,
                    "role": p.role,
                    "embedding": [round(float(v), 6) for v in p.embedding],
                    "samples": p.samples,
                    "updated_at": p.updated_at,
                }
                for p in profiles
            ],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self._cache[device_id] = profiles

    # ------------------------------------------------------------ 名册
    def owner(self, device_id: str) -> Profile | None:
        for profile in self.load(device_id):
            if profile.role == ROLE_OWNER:
                return profile
        return None

    def members(self, device_id: str) -> list[Profile]:
        return [p for p in self.load(device_id) if p.role == ROLE_MEMBER]

    def enroll(self, device_id: str, name: str, embedding: np.ndarray, role: str) -> str:
        """新增或更新一个人；返回给用户播报的结果文案。"""

        profiles = list(self.load(device_id))
        name = (name or "").strip()
        if not name:
            return "没听清名字，请再说一次要登记的名字。"
        if role == ROLE_OWNER:
            exists = self.owner(device_id)
            if exists is not None:
                return f"这台设备已经有主人{exists.name}了，不能再登记第二个主人。"
            profiles.append(Profile(name=name, role=ROLE_OWNER, embedding=embedding))
            self._save(device_id, profiles)
            return f"好了，{name}现在是这台设备的主人。"
        if self.owner(device_id) is None:
            return "这台设备还没有主人，请主人先完成自己的声纹登记。"
        if len(self.members(device_id)) >= MAX_MEMBERS:
            return f"最多只能登记{MAX_MEMBERS}个家人，需要先删除一个才能再加。"
        for profile in profiles:
            if profile.name == name:
                profile.embedding = embedding
                profile.samples += 1
                profile.updated_at = time.time()
                self._save(device_id, profiles)
                return f"已经更新{name}的声纹。"
        profiles.append(Profile(name=name, role=ROLE_MEMBER, embedding=embedding))
        self._save(device_id, profiles)
        return f"好了，{name}现在也可以使用这台设备了。"

    def remove(self, device_id: str, name: str) -> str:
        profiles = self.load(device_id)
        target = next((p for p in profiles if p.name == name), None)
        if target is None:
            return f"名册里没有{name}这个人。"
        if target.role == ROLE_OWNER:
            return "不能删除主人，只能删除家人。"
        self._save(device_id, [p for p in profiles if p.name != name])
        return f"已经把{name}从名册里删掉了。"

    # ------------------------------------------------------------ 比对
    def identify(self, device_id: str, embedding: np.ndarray) -> Match:
        profiles = self.load(device_id)
        if not profiles:
            return Match(status="unknown")
        query = embedding / (float(np.linalg.norm(embedding)) + 1e-8)
        best: Profile | None = None
        best_score = -1.0
        for profile in profiles:
            ref = profile.embedding / (float(np.linalg.norm(profile.embedding)) + 1e-8)
            score = float(np.dot(ref, query))
            if score > best_score:
                best, best_score = profile, score
        if best is not None and best_score >= self._accept:
            return Match(status=best.role, name=best.name, score=best_score)
        if best_score >= self._retry:
            return Match(status="retry", name=best.name if best else "", score=best_score)
        return Match(status="unknown", score=max(best_score, 0.0))

    def adapt(self, device_id: str, name: str, embedding: np.ndarray) -> None:
        """把通过校验的新样本按小权重并进名册，适应感冒/距离变化。"""

        profiles = self.load(device_id)
        for profile in profiles:
            if profile.name != name:
                continue
            merged = profile.embedding * profile.samples + embedding
            profile.samples += 1
            profile.embedding = merged / profile.samples
            profile.updated_at = time.time()
            self._save(device_id, profiles)
            return
