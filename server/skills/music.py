"""音乐技能：找歌并说清楚是哪一首，不负责真的播放。

设备侧没有可用的播放通道，所以定位是"帮你找到歌"：配了 MUSIC_API_BASE 和
MUSIC_API_KEY 才去搜，最多念前两首的歌名与歌手；没配就直接播一句提示。
各家搜索接口返回的结构不一样（data.songs / result.songs / 顶层数组都有），
这里不预设路径，只在 JSON 里找"同时有歌名列和歌手列"的那一层，
认不出来就说没搜到——宁可少说，也不猜一个歌名出来。
"""

import logging

import httpx

from config import Config

from .base import SkillContext

logger = logging.getLogger(__name__)

_client = httpx.AsyncClient(timeout=3.0, trust_env=False)

# 听到这些词说明是在说"放首歌"，剩下的才是歌名（"放一首周杰伦的歌"）
_FILLER = (
    "帮我", "给我", "我想", "我要", "麻烦", "请",
    "来点音乐", "放点音乐", "来首歌", "放首歌", "点一首", "点首", "放一首", "放首",
    "来一首", "来首", "听一首", "听首", "点歌", "听歌", "放歌", "想听",
    "音乐", "歌曲", "一下", "放", "来", "点", "搜", "查",
)
# 歌名后面的口头尾巴，去掉才好搜
_TAILS = ("的歌", "歌曲", "这首歌", "的歌吗", "的歌曲")

_NAME_KEYS = ("name", "title", "songname", "songName", "song")
_ARTIST_KEYS = ("artist", "artists", "singer", "author", "artistName")


def _keywords(text: str) -> str:
    """从"放一首七里香"里取出"七里香"；取不到返回空串。"""

    core = (text or "").replace(" ", "")
    changed = True
    while changed:
        changed = False
        for word in _FILLER:
            if word in core:
                core = core.replace(word, "")
                changed = True
    core = core.strip("。！？!?，,、 ？")
    for tail in _TAILS:
        if core.endswith(tail):
            core = core[: -len(tail)]
    return core.strip()


def _name_of(item: dict) -> str:
    for key in _NAME_KEYS:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _artist_of(item: dict) -> str:
    for key in _ARTIST_KEYS:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list):
            # artists 常是 [{"name": "周杰伦"}] 这种，也可能直接是字符串数组
            names = [
                str(one.get("name") if isinstance(one, dict) else one).strip()
                for one in value
            ]
            names = [one for one in names if one]
            if names:
                return "、".join(names[:2])
    return ""


def _tracks(data) -> list[tuple[str, str]]:
    """在返回体里找"歌名 + 歌手"都齐的那一层；找不到返回空列表。"""

    queue = [data]
    while queue:
        node = queue.pop(0)
        if isinstance(node, list):
            pairs = [
                (_name_of(item), _artist_of(item))
                for item in node
                if isinstance(item, dict)
            ]
            pairs = [pair for pair in pairs if pair[0] and pair[1]]
            if pairs:
                return pairs[:3]
            queue.extend(node)
        elif isinstance(node, dict):
            queue.extend(node.values())
    return []


async def _search(keyword: str) -> list[tuple[str, str]]:
    url = Config.MUSIC_API_BASE.rstrip("/") + "/search"
    try:
        response = await _client.get(
            url,
            params={"keywords": keyword, "limit": 3},
            headers={"Authorization": f"Bearer {Config.MUSIC_API_KEY}"},
        )
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        logger.warning("音乐搜索失败：%s（%s）", keyword, exc)
        return []
    return _tracks(data)


def _said(track: tuple[str, str]) -> str:
    name, artist = track
    return f"{name}，{artist}唱的。"


class MusicSkill:
    name = "music"
    label = "音乐"
    description = "点歌、放歌、来点音乐：搜到歌名和歌手并说明，设备不能真的播放"
    triggers = ("音乐", "放首歌", "点歌", "来首歌", "听歌")
    follow_up_hints = ("换一首", "再放", "别的歌", "下一首")

    async def reply(self, text: str, ctx: SkillContext, intent_fp: str = ""):
        if not (Config.MUSIC_API_BASE and Config.MUSIC_API_KEY):
            yield "音乐服务还没配置，暂时播不了歌。"
            return
        keyword = _keywords(text)
        if not keyword:
            yield "你想听哪首歌？说个歌名就行。"
            return
        tracks = await _search(keyword)
        if not tracks:
            yield "没搜到这首歌，换个歌名试试。"
            return
        yield "找到" + _said(tracks[0])
        if len(tracks) > 1:
            yield "还有" + _said(tracks[1])

    def state(self, ctx: SkillContext):
        return None

    def reset(self, ctx: SkillContext):
        return None
