"""知识问答技能：包一层在线对话模型，一问一答，没有跨轮流程。

注意：不能沿用 .env 里那份滴滴智能体的提示词，否则用户问"为什么这一单不下"
会听到"我这边还没收到完整的叫车信息"，答非所问。这里用自己的通用助手提示词。
"""

from capabilities import llm

from .base import SkillContext

_PROMPT = (
    "你是一个家用语音助手，用口语回答，两句话以内，不要用 Markdown。"
    "只回答用户问的问题；没听清就简短反问一句，不要主动揽业务。"
)


class KnowledgeSkill:
    name = "qa"
    label = "问答"
    description = "一次问答能答完的问题：知识、闲聊、时间、天气等查询"
    triggers = ()  # 路由兜底用，不靠关键词命中
    follow_up_hints = ()  # 一问一答，没有"接着上一句说"的接续词

    async def reply(self, text: str, ctx: SkillContext, intent_fp: str = ""):
        async for piece in llm.stream_reply(ctx.session_id, text, system=_PROMPT):
            yield piece

    def state(self, ctx: SkillContext):
        # 一问一答：不给 awaiting_input，避免网关把会话挂在"等输入"上
        return None

    def reset(self, ctx: SkillContext):
        llm.reset(ctx.session_id)
