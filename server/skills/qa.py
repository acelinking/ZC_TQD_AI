"""知识问答技能：包一层在线对话模型，一问一答，没有跨轮流程。"""

from capabilities import llm

from .base import SkillContext


class KnowledgeSkill:
    name = "qa"
    label = "问答"
    description = "一次问答能答完的问题：知识、闲聊、时间、天气等查询"
    triggers = ()  # 路由兜底用，不靠关键词命中
    follow_up_hints = ()  # 一问一答，没有"接着上一句说"的接续词

    async def reply(self, text: str, ctx: SkillContext, intent_fp: str = ""):
        async for piece in llm.stream_reply(ctx.session_id, text):
            yield piece

    def state(self, ctx: SkillContext):
        # 一问一答：不给 awaiting_input，避免网关把会话挂在"等输入"上
        return None

    def reset(self, ctx: SkillContext):
        llm.reset(ctx.session_id)
