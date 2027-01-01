"""跑腿技能（网关侧）：只做协议调用，槽位和状态机在独立进程里。

服务进程见 skills/courier/service.py（默认 8101）；本文件只保留技能注册需要的
元信息、长任务话术，以及和打车完全一致的协议客户端。主控不认识跑腿的任何字段。
"""

import asyncio
import json
import logging
from typing import AsyncIterator

import httpx

from config import Config
from contracts import (
    SkillContext,
    SkillState,
    Unavailable,
    WatchSpec,
    classify_error,
)

logger = logging.getLogger(__name__)

# 订单终态词：出现即认为这一单已经结束（与技能进程内的判定保持一致）
_TERMINAL_WORDS = ("已完成", "已取消", "已关闭", "已撤单", "已退回", "已失效")

# trust_env=False：Windows 系统代理会劫持到 127.0.0.1 的请求
_client = httpx.AsyncClient(timeout=Config.COURIER_TIMEOUT, trust_env=False)
# 会话 -> 技能进程最近一次返回的状态（网关本地只留只读快照）
_states: dict[str, dict] = {}


def _body(response: httpx.Response) -> dict:
    try:
        data = response.json()
    except ValueError:
        return {"message": response.text[:200]}
    return data if isinstance(data, dict) else {}


def _terminal(status: str) -> bool:
    return any(word in (status or "") for word in _TERMINAL_WORDS)


class CourierSkill:
    name = "courier"
    label = "跑腿"
    description = "UU 跑腿：帮我取东西、送东西、帮买帮排队，需要收寄地址与收件人电话"
    triggers = (
        "跑腿", "帮我取", "帮我送", "送个东西", "送份", "送文件", "取个快递",
        "取快递", "同城送", "帮买", "代买", "帮我买",
    )
    follow_up_hints = (
        "确认", "确定", "下单", "取消", "订单", "骑手", "配送员", "送到", "取件",
        "收件", "手机号", "电话", "第一个", "第二个", "第三个", "还没到",
    )

    async def reply(
        self, text: str, ctx: SkillContext, intent_fp: str = ""
    ) -> AsyncIterator[str]:
        payload = {
            "text": text,
            "session_id": ctx.session_id,
            "device_id": ctx.device_id,
        }
        if intent_fp:
            payload["intent_fp"] = intent_fp
        try:
            response = await _client.post(
                f"{Config.COURIER_URL}/turn", json=payload
            )
        except httpx.HTTPError as exc:
            logger.error("跑腿技能进程连不上：%s", exc)
            raise Unavailable("跑腿服务连接失败") from exc
        if response.status_code >= 400:
            raise classify_error(response.status_code, _body(response))
        data = response.json()
        state = data.get("state") or {}
        if state:
            _states[ctx.session_id] = state
        speech = str(data.get("speech") or "").strip()
        if speech:
            yield speech

    def state(self, ctx: SkillContext) -> SkillState | None:
        raw = _states.get(ctx.session_id)
        if not raw:
            return None
        stage = str(raw.get("stage") or "")
        order_code = str(raw.get("order_id") or "")
        return SkillState(
            stage=stage,
            awaiting_input=bool(raw.get("awaiting_input")),
            prompt=str(raw.get("prompt") or ""),
            order_id=order_code,
            status=str(raw.get("status") or ""),
            watch=WatchSpec(topic="order", target=order_code)
            if stage == "ordered" and order_code
            else None,
        )

    def reset(self, ctx: SkillContext):
        _states.pop(ctx.session_id, None)
        try:
            asyncio.get_running_loop().create_task(_remote_reset(ctx))
        except RuntimeError:
            # 没有事件循环（脚本/测试里）时只清本地，服务端会自己过期
            pass

    def conversation_id(self, ctx: SkillContext) -> str:
        raw = _states.get(ctx.session_id) or {}
        if raw.get("stage") in ("ordered", "quoted"):
            return str(raw.get("order_id") or "")
        return ""

    async def events(self, conversation_id: str, device_id: str, since: int = 0):
        """订阅跑腿技能进程的订单事件流（SSE）。

        read=None：这条连接会长期挂着，不能设读超时；连不上由调用方退避重试。
        """

        if not conversation_id:
            return
        timeout = httpx.Timeout(connect=5.0, read=None, write=10.0, pool=5.0)
        params = {
            "conversation_id": conversation_id,
            "device_id": device_id or "device",
            "since": int(since),
        }
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            async with client.stream(
                "GET", f"{Config.COURIER_URL}/events", params=params
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw:
                        continue
                    try:
                        yield json.loads(raw)
                    except ValueError:
                        continue

    # ------------------------------------------------------ 长任务话术契约
    def alive(self, state: dict) -> bool:
        if not state.get("order_id"):
            return False
        status = str(state.get("status") or "")
        return not (status and _terminal(status))

    def event_text(self, event: dict) -> str:
        return str(event.get("answer") or "").strip()

    def event_terminal(self, event: dict) -> bool:
        return _terminal(str(event.get("status") or event.get("answer") or ""))

    def notice(self, kind: str) -> str:
        return {
            "wait_screen": "正在等候骑手接单，请稍候…",
            "order_ended": "这一单已经结束了，我先不盯着了。",
            "watch_timeout": "订单还没结束，这单我先不盯着了，可以说查询订单继续查看。",
            "no_driver": "骑手还没接单，要继续等吗？",
        }.get(kind, "")


async def _remote_reset(ctx: SkillContext) -> None:
    try:
        await _client.post(
            f"{Config.COURIER_URL}/reset",
            json={"session_id": ctx.session_id, "device_id": ctx.device_id},
        )
    except Exception:
        logger.info("通知跑腿进程重置流程失败：%s", ctx.session_id)
