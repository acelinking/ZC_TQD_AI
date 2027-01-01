"""跑腿技能进程：把 engine 的状态机挂到技能进程协议上（默认 8101）。

启动：python -m skills.courier.service
"""

import logging
import os

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from contracts import SkillContext, sse_line

from .engine import CourierSkill

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("courier")

app = FastAPI(title="UU 跑腿技能")
_skill = CourierSkill()

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


class TurnRequest(BaseModel):
    text: str = ""
    session_id: str = ""
    device_id: str = ""
    intent_fp: str = ""


def _ctx(session_id: str, device_id: str) -> SkillContext:
    return SkillContext(session_id=session_id, device_id=device_id)


def _state_dict(ctx: SkillContext) -> dict:
    state = _skill.state(ctx)
    if state is None:
        return {}
    data = state.as_dict()
    if state.prompt:
        data["prompt"] = state.prompt
    return data


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/turn")
async def turn(req: TurnRequest):
    """推进一轮对话；槽位与状态机都在本进程，网关只收结果。"""

    ctx = _ctx(req.session_id, req.device_id)
    pieces: list[str] = []
    try:
        async for piece in _skill.reply(req.text, ctx, intent_fp=req.intent_fp):
            if piece:
                pieces.append(piece)
    except Exception:
        logger.exception("跑腿流程执行失败")
        return JSONResponse(
            status_code=500,
            content={
                "code": "unavailable",
                "message": "跑腿服务出错了",
                "status": 500,
            },
        )
    return {
        "speech": "\n".join(pieces),
        "state": _state_dict(ctx),
        "conversation_id": _skill.conversation_id(ctx),
    }


@app.get("/state")
def state(
    session_id: str = Query(default=""), device_id: str = Query(default="")
) -> dict:
    return _state_dict(_ctx(session_id, device_id))


@app.post("/reset")
def reset(req: TurnRequest) -> dict:
    _skill.reset(_ctx(req.session_id, req.device_id))
    return {}


@app.get("/events")
def events(
    conversation_id: str = Query(default=""),
    device_id: str = Query(default=""),
    since: int = Query(default=0),
):
    """订单状态事件流（SSE）：进程内轮询 UU，有变化才推一条。"""

    async def generate():
        async for event in _skill.events(conversation_id, device_id, since):
            yield sse_line(event)

    return StreamingResponse(
        generate(), media_type="text/event-stream", headers=_SSE_HEADERS
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("COURIER_HOST", "127.0.0.1"),
        port=int(os.environ.get("COURIER_PORT", "8101")),
    )
