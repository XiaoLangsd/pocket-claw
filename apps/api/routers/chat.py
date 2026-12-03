"""流式对话入口（SSE）。"""
import asyncio
import json
import logging

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from apps.api.deps import ensure_session_owner, get_current_user
from packages.chat.schema import ChatRequest
from packages.chat.service import create_new_conversation

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    request: Request,
    user_id: str = Depends(get_current_user),
):
    service = request.app.state.chat_stream_service

    # 1) 带 session_id：校验归属
    # 2) 不带 session_id：用当前登录用户新建
    session_id = req.session_id
    if session_id:
        await ensure_session_owner(session_id, user_id)
    else:
        session_id = await create_new_conversation(user_id)

    async def gen():
        # 首帧回传 session_id：自动新建场景下前端必须拿到它
        yield f"data: {json.dumps({'type': 'session', 'session_id': session_id}, ensure_ascii=False)}\n\n"

        try:
            async for frame in service.stream_chat(
                session_id=session_id,
                user_text=req.message,
                extra_system=req.extra_system,
            ):
                yield frame
        except asyncio.CancelledError:
            logger.info("chat stream cancelled, session=%s", session_id)
            raise
        except Exception:
            logger.exception("chat stream error, session=%s", session_id)
            yield f"data: {json.dumps({'type': 'error', 'message': '服务异常，请稍后重试'}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "X-Accel-Buffering": "no",
            "Cache-Control": "no-cache",
            "X-Session-Id": session_id,  # 双保险：前端也可以从 Header 拿
        },
    )
