"""会话与消息管理接口（列表、历史、删除）。"""
import logging

from fastapi import APIRouter, Depends, Query

from apps.api.deps import ensure_session_owner, get_current_user
from packages.chat.service import (
    create_new_conversation,
    delete_entire_conversation,
    get_conversation_messages,
    get_user_conversations,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/conversations")
async def api_create_conversation(user_id: str = Depends(get_current_user)):
    session_id = await create_new_conversation(user_id)
    return {"status": "ok", "data": {"session_id": session_id}}


@router.get("/conversations")
async def api_list_conversations(
    user_id: str = Depends(get_current_user),
    limit: int = Query(50, ge=1, le=100),
):
    data = await get_user_conversations(user_id, limit)
    return {"status": "ok", "data": data}


@router.get("/conversations/{session_id}/messages")
async def api_get_messages(
    session_id: str,
    user_id: str = Depends(get_current_user),
    limit: int = Query(50, ge=1, le=100),
    before_seq: int | None = Query(None, ge=1, description="游标：加载比此 seq 更早的消息"),
):
    await ensure_session_owner(session_id, user_id)
    data = await get_conversation_messages(session_id, limit, before_seq)
    return {"status": "ok", "data": data}


@router.delete("/conversations/{session_id}")
async def api_delete_conv(
    session_id: str,
    user_id: str = Depends(get_current_user),
):
    await ensure_session_owner(session_id, user_id)
    await delete_entire_conversation(session_id)
    return {"status": "ok"}
