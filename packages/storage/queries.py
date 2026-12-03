"""跨层用的简单查询：只读，不含业务规则。"""

from sqlalchemy import select

from .db import async_session_maker
from .models import Conversation


async def conversation_owner(session_id: str) -> str | None:
    """会话归属的 user_id；会话不存在返回 None。"""
    async with async_session_maker() as session:
        return (
            await session.execute(select(Conversation.user_id).where(Conversation.id == session_id))
        ).scalar_one_or_none()
