from typing import Annotated

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """流式对话请求模型（该端点永远返回 SSE）"""

    session_id: str | None = Field(None, description="会话ID，如果不传则表示新会话")
    message: Annotated[str, Field(min_length=1, max_length=100_000, description="用户的提问内容")]
    extra_system: str | None = Field(None, description="额外注入的 System Prompt，用于临时改变模型行为")


class MemoryDeleteRequest(BaseModel):
    """批量删除记忆：一次最多 200 个 id"""
    ids: list[str] = Field(..., min_length=1, max_length=200, description="要删除的记忆 id 列表")
