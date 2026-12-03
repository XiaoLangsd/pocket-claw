"""接入层共享依赖：鉴权与归属校验。"""

from fastapi import Header, HTTPException

from packages.chat.service import get_conversation_owner


def verify_token(token: str) -> str | None:
    """
    TODO: 替换为真实的 JWT 解码或网关校验。
    这里为了测试，写了一个 mock 逻辑：
    前端传 Bearer mock_token_123，解析出的 user_id 就是 "123"
    """
    if token.startswith("mock_token_"):
        return token.replace("mock_token_", "")
    return None


async def get_current_user(authorization: str = Header(...)) -> str:
    """从 Authorization 头解析当前用户，统一入口"""
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized")
    user_id = verify_token(authorization[7:].strip())
    if not user_id:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return user_id


async def ensure_session_owner(session_id: str, user_id: str) -> None:
    """校验 session_id 确实属于 user_id，防止越权读写/删除"""
    owner = await get_conversation_owner(session_id)
    if owner is None or owner != user_id:
        # 统一返回 404 防止探测他人会话
        raise HTTPException(status_code=404, detail="Conversation not found")
