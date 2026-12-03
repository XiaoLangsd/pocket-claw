import asyncio
import logging
import re
import uuid

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import delete, or_, select, update
from sqlalchemy.exc import IntegrityError

from packages.common.redis_client import get_redis
from packages.memory import l0_working, l1_episodic, l3_evidence
from packages.memory.config import ACTIVE_SESSIONS_KEY
from packages.memory.context import get_structured_context
from packages.storage.db import async_session_maker
from packages.storage.models import Conversation, Message

logger = logging.getLogger(__name__)
STREAM_KEY = "chat:events:stream"


async def save_message_publish(session_id: str, role: str, content: str, turn_id: str | None = None) -> str:
    """发消息核心：只写 Redis，并异步扔进 Stream 落库"""
    redis = get_redis()
    seq_key = f"chat:seq:{session_id}"

    # 👇 修复：检查 Redis 计数器是否存在，如果不存在，从 DB 播种
    if not await redis.exists(seq_key):
        async with async_session_maker() as session:
            stmt = select(Conversation.last_seq).where(Conversation.id == session_id)
            last_seq = (await session.execute(stmt)).scalar_one_or_none() or 0
            # 使用 setnx 防止并发覆盖 (如果并发刚巧被其他人 set 了，就不覆盖)
            await redis.setnx(seq_key, last_seq)

    seq = await redis.incr(f"chat:seq:{session_id}")

    if role == "user":
        turn_id = await l0_working.start_turn(session_id, content, seq, turn_id)
    else:
        await l0_working.append_assistant(session_id, content, seq, turn_id)

    await redis.xadd(STREAM_KEY, {
        "event_id": str(uuid.uuid4()), "conversation_id": session_id,
        "seq": seq, "role": role, "content": content,
    })
    return turn_id


async def build_context(session_id: str, query: str, llm):
    """构建上下文（包含 DB 冷启动回源）"""
    await l0_working.rebuild_from_db(session_id, async_session_maker, limit=10)

    # 复用你的四层记忆 context_builder
    return await get_structured_context(session_id, llm=llm, query=query)

# ==================== 鉴权辅助 ====================
async def get_conversation_owner(session_id: str) -> str | None:
    async with async_session_maker() as session:
        stmt = select(Conversation.user_id).where(Conversation.id == session_id)
        return (await session.execute(stmt)).scalar_one_or_none()



async def _delete_conversation_rows(session_id: str) -> None:
    """先删消息再删会话。

    drainer 是异步落库的：刚聊完立刻删会话时，它可能正好在插入消息，
    撞上外键就整笔失败。重试几次即可（窗口很短）。
    """
    for attempt in range(3):
        try:
            async with async_session_maker() as session:
                async with session.begin():
                    await session.execute(
                        delete(Message).where(Message.conversation_id == session_id)
                    )
                    await session.execute(
                        delete(Conversation).where(Conversation.id == session_id)
                    )
            return
        except IntegrityError:
            if attempt == 2:
                raise
            await asyncio.sleep(0.2)


async def delete_entire_conversation(session_id: str) -> dict:
    """彻底删除一个会话。

    顺序：先 DB（权威），再缓存/文件（尽力而为）。
    DB 删成功就算删除成功——Redis 挂了不该阻塞删除，残留的 L0 会在 TTL 后过期。
    L2 语义记忆保留：它是跨会话的事实与偏好，不随单个会话消失。
    """
    logger.info(f"[{session_id}] 执行彻底删除...")

    # 1. DB：消息、会话本身
    await _delete_conversation_rows(session_id)

    # 2. L3 证据文件（尽力而为）
    evidence_files = 0
    try:
        evidence_files = l3_evidence.delete_session(session_id)
    except Exception:
        logger.exception("[%s] 证据目录删除失败（DB 已删）", session_id)

    # 3. Redis：L0 / L1 / seq / 标题锁 / 活跃会话表（尽力而为；L2 故意不删）
    cache_cleared = True
    try:
        await l0_working.clear_session(session_id)
        await l1_episodic.clear_session(session_id)
        redis = get_redis()
        await redis.delete(f"chat:seq:{session_id}", f"chat:title:gen:{session_id}")
        # 从活跃表移除，否则空闲压缩扫描还会去找一个已删除的会话
        await redis.zrem(ACTIVE_SESSIONS_KEY, session_id)
    except Exception:
        cache_cleared = False
        logger.exception("[%s] 缓存清理失败（DB 已删，等 TTL 过期）", session_id)

    logger.info(
        "[%s] 已删除：证据 %d 个，缓存清理 %s；L2 保留",
        session_id, evidence_files, cache_cleared,
    )
    return {"evidence_files": evidence_files, "cache_cleared": cache_cleared}





# ================= 前端渲染：查询接口 =================

async def get_user_conversations(user_id: str, limit: int = 50):
    """获取用户的会话列表（侧边栏展示）"""
    async with async_session_maker() as session:
        stmt = select(Conversation).where(
            Conversation.user_id == user_id,
        ).order_by(Conversation.updated_at.desc()).limit(limit)

        result = await session.execute(stmt)
        convs = result.scalars().all()

        return [
            {
                "id": c.id,
                "title": c.title,
                "updated_at": c.updated_at.isoformat() if c.updated_at else None
            }
            for c in convs
        ]


async def get_conversation_messages(
        session_id: str,
        limit: int = 50,
        before_seq: int | None = None
):
    """
    获取会话的完整消息列表（主聊天窗口渲染）
    支持游标分页：传 before_seq 获取更早的消息
    """
    async with async_session_maker() as session:
        stmt = select(Message).where(
            Message.conversation_id == session_id,
        )

        # 分页游标：加载比 before_seq 更早的消息
        if before_seq is not None:
            stmt = stmt.where(Message.seq < before_seq)

        # 倒序取最新的 limit 条，然后再正序返回给前端
        stmt = stmt.order_by(Message.seq.desc()).limit(limit)
        result = await session.execute(stmt)
        msgs = result.scalars().all()

        # 翻转回按时间正序
        msgs.reverse()

        return [
            {
                "id": str(m.id),
                "seq": m.seq,
                "role": m.role,
                "content": m.content,
                "created_at": m.created_at.isoformat() if m.created_at else None
            }
            for m in msgs
        ]


async def create_new_conversation(user_id: str) -> str:
    """创建新会话，返回 session_id"""
    async with async_session_maker() as session:
        async with session.begin():
            conv_id = str(uuid.uuid4())
            new_conv = Conversation(
                id=conv_id,
                user_id=user_id,
                title="新会话" # 可以之后让大模型根据第一句话自动总结标题
            )
            session.add(new_conv)
    return conv_id




logger = logging.getLogger(__name__)


def _clean_title(raw: str) -> str:
    """清洗大模型返回的标题"""
    t = raw.strip()
    # 移除前缀
    t = re.sub(r'^(标题[:：]\s*)', '', t)

    # 移除各类标点符号和换行（包含中英文引号、括号等）
    # \u201c 是 “ ; \u201d 是 ” ; \u2018 是 ‘ ; \u2019 是 ’
    pattern = r'[，。！？；：、“”‘’「」『』（）《》【】,.!?;:()\[\]{}"`\n\r]'

    t = re.sub(pattern, '', t)
    return t.strip()


async def generate_and_update_title(session_id: str, user_text: str, ai_text: str, llm):
    """根据首轮对话自动生成会话标题。

    已有标题就直接返回，一次 LLM 都不发；再用 SETNX 挡住连发消息时的并发请求。
    """
    async with async_session_maker() as session:
        current = (
            await session.execute(
                select(Conversation.title).where(Conversation.id == session_id)
            )
        ).scalar_one_or_none()
    if current not in (None, "新会话"):
        logger.info("[%s] 已有标题 %r，跳过生成", session_id, current)
        return

    redis = get_redis()
    if not await redis.set(f"chat:title:gen:{session_id}", "1", nx=True, ex=60):
        logger.info("[%s] 标题生成已在进行中，跳过", session_id)
        return

    prompt_msgs = [
        SystemMessage(content="你是会话标题生成助手。只输出标题本身，4-15字，无标点无引号无前缀。"),
        HumanMessage(content=f"用户: {user_text}\nAI: {ai_text[:200]}\n\n标题："),
    ]
    try:
        resp = await llm.ainvoke(prompt_msgs)
        title = _clean_title(resp.content)

        # 兜底：如果太短或太长，直接用用户第一句话的前 10 个字
        if not (4 <= len(title) <= 20):
            title = (user_text.strip()[:10] or "新对话")

        async with async_session_maker() as session:
            async with session.begin():
                await session.execute(
                    update(Conversation)
                    .where(Conversation.id == session_id)
                    # 注意这里：改成你的默认值 "新会话"
                    .where(or_(Conversation.title.is_(None), Conversation.title == "新会话"))
                    .values(title=title)
                )
        logger.info(f"[{session_id}] 自动生成标题成功: {title}")
    except Exception as e:
        logger.warning(f"[{session_id}] 生成标题失败，保留默认: {e}")



