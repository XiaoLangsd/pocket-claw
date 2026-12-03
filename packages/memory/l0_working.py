"""L0 工作记忆：最近若干条完整消息 + turn 状态

存储结构：
  chat:l0:turns:{sid}    ZSET   score=全局seq  member=JSON消息
  chat:l0:status:{sid}   HASH   field=turn_id  value=active|completed
  chat:l0:turns:current:{sid}  STRING 当前 turn_id

设计：
  - 消息级有序存储 → 可按范围取、可按 turn_id 精确移除
  - turn 级状态 → 压缩时只处理 completed 且不在保留窗口内的轮次
  - 每条消息写入时算好 tok（token 数），读取时只做整数求和
"""
import json
import logging
import time
import uuid
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from packages.common.redis_client import get_redis

from .config import (
    ACTIVE_SESSIONS_KEY,
    L0_KEY_PREFIX,
    L0_STATUS_PREFIX,
    L0_TTL,
)
from .tokens import count_tokens

logger = logging.getLogger(__name__)

def _turns_key(sid):
    return f"{L0_KEY_PREFIX}{sid}"
def _status_key(sid):
    return f"{L0_STATUS_PREFIX}{sid}"
def _current_key(sid):
    return f"{L0_KEY_PREFIX}current:{sid}"


async def start_turn(session_id: str, content: str, seq: int, turn_id: str | None = None) -> str:
    redis = get_redis()
    turn_id = turn_id or uuid.uuid4().hex

    payload = json.dumps({
        "turn_id": turn_id, "role": "user",
        "content": content, "ts": time.time(), "seq": seq,
        "tok": count_tokens(content),
    }, ensure_ascii=False)

    pipe = redis.pipeline()
    pipe.zadd(_turns_key(session_id), {payload: seq})
    pipe.hset(_status_key(session_id), turn_id, "active")
    pipe.set(_current_key(session_id), turn_id, ex=L0_TTL)
    pipe.expire(_turns_key(session_id), L0_TTL)
    pipe.expire(_status_key(session_id), L0_TTL)
    # 记录活跃时间，供"空闲压缩"扫描（会话结束时会压成 L1）
    pipe.zadd(ACTIVE_SESSIONS_KEY, {session_id: time.time()})
    await pipe.execute()
    return turn_id


async def append_assistant(session_id: str, content: str, seq: int, turn_id: str) -> str:
    redis = get_redis()
    payload = json.dumps({
        "turn_id": turn_id, "role": "assistant",
        "content": content, "ts": time.time(), "seq": seq,
        "tok": count_tokens(content),
    }, ensure_ascii=False)

    pipe = redis.pipeline()
    pipe.zadd(_turns_key(session_id), {payload: seq})
    pipe.expire(_turns_key(session_id), L0_TTL)
    await pipe.execute()
    return turn_id


async def finish_turn(session_id: str, turn_id: str):
    """标记 turn 已完成（可被压缩）"""
    redis = get_redis()
    await redis.hset(_status_key(session_id), turn_id, "completed")


async def load_turns(session_id: str) -> list[dict[str, Any]]:
    """读取全部 L0 消息（按 seq 升序）"""
    redis = get_redis()
    raw = await redis.zrange(_turns_key(session_id), 0, -1)
    out: list[dict[str, Any]] = []
    for r in raw:
        try:
            out.append(json.loads(r))
        except Exception as e:
            logger.error("[%s] L0 解析失败: %s", session_id, e)
    return out


async def get_turn_status(session_id: str) -> dict[str, str]:
    redis = get_redis()
    return await redis.hgetall(_status_key(session_id)) or {} # noqa


async def rebuild_from_db(session_id: str, session_maker, limit: int = 10):
    """如果 Redis 为空（重启/过期），从 DB 加载最近消息到 Redis"""
    redis = get_redis()
    if await redis.exists(_turns_key(session_id)):
        return
    from sqlalchemy import select

    from packages.storage.models import Message

    async with session_maker() as session:
        stmt = select(Message).where(
            Message.conversation_id == session_id
        ).order_by(Message.seq.desc()).limit(limit * 2)
        result = await session.execute(stmt)
        msgs = result.scalars().all()

        if not msgs:
            return
        pipe = redis.pipeline()
        seen_turns = set()
        for msg in reversed(msgs):
            turn_id = f"db_{(msg.seq - 1) // 2}"
            payload = json.dumps({
                "turn_id": turn_id,  # 简化的 turn_id 生成
                "role": msg.role, "content": msg.content,
                "ts": msg.created_at.timestamp(), "seq": msg.seq
            }, ensure_ascii=False)
            pipe.zadd(_turns_key(session_id), {payload: msg.seq}) # noqa
            if turn_id not in seen_turns:
                pipe.hset(_status_key(session_id), turn_id, "completed") # noqa
                seen_turns.add(turn_id)
        pipe.expire(_turns_key(session_id), L0_TTL) # noqa
        await pipe.execute()


async def remove_turns(session_id: str, turn_ids: list[str]):
    """从 L0 精确移除指定 turn 的全部消息（供压缩器调用）"""
    if not turn_ids:
        return
    redis = get_redis()
    all_msgs = await load_turns(session_id)
    target = set(turn_ids)
    to_remove = [
        json.dumps(m, ensure_ascii=False)
        for m in all_msgs if m.get("turn_id") in target
    ]
    pipe = redis.pipeline()
    if to_remove:
        pipe.zrem(_turns_key(session_id), *to_remove)  # noqa
    for tid in turn_ids:
        pipe.hdel(_status_key(session_id), tid)         # noqa
    await pipe.execute()


async def clear_session(session_id: str) -> None:
    """清空整个会话的 L0"""
    redis = get_redis()
    pipe = redis.pipeline()
    pipe.delete(_turns_key(session_id))       # noqa
    pipe.delete(_status_key(session_id))      # noqa
    pipe.delete(_current_key(session_id))     # noqa
    await pipe.execute()


# ---------- 组装 / 估算 ----------
def group_by_turn(msgs: list[dict[str, Any]]) -> list[tuple[str, list[dict]]]:
    """按 turn_id 聚合，保持出现顺序"""
    turns: list[tuple[str, list[dict]]] = []
    index: dict[str, int] = {}
    for m in msgs:
        tid = m.get("turn_id", "")
        if tid not in index:
            index[tid] = len(turns)
            turns.append((tid, []))
        turns[index[tid]][1].append(m)
    return turns


def message_tokens(msg: dict[str, Any]) -> int:
    """优先用写入时缓存的 tok；旧数据没有就现算一次。"""
    tok = msg.get("tok")
    if isinstance(tok, int):
        return tok
    return count_tokens(msg.get("content", ""))


def to_messages(msgs: list[dict[str, Any]]) -> list[BaseMessage]:
    """dict → LangChain 消息（长文原样保留，不截断）"""
    out: list[BaseMessage] = []
    for m in msgs:
        role = m.get("role")
        content = m.get("content", "")
        if role == "user":
            out.append(HumanMessage(content=content))
        elif role == "assistant":
            out.append(AIMessage(content=content))
    return out


def estimate_tokens(msgs: list[dict[str, Any]]) -> int:
    """消息总 token：有缓存就是整数求和，没有才逐条现算。"""
    return sum(message_tokens(m) for m in msgs)