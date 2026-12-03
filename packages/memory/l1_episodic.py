"""L1 情节记忆：已完成任务的结构化摘要 + ref 指针

存储：chat:l1:tasks:{sid}  HASH  field=task_id  value=JSON
记录结构：
{
  "task_id": ..., "turn_id": ..., "goal": ...,
  "summary": ..., "tags": [...],
  "ref": "refs/{sid}/{task_id}.md",
  "status": "archived", "updated_time": ...
}
"""
import json
import logging
import time
import uuid
from typing import Any

from packages.common.redis_client import get_redis

from .config import BUDGET_L1, L1_KEY_PREFIX, L1_TTL
from .tokens import count_tokens

logger = logging.getLogger(__name__)
def _key(sid):
    return f"{L1_KEY_PREFIX}{sid}"


async def save_task_record(session_id: str, record: dict[str, Any]) -> str:
    redis = get_redis()
    task_id = record.get("task_id") or uuid.uuid4().hex
    record["task_id"] = task_id
    record.setdefault("updated_time", time.time())
    record.setdefault("status", "archived")

    pipe = redis.pipeline()
    pipe.hset(_key(session_id), task_id, json.dumps(record, ensure_ascii=False))  # noqa
    pipe.expire(_key(session_id), L1_TTL)  # noqa
    await pipe.execute()
    return task_id


async def list_task_records(session_id: str) -> list[dict[str, Any]]:
    redis = get_redis()
    raw = await redis.hgetall(_key(session_id)) or {}
    out = []
    for v in raw.values():
        try:
            out.append(json.loads(v))
        except Exception as e:
            logger.exception("bad L1 record in %s: %r", session_id, e)
            continue
    out.sort(key=lambda r: r.get("updated_time", 0), reverse=True)
    return out


async def clear_session(session_id: str) -> int:
    redis = get_redis()
    return await redis.delete(_key(session_id))


def render_for_context(records: list[dict[str, Any]], max_tokens: int = BUDGET_L1) -> str:
    """渲染为轻量上下文文本，按 token 预算截断（记录已按时间倒序）。

    不再按"最多几条"截断——条数一样的摘要可能差十倍 token。
    """
    if not records:
        return ""
    lines: list[str] = []
    used = 0
    for r in records:
        line = (
            f"- [task:{r['task_id'][:8]}] "
            f"goal={r.get('goal','')} | "
            f"status={r.get('status','')} | "
            f"summary={r.get('summary','')} | "
            f"ref={r.get('ref','')}"
        )
        cost = count_tokens(line)
        if used + cost > max_tokens:
            break
        lines.append(line)
        used += cost
    return "\n".join(lines)