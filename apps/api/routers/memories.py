"""L2 语义记忆的查看与删除。

删除是物理删除，不可恢复；前端需要二次确认。
L2 关闭时接口照常返回，只是 enabled=false / 删 0 条。
"""

import logging
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Query

from apps.api.deps import get_current_user
from packages.chat.schema import MemoryDeleteRequest
from packages.memory import l2_semantic as l2
from packages.memory.config import L2_ENABLE

logger = logging.getLogger(__name__)
router = APIRouter()


def _iso(ts: float) -> str | None:
    if not ts:
        return None
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


@router.get("/memories")
async def api_list_memories(
    user_id: str = Depends(get_current_user),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    data = await l2.list_memories(user_id, limit, offset)
    items = [
        {
            "id": item["id"],
            "text": item["text"],
            "kind": item["kind"],
            "created_at": _iso(item["ts"]),
        }
        for item in data["items"]
    ]
    return {
        "status": "ok",
        "data": {"enabled": L2_ENABLE, "total": data["total"], "items": items},
    }


@router.delete("/memories")
async def api_delete_memories(
    payload: MemoryDeleteRequest,
    user_id: str = Depends(get_current_user),
):
    deleted = await l2.delete_many(user_id, payload.ids)
    return {"status": "ok", "data": {"deleted": deleted}}
