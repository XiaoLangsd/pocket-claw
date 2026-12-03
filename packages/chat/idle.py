"""空闲压缩：会话空闲超过阈值后，把 completed 轮次压成 L1。

没有这一步，短对话永远到不了水位，24 小时后 L0 过期就什么都不剩。
压缩逻辑完全复用 compressor，只是触发条件多了一个。
"""

import asyncio
import logging
import time

from langchain_core.language_models import BaseLanguageModel

from packages.common.redis_client import get_redis
from packages.memory.compressor import maybe_compress
from packages.memory.config import (
    ACTIVE_SESSIONS_KEY,
    IDLE_COMPRESS_SECONDS,
    IDLE_SWEEP_INTERVAL,
)

logger = logging.getLogger(__name__)

MAX_SESSIONS_PER_SWEEP = 20
STALE_MEMBER_SECONDS = 7 * 24 * 3600


async def sweep_idle_sessions(llm: BaseLanguageModel | None = None) -> int:
    """扫描空闲会话并压缩，返回本次处理的会话数。"""
    redis = get_redis()
    now = time.time()
    await redis.zremrangebyscore(ACTIVE_SESSIONS_KEY, "-inf", now - STALE_MEMBER_SECONDS)

    sessions = await redis.zrangebyscore(
        ACTIVE_SESSIONS_KEY,
        "-inf",
        now - IDLE_COMPRESS_SECONDS,
        start=0,
        num=MAX_SESSIONS_PER_SWEEP,
    )
    for session_id in sessions:
        try:
            info = await maybe_compress(session_id, llm=llm, mode="idle")
            logger.info(
                "[%s] 空闲压缩: reason=%s archived=%s",
                session_id, info.get("reason"), info.get("archived_turns"),
            )
        except Exception:
            logger.exception("[%s] 空闲压缩失败", session_id)
        finally:
            # 压完移出活跃表；用户再说话时会重新加回来
            await redis.zrem(ACTIVE_SESSIONS_KEY, session_id)
    return len(sessions)


async def run_idle_sweeper(llm: BaseLanguageModel | None = None) -> None:
    """后台循环：每隔 IDLE_SWEEP_INTERVAL 扫一次。"""
    while True:
        await asyncio.sleep(IDLE_SWEEP_INTERVAL)
        try:
            await sweep_idle_sessions(llm)
        except Exception:
            logger.exception("空闲压缩扫描失败")
