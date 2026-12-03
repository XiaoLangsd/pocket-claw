"""Redis Stream -> PostgreSQL 异步落库。

语义：至少一次投递 + 幂等写入（`event_id` 唯一）+ `last_seq` 单调递增。

三条防线：
1. 坏消息（字段缺失/类型错误、会话不存在）进死信流 `chat:events:dead` 并 ACK，
   不阻塞后续批次；
2. 批次落库失败不 ACK，消息留在 PEL，由 `XAUTOCLAIM` 定期回收重投；
3. `last_seq` 带 `< seq` 条件，只允许前进，乱序/重投不会把进度改小。
"""
import asyncio
import json
import logging
import os
import socket

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert

from packages.common.redis_client import get_redis
from packages.storage.db import async_session_maker
from packages.storage.models import Conversation, Message

logger = logging.getLogger(__name__)

STREAM_KEY = "chat:events:stream"
GROUP_NAME = "db_drainer_group"
DEAD_LETTER_KEY = "chat:events:dead"
# 多实例部署时不能用固定名字，否则 PEL 会混在一起
CONSUMER_NAME = f"worker-{socket.gethostname()}-{os.getpid()}"

BATCH_SIZE = 50
# pending 超过这个空闲时间就认领回来重投
CLAIM_MIN_IDLE_MS = 60_000
# 每 N 轮回收一次 pending（正常情况下没有 pending，开销可忽略）
CLAIM_EVERY_ROUNDS = 5
REQUIRED_FIELDS = ("event_id", "conversation_id", "seq", "role", "content")


# ---------------------------------------------------------------- 解析
def _decode(raw: dict) -> dict:
    """兼容未开启 decode_responses 时返回 bytes 的情况。"""
    if not raw:
        return {}
    if all(isinstance(k, str) for k in raw):
        return raw
    return {
        (k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v)
        for k, v in raw.items()
    }


def _parse(raw: dict) -> dict:
    """把一条 stream 记录解析成落库需要的最小结构，失败抛 ValueError。"""
    data = _decode(raw)
    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        raise ValueError(f"缺少字段: {missing}")
    seq = int(data["seq"])
    return {
        "event_id": str(data["event_id"]),
        "conversation_id": str(data["conversation_id"]),
        "seq": seq,
        "role": str(data["role"]),
        "content": str(data["content"]),
    }


# ---------------------------------------------------------------- 消费组
async def _ensure_group(redis) -> None:
    try:
        # id="0"：从最早开始，宁可重放（靠 event_id 幂等去重）也不漏消息
        await redis.xgroup_create(STREAM_KEY, GROUP_NAME, id="0", mkstream=True)
        logger.info("已创建消费组 %s", GROUP_NAME)
    except Exception as e:
        if "BUSYGROUP" not in str(e):
            logger.error("创建消费组失败: %s", e)


async def _claim_pending(redis) -> None:
    """认领超时未 ACK 的消息，形成 PEL 闭环。"""
    try:
        result = await redis.xautoclaim(
            STREAM_KEY,
            GROUP_NAME,
            CONSUMER_NAME,
            min_idle_time=CLAIM_MIN_IDLE_MS,
            start_id="0-0",
            count=BATCH_SIZE,
        )
    except Exception as e:
        if "NOGROUP" in str(e):
            await _ensure_group(redis)
        else:
            logger.warning("XAUTOCLAIM 失败: %s", e)
        return

    entries = result[1] if isinstance(result, (list, tuple)) and len(result) >= 2 else []
    if entries:
        logger.info("回收 %d 条 pending 消息", len(entries))
        await _process_batch(entries)


# ---------------------------------------------------------------- 死信
async def _dead_letter(redis, items: list, kind: str = "bad-payload") -> None:
    """坏消息写死信流并 ACK：宁可丢弃一条，也不让 PEL 卡死。"""
    pipe = redis.pipeline()
    for msg_id, payload, err in items:
        try:
            data = _decode(payload) if isinstance(payload, dict) else {}
        except Exception:
            data = {"raw": repr(payload)[:2000]}
        pipe.xadd(
            DEAD_LETTER_KEY,
            {
                "kind": kind,
                "reason": str(err)[:500],
                "source_id": str(msg_id),
                "payload": json.dumps(data, ensure_ascii=False, default=str)[:4000],
            },
            maxlen=1000,
            approximate=True,
        )
    try:
        await pipe.execute()
        logger.error("写入死信 %d 条 -> %s（%s）", len(items), DEAD_LETTER_KEY, kind)
    except Exception:
        logger.exception("写死信失败，消息将留在 pending")

    try:
        await redis.xack(STREAM_KEY, GROUP_NAME, *[m for m, _, _ in items])
    except Exception:
        logger.exception("死信 XACK 失败")


# ---------------------------------------------------------------- 落库
async def _persist(records: list) -> tuple[list, list]:
    """把一批已解析的记录写进 PG。

    返回 (可以 ACK 的 msg_id, 会话不存在的 msg_id)。抛异常表示整批失败，
    调用方不应 ACK。
    """
    ack_ids: list = []
    orphans: list = []
    async with async_session_maker() as session:
        async with session.begin():
            for msg_id, rec in records:
                # 1) 只允许前进：乱序或重投不会把 last_seq 改小
                touched = await session.execute(
                    update(Conversation)
                    .where(
                        Conversation.id == rec["conversation_id"],
                        Conversation.last_seq < rec["seq"],
                    )
                    .values(last_seq=rec["seq"], updated_at=func.now())
                )
                if touched.rowcount == 0:
                    # 可能是 seq 落后（正常），也可能是会话根本不存在（毒消息）
                    exists = (
                        await session.execute(
                            select(Conversation.id).where(
                                Conversation.id == rec["conversation_id"]
                            )
                        )
                    ).scalar_one_or_none()
                    if exists is None:
                        orphans.append(msg_id)
                        continue

                # 2) 幂等写消息
                await session.execute(
                    insert(Message)
                    .values(
                        event_id=rec["event_id"],
                        conversation_id=rec["conversation_id"],
                        seq=rec["seq"],
                        role=rec["role"],
                        content=rec["content"],
                    )
                    .on_conflict_do_nothing(index_elements=["event_id"])
                )
                ack_ids.append(msg_id)
    return ack_ids, orphans


async def _process_batch(events: list) -> None:
    redis = get_redis()

    good, bad = [], []
    for msg_id, raw in events:
        try:
            good.append((msg_id, _parse(raw)))
        except Exception as e:  # noqa: BLE001 - 单条坏数据不能拖垮整批
            bad.append((msg_id, raw, e))

    if bad:
        await _dead_letter(redis, bad)

    if not good:
        return

    try:
        ack_ids, orphan_ids = await _persist(good)
    except Exception:
        # 不 ACK：留给 XAUTOCLAIM 重投
        logger.exception("批次落库失败，%d 条保留在 pending", len(good))
        return

    if orphan_ids:
        by_id = dict(good)
        await _dead_letter(
            redis,
            [(m, by_id[m], ValueError("会话不存在")) for m in orphan_ids],
            kind="orphan-message",
        )
        ack_ids.extend(orphan_ids)

    if ack_ids:
        try:
            await redis.xack(STREAM_KEY, GROUP_NAME, *ack_ids)
        except Exception:
            # 已提交但未 ACK：会被重投，靠 event_id 幂等吸收
            logger.exception("XACK 失败，消息将由 XAUTOCLAIM 重投")


# ---------------------------------------------------------------- 主循环
async def start_drainer():
    redis = get_redis()
    await _ensure_group(redis)
    logger.info("DB Drainer 已启动 consumer=%s", CONSUMER_NAME)

    rounds = 0
    while True:
        try:
            if rounds % CLAIM_EVERY_ROUNDS == 0:
                await _claim_pending(redis)
            rounds += 1

            resp = await redis.xreadgroup(
                GROUP_NAME,
                CONSUMER_NAME,
                {STREAM_KEY: ">"},
                count=BATCH_SIZE,
                block=2000,
            )
            if not resp:
                continue
            events = resp[0][1]
            if events:
                await _process_batch(events)

        except asyncio.CancelledError:
            logger.info("DB Drainer 收到取消信号，退出")
            raise
        except Exception as e:
            if "NOGROUP" in str(e):
                logger.warning("检测到 Stream/消费组丢失，正在重建...")
                await _ensure_group(redis)
            else:
                logger.exception("Drainer 消费异常: %s", e)
            await asyncio.sleep(1)
