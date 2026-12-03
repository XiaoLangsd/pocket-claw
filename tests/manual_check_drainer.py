"""验证 drainer 的三条防线：顺序、坏消息、pending 闭环。运行后自动清理。

需要 PostgreSQL + Redis 都在跑：
    .venv\\Scripts\\python tests\\manual_check_drainer.py
"""
import asyncio
import sys
import uuid
from pathlib import Path

# 直接运行脚本时 sys.path[0] 是 tests/，把项目根目录补回来
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from sqlalchemy import delete, select

    from packages.chat import drainer
    from packages.common.redis_client import get_redis
    from packages.storage.db import async_session_maker, engine
    from packages.storage.models import Conversation, Message
except ModuleNotFoundError as exc:  # 常见：用了全局 python 而不是 .venv
    raise SystemExit(
        f"缺少依赖 {exc.name!r}。\n"
        "如果缺的是 sqlalchemy 这类第三方包，说明用的是全局 Python，请改用：\n"
        r"  .venv\Scripts\python tests\manual_check_drainer.py"
    ) from exc


async def main():
    redis = get_redis()
    conv_id = str(uuid.uuid4())

    async with async_session_maker() as s:
        async with s.begin():
            s.add(Conversation(id=conv_id, user_id="test", title="drainer-check"))

    task = asyncio.create_task(drainer.start_drainer())
    await asyncio.sleep(0.5)

    # 1) 乱序：先 10 后 5
    await redis.xadd(drainer.STREAM_KEY, {
        "event_id": str(uuid.uuid4()), "conversation_id": conv_id,
        "seq": "10", "role": "user", "content": "ten", "token_count": "1",
    })
    await redis.xadd(drainer.STREAM_KEY, {
        "event_id": str(uuid.uuid4()), "conversation_id": conv_id,
        "seq": "5", "role": "user", "content": "five", "token_count": "1",
    })
    # 2) 坏消息：缺字段
    await redis.xadd(drainer.STREAM_KEY, {"event_id": "bad-1"})
    # 3) 孤儿消息：会话不存在
    await redis.xadd(drainer.STREAM_KEY, {
        "event_id": str(uuid.uuid4()), "conversation_id": str(uuid.uuid4()),
        "seq": "1", "role": "user", "content": "ghost", "token_count": "1",
    })

    await asyncio.sleep(3)

    async with async_session_maker() as s:
        last_seq = (await s.execute(
            select(Conversation.last_seq).where(Conversation.id == conv_id)
        )).scalar_one()
        contents = (await s.execute(
            select(Message.seq, Message.content).where(Message.conversation_id == conv_id).order_by(Message.seq)
        )).all()

    pending = await redis.xpending(drainer.STREAM_KEY, drainer.GROUP_NAME)
    dlq_len = await redis.xlen(drainer.DEAD_LETTER_KEY)

    print("last_seq =", last_seq, "(期望 10)")
    print("messages =", contents, "(期望 [(5,'five'),(10,'ten')])")
    print("pending =", pending.get("pending"), "(期望 0)")
    print("dlq =", dlq_len, "(期望 2：缺字段 + 孤儿)")

    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    async with async_session_maker() as s:
        async with s.begin():
            await s.execute(delete(Message).where(Message.conversation_id == conv_id))
            await s.execute(delete(Conversation).where(Conversation.id == conv_id))

    await redis.delete(drainer.DEAD_LETTER_KEY)
    await redis.aclose()
    await engine.dispose()


asyncio.run(main())
