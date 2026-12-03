"""验证压缩器改造：正常压缩 / 孤儿回收 / 批量失败冷却。运行后自动清理。

需要 PostgreSQL + Redis 都在跑：
    .venv\\Scripts\\python tests\\manual_check_compress.py
"""
import asyncio
import json
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import redis.asyncio as aioredis
    from sqlalchemy import delete

    from packages.memory import l0_working as l0
    from packages.memory import l1_episodic as l1
    from packages.memory import l3_evidence as l3
    from packages.memory.compressor import maybe_compress
    from packages.memory.config import BUDGET_HISTORY, LOW_WATERLINE
    from packages.storage.db import async_session_maker, engine
    from packages.storage.models import Conversation
except ModuleNotFoundError as exc:  # 常见：用了全局 python 而不是 .venv
    raise SystemExit(
        f"缺少依赖 {exc.name!r}。\n"
        "请用：.venv\\Scripts\\python tests\\manual_check_compress.py"
    ) from exc

LOW = BUDGET_HISTORY * LOW_WATERLINE


class _Resp:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self):
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        ids = re.findall(r"### turn_id: (\S+)", messages[0].content)
        return _Resp(json.dumps(
            [{"turn_id": i, "goal": "g", "summary": "s", "tags": []} for i in ids],
            ensure_ascii=False,
        ))


class DeadLLM:
    def __init__(self):
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        raise RuntimeError("llm down")


async def _seed(session_id: str, n: int = 20, size: int = 4000) -> None:
    for i in range(n):
        text = "测" * size
        turn_id = await l0.start_turn(session_id, text, seq=2 * i)
        await l0.append_assistant(session_id, text, seq=2 * i + 1, turn_id=turn_id)
        await l0.finish_turn(session_id, turn_id)


async def _make_conv(session_id: str) -> None:
    async with async_session_maker() as s:
        async with s.begin():
            s.add(Conversation(id=session_id, user_id="compress-check", title="t"))


async def _cleanup(session_id: str) -> None:
    await l0.clear_session(session_id)
    await l1.clear_session(session_id)
    l3.delete_session(session_id)
    async with async_session_maker() as s:
        async with s.begin():
            await s.execute(delete(Conversation).where(Conversation.id == session_id))


async def main() -> None:
    redis = aioredis.from_url("redis://localhost:6379", decode_responses=True)

    # ---------- A. 正常压缩 ----------
    sid = str(uuid.uuid4())
    await _make_conv(sid)
    await _seed(sid)
    llm = FakeLLM()
    res = await maybe_compress(sid, llm=llm, mode="force")
    print("A 正常压缩:", {k: res[k] for k in
                        ("archived_turns", "tokens_before", "tokens_after", "below_low", "batches")},
          "| llm_calls =", llm.calls)
    assert res["tokens_after"] <= LOW or not res["below_low"]
    assert res["archived_turns"] > 0

    # ---------- B. 孤儿回收：L1 有、L0 还在 ----------
    remaining = l0.group_by_turn(await l0.load_turns(sid))
    orphan = remaining[0][0]
    await l1.save_task_record(sid, {
        "turn_id": orphan, "goal": "g", "summary": "s",
        "tags": [], "ref": "x", "status": "archived",
    })
    llm2 = FakeLLM()
    res2 = await maybe_compress(sid, llm=llm2, mode="force")
    left = [tid for tid, _ in l0.group_by_turn(await l0.load_turns(sid))]
    print("B 孤儿回收:", {"reason": res2["reason"], "archived": res2["archived_turns"]},
          "| 孤儿还在 =", orphan in left, "| llm_calls =", llm2.calls)
    assert orphan not in left
    await _cleanup(sid)

    # ---------- C. 批量失败 → 冷却、不逐轮硬刚 ----------
    sid2 = str(uuid.uuid4())
    await _make_conv(sid2)
    await _seed(sid2)
    dead = DeadLLM()
    res3 = await maybe_compress(sid2, llm=dead, mode="force")
    cooldown = await redis.exists(f"chat:compress:cooldown:{sid2}")
    print("C 失败:", {"archived": res3["archived_turns"]},
          "| llm_calls =", dead.calls, "| cooldown =", bool(cooldown))
    assert dead.calls == res3["batches"], "不应逐轮重试"
    assert cooldown

    res4 = await maybe_compress(sid2, llm=DeadLLM())
    print("  冷却后再次调用: reason =", res4["reason"])
    assert res4["reason"] == "cooldown"

    await _cleanup(sid2)
    await redis.delete(f"chat:compress:cooldown:{sid2}")
    await redis.aclose()
    await engine.dispose()
    print("全部通过")


if __name__ == "__main__":
    asyncio.run(main())
