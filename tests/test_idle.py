"""空闲压缩扫描：不依赖 Redis，用假客户端验证调度逻辑。"""
import asyncio

import packages.chat.idle as idle


class FakeRedis:
    def __init__(self):
        self.removed = []
        self.pruned = None

    async def zremrangebyscore(self, key, low, high):
        self.pruned = (key, low, high)

    async def zrangebyscore(self, key, low, high, start=0, num=10):
        return ["s1", "s2"]

    async def zrem(self, key, member):
        self.removed.append(member)


def test_sweep_idle_sessions(monkeypatch):
    fake = FakeRedis()
    calls = []

    async def fake_compress(session_id, llm=None, *, msgs=None, mode="auto"):
        calls.append((session_id, mode))
        return {"reason": "ok", "archived_turns": 2}

    monkeypatch.setattr(idle, "get_redis", lambda: fake)
    monkeypatch.setattr(idle, "maybe_compress", fake_compress)

    handled = asyncio.run(idle.sweep_idle_sessions())

    assert handled == 2
    assert calls == [("s1", "idle"), ("s2", "idle")]
    assert fake.removed == ["s1", "s2"]
    assert fake.pruned[0] == idle.ACTIVE_SESSIONS_KEY


def test_sweep_keeps_going_when_one_session_fails(monkeypatch):
    fake = FakeRedis()
    calls = []

    async def flaky_compress(session_id, llm=None, *, msgs=None, mode="auto"):
        calls.append(session_id)
        if session_id == "s1":
            raise RuntimeError("boom")
        return {"reason": "ok", "archived_turns": 1}

    monkeypatch.setattr(idle, "get_redis", lambda: fake)
    monkeypatch.setattr(idle, "maybe_compress", flaky_compress)

    handled = asyncio.run(idle.sweep_idle_sessions())

    assert handled == 2
    assert calls == ["s1", "s2"]
    assert fake.removed == ["s1", "s2"]
