"""L2 语义记忆：写入、召回、按 turn 删除、按 owner 清空。用假 embedding，不调外部接口。"""
import asyncio

import pytest

import packages.memory.l2_semantic as l2
from packages.memory.embedding import embed_text


async def fake_embed(text: str) -> list[float]:
    """极简向量：猫/狗各占一维，第三维给常数避免零向量。"""
    return [
        1.0 if "猫" in text else 0.0,
        1.0 if "狗" in text else 0.0,
        0.1,
    ]


_CHROMA_DIR = None


@pytest.fixture(scope="session", autouse=True)
def _session_chroma(tmp_path_factory):
    """整个测试会话共用一个 Chroma 目录。

    Chroma 的 Rust 绑定在同一个进程里反复创建指向不同目录的 PersistentClient
    会不稳定（偶发 "unable to open database file" / bindings 错误）。
    每个测试用不同的 owner，本身就隔离，不需要每个测试换目录。
    """
    global _CHROMA_DIR
    _CHROMA_DIR = tmp_path_factory.mktemp("chroma")
    l2.reset_client()
    yield
    l2.reset_client()


def _fresh(tmp_path, monkeypatch):
    # 全局开关默认关闭；测试 L2 自身逻辑时临时打开
    monkeypatch.setattr(l2, "L2_ENABLE", True)
    monkeypatch.setattr(l2, "_chroma_dir", lambda: _CHROMA_DIR or tmp_path)


def test_add_and_recall_isolated_by_owner(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)

    asyncio.run(l2.add_memory("u1", "用户养了一只猫", {"turn_id": "t1"}, embed_fn=fake_embed))
    asyncio.run(l2.add_memory("u2", "用户养了一只狗", {"turn_id": "t2"}, embed_fn=fake_embed))

    hits = asyncio.run(l2.recall("u1", "猫", embed_fn=fake_embed))
    assert len(hits) == 1
    assert "猫" in hits[0]["content"]
    assert hits[0]["score"] >= l2.L2_MIN_SCORE

    other = asyncio.run(l2.recall("u2", "猫", embed_fn=fake_embed))
    assert all("狗" in h["content"] for h in other)


def test_low_score_filtered_out(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    asyncio.run(l2.add_memory("u3", "用户养了一只狗", {"turn_id": "t3"}, embed_fn=fake_embed))
    hits = asyncio.run(l2.recall("u3", "猫", embed_fn=fake_embed))
    assert hits == []


def test_duplicate_memory_keeps_one_row(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    first = asyncio.run(l2.add_memory("u6", "用户养了一只猫", {"kind": "fact"}, embed_fn=fake_embed))
    second = asyncio.run(l2.add_memory("u6", "用户养了一只猫", {"kind": "preference"}, embed_fn=fake_embed))

    # 内容哈希相同 → 同一个 id；add 对已存在的 id 不覆盖，旧 metadata 保持
    assert first == second
    col = l2._collection("u6")
    assert col.count() == 1
    meta = col.get(ids=[first], include=["metadatas"])["metadatas"][0]
    assert meta["kind"] == "fact"


def test_collection_name_avoids_sanitize_collision():
    # 净化后同名的两个 id 必须落到不同 collection
    assert l2._collection_name("user/abc") != l2._collection_name("user:abc")
    assert l2._collection_name("user_abc") != l2._collection_name("user/abc")


def test_collection_name_valid_and_stable():
    name = l2._collection_name("user_123")
    assert name == l2._collection_name("user_123")
    assert name.startswith(l2.L2_COLLECTION_PREFIX)
    assert len(name) <= 63


def test_collection_name_long_id_is_hashed():
    long_id = "u" * 100
    name = l2._collection_name(long_id)
    assert len(name) <= 63
    assert name == l2._collection_name(long_id)
    assert name != l2._collection_name("u" * 99)


def test_collection_uses_cosine_space(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    col = l2._collection("space_test")
    assert col.configuration["hnsw"]["space"] == "cosine"


def test_add_memory_protects_system_meta(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    mem_id = asyncio.run(l2.add_memory(
        "u7",
        "用户养了一只猫",
        {"owner_id": "hacker", "ts": 0, "text": "fake", "kind": "preference"},
        embed_fn=fake_embed,
    ))
    meta = l2._collection("u7").get(ids=[mem_id], include=["metadatas"])["metadatas"][0]
    assert meta["owner_id"] == "u7"
    assert meta["text"] == "用户养了一只猫"
    assert meta["ts"] > 0
    assert meta["kind"] == "preference"


def test_add_memory_drops_non_scalar_meta(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    mem_id = asyncio.run(l2.add_memory(
        "u8",
        "用户养了一只猫",
        {"score": float("nan"), "obj": {"a": 1}, "none": None, "ok": 5},
        embed_fn=fake_embed,
    ))
    meta = l2._collection("u8").get(ids=[mem_id], include=["metadatas"])["metadatas"][0]
    assert "score" not in meta
    assert "obj" not in meta
    assert "none" not in meta
    assert meta["ok"] == 5


def test_embed_text_rejects_empty():
    with pytest.raises(ValueError):
        asyncio.run(embed_text("   "))


def test_count_memories(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    assert asyncio.run(l2.count_memories("u16")) == 0

    asyncio.run(l2.add_memory("u16", "用户养了一只猫", {}, embed_fn=fake_embed))
    assert asyncio.run(l2.count_memories("u16")) == 1


def test_count_memories_disabled(monkeypatch):
    monkeypatch.setattr(l2, "L2_ENABLE", False)
    assert asyncio.run(l2.count_memories("u17")) == 0


def test_list_memories_sorted_and_paginated(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    for text in ("用户养了一只猫", "用户养了一只狗", "用户喜欢猫粮"):
        asyncio.run(l2.add_memory("u11", text, {}, embed_fn=fake_embed))

    data = asyncio.run(l2.list_memories("u11", limit=2, offset=0))
    assert data["total"] == 3
    assert len(data["items"]) == 2
    assert data["items"][0]["ts"] >= data["items"][1]["ts"]

    page2 = asyncio.run(l2.list_memories("u11", limit=2, offset=2))
    assert len(page2["items"]) == 1


def test_delete_many_ignores_missing(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    keep = asyncio.run(l2.add_memory("u12", "用户养了一只狗", {}, embed_fn=fake_embed))
    drop = asyncio.run(l2.add_memory("u12", "用户养了一只猫", {}, embed_fn=fake_embed))

    assert asyncio.run(l2.delete_many("u12", [drop, "not-exist"])) == 1
    data = asyncio.run(l2.list_memories("u12"))
    assert [item["id"] for item in data["items"]] == [keep]


def test_list_and_delete_when_disabled(monkeypatch):
    monkeypatch.setattr(l2, "L2_ENABLE", False)
    assert asyncio.run(l2.list_memories("u13")) == {"total": 0, "items": []}
    assert asyncio.run(l2.delete_many("u13", ["anything"])) == 0


def test_disabled_memory_is_noop(monkeypatch):
    monkeypatch.setattr(l2, "L2_ENABLE", False)
    assert asyncio.run(l2.add_memory("u14", "用户养了一只猫")) is None
    assert asyncio.run(l2.recall("u14", "猫")) == []
