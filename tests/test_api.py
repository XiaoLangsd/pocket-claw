"""路由装配自检：不触发 lifespan，因此不需要 PG / Redis。"""
from fastapi.testclient import TestClient

from apps.api.main import app
from apps.api.routers.chat import router as chat_router
from apps.api.routers.conversations import router as conversations_router
from apps.api.routers.memories import router as memories_router

client = TestClient(app)


def test_health_route():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_chat_router_paths():
    paths = {r.path for r in chat_router.routes}
    assert "/chat/stream" in paths


def test_conversation_router_paths():
    paths = {r.path for r in conversations_router.routes}
    assert "/conversations" in paths
    assert "/conversations/{session_id}" in paths
    assert "/conversations/{session_id}/messages" in paths


def test_chat_requires_auth():
    resp = client.post(
        "/api/v1/chat/stream",
        json={"message": "hi"},
        headers={"Authorization": "Bearer not-a-mock-token"},
    )
    assert resp.status_code == 401


def test_memories_router_paths():
    paths = {r.path for r in memories_router.routes}
    assert "/memories" in paths


def test_memories_list_shape(monkeypatch):
    # 不碰真实 Chroma 目录
    monkeypatch.setattr("packages.memory.l2_semantic.L2_ENABLE", False)
    resp = client.get(
        "/api/v1/memories",
        headers={"Authorization": "Bearer mock_token_123"},
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert set(data) == {"enabled", "total", "items"}
    assert data["items"] == []


def test_memories_delete_requires_ids():
    resp = client.request(
        "DELETE",
        "/api/v1/memories",
        json={"ids": []},
        headers={"Authorization": "Bearer mock_token_123"},
    )
    assert resp.status_code == 422


def test_memories_delete_returns_count(monkeypatch):
    monkeypatch.setattr("packages.memory.l2_semantic.L2_ENABLE", False)
    resp = client.request(
        "DELETE",
        "/api/v1/memories",
        json={"ids": ["not-exist"]},
        headers={"Authorization": "Bearer mock_token_123"},
    )
    assert resp.status_code == 200
    assert resp.json()["data"]["deleted"] == 0
