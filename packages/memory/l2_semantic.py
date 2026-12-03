"""L2 语义记忆：跨会话的稳定事实/偏好，用 Chroma 持久化 + 向量召回。

与 L0/L1 的区别：作用域是 **user**（不是 session）——换个会话也要记得住。
写入只收"值得长期记住"的内容，由压缩阶段顺带提炼（见 compressor）。
"""

import asyncio
import hashlib
import logging
import math
import re
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from packages.common.config import settings

from .config import (
    L2_COLLECTION_PREFIX,
    L2_ENABLE,
    L2_MAX_CHARS,
    L2_MIN_SCORE,
    L2_TOP_K,
)
from .embedding import embed_text

logger = logging.getLogger(__name__)

EmbedFn = Callable[[str], Awaitable[list[float]]]

_client: chromadb.ClientAPI | None = None
_client_lock = threading.Lock()


def _chroma_dir() -> Path:
    """L2 独占一个子目录，避免和 RAG 的 Chroma 抢同一个持久化目录。"""
    override = Path(settings.chroma_path) / "l2"
    return override


def _client_sync() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                path = _chroma_dir()
                path.mkdir(parents=True, exist_ok=True)
                _client = chromadb.PersistentClient(
                    path=str(path),
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
    return _client


_OWNER_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*[a-zA-Z0-9]$")
_MAX_NAME = 63


def _collection_name(owner_id: str) -> str:
    """把任意 owner_id 映射成稳定且唯一的 collection 名。

    只有「原串本身合法且长度合适」才直接使用；凡是需要净化的（含非法字符、
    超长、过短）一律走哈希——否则 "user/abc" 和 "user:abc" 净化后都会变成
    "user_abc"，两个用户会共用一个 collection。
    """
    limit = _MAX_NAME - len(L2_COLLECTION_PREFIX)
    if 3 <= len(owner_id) <= limit and _OWNER_RE.match(owner_id):
        return f"{L2_COLLECTION_PREFIX}{owner_id}"
    digest = hashlib.sha1(owner_id.encode("utf-8")).hexdigest()[:24]
    return f"{L2_COLLECTION_PREFIX}h_{digest}"


def _collection(owner_id: str):
    # 新版 Chroma 用结构化 configuration；旧的 metadata={"hnsw:space": ...} 已弃用
    return _client_sync().get_or_create_collection(
        name=_collection_name(owner_id),
        configuration={"hnsw": {"space": "cosine"}}, # noqa
    )


def reset_client() -> None:
    """仅测试用：丢掉缓存的 Chroma 客户端（换目录后重新初始化）。"""
    global _client
    with _client_lock:
        _client = None


def _embed(embed_fn: EmbedFn | None, text: str) -> Awaitable[list[float]]:
    return (embed_fn or embed_text)(text)


def _doc_id(owner_id: str, text: str) -> str:
    """同一用户下的同一段文本共用 id：重复提炼会覆盖而不是新增。"""
    return hashlib.sha1(f"{owner_id}\n{text}".encode()).hexdigest()


# 这三个字段由代码维护，不允许调用方通过 meta 覆盖
_SYSTEM_FIELDS = frozenset({"owner_id", "ts", "text"})


def _scalar_meta(meta: dict[str, Any] | None) -> dict[str, Any]:
    """只放行 Chroma 能存的标量字段。

    系统字段（owner_id / ts / text）一律忽略；NaN/Inf、None、嵌套结构也丢弃，
    并留一条 debug 日志，避免"字段怎么没存进去"这种无声问题。
    """
    out: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in (meta or {}).items():
        if key in _SYSTEM_FIELDS:
            dropped.append(key)
            continue
        if isinstance(value, bool) or isinstance(value, int) or isinstance(value, str):
            out[key] = value
        elif isinstance(value, float) and math.isfinite(value):
            out[key] = value
        else:
            dropped.append(key)
    if dropped:
        logger.debug("L2 meta 丢弃字段: %s", dropped)
    return out


# ---------------------------------------------------------------- 写
async def add_memory(
    owner_id: str,
    text: str,
    meta: dict[str, Any] | None = None,
    embed_fn: EmbedFn | None = None,
) -> str | None:
    """写一条长期记忆。

    id 由内容哈希得到，所以重复写入天然幂等：Chroma 的 add 对已存在的 id
    既不会报错也不会覆盖，旧记录的 ts 保持不变。失败返回 None。
    """
    if not L2_ENABLE or not text.strip():
        return None
    text = text.strip()[:L2_MAX_CHARS]
    mem_id = _doc_id(owner_id, text)
    try:
        vector = await _embed(embed_fn, text)
    except Exception:
        logger.warning("L2 embedding 失败，跳过写入: %s", text[:40])
        return None

    # 系统字段最后写入：调用方传同名 key 也覆盖不掉
    metadata = _scalar_meta(meta)
    metadata.update({"owner_id": owner_id, "ts": time.time()})
    metadata.setdefault("kind", "fact")
    metadata["text"] = text

    def _write() -> None:
        _collection(owner_id).add(
            ids=[mem_id],
            embeddings=[vector],
            documents=[text],
            metadatas=[metadata],
        )

    try:
        await asyncio.to_thread(_write)
        return mem_id
    except Exception:
        logger.exception("L2 写入失败")
        return None


# ---------------------------------------------------------------- 读
async def recall(
    owner_id: str,
    query: str,
    top_k: int = L2_TOP_K,
    embed_fn: EmbedFn | None = None,
) -> list[dict[str, Any]]:
    """按 query 召回该用户的记忆，按相似度过滤。

    记忆不会过期：只有用户手动删除才会消失。
    """
    if not L2_ENABLE or not query.strip():
        return []
    try:
        qvec = await _embed(embed_fn, query)
    except Exception:
        logger.warning("L2 查询 embedding 失败，跳过召回")
        return []

    def _query() -> dict[str, Any]:
        return _collection(owner_id).query(
            query_embeddings=[qvec],
            n_results=max(1, top_k),
            include=["documents", "metadatas", "distances"],
        )

    try:
        result = await asyncio.to_thread(_query)
    except Exception:
        logger.exception("L2 查询失败")
        return []

    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]

    hits: list[dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists, strict=False):
        score = 1.0 - float(dist)
        if score < L2_MIN_SCORE:
            continue
        hits.append({"content": doc, "score": score, "meta": dict(meta)})
    return hits


# ---------------------------------------------------------------- 列表 / 删
MAX_LIST_SCAN = 500  # 列表一次最多扫描多少条（Chroma 不支持按 metadata 排序）


async def count_memories(owner_id: str) -> int:
    """该用户的记忆条数；L2 关闭或异常时返回 0。"""
    if not L2_ENABLE:
        return 0
    try:
        return await asyncio.to_thread(_collection(owner_id).count)
    except Exception:
        logger.exception("L2 计数失败")
        return 0


async def list_memories(owner_id: str, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    """列出该用户的记忆，按写入时间倒序。

    Chroma 的 get 不保证顺序，所以先取一段再在内存里排序；
    单用户记忆量很小，扫描上限 500 条足够。
    """
    if not L2_ENABLE:
        return {"total": 0, "items": []}

    def _list() -> tuple[int, list[dict[str, Any]]]:
        collection = _collection(owner_id)
        total = collection.count()
        if total == 0:
            return 0, []
        scan = min(total, offset + limit, MAX_LIST_SCAN)
        data = collection.get(limit=scan, include=["documents", "metadatas"])
        rows = [
            {
                "id": mem_id,
                "text": doc or "",
                "kind": (meta or {}).get("kind", "fact"),
                "ts": float((meta or {}).get("ts") or 0),
            }
            for mem_id, doc, meta in zip(
                data.get("ids") or [],
                data.get("documents") or [],
                data.get("metadatas") or [],
                strict=False,
            )
        ]
        rows.sort(key=lambda row: row["ts"], reverse=True)
        return total, rows[offset: offset + limit]

    try:
        total, items = await asyncio.to_thread(_list)
        return {"total": total, "items": items}
    except Exception:
        logger.exception("L2 列表读取失败")
        return {"total": 0, "items": []}


MAX_DELETE_IDS = 200


async def delete_many(owner_id: str, ids: list[str]) -> int:
    """按 id 批量删除，返回实际删除条数；不存在的 id 静默忽略。"""
    if not L2_ENABLE:
        return 0
    wanted = [mem_id for mem_id in dict.fromkeys(ids) if mem_id][:MAX_DELETE_IDS]
    if not wanted:
        return 0

    def _delete() -> int:
        collection = _collection(owner_id)
        found = collection.get(ids=wanted, include=[])["ids"]
        if found:
            collection.delete(ids=found)
        return len(found)

    try:
        return await asyncio.to_thread(_delete)
    except Exception:
        logger.exception("L2 批量删除失败")
        return 0


# ---------------------------------------------------------------- 渲染
def render_for_context(items: list[dict[str, Any]]) -> str:
    if not items:
        return ""
    return "\n".join(f"- {it['content']}" for it in items)
