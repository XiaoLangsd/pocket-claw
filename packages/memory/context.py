"""统一上下文构建：L0 工作记忆 + L1 摘要 + L2 召回 + 可选 RAG。

预算是真的会生效的：先装配 L1/L2/RAG 文本，再把剩余额度交给 L0，
按「轮」从最近往前装箱，装不下就停——保证最近的一轮完整、总长不超上限。
没有"保留几轮"这种参数，能看多少完全由 token 预算决定。
"""
import logging
import time
from typing import Any

from langchain_core.language_models import BaseLanguageModel

from packages.storage.queries import conversation_owner

from . import l0_working as l0
from . import l1_episodic as l1
from . import l2_semantic as l2
from .compressor import maybe_compress
from .config import (
    ADAPTIVE_INJECT_ALL,
    BUDGET_EPISODIC,
    BUDGET_HISTORY,
    BUDGET_OUTPUT,
    BUDGET_PROFILE,
    L2_ENABLE,
    MAX_TOTAL_TOKENS,
)
from .tokens import count_tokens

logger = logging.getLogger(__name__)


def _pack_turns(msgs: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    """按轮反向装箱：从最近一轮往回装，装不下就停。

    Args:
        msgs: L0 里的消息（按 seq 升序）。
        budget: 允许占用的 token 数。

    Returns:
        保留的消息，顺序仍是升序。
    """
    if not msgs or budget <= 0:
        return []
    groups = l0.group_by_turn(msgs)
    kept: list[list[dict[str, Any]]] = []
    used = 0
    for _turn_id, items in reversed(groups):
        cost = sum(l0.message_tokens(m) for m in items)
        if kept and used + cost > budget:
            break
        kept.append(items)
        used += cost
    kept.reverse()
    return [m for items in kept for m in items]


async def get_structured_context(
    session_id: str,
    *,
    llm: BaseLanguageModel | None = None,
    query: str | None = None,
) -> dict[str, Any]:
    """
    构建上下文。返回 {history, context}
      history: List[BaseMessage]  直接喂 LLM
      context: str                L1 摘要 + L2 记忆
    """
    # 1) L0 只读一次：先交给压缩判水位；压缩真的改了 Redis 再补读一次
    all_msgs = await l0.load_turns(session_id)
    try:
        info = await maybe_compress(session_id, llm=llm, msgs=all_msgs)
        if info.get("l0_changed"):
            all_msgs = await l0.load_turns(session_id)
    except Exception as e:
        logger.exception("[%s] 压缩异常: %s", session_id, e)

    # 3) L1：情节摘要
    task_records = await l1.list_task_records(session_id)
    l1_text = l1.render_for_context(task_records)

    # 4) L2：长期记忆（档案全量 + 情节检索，见 _memory_context）
    l2_text = ""
    if L2_ENABLE:
        owner = await conversation_owner(session_id)
        if owner:
            l2_text = await _memory_context(owner, query)

    # 5) 拼装 context 文本，并算出它占了多少预算
    parts: list[str] = []
    if l1_text:
        parts.append("## 历史任务摘要\n" + l1_text)
    if l2_text:
        parts.append(l2_text)
    context = "\n\n".join(parts)

    ctx_tokens = count_tokens(context) if context else 0

    # 7) 剩下的额度才给 L0：总预算 - 输出预留 - 已装配的 context
    #    只有 token 预算，没有"轮"的概念
    hard_budget = MAX_TOTAL_TOKENS - BUDGET_OUTPUT - ctx_tokens
    if hard_budget <= 0:
        logger.warning(
            "[%s] 预算不足：context 已占 %d token，历史将被清空", session_id, ctx_tokens
        )
        hist_budget = 0
    else:
        hist_budget = min(BUDGET_HISTORY, hard_budget)

    packed = _pack_turns(all_msgs, hist_budget)
    history = l0.to_messages(packed)

    return {"history": history, "context": context}


_SYNONYM_GROUPS = (
    ("名字", "称呼", "称为", "叫"),
    ("偏好", "习惯", "喜欢"),
    ("上次", "之前", "刚才", "最近"),
)


def _expand_query(query: str) -> str:
    """同义词扩展：让"名字"能匹配到"称为"这类措辞差异。"""
    extra = [
        word
        for group in _SYNONYM_GROUPS
        if any(alias in query for alias in group)
        for word in group
    ]
    if not extra:
        return query
    return query + " " + " ".join(dict.fromkeys(extra))


def _bigrams(text: str) -> set[str]:
    clean = "".join(ch for ch in text if ch.isalnum() or ch == "_")
    return {clean[i: i + 2] for i in range(len(clean) - 1)}


def _lexical_score(query: str, text: str) -> float:
    query_grams = _bigrams(query)
    if not query_grams:
        return 0.0
    return len(query_grams & _bigrams(text)) / len(query_grams)


def _same_slot(old: str, new: str) -> bool:
    """判断两条记忆是不是"同一句话、换了值"。

    纯相似度不可靠（"阿超 vs 小智" 0.79，"猫 vs 狗" 0.81），
    改用公共前后缀覆盖率 + 差异片段长度：换名字/换版本号命中，
    两条不同的偏好不会命中。
    """
    if not old or not new:
        return False
    prefix = 0
    for left, right in zip(old, new, strict=False):
        if left != right:
            break
        prefix += 1
    limit = min(len(old), len(new)) - prefix
    suffix = 0
    while suffix < limit and old[-1 - suffix] == new[-1 - suffix]:
        suffix += 1
    longest = max(len(old), len(new))
    coverage = (prefix + suffix) / longest
    middle = min(len(old), len(new)) - prefix - suffix
    # 公共前缀至少 6 个字，避免"用户喜欢猫/狗"这种短句被当成同一件事
    return coverage >= 0.8 and prefix >= 6 and middle <= 12


def _dedupe_same_slot(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """同一件事只保留最新一条（列表按时间倒序），旧记录留在库里不删。"""
    kept: list[dict[str, Any]] = []
    texts: list[str] = []
    for item in items:
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        if any(_same_slot(text, existing) for existing in texts):
            continue
        kept.append(item)
        texts.append(text)
    return kept


def _pack_items(items: list[dict[str, Any]], max_tokens: int) -> str:
    """去重 + 按 token 预算装箱，输出 markdown 列表。"""
    seen: set[str] = set()
    lines: list[str] = []
    used = 0
    for item in items:
        text = str(item.get("text") or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        cost = count_tokens(text)
        if used + cost > max_tokens:
            break
        lines.append(f"- {text}")
        used += cost
    return "\n".join(lines)


def _compose_memory(profile: str, episodic: str) -> str:
    parts: list[str] = []
    if profile:
        parts.append("## 长期记忆（必须遵守）\n" + profile)
    if episodic:
        parts.append("## 相关记忆\n" + episodic)
    return "\n\n".join(parts)


async def _memory_context(owner_id: str, query: str | None) -> str:
    """记忆上下文：档案全量注入，情节按需检索。

    - 记忆总数 <= ADAPTIVE_INJECT_ALL：全量注入，省掉一次 embedding
    - 超过阈值：档案全量 + 情节（向量 + 词法 + 近因）融合排序
    """
    try:
        data = await l2.list_memories(owner_id, limit=100)
    except Exception as e:
        logger.warning("L2 列表读取失败: %s", e)
        return ""

    items = data["items"]
    if not items:
        return ""

    profile = [item for item in items if item.get("kind") != "fact"]
    facts = [item for item in items if item.get("kind") == "fact"]
    profile = _dedupe_same_slot(profile)

    if data["total"] <= ADAPTIVE_INJECT_ALL:
        return _compose_memory(
            _pack_items(profile, BUDGET_PROFILE),
            _pack_items(facts, BUDGET_EPISODIC),
        )

    profile_text = _pack_items(profile, BUDGET_PROFILE)
    if not facts or not query:
        return _compose_memory(profile_text, "")

    expanded = _expand_query(query)
    similarity: dict[str, float] = {}
    try:
        for hit in await l2.recall(owner_id, query, top_k=8):
            similarity[hit["content"]] = float(hit["score"])
    except Exception as e:
        logger.warning("L2 召回失败: %s", e)

    now = time.time()
    scored: list[tuple[float, dict[str, Any]]] = []
    for item in facts:
        text = str(item.get("text") or "")
        cosine = similarity.get(text, 0.0)
        lexical = _lexical_score(expanded, text)
        age_days = max(0.0, (now - float(item.get("ts") or 0)) / 86400)
        recency = 1.0 / (1.0 + age_days)
        scored.append((0.55 * cosine + 0.30 * lexical + 0.15 * recency, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    picked = [item for score, item in scored[:5] if score > 0]
    return _compose_memory(profile_text, _pack_items(picked, BUDGET_EPISODIC))
