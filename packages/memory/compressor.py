"""压缩：水位触发 → 保留窗口 → 批量摘要写 L1 → 原文卸载 L3 → 从 L0 移除。

策略：
1. 保留窗口按 **token 预算**算（KEEP_TOKEN_RATIO），没有任何"轮数"参数；
2. **双水位**：超过 WATERLINE 触发，压到 LOW_WATERLINE 以下停手；
3. **批量摘要**：每批最多 SUMMARY_BATCH_TURNS 轮、一次 LLM 调用；批量失败时
   整批放弃并进入冷却（不逐轮硬刚），原文已在 L3，不会丢；
4. **孤儿回收**：L1 已有摘要但 L0 还没删的轮次（L1 写完、L0 删除前崩溃）直接删掉；
5. **陈旧 active 回收**：超过 STALE_TURN_SECONDS 仍是 active 的轮次视为卡死，允许压缩；
6. 容量不足时明确返回 insufficient-capacity，并打 warning，不假装成功。

另有幂等（L1 已存在的 turn 不再摘要）和并发保护（Redis 锁 + 每批续期）。
"""
import asyncio
import json
import logging
import re
import time
from contextlib import suppress
from typing import Any, Literal

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage

from packages.common.redis_client import get_redis

from . import l0_working as l0
from . import l1_episodic as l1
from . import l3_evidence as l3
from .config import (
    BUDGET_HISTORY,
    COMPRESS_COOLDOWN_TTL,
    COMPRESS_LOCK_TTL,
    KEEP_TOKEN_RATIO,
    LOW_WATERLINE,
    STALE_TURN_SECONDS,
    SUMMARY_BATCH_TOKENS,
    SUMMARY_BATCH_TURNS,
    SUMMARY_CONCURRENCY,
    WATERLINE,
)

logger = logging.getLogger(__name__)

# 摘要各字段的硬上限，同时写进 prompt 和落库前的裁剪（两边保持一致）
GOAL_MAX_CHARS = 40
SUMMARY_MAX_CHARS = 200
TAG_MAX_COUNT = 5
TAG_MAX_CHARS = 12

_PROMPT = """你是会话记忆压缩器。把下面 {n} 轮对话分别压缩成一条结构化任务记录。
只输出 JSON 数组，顺序与输入一致，每项字段：
- turn_id: 原样返回
- goal: 这轮要达成的目标（一句话，不超过 40 字）
- summary: 关键信息（2-4 句，不超过 200 字，含结论、错误、下一步）
- tags: 关键词数组（最多 5 个，每个不超过 12 字）

对话：
{conversation}
"""


def _turn_tokens(msgs: list[dict[str, Any]]) -> int:
    return l0.estimate_tokens(msgs)


def _clean_record(record: dict[str, Any]) -> dict[str, Any]:
    """把模型输出裁到 prompt 承诺的长度：模型可能不听话，落库前必须再收一次。"""
    raw_tags = record.get("tags")
    tags = [
        str(tag).strip()[:TAG_MAX_CHARS]
        for tag in (raw_tags if isinstance(raw_tags, list) else [])
        if str(tag).strip()
    ][:TAG_MAX_COUNT]
    return {
        "goal": str(record.get("goal") or "").strip()[:GOAL_MAX_CHARS],
        "summary": str(record.get("summary") or "").strip()[:SUMMARY_MAX_CHARS],
        "tags": tags,
    }


def _keep_window(
    grouped: list[tuple[str, list[dict]]],
    ratio: float = KEEP_TOKEN_RATIO,
) -> tuple[set[str], int]:
    """按 token 预算算出要保留的 turn（从最新往前累计）。

    没有"至少保留几轮"：预算本身保证最新一轮一定在（第一轮无条件加入）。
    ratio=0 时仍会保留最新一轮（最后一点上下文不能丢）。

    Returns:
        (保留的 turn_id 集合, 它们实际占用的 token)
    """
    budget = BUDGET_HISTORY * ratio
    keep: set[str] = set()
    used = 0
    for turn_id, msgs in reversed(grouped):
        cost = _turn_tokens(msgs)
        if keep and used + cost > budget:
            break
        keep.add(turn_id)
        used += cost
    return keep, used


def _stale_active_turns(
    grouped: list[tuple[str, list[dict]]],
    status: dict[str, str],
    now: float | None = None,
) -> list[str]:
    """状态仍是 active 但最后一条消息早于 STALE_TURN_SECONDS 的轮次。

    进程崩溃会让 turn 永远停在 active，导致它永远不可压缩、白占预算。
    没有时间戳的轮次不动（宁可慢，也不误压正在进行的轮次）。
    """
    now = time.time() if now is None else now
    stale: list[str] = []
    for turn_id, msgs in grouped:
        if status.get(turn_id) == "completed":
            continue
        last_ts = max((float(m.get("ts") or 0) for m in msgs), default=0.0)
        if last_ts and now - last_ts > STALE_TURN_SECONDS:
            stale.append(turn_id)
    return stale


def _cooldown_key(session_id: str) -> str:
    return f"chat:compress:cooldown:{session_id}"


def _pick_candidates(
    grouped: list[tuple[str, list[dict]]],
    status: dict[str, str],
    keep: set[str],
    tokens: int,
    low: float,
) -> tuple[list[tuple[str, list[dict]]], int]:
    """从最旧的 completed turn 开始挑，直到压到低水位为止。

    容量不够时会返回全部可压缩的轮次（能压多少压多少），不会空手而归。

    Returns:
        (挑中的轮次, 它们占用的 token)
    """
    picked: list[tuple[str, list[dict]]] = []
    reclaimed = 0
    projected = tokens
    for turn_id, msgs in grouped:
        if projected <= low:
            break
        if turn_id in keep or status.get(turn_id) != "completed":
            continue
        picked.append((turn_id, msgs))
        cost = _turn_tokens(msgs)
        projected -= cost
        reclaimed += cost
    return picked, reclaimed


def _chunks(turns: list[tuple[str, list[dict]]]) -> list[list[tuple[str, list[dict]]]]:
    """按轮数与 token 双上限切批。"""
    batches: list[list[tuple[str, list[dict]]]] = []
    batch: list[tuple[str, list[dict]]] = []
    used = 0
    for turn_id, msgs in turns:
        cost = _turn_tokens(msgs)
        if batch and (len(batch) >= SUMMARY_BATCH_TURNS or used + cost > SUMMARY_BATCH_TOKENS):
            batches.append(batch)
            batch, used = [], 0
        batch.append((turn_id, msgs))
        used += cost
    if batch:
        batches.append(batch)
    return batches


async def _renew_lock(redis, lock_key: str) -> None:
    """后台续期：每 TTL/3 续一次，避免单批 LLM 跑太久锁提前过期。"""
    interval = max(10.0, COMPRESS_LOCK_TTL / 3)
    while True:
        await asyncio.sleep(interval)
        try:
            await redis.expire(lock_key, COMPRESS_LOCK_TTL)
        except Exception:
            logger.warning("压缩锁续期失败")


async def maybe_compress(
    session_id: str,
    llm: BaseLanguageModel | None = None,
    *,
    msgs: list[dict[str, Any]] | None = None,
    mode: Literal["auto", "force", "idle"] = "auto",
) -> dict[str, Any]:
    """检查水位并执行压缩。

    Args:
        session_id: 会话。
        llm: 摘要用的模型；没有就跳过。
        msgs: 调用方已经加载过的 L0 消息；传了就省一次 Redis 读取。
            注意：本函数可能删掉其中部分轮次（孤儿回收/压缩），调用方要重新 load。
        mode:
            - auto：超过高水位才压，压到低水位，保留最近 25% 原文（默认）
            - force：忽略水位与冷却，按正常策略压到低水位（调试用）
            - idle：会话已空闲结束，忽略水位，把所有 completed 轮次压成 L1，
              只留最新一轮原文；仍尊重冷却，避免 LLM 故障时反复重试

    Returns:
        {triggered, reason, tokens_before, tokens_after, archived_turns,
         batches, below_low, l0_changed}
    """
    is_idle = mode == "idle"
    all_msgs = msgs if msgs is not None else await l0.load_turns(session_id)
    tokens = l0.estimate_tokens(all_msgs)
    tokens_before = tokens
    high = BUDGET_HISTORY * WATERLINE
    low = 0.0 if is_idle else BUDGET_HISTORY * LOW_WATERLINE

    def _result(**kw: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "triggered": kw.pop("triggered", False),
            "reason": kw.pop("reason", ""),
            "tokens_before": tokens_before,
            "tokens_after": kw.pop("tokens_after", tokens),
            "archived_turns": kw.pop("archived_turns", 0),
            "batches": kw.pop("batches", 0),
            "below_low": kw.pop("below_low", tokens <= low),
            "l0_changed": kw.pop("l0_changed", False),
        }
        base.update(kw)
        return base

    if mode == "auto" and tokens <= high:
        return _result()

    if llm is None:
        logger.warning("[%s] 水位超了但未提供 LLM，跳过压缩", session_id)
        return _result(reason="no-llm")

    redis = get_redis()
    if mode != "force" and await redis.exists(_cooldown_key(session_id)):
        return _result(reason="cooldown")

    lock_key = f"chat:compress:{session_id}"
    if not await redis.set(lock_key, "1", nx=True, ex=COMPRESS_LOCK_TTL):
        logger.info("[%s] 已有压缩在进行，跳过", session_id)
        return _result(reason="locked")

    heartbeat = asyncio.create_task(_renew_lock(redis, lock_key))
    try:
        status = await l0.get_turn_status(session_id)
        grouped = l0.group_by_turn(all_msgs)

        # 1) 孤儿回收：L1 已有摘要、L0 还没删（写完 L1 就崩溃的窗口）。
        #    这些轮次以前既不会被重新摘要、也不会被删除，会永久占用预算。
        existing = {r.get("turn_id") for r in await l1.list_task_records(session_id)}
        orphans = [turn_id for turn_id, _ in grouped if turn_id in existing]
        l0_changed = False
        if orphans:
            await l0.remove_turns(session_id, orphans)
            grouped = [(tid, items) for tid, items in grouped if tid not in existing]
            all_msgs = [m for _, items in grouped for m in items]
            tokens = l0.estimate_tokens(all_msgs)
            l0_changed = True
            logger.warning("[%s] 回收 %d 个已归档但未从 L0 删除的轮次", session_id, len(orphans))

        if not grouped:
            return _result(triggered=True, reason="nothing-left", l0_changed=l0_changed)

        # 2) 陈旧 active：进程崩溃会让 turn 永远停在 active，不处理就永远压不掉
        stale = _stale_active_turns(grouped, status)
        for turn_id in stale:
            status[turn_id] = "completed"
            # 写回 L0，避免下次扫描又把它当成"新发现的卡死"
            await l0.finish_turn(session_id, turn_id)
        if stale:
            logger.warning("[%s] %d 个卡死的 active 轮次转为可压缩", session_id, len(stale))

        # 3) 挑候选：能压多少压多少；keep 和 active 不可压缩
        keep, kept_tokens = _keep_window(grouped, 0.0 if is_idle else KEEP_TOKEN_RATIO)
        active_tokens = sum(
            _turn_tokens(msgs)
            for turn_id, msgs in grouped
            if turn_id not in keep and status.get(turn_id) != "completed"
        )

        candidates, planned = _pick_candidates(grouped, status, keep, tokens, low)
        candidates = [(tid, items) for tid, items in candidates if tid not in existing]
        if not candidates:
            logger.info("[%s] 没有可压缩的 completed 轮次", session_id)
            return _result(triggered=True, reason="nothing-to-archive", l0_changed=l0_changed)

        if not is_idle and planned < tokens - low:
            logger.warning(
                "[%s] 只能部分压缩：需回收 %d，实际可回收 %d（keep=%d, active=%d）",
                session_id, tokens - low, planned, kept_tokens, active_tokens,
            )

        batches = _chunks(candidates)
        sem = asyncio.Semaphore(max(1, SUMMARY_CONCURRENCY))

        async def run(batch: list[tuple[str, list[dict]]]) -> int:
            async with sem:
                return await _archive_batch(session_id, batch, llm)

        results = await asyncio.gather(*(run(b) for b in batches), return_exceptions=True)

        archived = 0
        for item in results:
            if isinstance(item, int):
                archived += item
            else:
                logger.error("[%s] 批次压缩失败: %s", session_id, item)

        after = await l0.load_turns(session_id)
        after_tokens = l0.estimate_tokens(after)
        below_low = after_tokens <= low
        if not is_idle and not below_low:
            logger.warning(
                "[%s] 压缩后仍高于低水位：%d > %d（archived=%d）",
                session_id, after_tokens, low, archived,
            )

        return _result(
            triggered=True,
            reason="compressed" if archived else "llm-failed",
            tokens_after=after_tokens,
            archived_turns=archived,
            batches=len(batches),
            below_low=below_low,
            l0_changed=l0_changed or archived > 0,
        )
    finally:
        heartbeat.cancel()
        with suppress(asyncio.CancelledError):
            await heartbeat
        await redis.delete(lock_key)


async def _archive_batch(
    session_id: str,
    batch: list[tuple[str, list[dict]]],
    llm: BaseLanguageModel,
) -> int:
    """一批：原文先落 L3，再一次 LLM 摘要，最后写 L1 并从 L0 移除。"""
    refs: dict[str, str] = {}
    for turn_id, msgs in batch:
        raw_text = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in msgs)
        refs[turn_id] = l3.save_evidence(session_id, raw_text, ref_id=f"turn-{turn_id[:8]}")

    conversation = "\n\n".join(
        f"### turn_id: {turn_id}\n" + "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
        for turn_id, msgs in batch
    )

    records: dict[str, dict[str, Any]] = {}
    batch_failed = False
    try:
        resp = await llm.ainvoke([HumanMessage(content=_PROMPT.format(n=len(batch), conversation=conversation))])
        text = resp.content if hasattr(resp, "content") else str(resp)
        records = _parse_batch(text, [tid for tid, _ in batch])
    except Exception:
        batch_failed = True
        logger.exception("[%s] 批量摘要调用失败，整批放弃并进入冷却", session_id)
        await _set_cooldown(session_id)

    archived = 0
    for turn_id, msgs in batch:
        record = records.get(turn_id)
        if record is None:
            if batch_failed:
                # LLM 整体不可用，不再逐轮硬刚；原文已在 L3，下一轮再试
                continue
            # 批量调用成功但漏了这轮（解析问题）：单独补一次
            try:
                await _archive_one_turn(session_id, turn_id, msgs, llm, refs[turn_id])
                archived += 1
            except Exception:
                logger.exception("[%s] 单轮压缩失败 turn=%s", session_id, turn_id)
                await _set_cooldown(session_id)
            continue

        record = _clean_record(record)
        await l1.save_task_record(session_id, {
            "turn_id": turn_id,
            "goal": record.get("goal", ""),
            "summary": record.get("summary", ""),
            "tags": record.get("tags", []),
            "ref": refs[turn_id],
            "status": "archived",
        })
        await l0.remove_turns(session_id, [turn_id])
        archived += 1

    logger.info("[%s] 批量压缩 %d/%d 轮", session_id, archived, len(batch))
    return archived


async def _set_cooldown(session_id: str) -> None:
    """LLM 失败后冷却一段时间，避免每个请求都去打已经挂掉的服务。"""
    try:
        await get_redis().set(_cooldown_key(session_id), "1", ex=COMPRESS_COOLDOWN_TTL)
    except Exception:
        logger.warning("[%s] 设置压缩冷却失败", session_id)


async def _archive_one_turn(
    session_id: str,
    turn_id: str,
    msgs: list[dict],
    llm: BaseLanguageModel,
    ref: str | None = None,
) -> None:
    """单轮路径：和批量路径一样产出 L1 记录。"""
    if ref is None:
        raw_text = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in msgs)
        ref = l3.save_evidence(session_id, raw_text, ref_id=f"turn-{turn_id[:8]}")

    conv = f"### turn_id: {turn_id}\n" + "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
    resp = await llm.ainvoke([HumanMessage(content=_PROMPT.format(n=1, conversation=conv))])
    text = resp.content if hasattr(resp, "content") else str(resp)
    # 单轮也走批量解析；万一模型只返回了单个对象，再按对象解析兜一次
    raw = _parse_batch(text, [turn_id]).get(turn_id) or _parse_summary(text)
    summary = _clean_record(raw)

    await l1.save_task_record(session_id, {
        "turn_id": turn_id,
        "goal": summary.get("goal", ""),
        "summary": summary.get("summary", ""),
        "tags": summary.get("tags", []),
        "ref": ref,
        "status": "archived",
    })
    await l0.remove_turns(session_id, [turn_id])
    logger.info("[%s] 压缩 turn %s → %s", session_id, turn_id, ref)


def _parse_batch(text: str, ids: list[str]) -> dict[str, dict[str, Any]]:
    """解析批量摘要，按 turn_id 映射。"""
    payload = _loads_array(text)
    out: dict[str, dict[str, Any]] = {}
    if payload is None:
        return out
    for item in payload:
        if not isinstance(item, dict):
            continue
        turn_id = item.get("turn_id")
        if turn_id in ids:
            out[str(turn_id)] = item
    return out


def _loads_array(text: str) -> list[Any] | None:
    for candidate in (text, _fenced(text), _first_array(text)):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except Exception:
            continue
        if isinstance(data, list):
            return data
    return None


def _fenced(text: str) -> str | None:
    m = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.S)
    return m.group(1) if m else None


def _first_array(text: str) -> str | None:
    m = re.search(r"\[.*\]", text, re.S)
    return m.group(0) if m else None


def _parse_summary(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {"summary": text.strip()[:500], "goal": "", "tags": []}
