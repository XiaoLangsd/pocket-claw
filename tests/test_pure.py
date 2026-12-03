"""模块边界与纯函数的行为锁：不依赖 PG / Redis / LLM。"""
from packages.chat.service import _clean_title
from packages.memory.compressor import (
    _chunks,
    _clean_record,
    _keep_window,
    _parse_batch,
    _parse_summary,
    _pick_candidates,
    _stale_active_turns,
    _turn_tokens,
)
from packages.memory.context import (
    _compose_memory,
    _dedupe_same_slot,
    _expand_query,
    _lexical_score,
    _pack_items,
    _pack_turns,
    _same_slot,
)
from packages.memory.l0_working import group_by_turn


def test_group_by_turn_keeps_order():
    msgs = [
        {"turn_id": "t1", "role": "user", "content": "a"},
        {"turn_id": "t1", "role": "assistant", "content": "b"},
        {"turn_id": "t2", "role": "user", "content": "c"},
    ]
    turns = group_by_turn(msgs)
    assert [tid for tid, _ in turns] == ["t1", "t2"]
    assert len(turns[0][1]) == 2


def test_parse_summary_plain_json():
    out = _parse_summary('{"goal":"g","summary":"s","tags":["a"]}')
    assert out["goal"] == "g"
    assert out["tags"] == ["a"]


def test_clean_record_truncates_to_limits():
    out = _clean_record({
        "goal": "目" * 100,
        "summary": "摘" * 500,
        "tags": ["标签" * 20] * 9,
    })
    assert len(out["goal"]) == 40
    assert len(out["summary"]) == 200
    assert len(out["tags"]) == 5
    assert all(len(t) <= 12 for t in out["tags"])


def test_clean_record_handles_bad_types():
    out = _clean_record({"goal": None, "summary": None, "tags": "not-a-list"})
    assert out["goal"] == ""
    assert out["summary"] == ""
    assert out["tags"] == []


def test_prompt_is_shared_by_batch_and_single_turn():
    from packages.memory.compressor import _PROMPT

    # 批量和单轮共用一份模板，字段不会各写各的
    assert "turn_id" in _PROMPT
    assert "{n}" in _PROMPT
    assert "{conversation}" in _PROMPT


def test_parse_summary_fenced_json():
    out = _parse_summary('```json\n{"goal":"g","summary":"s"}\n```')
    assert out["goal"] == "g"


def test_parse_summary_fallback():
    out = _parse_summary("这不是 JSON")
    assert out["summary"] == "这不是 JSON"


def test_pack_turns_respects_budget():
    msgs = [{"turn_id": f"t{i}", "role": "user", "content": "x" * 400} for i in range(10)]
    packed = _pack_turns(msgs, 300)
    assert 0 < len(packed) < len(msgs)
    # 最近的一轮一定保留
    assert packed[-1]["turn_id"] == "t9"


def test_pack_turns_zero_budget_is_empty():
    msgs = [{"turn_id": "t0", "role": "user", "content": "hello"}]
    assert _pack_turns(msgs, 0) == []


def test_clean_title_strips_prefix_and_punctuation():
    assert _clean_title("标题：你好，世界！") == "你好世界"
    assert _clean_title("  「测试标题」  ") == "测试标题"


def _turns(n: int, size: int = 8000):
    return [(f"t{i}", [{"turn_id": f"t{i}", "role": "user", "content": "x" * size}]) for i in range(n)]


def test_expand_query_adds_synonyms():
    expanded = _expand_query("你叫什么名字")
    assert "称为" in expanded
    assert _expand_query("今天天气不错") == "今天天气不错"


def test_lexical_score_matches_with_expansion():
    # 原始查询和"称为"没有字符重叠，扩展后应该能匹配
    assert _lexical_score("你叫什么名字", "用户要求将助手称为阿超") == 0
    expanded = _expand_query("你叫什么名字")
    assert _lexical_score(expanded, "用户要求将助手称为阿超") > 0


def test_same_slot_detects_value_change():
    assert _same_slot("用户要求将 AI 助手称为阿超", "用户要求将 AI 助手称为小智")
    assert _same_slot("项目使用 Python 3.11", "项目使用 Python 3.12")


def test_same_slot_keeps_different_preferences():
    assert not _same_slot("用户喜欢猫", "用户喜欢狗")
    assert not _same_slot("用户偏好用中文回答", "用户偏好简洁回答")


def test_dedupe_same_slot_keeps_newest():
    items = [
        {"text": "用户要求将助手称为小智"},
        {"text": "用户要求将助手称为阿超"},
        {"text": "用户喜欢猫"},
    ]
    texts = [item["text"] for item in _dedupe_same_slot(items)]
    assert texts[0] == "用户要求将助手称为小智"
    assert "用户要求将助手称为阿超" not in texts
    assert "用户喜欢猫" in texts


def test_pack_items_dedups_and_respects_budget():
    items = [{"text": "A"}, {"text": "A"}, {"text": "B" * 5000}]
    assert _pack_items(items, max_tokens=10) == "- A"


def test_compose_memory_sections():
    text = _compose_memory("- 偏好", "- 事实")
    assert "## 长期记忆" in text
    assert "## 相关记忆" in text
    assert _compose_memory("", "") == ""


def test_keep_window_respects_token_budget():
    keep, used = _keep_window(_turns(40))
    # 每轮约 1000~2000 token；保留窗口 = BUDGET_HISTORY * KEEP_TOKEN_RATIO
    assert 1 <= len(keep) < 40
    assert used > 0
    # 最近一轮一定在
    assert "t39" in keep


def test_keep_window_always_keeps_newest_even_if_huge():
    keep, used = _keep_window(_turns(3, size=400_000))  # 单轮就超过整个保留预算
    assert "t2" in keep
    assert used > 0


def test_keep_window_zero_ratio_keeps_only_newest():
    keep, used = _keep_window(_turns(10), ratio=0.0)
    assert keep == {"t9"}
    assert used > 0


def test_stale_active_turns():
    grouped = _turns(3)
    now = 1_000_000.0
    for _, msgs in grouped:
        for m in msgs:
            m["ts"] = now - 60
    status = {"t0": "active", "t1": "completed", "t2": "active"}
    # 刚活跃过，不算卡死
    assert _stale_active_turns(grouped, status, now=now) == []
    # 两小时后：t0/t2 卡死；t1 已完成，不参与
    assert _stale_active_turns(grouped, status, now=now + 7200) == ["t0", "t2"]


def test_stale_active_ignores_missing_ts():
    grouped = [("t1", [{"turn_id": "t1", "role": "user", "content": "x"}])]
    assert _stale_active_turns(grouped, {"t1": "active"}, now=10**9) == []


def test_pick_candidates_stops_at_low_watermark():
    grouped = _turns(10)
    status = {tid: "completed" for tid, _ in grouped}
    tokens = sum(len(m["content"]) // 4 for _, msgs in grouped for m in msgs)
    picked, reclaimed = _pick_candidates(grouped, status, keep={"t9"}, tokens=tokens, low=tokens // 2)
    assert picked, "应该至少挑一轮"
    assert reclaimed > 0
    # 不碰保留窗口，也不挑未完成的
    assert all(tid != "t9" for tid, _ in picked)
    # 从最旧的开始
    assert picked[0][0] == "t0"


def test_pick_candidates_skips_unfinished():
    grouped = _turns(3)
    status = {"t0": "active", "t1": "completed", "t2": "completed"}
    picked, _ = _pick_candidates(grouped, status, keep=set(), tokens=10**9, low=0)
    assert [tid for tid, _ in picked] == ["t1", "t2"]


def test_pick_candidates_returns_everything_when_capacity_short():
    """容量不够时也要把能压的全挑出来，而不是空手而归。"""
    grouped = _turns(5)
    status = {"t0": "completed", "t1": "completed", "t2": "active",
              "t3": "active", "t4": "active"}
    tokens = sum(_turn_tokens(ms) for _, ms in grouped)
    picked, reclaimed = _pick_candidates(
        grouped, status, keep={"t4"}, tokens=tokens, low=1
    )
    assert [tid for tid, _ in picked] == ["t0", "t1"]
    assert reclaimed > 0


def test_chunks_split_by_turn_count():
    batches = _chunks(_turns(14, size=10))
    assert len(batches) == 3
    assert all(len(b) <= 6 for b in batches)
    assert sum(len(b) for b in batches) == 14


def test_parse_batch_maps_by_turn_id():
    text = '[{"turn_id":"t1","goal":"g","summary":"s"},{"turn_id":"zzz","goal":"x"}]'
    out = _parse_batch(text, ["t1", "t2"])
    assert list(out) == ["t1"]
    assert out["t1"]["goal"] == "g"


def test_parse_batch_handles_code_fence():
    text = '```json\n[{"turn_id":"t2","summary":"s"}]\n```'
    assert "t2" in _parse_batch(text, ["t2"])
