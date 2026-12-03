"""L1 摘要渲染：按 token 预算截断，而不是按条数。"""
from packages.memory.l1_episodic import render_for_context
from packages.memory.tokens import count_tokens


def _records(n: int, summary_len: int):
    return [
        {
            "task_id": f"task{i:04d}",
            "goal": "目标",
            "status": "archived",
            "summary": "摘" * summary_len,
            "ref": f"refs/s/turn-{i}.md",
        }
        for i in range(n)
    ]


def test_empty_records():
    assert render_for_context([]) == ""


def test_respects_token_budget():
    text = render_for_context(_records(30, 100), max_tokens=300)
    assert text
    assert count_tokens(text) <= 300


def test_keeps_newest_records():
    # 记录按时间倒序传入，截断应该从最新（第一条）开始保留
    text = render_for_context(_records(30, 100), max_tokens=350)
    assert text
    assert "task0000" in text.splitlines()[0]


def test_small_budget_can_return_empty():
    assert render_for_context(_records(3, 500), max_tokens=10) == ""
