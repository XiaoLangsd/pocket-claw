"""Drainer 的解析逻辑：坏数据必须在进库前被识别出来。"""
import pytest

from packages.chat.drainer import _decode, _parse


def test_decode_bytes_keys_and_values():
    raw = {b"event_id": b"e1", b"seq": b"1"}
    assert _decode(raw) == {"event_id": "e1", "seq": "1"}


def test_decode_str_passthrough():
    raw = {"event_id": "e1"}
    assert _decode(raw) is raw


def test_parse_ok():
    rec = _parse({
        "event_id": "e1", "conversation_id": "c1", "seq": "3",
        "role": "user", "content": "hi",
    })
    assert rec == {
        "event_id": "e1", "conversation_id": "c1", "seq": 3,
        "role": "user", "content": "hi",
    }


def test_parse_ignores_extra_fields():
    rec = _parse({
        "event_id": "e1", "conversation_id": "c1", "seq": "3",
        "role": "user", "content": "hi", "token_count": "2",
    })
    assert "token_count" not in rec


def test_parse_missing_field():
    with pytest.raises(ValueError, match="缺少字段"):
        _parse({"event_id": "e1"})


def test_parse_bad_seq():
    with pytest.raises(ValueError):
        _parse({
            "event_id": "e1", "conversation_id": "c1", "seq": "abc",
            "role": "user", "content": "hi",
        })
