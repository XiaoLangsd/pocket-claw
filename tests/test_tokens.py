"""token 计数：预算/水位共用同一个口径，中文不能被严重低估。"""
from packages.memory.tokens import count_tokens


def test_empty_is_zero():
    assert count_tokens("") == 0


def test_chinese_not_underestimated():
    # 40 个汉字，字符估算会算成 14；tiktoken 应该接近 40~55
    assert count_tokens("你好世界" * 10) >= 35


def test_english_reasonable():
    # 120 个英文字符大约 20~40 token
    n = count_tokens("hello world " * 10)
    assert 10 <= n <= 45


def test_longer_text_has_more_tokens():
    assert count_tokens("hello") < count_tokens("hello world " * 10)
