"""统一的 token 计数。

预算和水位共用这一个口径：写入 L0 时算一次、存进消息，之后所有地方只做整数求和。
用 tiktoken 的 cl100k_base 近似（不是 DeepSeek 官方分词器，中文误差约 10~20%，
对"别超窗口"这个用途够用）；tiktoken 缺失时退回字符估算。
"""

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from packages.common.config import BASE_DIR

logger = logging.getLogger(__name__)

# tiktoken 的 BPE 缓存目录：优先用 common.config 里设置好的绝对路径
_CACHE_DIR = Path(os.environ.get("TIKTOKEN_CACHE_DIR") or (BASE_DIR / "data" / "tiktoken"))


@lru_cache(maxsize=1)
def _encoder() -> Any | None:
    try:
        import tiktoken

        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(_CACHE_DIR))
        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # pragma: no cover - 依赖缺失时的兜底
        logger.warning("tiktoken 不可用，回退到字符估算")
        return None


def count_tokens(text: str) -> int:
    """一段文本的 token 数（近似）。空文本返回 0。"""
    if not text:
        return 0
    encoder = _encoder()
    if encoder is None:
        return len(text) // 4 + 1
    return len(encoder.encode_ordinary(text))
