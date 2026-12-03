"""L2 用的嵌入函数（OpenAI 兼容接口，默认 DashScope text-embedding-v4）。"""

import asyncio
from functools import lru_cache

from langchain_openai import OpenAIEmbeddings

from packages.common.config import settings

# 单次 embedding 的超时（秒）。超时由上层降级为"跳过 L2"，不阻塞主流程。
EMBED_TIMEOUT_SECONDS = 10.0


@lru_cache(maxsize=1)
def _client() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        api_key=settings.embedding.api_key,
        base_url=settings.embedding.base_url,
        model=settings.embedding.model,
        dimensions=settings.embedding.dimension,
        # DashScope 兼容接口只收字符串，不收 tiktoken 切好的 token 数组
        check_embedding_ctx_length=False,
    )


async def embed_text(text: str) -> list[float]:
    """把一段文本转成向量。

    - 空白文本直接拒绝，不浪费一次请求
    - 带超时保护，避免慢请求把压缩流程挂住
    - 失败由调用方降级处理（L2 是增强项，不是关键路径）

    Raises:
        ValueError: 文本为空白。
        TimeoutError: 超过 EMBED_TIMEOUT_SECONDS。
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("embed_text: 文本为空")
    return await asyncio.wait_for(_client().aembed_query(text), timeout=EMBED_TIMEOUT_SECONDS)
