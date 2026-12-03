from langchain_openai import OpenAIEmbeddings

from packages.common.config import settings


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        api_key=settings.embedding.api_key,
        base_url=settings.embedding.base_url,
        model=settings.embedding.model,
        dimensions=settings.embedding.dimension,
        # DashScope 兼容接口只收字符串，不收 tiktoken 切好的 token 数组
        check_embedding_ctx_length=False,
    )