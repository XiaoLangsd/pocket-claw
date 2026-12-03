import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# 1. 定义寻根函数 (加上 lru_cache 缓存结果，提高性能)
@lru_cache(maxsize=1)
def get_project_root() -> Path:
    current_dir = Path(__file__).resolve().parent
    for parent in [current_dir, *current_dir.parents]:
        # 找标志性文件，存在说明就是根目录
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return current_dir

BASE_DIR = get_project_root()
ENV_FILE = BASE_DIR / ".env"

class LLMSettings(BaseSettings):
    """大语言模型配置 (DeepSeek)"""
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    temperature: float = 0.7
    max_tokens: int = 16384

    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        env_file = str(ENV_FILE),
        env_file_encoding = "utf-8",
        extra="ignore",
    )

class EmbeddingSettings(BaseSettings):
    """嵌入向量模型配置 (千问)"""
    api_key: str
    # 必须由 .env 提供：共享域名或业务空间专属域名都可以，不在代码里写默认值，
    # 避免"代码默认值和实际部署不一致"的误会
    base_url: str
    model: str = "text-embedding-v4"
    dimension: int = 1024

    model_config = SettingsConfigDict(
        env_prefix="EMBEDDING_",
        env_file = str(ENV_FILE),
        env_file_encoding = "utf-8",
        extra="ignore",
    )

class Settings(BaseSettings):
    """应用总配置"""
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)

    # 数据库
    database_url: str = "postgresql+asyncpg://postgres:chao123@localhost:5432/postgres"
    redis_url: str = "redis://127.0.0.1:6379"

    # 向量数据库（绝对路径，避免从不同工作目录启动时落到别处）
    chroma_path: str = str(BASE_DIR / "data" / "chroma")
    chunk_size: int = 500
    chunk_overlap: int = 50
    retrieval_k: int = 4

    # 文件上传
    upload_dir: str = str(BASE_DIR / "data" / "uploads")
    max_file_size: int = 10 * 1024 * 1024

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

settings = Settings()


def _absolute(path_str: str) -> str:
    """把配置里的相对路径按项目根解析，避免跟着启动目录到处跑。"""
    path = Path(path_str)
    return str(path if path.is_absolute() else (BASE_DIR / path))


# .env 里可能写的是相对路径，这里统一转成绝对路径
settings.chroma_path = _absolute(settings.chroma_path)
settings.upload_dir = _absolute(settings.upload_dir)

# tiktoken 的 BPE 缓存：尽早指到项目内的绝对路径。
# 不指定的话它会用 tempfile.gettempdir()，某些环境里那就是当前工作目录，
# 于是 data-gym-cache 会莫名其妙出现在 apps/api 或项目根下。
TIKTOKEN_CACHE_DIR = BASE_DIR / "data" / "tiktoken"
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(TIKTOKEN_CACHE_DIR))

# 启动时确保目录存在
for _path in (settings.upload_dir, settings.chroma_path, TIKTOKEN_CACHE_DIR):
    Path(_path).mkdir(parents=True, exist_ok=True)