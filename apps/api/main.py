"""应用入口：装配 FastAPI、生命周期与路由。"""
import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_openai import ChatOpenAI

from apps.api.routers.chat import router as chat_router
from apps.api.routers.conversations import router as conversations_router
from apps.api.routers.health import router as health_router
from apps.api.routers.memories import router as memories_router
from packages.chat.drainer import start_drainer
from packages.chat.idle import run_idle_sweeper
from packages.chat.stream import ChatStreamService
from packages.common.config import settings
from packages.common.logger import setup_logging
from packages.storage.db import engine
from packages.storage.models import Base

setup_logging()
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "你是一个专业、高效的AI助手。请根据提供的上下文准确回答用户问题。"
    "用户提问时先直接回答；只有真正需要跨会话保留的偏好或设定才调用 remember 工具。"
    "上下文中的「长期记忆」是你必须遵守的事实（例如用户给你起的名字、用户的偏好），不得与之矛盾。"
)


def build_llm() -> ChatOpenAI:
    """构建 LLM 实例（兼容 OpenAI 协议的接口）。

    - thinking 默认关闭：聊天场景不需要每轮思考，关掉后首字更快、temperature 才生效
    - max_tokens 显式传入，避免长回答被 API 默认值截断
    """
    return ChatOpenAI(
        model=settings.llm.model,
        api_key=settings.llm.api_key,
        base_url=settings.llm.base_url,
        streaming=True,
        max_retries=2,
        temperature=settings.llm.temperature,
        max_tokens=settings.llm.max_tokens,
        extra_body={"thinking": {"type": "disabled"}},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动：建表 + 拉起异步落库协程；关闭：优雅停止。"""
    logger.info("应用正在启动...")
    logger.info("正在检查并创建数据库表...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("数据库表检查/创建完毕")

    drainer_task = asyncio.create_task(start_drainer())
    app.state.chat_stream_service = ChatStreamService(
        llm=build_llm(),
        system_prompt=SYSTEM_PROMPT,
    )
    idle_task = asyncio.create_task(
        run_idle_sweeper(app.state.chat_stream_service.llm)
    )
    logger.info("应用启动完成，服务就绪。")
    yield

    logger.info("应用正在关闭，准备清理后台任务...")
    idle_task.cancel()
    drainer_task.cancel()
    for task, name in ((idle_task, "空闲压缩扫描"), (drainer_task, "DB Drainer")):
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"停止 {name} 时发生异常: {e}")
        else:
            logger.info(f"{name} 已安全停止。")


app = FastAPI(
    title="Pocket-Claw Chat API",
    description="基于四层记忆架构的流式对话与管理系统",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境建议改为具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/api/v1", tags=["Chat"])
app.include_router(conversations_router, prefix="/api/v1", tags=["Conversations"])
app.include_router(memories_router, prefix="/api/v1", tags=["Memories"])
app.include_router(health_router, tags=["Health"])

