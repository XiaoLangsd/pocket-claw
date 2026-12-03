# Pocket-Claw

基于四层记忆架构的流式对话服务：FastAPI + Redis + PostgreSQL + 本地证据文件。

## 目录结构

```
apps/
  api/                  进程入口（FastAPI）
    main.py             create_app / lifespan / 路由装配
    deps.py             鉴权、会话归属校验
    routers/            chat（SSE）、conversations、health

packages/
  common/               配置、日志、Redis 客户端（最底层）
  storage/              SQLAlchemy models / engine / session
  chat/                 会话域：turn 编排、SSE、异步落库
  memory/               四层记忆：L0-L3、压缩、上下文装配
  rag/                  检索域：embeddings、ingest（含 Chroma 写入）

data/                   运行时数据（已 gitignore）：chroma/ 向量库、uploads/ 上传文件
tests/                  不依赖外部服务的结构测试与纯函数测试
```

## 依赖规则

只能向下依赖，违反会被 `import-linter` 拦下：

```
apps  →  chat / memory / rag  →  storage  →  common
```

- `common` 不依赖任何业务包
- `storage` 不依赖 chat / memory / rag
- `memory` 不知道 `chat` 存在
- `rag` 不依赖 chat / memory

## 本地运行

```bash
# 0. 建虚拟环境（只做一次）
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Windows PowerShell
# source .venv/bin/activate       # macOS / Linux

# 1. 依赖
pip install -e ".[dev]"

# 2. 配置：复制 .env.example 为 .env，填 LLM / Embedding / PG / Redis

# 3. 启动
python -m uvicorn apps.api.main:app --reload --port 8010
```

> **Windows 注意**：项目依赖装在 `.venv`，不在全局 Python 里。
> 没激活环境时直接 `python xxx.py` 会报 `ModuleNotFoundError`。
> 不想激活就显式用解释器：`.venv\Scripts\python -m uvicorn ...`。

### 本地依赖（可选）

没有现成的 PostgreSQL / Redis 时，用 Docker 起：

```bash
docker compose up -d      # 启动 postgres:16 + redis:7
docker compose ps         # 看状态
docker compose down       # 停止（数据留在 volume）
```

默认 `postgres/chao123`、库 `postgres`、端口 `5432` / `6379`，与 `.env.example` 一致；
可用 `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` 覆盖。

**端口冲突**：本机已有服务占用 5432 / 6379 时，改 compose 里的宿主端口（如 `15432:5432`），
并同步修改 `.env` 的 `DATABASE_URL`。

Redis 开了 `appendonly yes`——L0 工作记忆和 Stream 事件都在里面，重启不该丢。

启动时会自动建表，并拉起后台的 DB Drainer（把 Redis Stream 里的事件异步落库）。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| POST | `/api/v1/conversations` | 新建会话 |
| GET | `/api/v1/conversations` | 会话列表 |
| GET | `/api/v1/conversations/{id}/messages` | 消息分页（`before_seq` 游标） |
| DELETE | `/api/v1/conversations/{id}` | 删除整个会话（L0/L1/L3 + DB，保留 L2） |
| POST | `/api/v1/chat/stream` | 流式对话（SSE） |

鉴权目前是 mock：`Authorization: Bearer mock_token_123` → `user_id=123`。

## 校验

```bash
pytest          # 结构 + 纯函数
ruff check .    # lint
lint-imports    # 模块边界
```
