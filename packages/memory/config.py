"""四层记忆配置（集中管理，便于调参）。

token 预算的依据：deepseek-flash 上下文 1M、最大输出 384K
（https://api-docs.deepseek.com/quick_start/pricing）。
1M 全填满成本很高，这里按 128k 取一个"够用且便宜"的总预算，
需要更大时改 MAX_TOTAL_TOKENS 一处即可。
"""

from packages.common.config import BASE_DIR

# ============ 预算（单位：token） ============
MAX_TOTAL_TOKENS = 128_000  # 单次请求上限（prompt + 输出）
BUDGET_HISTORY = 96_000  # L0 工作记忆预算（真正限制喂进去的原文）
BUDGET_L1 = 2_000  # L1 摘要预算（按 token 截断，不再按条数）
BUDGET_PROFILE = 800  # 档案型记忆（偏好/纠正/显式）每次必带的预算
BUDGET_EPISODIC = 700  # 情节型记忆（fact）检索注入的预算
BUDGET_OUTPUT = 16_000  # 给模型回答预留，必须从总预算里扣掉

# ============ 压缩策略 ============
# 触发水位：L0 超过 BUDGET_HISTORY * WATERLINE 开始压缩
WATERLINE = 0.8
# 停止水位：压到这个比例以下就收手，留出缓冲避免每个请求都触发
LOW_WATERLINE = 0.4
# 保留窗口按 token 算：从最新一轮往前累计到这个比例
KEEP_TOKEN_RATIO = 0.25
# 批量摘要：每批最多几轮 / 多少 token / 同时几批
SUMMARY_BATCH_TURNS = 6
SUMMARY_BATCH_TOKENS = 15_000
SUMMARY_CONCURRENCY = 2
# 压缩锁的 TTL（秒），防止并发重复压缩
COMPRESS_LOCK_TTL = 120
# LLM 批量失败后的冷却（秒）：冷却期内不再尝试压缩
COMPRESS_COOLDOWN_TTL = 60
# 超过这个时长仍处于 active 的轮次视为"卡死"，允许被压缩
STALE_TURN_SECONDS = 30 * 60

# 三个水位必须严格有序，否则压缩永远到不了低水位（keep 会吃掉全部可回收空间）
if not (KEEP_TOKEN_RATIO < LOW_WATERLINE < WATERLINE):
    raise ValueError(
        f"压缩水位配置非法：需要 KEEP < LOW < HIGH，"
        f"实际 {KEEP_TOKEN_RATIO} / {LOW_WATERLINE} / {WATERLINE}"
    )

# ============ L0 工作记忆 ============
L0_KEY_PREFIX = "chat:l0:turns:"
L0_STATUS_PREFIX = "chat:l0:status:"
L0_TTL = 24 * 3600

# 活跃会话表：ZSET，score = 最后活跃时间，供"空闲压缩"扫描
ACTIVE_SESSIONS_KEY = "chat:sessions:active"
IDLE_COMPRESS_SECONDS = 30 * 60  # 超过这么久没动静 → 判定会话结束
IDLE_SWEEP_INTERVAL = 5 * 60  # 后台扫描间隔

# ============ L1 情节记忆 ============
L1_KEY_PREFIX = "chat:l1:tasks:"
L1_TTL = 7 * 24 * 3600

# ============ L2 语义记忆（Chroma 持久化） ============
L2_ENABLE = True  # 语义记忆开关（关闭后不召回、不写入）
L2_COLLECTION_PREFIX = "l2_"
L2_TOP_K = 3
L2_MIN_SCORE = 0.6  # 余弦相似度门限（Chroma 返回的是距离 = 1 - 相似度）
L2_MAX_CHARS = 2000  # 单条记忆的最大字符数
ADAPTIVE_INJECT_ALL = 30  # 记忆总数不超过这个值时全量注入，省掉检索

# ============ L3 证据层 ============
EVIDENCE_ROOT = str(BASE_DIR / "data" / "evidence")
