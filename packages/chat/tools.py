"""模型可调用的工具。

目前只有 `remember`：模型判断需要长期记住时调用，执行结果会喂回模型，
让它继续正常回复（不会只回一句"已记住"）。
"""

import json
import logging

from packages.memory import l2_semantic as l2
from packages.storage.queries import conversation_owner

logger = logging.getLogger(__name__)

REMEMBER_TOOL = {
    "type": "function",
    "function": {
        "name": "remember",
        "description": (
            "把用户长期稳定的事实、偏好、约束写入长期记忆。"
            "只在以下情况调用：用户明确要求记住某事；用户给你起名字或改称呼；"
            "用户声明跨会话长期有效的偏好或纠正你的行为。"
            "不要记录：用户对项目的描述、目标、计划、需求清单、一次性任务、"
            "临时状态、寒暄、关于当前对话本身的评论。"
            "用户提问时先回答问题，不要用调用工具代替回答。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "一句第三人称陈述，不超过 60 字"},
                "kind": {
                    "type": "string",
                    "enum": ["preference", "fact", "correction"],
                    "description": "记忆类型：偏好 / 事实 / 纠正",
                },
            },
            "required": ["text"],
        },
    },
}


async def remember(session_id: str, text: str, kind: str = "fact") -> int:
    """写一条长期记忆，返回写入条数（会话没有归属用户时返回 0）。"""
    owner = await conversation_owner(session_id)
    if not owner:
        logger.warning("[%s] 记忆写入失败：会话没有归属用户", session_id)
        return 0
    mem_id = await l2.add_memory(owner, text, {"kind": kind})
    return 1 if mem_id else 0


def parse_tool_args(raw: str) -> dict:
    """解析工具参数；坏 JSON 返回空 dict，不抛。"""
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}
