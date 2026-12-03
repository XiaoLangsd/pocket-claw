import asyncio
import json
import logging
import time

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from packages.chat.service import build_context, generate_and_update_title, save_message_publish
from packages.chat.tools import REMEMBER_TOOL, parse_tool_args, remember
from packages.memory import l0_working
from packages.memory import l2_semantic as l2
from packages.memory.compressor import maybe_compress
from packages.storage.queries import conversation_owner

logger = logging.getLogger(__name__)

# 一次对话里最多允许几轮"工具调用 → 再生成"，防止模型反复调用
MAX_TOOL_ROUNDS = 2

# 全局集合，防止后台任务被 GC 垃圾回收
_BACKGROUND_TASKS: set[asyncio.Task] = set()


def _safe_task(coro):
    """包装 create_task，防止任务中途被销毁并记录异常"""
    task = asyncio.create_task(coro)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task


class ChatStreamService:
    def __init__(self, llm, system_prompt: str):
        self.llm = llm
        self.system_prompt = system_prompt
        # 只有对话需要工具；压缩/标题生成用不带工具的 self.llm
        self._tool_llm = llm.bind_tools([REMEMBER_TOOL]) if hasattr(llm, "bind_tools") else llm

    async def stream_chat(self, session_id: str, user_text: str, extra_system: str = None):
        start_time = time.time()
        finish_reason = "stop"
        generated = []

        # 1. 落用户消息 (极速写 Redis + Stream)
        turn_id = await save_message_publish(session_id, "user", user_text)

        # 2. 先发 start，让前端立刻知道请求已受理
        yield _sse({"type": "start"})

        try:
            # 3. 构建上下文
            ctx = await build_context(session_id, user_text, self.llm)

            # 4. 组装 prompt
            sys_text = self.system_prompt + (f"\n\n{extra_system}" if extra_system else "")
            if ctx["context"]:
                sys_text += "\n\n" + ctx["context"]

            messages = [SystemMessage(content=sys_text)]
            messages.extend(ctx["history"])
            # 注意：这里千万不要再 append(user_text) 了，因为 save_message_publish
            # 已经把 user_text 写进 Redis，build_context 拉取历史时已经包含了！

            # 5. 流式生成：每个 chunk 立刻下发，不攒整轮。
            #    模型调工具就执行，再把结果喂回去继续生成。
            rounds = 0
            while True:
                llm_stream = self._tool_llm.astream(messages)
                pending: dict[int, dict] = {}
                round_text: list[str] = []

                while True:
                    try:
                        # 设置 15 秒超时，防止网关或长思考断连
                        chunk = await asyncio.wait_for(llm_stream.__anext__(), timeout=15.0)
                    except StopAsyncIteration:
                        break
                    except TimeoutError:
                        # 发送心跳注释帧，SSE 标准中 : 开头的行是注释
                        yield ": ping\n\n"
                        continue

                    content = getattr(chunk, "content", "")
                    if content:
                        round_text.append(content)
                        generated.append(content)
                        yield _sse({"type": "delta", "content": content})

                    # 工具调用是分片到达的：按 index 累积 id / name / args
                    for call in getattr(chunk, "tool_call_chunks", None) or []:
                        index = call.get("index", 0)
                        slot = pending.setdefault(index, {"id": "", "name": "", "args": ""})
                        if call.get("id"):
                            slot["id"] = call["id"]
                        if call.get("name"):
                            slot["name"] = call["name"]
                        if call.get("args"):
                            slot["args"] += call["args"]

                if pending and rounds < MAX_TOOL_ROUNDS:
                    rounds += 1
                    ai_message, tool_messages = await self._run_tools(
                        session_id, pending, pre_text="".join(round_text)
                    )
                    messages.append(ai_message)
                    messages.extend(tool_messages)
                    continue

                break

            # 6. 正常结束：落助手消息
            full_text = "".join(generated)
            if full_text:
                await save_message_publish(session_id, "assistant", full_text, turn_id)
                await l0_working.finish_turn(session_id, turn_id)
                _safe_task(self._post_turn_jobs(session_id, user_text, full_text))

        except asyncio.CancelledError:
            logger.info(f"[{session_id}] 用户主动断开，停止生成")
            finish_reason = "cancelled"
            # 中断时也尽量保存已生成的部分
            if generated:
                await save_message_publish(session_id, "assistant", "".join(generated), turn_id)
                await l0_working.finish_turn(session_id, turn_id)
            # 不要 raise，否则后面的 done 发不出去，直接 pass 往下走即可

        except Exception as e:
            logger.error(f"[{session_id}] 生成异常: {e}", exc_info=True)
            finish_reason = "error"
            yield _sse({"type": "error", "message": str(e)})

        # 7. 【必须在这里】跳出 try/except 后，无论成功、异常还是取消，统一发送 done
        #    memory_total 让前端不用再单独请求一次记忆列表来更新角标
        memory_total = 0
        try:
            owner = await conversation_owner(session_id)
            if owner:
                memory_total = await l2.count_memories(owner)
        except Exception as e:
            logger.warning("[%s] 读取记忆总数失败: %s", session_id, e)

        elapsed_ms = int((time.time() - start_time) * 1000)
        yield _sse({
            "type": "done",
            "finish_reason": finish_reason,
            "elapsed_ms": elapsed_ms,
            "memory_total": memory_total,
        })


    async def _run_tools(
        self, session_id: str, pending: dict[int, dict], pre_text: str = ""
    ) -> tuple[AIMessage, list[ToolMessage]]:
        """执行模型调用的工具，返回 (带 tool_calls 的 AIMessage, 工具结果消息)。"""
        tool_calls: list[dict] = []
        tool_messages: list[ToolMessage] = []

        for index, slot in sorted(pending.items()):
            name = slot.get("name") or "unknown"
            call_id = slot.get("id") or f"call_{index}"
            args = parse_tool_args(slot.get("args", ""))
            text = str(args.get("text") or "").strip()

            if name != "remember":
                content = f"未知工具 {name}，没有执行。"
            elif not text:
                content = "参数缺失，没有写入记忆。"
            else:
                written = await remember(session_id, text, str(args.get("kind") or "fact"))
                content = (
                    "已写入长期记忆（用户已看到确认，直接继续回答，不要重复刚说过的话）。"
                    if written
                    else "记忆写入失败。"
                )

            tool_calls.append({"name": name, "args": args, "id": call_id})
            tool_messages.append(ToolMessage(content=content, tool_call_id=call_id))

        return AIMessage(content=pre_text, tool_calls=tool_calls), tool_messages

    async def _post_turn_jobs(self, session_id, user_text, ai_text):
        """一轮结束后要做的后台杂活：压缩优先，标题其次。

        顺序不能反：压缩是记忆系统的关键路径，不能被标题生成挡在后面。
        """
        try:
            await maybe_compress(session_id, llm=self.llm)
        except Exception as e:
            logger.warning(f"[{session_id}] 压缩失败: {e}")
        try:
            await generate_and_update_title(session_id, user_text, ai_text, self.llm)
        except Exception as e:
            logger.warning(f"[{session_id}] 自动生成标题失败: {e}")


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
