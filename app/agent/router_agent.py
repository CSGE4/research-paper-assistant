"""
把模型链路串在一起，初始化意图识别模型，检索智能体，闲聊模型
    _latest_question：取出这一轮的问题
    _history：读取会话记忆，没有id就没有记忆
    _chat_messages：返回系统提示词，过滤后的记忆和问题
    _save_chat：追加记忆。因为闲聊和意图识别不由checkpoint管理，需要自己追加记忆
    invoke：阻塞式调用函数
    stream:流式调用函数
"""
"""意图路由层：闲聊直接回答，需要检索的问题交给原检索 Agent。

调用方式与原来的 main_agent 保持一致：
- invoke(...)：同步返回答案；
- stream(..., stream_mode="messages")：流式返回 (消息块, 元数据)。

闲聊分支不挂任何检索工具。后续优质回答 JSON 可以在 _chat_messages 之前
增加快速匹配通道，命中后直接返回，不再调用闲聊模型。
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from app.agent.intent_agent import IntentClassifier
from app.agent.memory import get_clean_history
from app.core.raglogging import log
from app.core.settings import setting
from app.rag.permission import (
    DEFAULT_USER_LEVEL,
    PERMISSION_BLOCK_NOTICE,
    normalize_user_level,
)


CHAT_SYSTEM_PROMPT = """你是科研文献助手里的闲聊对话模块。
只处理问候、感谢、告别、情绪交流等普通闲聊，用中文自然、简洁地回应。
不要编造文献内容、检索来源或页码，不要声称自己查阅过资料。
如果用户实际需要的是文献或事实答案，说明需要进入检索流程，不要用常识代替检索。"""


class RoutedAgent:
    """把意图识别、闲聊直答和原检索 Agent 组合成同一个对外入口。"""

    def __init__(
        self,
        retrieval_agent,
        chat_model: BaseChatModel,
        intent_classifier: IntentClassifier,
        output_checker=None,
    ):
        self._retrieval_agent = retrieval_agent
        self._chat_model = chat_model
        self._intent_classifier = intent_classifier
        # 输出权限校验器：(answer, user_level) -> (ok, reason)。
        # 不传时默认走检索门面的 vctor.check_output()；离线测试可以注入桩，避免打开向量库。
        self._output_checker = output_checker

    @staticmethod
    def _latest_question(inputs) -> str:
        """从与 LangGraph 相同的输入结构中取出本轮最新问题。"""
        messages = inputs.get("messages") or []
        if not messages:
            raise ValueError("输入中至少需要一条用户消息")
        content = getattr(messages[-1], "content", messages[-1])
        if not isinstance(content, str):
            content = str(content)
        question = content.strip()
        if not question:
            raise ValueError("用户问题不能为空")
        return question

    def _history(self, inputs, config) -> list[BaseMessage]:
        """读取本轮之前的会话记忆，清洗 + 截断后，意图识别和闲聊回答共用。

        统一记忆策略：从检查点读原始消息，交给 memory.get_clean_history()
        做两件事——过滤工具消息/中间推理轮、按 token 上限截断。这样闲聊和
        意图识别两个模型拿到的是同一份「干净历史」，裁剪规则只有 memory 一处。

        注意：这里的「干净历史」只供闲聊和意图识别使用；检索 Agent 不经过
        本方法，它由 LangGraph 的 checkpointer 自己管理完整消息（含 ToolMessage），
        因为检索需要工具消息来维持「调了哪个工具、结果是什么」的状态。
        """
        messages = list(inputs.get("messages") or [])
        previous_input = messages[:-1]
        configurable = (config or {}).get("configurable", {})
        if not configurable.get("thread_id"):
            # 没有 thread_id 就没有持久记忆，只能使用本次输入里显式携带的历史。
            raw_history = previous_input
        else:
            state = self._retrieval_agent.get_state(config)
            raw_history = list(state.values.get("messages") or [])
            if not raw_history:
                # 第一次使用某个 thread_id 时检查点为空，退回输入中显式提供的历史。
                raw_history = previous_input

        # 统一清洗 + 截断：过滤工具消息，按 settings 里的 token 上限保留最近历史。
        return get_clean_history(
            raw_history,
            max_tokens=setting.memory.max_tokens,
        )

    def _chat_messages(self, history, question_message):
        """闲聊模型只看到闲聊提示和对话，不会看到检索工具或文献提示词。"""
        return [
            SystemMessage(content=CHAT_SYSTEM_PROMPT),
            *history,
            question_message,
        ]

    def _save_chat(self, config, question_message, answer_message):
        """把闲聊问答追加到原来的会话记忆；无 thread_id 时仅返回、不落库。"""
        configurable = (config or {}).get("configurable", {})
        if not configurable.get("thread_id"):
            return
        self._retrieval_agent.update_state(
            config,
            {"messages": [question_message, answer_message]},
        )

    @staticmethod
    def _as_ai_message(message) -> AIMessage:
        """兼容真实模型和测试假模型的返回值，统一成最终 AIMessage。"""
        if isinstance(message, AIMessage):
            return message
        content = getattr(message, "content", message)
        if not isinstance(content, (str, list)):
            content = str(content)
        return AIMessage(content=content)

    # ── 权限：用户等级读取 + 输出校验（整条链路的最后一道门）────────────────
    @staticmethod
    def _user_level(context) -> str:
        """从 context 取提问者访问等级，不传按 public（最小权限）。"""
        return normalize_user_level((context or {}).get("user_level") or DEFAULT_USER_LEVEL)

    @staticmethod
    def _content_text(content) -> str:
        if isinstance(content, str):
            return content
        return str(content or "")

    @staticmethod
    def _is_answer_chunk(chunk, meta) -> bool:
        """只把模型最终正文计入答案：跳过工具节点和带 tool_call_chunks 的过渡语。"""
        if (meta or {}).get("langgraph_node") != "model":
            return False
        if getattr(chunk, "tool_call_chunks", None):
            return False
        return True

    def _check_output(self, answer, user_level):
        """对模型输出做权限校验，返回 (ok, reason)。

        校验器抛异常时保守拦截（fail closed），不放行未经校验的输出。
        """
        if not answer:
            return True, ""
        checker = self._output_checker
        try:
            if checker is None:
                from app.rag.vctor import default_vctor
                checker = default_vctor().check_output
            ok, reason = checker(str(answer), user_level)
            return bool(ok), str(reason or "")
        except Exception as e:
            log.warning("permission.check_failed", user_level=user_level,
                        error="%s: %s" % (type(e).__name__, e))
            return False, "checker_error"

    def _gate_result(self, result, user_level):
        """invoke 出口的输出校验：违规时把最后一条消息替换为统一拦截文案。"""
        if not isinstance(result, dict):
            return result
        messages = list(result.get("messages") or [])
        if not messages:
            return result
        ok, _ = self._check_output(self._content_text(getattr(messages[-1], "content", "")), user_level)
        if ok:
            return result
        gated = dict(result)
        gated["messages"] = [*messages[:-1], AIMessage(content=PERMISSION_BLOCK_NOTICE)]
        return gated

    def _blocked_chunk(self, route):
        """流式出口被拦截时下发的唯一一块（与 model 节点协议一致）。"""
        return AIMessageChunk(content=PERMISSION_BLOCK_NOTICE), {
            "langgraph_node": "model",
            "route": route,
        }

    def invoke(self, inputs, config=None, context=None, **kwargs):
        """同步路由：chat 直接回答；retrieval 原样交给检索 Agent。

        两条分支的回答在返回前都要过输出权限校验：违规时替换为统一拦截文案
        （chat 分支把拦截后的文案写回记忆）。
        """
        question = self._latest_question(inputs)
        history = self._history(inputs, config)
        intent = self._intent_classifier.classify(question, history=history)
        user_level = self._user_level(context)

        if intent.needs_retrieval:
            # 输入、会话 id、联网开关及其他参数全部保持不变。
            result = self._retrieval_agent.invoke(
                inputs,
                config=config,
                context=context,
                **kwargs,
            )
            return self._gate_result(result, user_level)

        question_message = HumanMessage(content=question)
        raw_answer = self._chat_model.invoke(
            self._chat_messages(history, question_message)
        )
        answer_message = self._as_ai_message(raw_answer)
        ok, _ = self._check_output(self._content_text(answer_message.content), user_level)
        if not ok:
            answer_message = AIMessage(content=PERMISSION_BLOCK_NOTICE)
        self._save_chat(config, question_message, answer_message)
        return {"messages": [*history, question_message, answer_message]}

    def stream(self, inputs, config=None, context=None, stream_mode="messages", **kwargs):
        """流式路由，闲聊消息块沿用 model 节点名，兼容现有页面和 SSE。

        输出权限校验采用「先缓冲、校验通过再放行」：整段回答攒齐后过闸门，
        违规时只下发拦截文案，原始内容一块都不往外吐。代价是回答不再逐字出现。
        """
        question = self._latest_question(inputs)
        history = self._history(inputs, config)
        intent = self._intent_classifier.classify(question, history=history)
        user_level = self._user_level(context)

        if intent.needs_retrieval:
            buffered = []
            answer = ""
            for chunk, meta in self._retrieval_agent.stream(
                inputs,
                config=config,
                context=context,
                stream_mode=stream_mode,
                **kwargs,
            ):
                buffered.append((chunk, meta))
                if self._is_answer_chunk(chunk, meta):
                    answer += self._content_text(getattr(chunk, "content", ""))
            ok, _ = self._check_output(answer, user_level)
            if ok:
                yield from buffered
            else:
                # 工具节点的消息不是模型正文（检索结果已按权限过滤），保留它们让页面的
                # 检索计数与状态提示正常；模型正文一块都不下发，只给统一拦截文案。
                for chunk, meta in buffered:
                    if not self._is_answer_chunk(chunk, meta):
                        yield chunk, meta
                yield self._blocked_chunk("retrieval")
            return

        if stream_mode != "messages":
            raise ValueError("闲聊分支目前只支持 stream_mode='messages'")

        question_message = HumanMessage(content=question)
        final_chunk = None
        events = []
        for chunk in self._chat_model.stream(
            self._chat_messages(history, question_message)
        ):
            if not isinstance(chunk, AIMessageChunk):
                content = getattr(chunk, "content", chunk)
                if not isinstance(content, (str, list)):
                    content = str(content)
                chunk = AIMessageChunk(content=content)
            final_chunk = chunk if final_chunk is None else final_chunk + chunk
            # 页面和 FastAPI 原来只接收 model 节点的正文，这里保持同一协议。
            events.append((chunk, {"langgraph_node": "model", "route": "chat"}))

        if final_chunk is None:
            raise RuntimeError("闲聊模型没有返回内容")

        ok, _ = self._check_output(self._content_text(final_chunk.content), user_level)
        if ok:
            yield from events
            answer_message = AIMessage(content=final_chunk.content)
        else:
            yield self._blocked_chunk("chat")
            answer_message = AIMessage(content=PERMISSION_BLOCK_NOTICE)
        self._save_chat(config, question_message, answer_message)
