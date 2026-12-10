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
from app.core.settings import setting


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
    ):
        self._retrieval_agent = retrieval_agent
        self._chat_model = chat_model
        self._intent_classifier = intent_classifier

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

    def invoke(self, inputs, config=None, context=None, **kwargs):
        """同步路由：chat 直接回答；retrieval 原样交给检索 Agent。"""
        question = self._latest_question(inputs)
        history = self._history(inputs, config)
        intent = self._intent_classifier.classify(question, history=history)

        if intent.needs_retrieval:
            # 输入、会话 id、联网开关及其他参数全部保持不变。
            return self._retrieval_agent.invoke(
                inputs,
                config=config,
                context=context,
                **kwargs,
            )

        question_message = HumanMessage(content=question)
        raw_answer = self._chat_model.invoke(
            self._chat_messages(history, question_message)
        )
        answer_message = self._as_ai_message(raw_answer)
        self._save_chat(config, question_message, answer_message)
        return {"messages": [*history, question_message, answer_message]}

    def stream(self, inputs, config=None, context=None, stream_mode="messages", **kwargs):
        """流式路由，闲聊消息块沿用 model 节点名，兼容现有页面和 SSE。"""
        question = self._latest_question(inputs)
        history = self._history(inputs, config)
        intent = self._intent_classifier.classify(question, history=history)

        if intent.needs_retrieval:
            yield from self._retrieval_agent.stream(
                inputs,
                config=config,
                context=context,
                stream_mode=stream_mode,
                **kwargs,
            )
            return

        if stream_mode != "messages":
            raise ValueError("闲聊分支目前只支持 stream_mode='messages'")

        question_message = HumanMessage(content=question)
        final_chunk = None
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
            yield chunk, {"langgraph_node": "model", "route": "chat"}

        if final_chunk is None:
            raise RuntimeError("闲聊模型没有返回内容")

        answer_message = AIMessage(content=final_chunk.content)
        self._save_chat(config, question_message, answer_message)
