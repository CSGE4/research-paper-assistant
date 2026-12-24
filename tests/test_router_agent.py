"""意图路由层的离线测试：不调用真实模型、不打开向量库、不写正式会话库。

跑法（项目根目录下）：
    python tests\test_router_agent.py
"""

import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
)

from app.agent.router_agent import RoutedAgent
from app.api.schemas import IntentResult

CONFIG = {"configurable": {"thread_id": "route-test"}}


class FakeIntentClassifier:
    """返回预置意图，并记录分类时收到的问题和历史。"""

    def __init__(self, intent):
        self.result = IntentResult(
            intent=intent,
            confidence=0.99,
            reason="路由离线测试",
        )
        self.calls = []

    def classify(self, question, history=None):
        self.calls.append((question, list(history or [])))
        return self.result


class FakeChatModel:
    """模拟无工具闲聊模型，分别支持同步和流式输出。"""

    def __init__(self, pieces):
        self.pieces = pieces
        self.invoke_calls = []
        self.stream_calls = []

    def invoke(self, messages):
        self.invoke_calls.append(messages)
        return AIMessage(content="".join(self.pieces))

    def stream(self, messages):
        self.stream_calls.append(messages)
        for piece in self.pieces:
            yield AIMessageChunk(content=piece)


class FakeRetrievalAgent:
    """记录检索分支是否被调用，并用内存列表模拟会话检查点。"""

    def __init__(self, history=None):
        self.history = list(history or [])
        self.invoke_calls = []
        self.stream_calls = []
        self.saved = []

    def get_state(self, config):
        return SimpleNamespace(values={"messages": list(self.history)})

    def update_state(self, config, values):
        self.saved.append((config, values))
        self.history.extend(values["messages"])

    def invoke(self, inputs, config=None, context=None, **kwargs):
        self.invoke_calls.append((inputs, config, context, kwargs))
        answer = AIMessage(content="检索答案")
        return {"messages": [*self.history, *inputs["messages"], answer]}

    def stream(self, inputs, config=None, context=None, stream_mode="messages", **kwargs):
        self.stream_calls.append((inputs, config, context, stream_mode, kwargs))
        yield AIMessageChunk(content="检索答案"), {"langgraph_node": "model"}


def make_inputs(question):
    return {"messages": [HumanMessage(content=question)]}


def make_router(intent, chat_pieces=None, history=None):
    retrieval = FakeRetrievalAgent(history=history)
    chat = FakeChatModel(chat_pieces or ["你好", "，很高兴见到你"])
    classifier = FakeIntentClassifier(intent)
    router = RoutedAgent(
        retrieval_agent=retrieval,
        chat_model=chat,
        intent_classifier=classifier,
        # 输出权限校验注入桩：本文件保持离线，不打开向量库
        output_checker=lambda answer, user_level: (True, ""),
    )
    return router, retrieval, chat, classifier


def run():
    passed = 0

    # 1. 闲聊同步调用：即使 use_web=True，也绝不能进入检索 Agent。
    history = [HumanMessage(content="之前的问题"), AIMessage(content="之前的回答")]
    router, retrieval, chat, classifier = make_router("chat", history=history)
    result = router.invoke(
        make_inputs("你好"),
        config=CONFIG,
        context={"use_web": True},
    )
    assert result["messages"][-1].content == "你好，很高兴见到你"
    assert retrieval.invoke_calls == [] and retrieval.stream_calls == []
    assert len(chat.invoke_calls) == 1
    assert isinstance(chat.invoke_calls[0][0], SystemMessage)
    assert classifier.calls[0][1] == history
    # 闲聊问题和答案也要追加到会话记忆，下一轮才能看到。
    assert len(retrieval.saved) == 1
    assert retrieval.saved[0][1]["messages"][-1].content == "你好，很高兴见到你"
    print("  闲聊同步       → 直接回答，未检索，记忆已保存")
    passed += 1

    # 2. 检索同步调用：原输入、config、context 全部委托，闲聊模型不能运行。
    router, retrieval, chat, classifier = make_router("retrieval")
    result = router.invoke(
        make_inputs("Transformer 是哪一年提出的？"),
        config=CONFIG,
        context={"use_web": False},
        custom_option="保留",
    )
    assert result["messages"][-1].content == "检索答案"
    assert len(retrieval.invoke_calls) == 1
    assert retrieval.invoke_calls[0][2] == {"use_web": False}
    assert retrieval.invoke_calls[0][3] == {"custom_option": "保留"}
    assert chat.invoke_calls == [] and retrieval.saved == []
    print("  检索同步       → 原样进入检索 Agent，参数未丢失")
    passed += 1

    # 3. 闲聊流式调用：消息块使用 model 节点协议，结束后保存完整答案。
    router, retrieval, chat, classifier = make_router("chat")
    events = list(
        router.stream(
            make_inputs("你好"),
            config=CONFIG,
            context={"use_web": False},
            stream_mode="messages",
        )
    )
    assert "".join(chunk.content for chunk, meta in events) == "你好，很高兴见到你"
    assert all(meta["langgraph_node"] == "model" for chunk, meta in events)
    assert all(meta["route"] == "chat" for chunk, meta in events)
    assert retrieval.stream_calls == []
    assert len(chat.stream_calls) == 1 and len(retrieval.saved) == 1
    print("  闲聊流式       → model 协议兼容，未检索，完整答案已保存")
    passed += 1

    # 4. 检索流式调用：直接转发原检索 Agent 的事件，不能经过闲聊模型。
    router, retrieval, chat, classifier = make_router("retrieval")
    events = list(
        router.stream(
            make_inputs("查一下多头注意力"),
            config=CONFIG,
            context={"use_web": True},
            stream_mode="messages",
        )
    )
    assert events[0][0].content == "检索答案"
    assert len(retrieval.stream_calls) == 1
    assert retrieval.stream_calls[0][2] == {"use_web": True}
    assert chat.stream_calls == [] and retrieval.saved == []
    print("  检索流式       → 原事件转发，闲聊模型未运行")
    passed += 1

    # 5. 没有 thread_id：可以回答，但不能尝试写持久会话。
    router, retrieval, chat, classifier = make_router("chat")
    result = router.invoke(make_inputs("你好"), config=None)
    assert result["messages"][-1].content == "你好，很高兴见到你"
    assert retrieval.saved == [] and len(chat.invoke_calls) == 1
    print("  无会话编号     → 正常直答，不写持久记忆")
    passed += 1

    # 6. 空输入：在分类和模型调用之前直接拒绝。
    router, retrieval, chat, classifier = make_router("chat")
    try:
        router.invoke({"messages": []}, config=CONFIG)
    except ValueError:
        pass
    else:
        raise AssertionError("空输入没有触发 ValueError")
    assert classifier.calls == [] and chat.invoke_calls == []
    assert retrieval.invoke_calls == []
    print("  空输入         → ValueError，未调用任何模型")
    passed += 1

    print("意图路由离线测试完成：%d 项通过，未调用真实 API。" % passed)


if __name__ == "__main__":
    run()
