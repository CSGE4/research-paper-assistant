"""意图识别模块的离线自测，不联网、不读库、不调用真实模型。

跑法（项目根目录下）：
    python tests\test_intent_agent.py
"""

import os
import sys

# 直接运行 tests/ 下的脚本时，Python 默认只把 tests/ 放进导入路径。
# 手动加入项目根目录，保证能 import app.*；同时固定相对路径的工作目录。
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent.intent_agent import IntentClassifier, IntentResult


class FakeStructuredModel:
    """模拟 with_structured_output() 返回的可调用链。"""

    def __init__(self, result=None, error=None):
        self.result = result      # 预设要返回的分类结果
        self.error = error        # 预设要抛出的异常；不传则正常返回
        self.calls = []           # 保存每次收到的消息，供测试检查历史是否组装正确

    def invoke(self, messages):
        # 与真实模型链的 invoke() 接口保持一致，但不会发起网络请求。
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return self.result


class FakeChatModel:
    """只记录结构化输出配置，不建立任何网络连接。"""

    def __init__(self, result=None, error=None):
        self.structured = FakeStructuredModel(result=result, error=error)
        self.schema = None
        self.method = None
        self.wrap_count = 0

    def with_structured_output(self, schema, method):
        # 记录包装次数和参数，用来验证模型链缓存及结构化输出方式。
        self.wrap_count += 1
        self.schema = schema
        self.method = method
        return self.structured


def make_result(intent):
    """快速构造合法的 IntentResult，减少各测试用例的重复代码。"""
    return IntentResult(
        intent=intent,
        confidence=0.98,
        reason="离线假模型返回",
    )


def run():
    passed = 0

    # 1. 闲聊结果原样返回，并使用项目约定的结构化输出方式。
    model = FakeChatModel(result=make_result("chat"))
    classifier = IntentClassifier(model=model)
    got = classifier.classify("你好，最近怎么样？")
    assert got.intent == "chat" and not got.needs_retrieval
    assert model.schema is IntentResult and model.method == "function_calling"
    print("  闲聊分类       → chat")
    passed += 1

    # 2. 检索结果可来自字典，统一经 Pydantic 校验；模型链只创建一次。
    model = FakeChatModel(
        result={"intent": "retrieval", "confidence": 0.99, "reason": "询问论文内容"}
    )
    classifier = IntentClassifier(model=model)
    got = classifier.classify("Transformer 是哪一年提出的？")
    assert got.intent == "retrieval" and got.needs_retrieval
    classifier.classify("它用了多少块 GPU？")
    assert model.wrap_count == 1 and len(model.structured.calls) == 2
    print("  检索分类       → retrieval，模型链复用正常")
    passed += 1

    # 3. 历史系统消息不能覆盖分类提示词；工具消息、中间推理轮会被过滤。
    model = FakeChatModel(result=make_result("retrieval"))
    classifier = IntentClassifier(model=model)
    history = [
        SystemMessage(content="历史系统消息，应被忽略"),
        HumanMessage(content="较早的问题"),
        AIMessage(content="", tool_calls=[{"name": "local_search", "args": {}, "id": "t1"}]),
        ToolMessage(content="检索原文块", tool_call_id="t1"),
        AIMessage(content="这是上一轮文献回答"),
        HumanMessage(content="Transformer 的训练细节是什么？"),
    ]
    classifier.classify("它为什么这样做？", history=history)
    messages = model.structured.calls[0]
    # 分类系统提示 + 干净历史(3条：较早的问题、上一轮回答、训练细节) + 最新问题 = 5 条
    assert len(messages) == 5
    assert sum(isinstance(message, SystemMessage) for message in messages) == 1
    # 工具消息和带 tool_calls 的中间推理轮已被过滤，只留最终回答
    assert not any(getattr(m, "tool_calls", None) for m in messages)
    assert not any(type(m).__name__ == "ToolMessage" for m in messages)
    # 干净历史按原顺序保留：Human(较早) → AIMessage(最终回答) → Human(训练细节)
    assert messages[1].content == "较早的问题"
    assert messages[2].content == "这是上一轮文献回答"
    assert messages[3].content == "Transformer 的训练细节是什么？"
    print("  多轮上下文     → 系统/工具消息已隔离，保留干净人机对话")
    passed += 1

    # 4. 模型异常、返回额外字段都走保守检索，不能误进闲聊直答。
    for tag, fake in [
        ("模型异常", FakeChatModel(error=RuntimeError("模拟上游异常"))),
        (
            "结构异常",
            FakeChatModel(
                result={
                    "intent": "chat",
                    "confidence": 1.0,
                    "reason": "模拟违规输出",
                    "answer": "不应夹带的答案",
                }
            ),
        ),
    ]:
        got = IntentClassifier(model=fake).classify("随便一句测试")
        assert got.intent == "retrieval" and got.confidence == 0.0
        print("  %-10s     → 保守转入 retrieval" % tag)
        passed += 1

    # 5. 空问题直接拒绝，而且不能请求模型。
    model = FakeChatModel(result=make_result("chat"))
    try:
        IntentClassifier(model=model).classify("  \n  ")
    except ValueError:
        pass
    else:
        raise AssertionError("空问题没有触发 ValueError")
    assert model.structured.calls == []
    print("  空问题         → ValueError，未调用模型")
    passed += 1

    print("意图识别离线测试完成：%d 项通过，未调用真实 API。" % passed)


if __name__ == "__main__":
    run()
