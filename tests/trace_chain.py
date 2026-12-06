"""临时追踪脚本：沿链路打印每一段结果，不改任何正式代码。

用法（项目根目录）：
    python tests/trace_chain.py "Transformer 中的超参数分别是多少？"

抓取的链路：
    1. 意图识别返回   IntentResult(intent / confidence / reason)
    2. 检索返回       local_search 拼出的那段文本（含模型复述 + 来源行）
       并单独还原「检索到的原文块」和「Rag 内部的模型复述」
    3. Agent 各模型轮  外层 Agent 每一步 model 节点的正文
    4. 模型最终回答   Agent 收尾那一条 AIMessage

说明：
    本脚本会真的调用模型和向量库（要 .env 的 key，产生 token 费用）。
    用独立 thread_id，不污染正式会话历史；但会加载一次向量库（约 1~2 秒）。
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from langchain.messages import HumanMessage
from app.api.schemas import IntentResult
from app.agent.router_agent import RoutedAgent


def sep(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    question = " ".join(sys.argv[1:]).strip() or "Transformer 中的超参数分别是多少？"

    # 1. 意图识别返回：用正式装配里的同一个分类器。
    from app.agent.agent import main_agent, retrieval_agent
    router = main_agent
    assert isinstance(router, RoutedAgent)

    sep("1. 意图识别返回")
    intent = router._intent_classifier.classify(question)
    print("intent     =", intent.intent)
    print("confidence =", intent.confidence)
    print("reason     =", intent.reason)

    if not intent.needs_retrieval:
        sep("（判定为闲聊，链路在意图识别后直接返回，不会进入检索）")
        return

    # 2. 检索返回：monkey-patch tool_3 里的 local_search，把它的返回文本截下来。
    #    local_search 内部已经调用了 Rag.get_answer()，即「检索 + 内部模型复述」一次完成。
    import app.agent.tool_3 as tool_3
    captured = {}
    original_local_search = tool_3.local_search

    def patched_local_search(query: str, runtime):
        result = original_local_search(query, runtime)
        captured["query"] = query
        captured["tool_output"] = result
        return result

    tool_3.local_search = patched_local_search
    try:
        # 3. Agent 逐轮模型输出 + 最终回答
        sep("3. 检索返回（local_search 拼出的整段文本）")
        final_answer = ""
        model_round = 0
        for chunk, meta in retrieval_agent.stream(
            {"messages": [HumanMessage(question)]},
            config={"configurable": {"thread_id": "trace-chain"}},
            context={"use_web": False},
            stream_mode="messages",
        ):
            if meta.get("langgraph_node") == "model":
                content = chunk.content
                if isinstance(content, list):
                    content = "".join(
                        str(getattr(c, "text", c)) for c in content
                    )
                if content:
                    # 每次 model 节点开始输出前，可能是新一轮「过渡语 + 工具」，
                    # 也可能是最终回答；这里逐轮分隔显示。
                    final_answer += str(content)
        sep("4. Agent 最终回答（model 节点拼接全文）")
        print(final_answer)
    finally:
        tool_3.local_search = original_local_search

    # 单独展示检索细节：原文块 + 来源 + 内部模型复述。
    if "tool_output" in captured:
        sep("补充：检索返回的完整原文块与内部模型复述")
        print(captured["tool_output"])


if __name__ == "__main__":
    main()
