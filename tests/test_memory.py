"""统一记忆层的离线自测，重点验证「过滤 ToolMessage」和「按 token 截断」。

跑法（项目根目录下）：
    python tests\test_memory.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent.memory import (
    filter_dialogue,
    get_clean_history,
    truncate_by_tokens,
    estimate_tokens,
)


def run():
    passed = 0

    # 1. 过滤：只留 HumanMessage 和「不带 tool_calls」的最终 AIMessage。
    raw = [
        SystemMessage(content="历史系统提示"),
        HumanMessage(content="Transformer 的层数？"),
        AIMessage(content="", tool_calls=[{"name": "local_search", "args": {}, "id": "t1"}]),
        ToolMessage(content="【检索结果】原文块……", tool_call_id="t1"),
        AIMessage(content="最终回答：6 层"),
    ]
    clean = filter_dialogue(raw)
    assert [type(m).__name__ for m in clean] == ["HumanMessage", "AIMessage"]
    assert clean[0].content == "Transformer 的层数？"
    assert clean[1].content == "最终回答：6 层"
    print("  过滤 ToolMessage → 只留 Human + 最终 AIMessage")
    passed += 1

    # 2. 空输入返回空列表，不抛异常。
    assert filter_dialogue(None) == []
    assert filter_dialogue([]) == []
    print("  空输入         → 返回空列表")
    passed += 1

    # 3. 按 token 截断：从最新往前累计，超预算的老消息被丢弃。
    long = "字" * 80  # 80 字符 ≈ 20 token
    messages = [
        HumanMessage(content="第一问" + long),
        AIMessage(content="第一答" + long),
        HumanMessage(content="第二问" + long),
        AIMessage(content="第二答" + long),
    ]
    # 每条约 80+2=82 字符 ≈ 20 token，max_tokens=45 只够保留最近 2 条左右。
    kept = truncate_by_tokens(messages, max_tokens=45)
    assert len(kept) < len(messages)
    assert kept[-1].content == "第二答" + long  # 最新的保留
    assert kept[0] != messages[0]  # 最老的被丢弃
    print("  按 token 截断  → 最新保留、最老丢弃")
    passed += 1

    # 4. max_tokens 为 0 时清空全部历史。
    assert truncate_by_tokens(messages, max_tokens=0) == []
    print("  max_tokens=0   → 清空全部历史")
    passed += 1

    # 5. token 估算：空内容至少计 1，长文本按系数折算。
    assert estimate_tokens(HumanMessage(content="")) == 1
    assert estimate_tokens(HumanMessage(content="x" * 40)) == 10  # 40//4
    print("  token 估算     → 空内容计 1，长文本按 4 字符/1 token")
    passed += 1

    # 6. 统一入口：先过滤再截断，两条规则串联生效。
    mixed = [
        SystemMessage(content="sys"),
        HumanMessage(content="问" + "x" * 100),
        ToolMessage(content="工具返回", tool_call_id="t"),
        AIMessage(content="答" + "x" * 100),
        HumanMessage(content="追问" + "x" * 100),
    ]
    result = get_clean_history(mixed, max_tokens=30)
    # ToolMessage 和 SystemMessage 都被过滤；只剩 Human/AIMessage，且按 token 截断。
    assert all(isinstance(m, (HumanMessage, AIMessage)) for m in result)
    assert not any(isinstance(m, (ToolMessage, SystemMessage)) for m in result)
    assert result[-1].content == "追问" + "x" * 100  # 最新的追问保留
    print("  统一入口       → 过滤 + 截断串联生效")
    passed += 1

    print("统一记忆层离线测试完成：%d 项通过。" % passed)


if __name__ == "__main__":
    run()
