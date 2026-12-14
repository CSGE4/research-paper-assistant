"""
estimate_tokens：估算单调记忆的token
_is_final_ai_message：判断AIMessages是不是最终回答
filter_dialogue：过滤记忆，只保留AI和Human   message
truncate_by_tokens：截断记忆
get_clean_history：对外入口
"""
"""统一会话记忆层：三个模型（意图识别、闲聊、检索）共用的干净历史。

为什么单独抽出这个模块：
    原来记忆是各模型各裁一段——意图识别按 [-6:] 硬截断，闲聊读原始检查点，
    导致同一段历史在不同模型眼里不一样。这里把「读历史 → 过滤 → 截断」收敛成
    一个入口，任何模型要历史都从 get_clean_history() 取，规则只在这里定义一份。

「干净历史」的定义：
    只保留用户消息(HumanMessage)和最终给用户看的助手回答(AIMessage)，
    过滤掉：
        - SystemMessage：各模型的系统提示每次单独加，历史里的旧提示会覆盖新规则；
        - ToolMessage：检索工具返回的原文块，是中间产物，不是对话内容；
        - 带 tool_calls 的 AIMessage：模型「决定调用工具」的中间推理轮，不是最终回答。
"""

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

# 估算中文文本 token 数的近似系数：中英文混合场景下，约 3~4 个字符折 1 个 token。
# 这里取 4，偏保守（少估 token 会让上下文偏长但不会漏掉关键历史）。
_CHARS_PER_TOKEN = 4


def estimate_tokens(message: BaseMessage) -> int:
    """粗略估算单条消息占用的 token 数，零依赖、不调 tokenizer。

    依据：内容字符数除以 _CHARS_PER_TOKEN，至少计 1 个 token。
    这是「控制上下文不要爆掉」的工程近似，不是精确的 tokenizer 计数；
    精确计数需要模型专用 tokenizer，代价高且对「截断历史」这个目的收益很小。
    """
    content = getattr(message, "content", "") or ""
    if isinstance(content, list):
        # content 可能是分块列表（如多模态），逐块取文本再拼。
        text = "".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        )
    else:
        text = str(content)
    return max(1, len(text) // _CHARS_PER_TOKEN)


def _is_final_ai_message(message: BaseMessage) -> bool:
    """判断一条 AIMessage 是不是「最终回答」。

    中间推理轮会带非空 tool_calls（模型在决定调用哪个工具），
    这类消息不是给用户看的答案，要过滤掉；只有不带 tool_calls 的才是最终回答。
    """
    if not isinstance(message, AIMessage):
        return False
    return not getattr(message, "tool_calls", None)


def filter_dialogue(messages: list[BaseMessage] | None) -> list[BaseMessage]:
    """过滤出干净的「人机对话」：只留 HumanMessage 和最终 AIMessage。

    按原始顺序保留，不改变相对先后。
    """
    if not messages:
        return []
    return [
        message
        for message in messages
        if isinstance(message, HumanMessage) or _is_final_ai_message(message)
    ]


def truncate_by_tokens(
    messages: list[BaseMessage],
    max_tokens: int,
) -> list[BaseMessage]:
    """按 token 上限从尾部截断，保留最近且不超预算的消息。

    从最新一条往前累计，累计 token 超过 max_tokens 就停，返回「离现在最近」
    的那一段。这样最新问题、最近几轮回答优先保留，越老越先被丢弃。
    """
    if max_tokens <= 0:
        return []
    kept: list[BaseMessage] = []
    total = 0
    for message in reversed(messages):
        cost = estimate_tokens(message)
        if total + cost > max_tokens and kept:
            # 已经保留了内容，再加这一条就超预算，停止。
            break
        kept.append(message)
        total += cost
    kept.reverse()
    return kept


def get_clean_history(
    messages: list[BaseMessage] | None,
    max_tokens: int,
) -> list[BaseMessage]:
    """统一入口：过滤中间产物 → 按 token 截断，返回干净历史。

    参数：
        messages：检查点或输入里拿到的原始消息序列。
        max_tokens：历史允许占用的 token 上限（来自 settings，不再散落各处）。

    这是三个模型取历史时唯一应该调用的函数。
    """
    return truncate_by_tokens(filter_dialogue(messages), max_tokens)
