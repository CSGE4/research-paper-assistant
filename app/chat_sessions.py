"""会话列表与历史回放：从 LangGraph 检查点（sqlite.db）读取已有对话。

只读：只调用 checkpointer.list() / get_tuple()，不 put、不 update_state，
不改 sqlite.db，也不引用 app.session（那是进程内幂等账本，重启即空，不含问答内容）。

为什么单独一个模块：
    /sessions 接口只需要读检查点，不应该顺带触发检索库/向量库初始化；
    这里延迟 import agent.py 里的 checkpoint 单例，和问答共用同一个 SqliteSaver。
    消息的筛选口径直接复用 memory.filter_dialogue：只保留用户消息和最终回答，
    过滤 ToolMessage 和带 tool_calls 的中间推理轮，和意图识别/闲聊看到的历史一致。
"""
from langchain_core.messages import HumanMessage

from app.agent.memory import filter_dialogue

# 列表里摘要文案的长度上限，只影响展示，不影响回放的历史正文
TITLE_MAX_CHARS = 40
PREVIEW_MAX_CHARS = 60


def _checkpoint():
    """取进程级 SqliteSaver（agent.py 里带 setup 的那个），延迟导入避免启动成本。"""
    from app.agent.agent import checkpoint
    return checkpoint


def _message_text(message):
    """把消息内容统一成字符串；分段列表（多模态格式）按块拼文本。"""
    content = getattr(message, "content", "")
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("text"):
                parts.append(str(part["text"]))
        content = "".join(parts)
    return str(content or "").strip()


def _dialogue(messages):
    """原始检查点消息 → [{"role": "user"/"assistant", "text": ...}]，丢掉空白消息。"""
    out = []
    for message in filter_dialogue(list(messages or [])):
        text = _message_text(message)
        if not text:
            continue
        out.append({
            "role": "user" if isinstance(message, HumanMessage) else "assistant",
            "text": text,
        })
    return out


def _clip(text, limit):
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


def list_sessions():
    """列出所有有对话内容的线程，按最近更新时间倒序。

    每个线程只取最新一个检查点（list 本身按 checkpoint_id 倒序，第一次遇到的就是最新）。
    返回：[{thread_id, updated_at, message_count, title, preview}]。
    没有任何问答消息的线程（例如只有空状态）不列出。
    """
    latest = {}
    for item in _checkpoint().list(None):
        thread_id = (item.config or {}).get("configurable", {}).get("thread_id")
        if not thread_id or thread_id in latest:
            continue
        latest[thread_id] = item

    sessions = []
    for thread_id, item in latest.items():
        messages = item.checkpoint.get("channel_values", {}).get("messages", [])
        dialogue = _dialogue(messages)
        if not any(m["role"] == "user" for m in dialogue):
            continue
        first_user = next(m["text"] for m in dialogue if m["role"] == "user")
        sessions.append({
            "thread_id": thread_id,
            "updated_at": item.checkpoint.get("ts") or "",
            "message_count": len(dialogue),
            "title": _clip(first_user, TITLE_MAX_CHARS),
            "preview": _clip(dialogue[-1]["text"], PREVIEW_MAX_CHARS),
        })
    sessions.sort(key=lambda s: s["updated_at"], reverse=True)
    return sessions


def get_session_messages(thread_id):
    """回放某个线程的最新一版干净对话；线程不存在或没有问答消息时返回 []。"""
    if not thread_id:
        return []
    item = _checkpoint().get_tuple({"configurable": {"thread_id": thread_id}})
    if item is None:
        return []
    messages = item.checkpoint.get("channel_values", {}).get("messages", [])
    return _dialogue(messages)
