"""Streamlit 前端控制台（单页五页签，对齐 FastAPI 的 /ui/ 页面）。

与 FastAPI 控制台的关系：
  界面与功能保持一致：顶栏（品牌 + 访问权限）、五个页签（问答 / 文档入库 /
  文献库 / 检索调试 / 库状态）、问答页左侧会话列表（读 sqlite.db 检查点，可切换续聊）、
  文献库卡片 + 结构化结果弹窗、检索调试、库状态。
  但这里【不经过 HTTP】：所有业务都直接调用 app/ 下的模块（Knolege / vctor /
  main_agent / chat_sessions），所以 `streamlit run web.py` 可以独立运行，
  部署到 Streamlit Cloud 也不需要另外起 FastAPI 进程。

执行模型提醒：Streamlit 每点一次交互就把脚本从头重跑一遍，所有需要跨重跑保留的
东西（会话 id、当前对话、挂起任务等）都放在 st.session_state 里；五个页签的代码
每次都会执行，所以耗时的读取用 st.cache_data / st.cache_resource 兜住，
真正写库、调模型的动作只在按钮 / 表单提交时发生。

pages/app.py 只保留一个薄入口调用 render_console()，两处打开看到的是同一个页面。
"""

import base64
import datetime
import html as html_lib
import json
import re
import time
import uuid

import pandas as pd
import streamlit as st
from langchain.messages import HumanMessage

# 检索次数口径必须和 agent 一致，常量、工具名单、拒绝文本判定统一从 search_budget 取
from app.rag.search_budget import LIMIT_NOTICE, SEARCH_TOOL_NAMES, is_refusal

# 会话列表与历史回放：只读 sqlite.db 检查点，不触发检索库初始化
from app.chat_sessions import get_session_messages, list_sessions

# ── 选项常量（与 FastAPI 控制台 / schemas.py 保持一致）────────────────────
LEVEL_OPTIONS = ["公用 public", "会员 member", "内部 internal"]
LEVEL_MAP = {
    "公用 public": "public",
    "会员 member": "member",
    "内部 internal": "internal",
}
PERMISSION_OPTIONS = ["公用（public）", "会员（member）", "内部（internal）"]
PERMISSION_MAP = {
    "公用（public）": "public",
    "会员（member）": "member",
    "内部（internal）": "internal",
}
PERMISSION_TEXT = {"public": "公用", "member": "会员", "internal": "内部"}
SUGGESTIONS = [
    "库里目前有哪些论文？",
    "LoRA 的秩 r 一般取多少？",
    "Transformer 是哪一年提出的？",
]

# ── 页面样式：对齐 static/index.html 的配色与布局 ─────────────────────────
CONSOLE_CSS = """
<style>
/* 隐藏 Streamlit 自带外壳，只保留内容区 */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarNav"], #MainMenu, footer { display: none !important; }

html, body, .stApp { background: #f4f6fa !important; color: #1a2233; color-scheme: light !important;
  font-family: "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", system-ui, -apple-system, sans-serif; }
[data-testid="stAppViewContainer"] { background: #f4f6fa; }
[data-testid="stMainBlockContainer"], .block-container { padding: 0 !important; max-width: 100% !important; }
[data-testid="stMainBlockContainer"] > div:first-child { gap: 0 !important; }

/* 顶栏 */
.st-key-topbar { background: #fff; border-bottom: 1px solid #e4e8f0; padding: 10px 24px !important; }
.st-key-topbar [data-testid="stHorizontalBlock"] { align-items: center; gap: 12px; }
.brand-row { display: flex; align-items: center; gap: 10px; white-space: nowrap; }
.brand-mark { width: 32px; height: 32px; border-radius: 9px; background: linear-gradient(135deg, #2340d8, #4563f0);
  color: #fff; display: grid; place-items: center; font-weight: 700; font-size: 15px; letter-spacing: .5px;
  box-shadow: 0 2px 8px rgba(35, 64, 216, .28); }
.brand-name { font-weight: 700; font-size: 15px; color: #1a2233; letter-spacing: .2px; }
.brand-sub { color: #7a8499; font-size: 12px; padding-left: 10px; border-left: 1px solid #e4e8f0; }
.st-key-topbar [data-testid="stSelectbox"] { margin: 0 !important; }
.st-key-topbar [data-testid="stSelectbox"] label { min-height: 0; margin: 0 !important; }
.st-key-topbar [data-testid="stSelectbox"] label p { font-size: 12px; color: #47526a; }
.st-key-topbar [data-baseweb="select"] > div { min-height: 32px; height: 32px; border-radius: 8px;
  border-color: #e4e8f0; background: #fafbfe; font-size: 12.5px; }
.st-key-topbar [data-baseweb="select"] span { font-size: 12.5px; }

/* 页签栏（Streamlit 1.59 用 React Aria：role=tablist / role=tab / stTabPanel） */
[data-testid="stTabs"] [role="tablist"] { gap: 4px; background: #fff; border-bottom: 1px solid #e4e8f0;
  padding: 0 24px; height: 46px; }
[data-testid="stTabs"] [role="tab"] { height: 46px; padding: 0 16px; color: #47526a; background: transparent;
  border-radius: 0; border-bottom: 2px solid transparent; font-size: 14px; }
[data-testid="stTabs"] [role="tab"]:hover { color: #2340d8; background: #f8f9fd; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { color: #2340d8 !important;
  border-bottom: 2px solid #2340d8 !important; font-weight: 600; }
[data-testid="stTabs"] [data-testid="stTabPanel"] { padding: 22px 24px 40px; }

/* 通用按钮（1.59 的 testid 是 stBaseButton-primary / -secondary）
   显式写死浅底深字：即使没吃到 config.toml 的浅色主题，暗色模式下也不会黑底黑字 */
[data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button {
  background: #fff; color: #1a2233; border: 1px solid #d0d7e4; border-radius: 8px;
  font-size: 13px; min-height: 34px; }
[data-testid="stButton"] button:hover, [data-testid="stFormSubmitButton"] button:hover {
  background: #f8f9fd; border-color: #c9d2ff; color: #2340d8; }
[data-testid="stButton"] button p, [data-testid="stFormSubmitButton"] button p { color: inherit; }
[data-testid^="stBaseButton-primary"] { background: #2340d8 !important; border-color: #2340d8 !important; color: #fff !important; }
[data-testid^="stBaseButton-primary"]:hover { background: #1a32b4 !important; border-color: #1a32b4 !important; color: #fff !important; }

/* 问答：左侧会话列表 */
.st-key-session_side { background: #fff; border: 1px solid #e4e8f0; border-radius: 12px;
  padding: 14px 12px !important; box-shadow: 0 1px 2px rgba(16, 24, 40, .05), 0 4px 16px rgba(16, 24, 40, .04);
  min-height: 620px; }
.side-title { font-weight: 700; font-size: 14px; color: #1a2233; line-height: 32px; }
.st-key-session_side [data-testid="stButton"] button { width: 100%; justify-content: flex-start;
  text-align: left; background: #fff; border: 1px solid #e4e8f0; border-radius: 10px; padding: 8px 11px;
  min-height: 0; height: auto; color: #1a2233; box-shadow: none; }
.st-key-session_side [data-testid="stButton"] button:hover { border-color: #c9d2ff; background: #f8f9fd; color: #1a2233; }
.st-key-session_side [data-testid="stButton"] button p { font-size: 12px; line-height: 1.55; text-align: left; margin: 0; color: inherit; }
.st-key-session_side [class*="st-key-sess_cur_"] button { border-color: #c9d2ff !important; background: #eef1ff !important; }
.st-key-session_side [class*="st-key-new_chat_side"] button { justify-content: center; font-weight: 600;
  color: #2340d8; border-color: #c9d2ff; background: #f5f7ff; padding: 4px 10px; min-height: 30px; }
.session-empty { color: #7a8499; font-size: 12.5px; line-height: 1.7; padding: 18px 4px; text-align: center; }

/* 问答：右侧聊天区 */
.st-key-chat_main { background: #fff; border: 1px solid #e4e8f0; border-radius: 12px;
  padding: 12px 16px 14px !important; box-shadow: 0 1px 2px rgba(16, 24, 40, .05), 0 4px 16px rgba(16, 24, 40, .04);
  min-height: 620px; }
.chat-thread { font-size: 12.5px; color: #47526a; }
.chat-thread code { background: #f4f6fa; border: 1px solid #e4e8f0; border-radius: 6px;
  padding: 1px 6px; font-size: 12px; color: #2340d8; }
.st-key-chat_main [data-testid="stToggle"] { margin: 0; }
.st-key-chat_main [data-testid="stToggle"] label p { font-size: 12.5px; color: #47526a; }
[data-testid="stChatMessage"] { background: #f8f9fd; border: 1px solid #e4e8f0; border-radius: 12px; padding: 10px 14px; color: #1a2233; }
[data-testid="stChatMessage"] p { font-size: 14px; }
/* 历史回放 / 回答正文写死深色字：暗色主题下 Streamlit 会把正文设成浅色，白底上就看不见了 */
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] :is(p, li, h1, h2, h3, h4, h5, h6, td, th, blockquote, span, strong, em) { color: #1a2233; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] a { color: #2340d8; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] code { color: #2340d8; }
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] { color: #7a8499; }
.st-key-chat_main [data-testid="stChatInput"] { border-radius: 12px; background: #fff; border: 1px solid #e4e8f0; }
.st-key-chat_main [data-testid="stChatInput"] textarea { font-size: 14px; color: #1a2233; -webkit-text-fill-color: #1a2233; }
.st-key-chat_main [data-testid="stChatInput"] textarea::placeholder { color: #8a93a6; -webkit-text-fill-color: #8a93a6; }

/* 问答空状态 */
.empty-state { text-align: center; padding: 46px 16px 18px; }
.empty-state .big-mark { width: 46px; height: 46px; margin: 0 auto 14px; border-radius: 12px;
  background: linear-gradient(135deg, #2340d8, #4563f0); color: #fff; display: grid; place-items: center;
  font-weight: 700; font-size: 20px; }
.empty-state h3 { margin: 0 0 6px; font-size: 18px; color: #1a2233; }
.empty-state p { margin: 0; color: #7a8499; font-size: 13px; }

/* 通用区块标题 */
.section-head h2 { margin: 0 0 4px; font-size: 20px; color: #1a2233; }
.section-head p { margin: 0; color: #7a8499; font-size: 13px; line-height: 1.6; }

/* 文档入库 */
.st-key-upload_card { background: #fff; border: 1px solid #e4e8f0; border-radius: 12px;
  padding: 18px 20px !important; box-shadow: 0 1px 2px rgba(16, 24, 40, .05), 0 4px 16px rgba(16, 24, 40, .04); }
[data-testid="stFileUploaderDropzone"] { border: 1.5px dashed #d0d7e4; border-radius: 12px;
  background: #fafbfe; padding: 24px 18px; }
.upload-note { color: #7a8499; font-size: 12.5px; margin-top: 6px; line-height: 1.6; }

/* 文献库卡片 */
[class*="st-key-doccard_"] { background: #fff; border: 1px solid #e4e8f0; border-radius: 12px;
  padding: 14px 16px !important; box-shadow: 0 1px 2px rgba(16, 24, 40, .05), 0 4px 16px rgba(16, 24, 40, .04);
  min-height: 158px; }
.doc-top { display: flex; align-items: center; justify-content: space-between; }
.doc-title { font-size: 15px; font-weight: 700; color: #1a2233; margin: 6px 0 2px; line-height: 1.45; }
.doc-title.none { color: #7a8499; font-weight: 500; font-style: italic; }
.doc-name { font-size: 12px; color: #7a8499; word-break: break-all; }
.doc-foot { font-size: 12px; color: #7a8499; margin-top: 4px; }
.doc-pages { font-size: 12px; color: #7a8499; }
.badge { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11.5px; border: 1px solid transparent; }
.badge.public { background: #eef1ff; color: #2340d8; border-color: #c9d2ff; }
.badge.member { background: #e8f6ef; color: #17875a; border-color: #bfe6d3; }
.badge.internal { background: #fff4e0; color: #a86400; border-color: #f0d7a8; }

/* 检索调试 */
.hit-card { background: #fff; border: 1px solid #e4e8f0; border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; }
.hit-head { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.hit-rank { font-weight: 700; color: #7a8499; font-size: 13px; }
.hit-rank.top { color: #2340d8; }
.chip { display: inline-block; padding: 1px 8px; border-radius: 6px; background: #eef1ff; color: #2340d8; font-size: 12px; }
.chip.soft { background: #f4f6fa; color: #47526a; }
.hit-final { margin-left: auto; font-weight: 700; color: #2340d8; font-size: 13px; }
.score-row { display: grid; grid-template-columns: 72px 1fr 64px; gap: 8px; align-items: center;
  font-size: 12px; color: #47526a; margin-top: 4px; }
.track { height: 6px; background: #eef1ff; border-radius: 999px; overflow: hidden; }
.track span { display: block; height: 100%; border-radius: 999px; }
.f-final { background: #2340d8; } .f-vec { background: #4563f0; } .f-bm25 { background: #17875a; }
.hit-text { white-space: pre-wrap; word-break: break-word; background: #f8f9fd; border: 1px solid #e4e8f0;
  border-radius: 8px; padding: 10px 12px; font-family: ui-monospace, Consolas, monospace; font-size: 12px;
  line-height: 1.6; margin: 8px 0 0; max-height: 260px; overflow: auto; }
.search-meta { color: #7a8499; font-size: 12.5px; margin: 10px 0; }

/* 库状态 */
.stat-card { background: #fff; border: 1px solid #e4e8f0; border-radius: 12px; padding: 16px 18px;
  box-shadow: 0 1px 2px rgba(16, 24, 40, .05), 0 4px 16px rgba(16, 24, 40, .04); }
.stat-label { font-size: 12px; color: #7a8499; }
.stat-value { font-size: 24px; font-weight: 700; color: #1a2233; margin-top: 4px; line-height: 1.3; }
.stat-value.text { font-size: 16px; }
.note-card { background: #fff; border: 1px solid #e4e8f0; border-radius: 12px; padding: 16px 18px; margin-top: 14px; }
.note-card h3 { margin: 0 0 6px; font-size: 15px; color: #1a2233; }
.note-card p { margin: 0; color: #47526a; font-size: 13px; line-height: 1.7; }
</style>
"""


# ── 小工具 ────────────────────────────────────────────────────────────────
def esc(value):
    return html_lib.escape("" if value is None else str(value))


def md_escape(text):
    """把会话标题/预览里的 Markdown 特殊字符转义，避免按钮文字被当成格式。"""
    return re.sub(r"([\\`*_{}\[\]()#+!>])", r"\\\1", str(text or ""))


def fmt_time(iso):
    """把检查点里的 ISO 时间转成本地「月-日 时:分」。"""
    if not iso:
        return ""
    try:
        dt = datetime.datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone()
        return dt.strftime("%m-%d %H:%M")
    except Exception:
        return str(iso)[:16].replace("T", " ")


def permission_badge(permission):
    if not permission:
        return '<span class="badge internal">未标注权限</span>'
    text = PERMISSION_TEXT.get(permission)
    if not text:
        return '<span class="badge internal">%s</span>' % esc(permission)
    return '<span class="badge %s">%s</span>' % (esc(permission), esc(text))


def clean_cell(value):
    """去掉 pymupdf4llm 残留的 markdown 标记，避免表格里出现一堆下划线和 <sup>。"""
    s = str(value)
    s = s.replace("**", "")
    s = s.replace("_", "")
    s = re.sub(r"<sup>(.*?)</sup>", r"^(\1)", s)
    s = re.sub(r"<sub>(.*?)</sub>", r"_(\1)", s)
    s = s.replace("</s>", "/s")
    return s


def parse_agent_json(ai_msg_content):
    """从带 ```json 标记的文本里提取相似文档建议，失败返回 None。"""
    try:
        match = re.search(r"```json(.*?)```", ai_msg_content, re.S)
        if match:
            json_str = match.group(1).strip()
        else:
            match = re.search(r"(\{.*?\})", ai_msg_content, re.S)
            if not match:
                return None
            json_str = match.group(1).strip()
        json_str = json_str.replace("“", '"').replace("”", '"')
        data = json.loads(json_str)
        if not {"sim_desc", "action", "reason"}.issubset(data.keys()):
            return None
        return data
    except Exception:
        return None


# ── 延迟加载的业务对象 ────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_agent():
    """智能体单例：只在第一次提问时 import（会连 sqlite、造模型对象）。"""
    from app.agent.agent import main_agent
    return main_agent


@st.cache_resource(show_spinner=False)
def get_vctor():
    """检索门面单例：和 FastAPI 的 _search_service() 是同一个 default_vctor()。"""
    from app.rag.vctor import default_vctor
    return default_vctor()


def get_upload_service():
    """入库用的 Knolege 实例，每个浏览器会话一份（和原 web.py 行为一致）。"""
    if "service" not in st.session_state:
        from app.rag.knolege import Knolege
        st.session_state["service"] = Knolege()
    return st.session_state["service"]


@st.cache_data(ttl=15, show_spinner=False)
def load_docs_summary(user_level):
    """当前等级可见的未过期文献摘要（只取展示需要的字段，不把 pages 等大块带出来）。"""
    docs = get_vctor().get_structured_all(user_level=user_level)
    items = []
    for name in sorted(docs or {}):
        info = docs.get(name) or {}
        title_field = info.get("title") or {}
        title = title_field.get("value") if isinstance(title_field, dict) else title_field
        items.append({
            "name": name,
            "title": (str(title).strip() if title else "") or None,
            "page_count": info.get("page_count"),
            "time": info.get("time"),
            "permission": info.get("permission"),
        })
    return items


@st.cache_data(ttl=10, show_spinner=False)
def load_health():
    service = get_vctor()
    ids = service.get_all().get("ids") or []
    docs = service.get_structured_all()
    return {
        "status": "ok",
        "chunks": len(ids),
        "documents": len(docs),
        "model": "qwen3.8-flash",
    }


def _field_value(info, key, default):
    field = info.get(key)
    if isinstance(field, dict):
        return field.get("value", default)
    return default if field is None else field


# ── 问答 ──────────────────────────────────────────────────────────────────
def _render_history(items):
    for item in items:
        with st.chat_message(item.get("role") or "assistant"):
            st.markdown(item.get("text") or "")
            if item.get("meta"):
                st.caption(item["meta"])


def _answer_once(question, thread_id, use_web, user_level, stream_mode):
    """跑一轮问答并把过程画在当前 assistant 气泡里，返回 (最终回答, 底部统计文案)。"""
    cfg = {"configurable": {"thread_id": thread_id}}
    context = {"use_web": use_web, "user_level": user_level}
    placeholder = st.empty()
    log_box = st.empty()
    t_start = time.time()
    answer = ""
    n_search = 0
    failed = None

    if stream_mode:
        placeholder.info("正在检索文献库…")
        log = []
        tag_args = ""
        pending = False
        try:
            for chunk, meta in get_agent().stream(
                {"messages": [HumanMessage(question)]},
                config=cfg,
                context=context,
                stream_mode="messages",
            ):
                node = meta.get("langgraph_node")
                if node != "model":
                    if pending:
                        pending = False
                        tag_args = ""
                        placeholder.info("已检索到资料，正在组织回答…")
                    tool_name = getattr(chunk, "name", "") or ""
                    if tool_name in SEARCH_TOOL_NAMES:
                        tool_text = chunk.content
                        if not isinstance(tool_text, str):
                            tool_text = str(tool_text or "")
                        if not is_refusal(tool_text):
                            n_search += 1
                    continue

                # model 节点：带 tool_call_chunks 说明这一轮在点工具，正文只是过渡语
                if getattr(chunk, "tool_call_chunks", None):
                    if answer.strip():
                        log.append(answer.strip())
                        del log[:-4]
                        log_box.caption(" · ".join(log))
                        answer = ""
                        placeholder.info("正在继续检索…")
                    for tc in chunk.tool_call_chunks:
                        tag_args = tag_args + (tc.get("args") or "")
                    if tag_args:
                        pending = True
                        try:
                            q = json.loads(tag_args).get("query")
                        except Exception:
                            q = None
                        if q:
                            placeholder.info("正在检索：%s" % q)
                    continue

                piece = chunk.content
                if not piece:
                    continue
                if not isinstance(piece, str):
                    piece = str(piece)
                answer += piece
                if answer.strip():
                    placeholder.markdown(answer + "▌")

            # 流式一个字都没收到时退回同步 invoke（异常不走这条路，避免重复付费）
            if not answer:
                result = get_agent().invoke(
                    {"messages": [HumanMessage(question)]},
                    config=cfg,
                    context=context,
                )
                answer = result["messages"][-1].content
                if not isinstance(answer, str):
                    answer = str(answer)
        except Exception as e:
            failed = e
            if isinstance(e, NotImplementedError):
                answer = LIMIT_NOTICE
            else:
                answer = "这一轮没有跑完（%s）。这不是查不到，是没跑完，请再问一次。" % type(e).__name__
    else:
        placeholder.info("正在生成回答…")
        try:
            result = get_agent().invoke(
                {"messages": [HumanMessage(question)]},
                config=cfg,
                context=context,
            )
            answer = result["messages"][-1].content
            if not isinstance(answer, str):
                answer = str(answer)
        except Exception as e:
            failed = e
            if isinstance(e, NotImplementedError):
                answer = LIMIT_NOTICE
            else:
                answer = "这一轮没有跑完（%s）。这不是查不到，是没跑完，请再问一次。" % type(e).__name__

    if answer and is_refusal(answer):
        answer = LIMIT_NOTICE

    if failed is None:
        if answer.strip():
            placeholder.markdown(answer)
        else:
            answer = "这一轮没有拿到回答，请再问一次。"
            placeholder.warning(answer)
    elif isinstance(failed, NotImplementedError):
        placeholder.warning(answer)
    else:
        placeholder.error(answer)

    elapsed = time.time() - t_start
    if stream_mode:
        meta_text = "共检索 %d 次，用时 %.0f 秒" % (n_search, elapsed)
    else:
        meta_text = "用时 %.0f 秒" % elapsed
    st.caption(meta_text)
    return answer, meta_text


def _handle_question(question, use_web, stream_mode, user_level, msg_area):
    """把用户问题上屏、流式跑完、写入 history，然后 rerun 刷新会话列表。"""
    thread_id = st.session_state.thread_id
    prior = list(st.session_state.history)
    st.session_state.history.append({"role": "user", "text": question})
    msg_area.empty()
    with msg_area.container():
        _render_history(prior)
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            answer, meta_text = _answer_once(question, thread_id, use_web, user_level, stream_mode)
    st.session_state.history.append({"role": "assistant", "text": answer, "meta": meta_text})
    st.rerun()


def _start_new_chat():
    st.session_state.thread_id = uuid.uuid4().hex[:8]
    st.session_state.history = []
    st.session_state.pending_question = None
    st.session_state.session_notice = None
    st.rerun()


def _open_session(thread_id):
    try:
        messages = get_session_messages(thread_id)
    except Exception as e:
        st.session_state.session_notice = "回放会话失败：%s: %s" % (type(e).__name__, e)
        st.rerun()
    if not messages:
        st.session_state.session_notice = "会话不存在或没有可回放的历史消息"
        st.rerun()
    st.session_state.thread_id = thread_id
    st.session_state.history = [
        {
            "role": m["role"],
            "text": m["text"],
            **({"meta": "历史记录"} if m["role"] == "assistant" else {}),
        }
        for m in messages
    ]
    st.session_state.pending_question = None
    st.session_state.session_notice = None
    st.rerun()


def _render_session_sidebar():
    with st.container(key="session_side"):
        title_col, btn_col = st.columns([1.3, 1], vertical_alignment="center")
        with title_col:
            st.markdown('<div class="side-title">会话列表</div>', unsafe_allow_html=True)
        with btn_col:
            if st.button("＋ 新会话", key="new_chat_side", use_container_width=True):
                _start_new_chat()

        notice = st.session_state.pop("session_notice", None)
        if notice:
            st.warning(notice)

        try:
            sessions = list_sessions()
        except Exception as e:
            st.markdown(
                '<div class="session-empty">加载会话列表失败<br>%s</div>' % esc("%s: %s" % (type(e).__name__, e)),
                unsafe_allow_html=True,
            )
            return

        if not sessions:
            st.markdown(
                '<div class="session-empty">还没有历史会话<br>提问一次后会自动出现在这里</div>',
                unsafe_allow_html=True,
            )
            return

        current = st.session_state.thread_id
        for s in sessions:
            tid = s.get("thread_id") or ""
            if not tid:
                continue
            active = tid == current
            title = s.get("title") or tid
            preview = s.get("preview") or ""
            when = fmt_time(s.get("updated_at"))
            count = s.get("message_count") or 0
            label = "**%s**  \n%s  \n%s · %s 条" % (
                md_escape(title),
                md_escape(preview),
                md_escape(when),
                count,
            )
            key = ("sess_cur_" if active else "sess_") + tid
            if st.button(label, key=key, use_container_width=True, help="会话 %s" % tid):
                _open_session(tid)


def _render_chat_tab(user_level):
    left, right = st.columns([1.05, 3.45], gap="medium")
    with left:
        _render_session_sidebar()

    with right:
        with st.container(key="chat_main"):
            t1, t2, t3, t4 = st.columns([2.2, 1.05, 1.05, 0.8], vertical_alignment="center")
            with t1:
                tid = st.session_state.thread_id
                shown = tid if st.session_state.history else "新会话"
                st.markdown(
                    '<div class="chat-thread">会话 <code>%s</code></div>' % esc(shown),
                    unsafe_allow_html=True,
                )
            with t2:
                use_web = st.toggle("允许联网", value=False, key="use_web")
            with t3:
                stream_mode = st.toggle("流式输出", value=True, key="stream_mode")
            with t4:
                if st.button("新会话", key="new_chat_main", use_container_width=True):
                    _start_new_chat()

            msg_area = st.empty()
            with msg_area.container():
                history = st.session_state.history
                if history:
                    _render_history(history)
                else:
                    st.markdown(
                        '<div class="empty-state">'
                        '<div class="big-mark">文</div>'
                        "<h3>基于文献库，给你有出处的答案</h3>"
                        "<p>回答只依据库里未过期的论文原文，并标注文件名与页码。</p>"
                        "</div>",
                        unsafe_allow_html=True,
                    )
                    cols = st.columns(3)
                    for i, q in enumerate(SUGGESTIONS):
                        with cols[i]:
                            if st.button(q, key="suggest_%d" % i, use_container_width=True):
                                st.session_state.pending_question = q
                                st.rerun()

            question = st.chat_input("输入问题，Enter 发送，Shift + Enter 换行", key="chat_input")
            pending_q = st.session_state.pop("pending_question", None)
            ask = (question or pending_q or "").strip()
            if ask:
                _handle_question(ask, use_web, stream_mode, user_level, msg_area)


# ── 文档入库 ──────────────────────────────────────────────────────────────
def _clear_selected_file():
    st.session_state.uploader_nonce = int(st.session_state.get("uploader_nonce", 0)) + 1


def _render_pending_panel():
    task = st.session_state.pending_task
    if not task:
        return
    st.markdown(
        '<div class="section-head" style="margin-top:18px"><h2>检测到相似文档，智能体给出分析建议</h2></div>',
        unsafe_allow_html=True,
    )
    st.info(task.get("agent_suggest") or "")
    st.caption("点按钮后最多需要约 1 分钟，请不要刷新页面或重复上传。该文件正在入库中")

    c1, c2, c3 = st.columns(3)
    with c1:
        btn_overwrite = st.button("覆盖旧文档入库", type="primary", key="pending_overwrite", use_container_width=True)
    with c2:
        btn_both = st.button("两篇全部保留", key="pending_both", use_container_width=True)
    with c3:
        btn_cancel = st.button("取消本次上传", key="pending_cancel", use_container_width=True)

    if btn_cancel:
        st.session_state.pending_task = None
        st.session_state.upload_flash = ("warning", "已取消，本次文件不会入库")
        _clear_selected_file()
        st.rerun()

    if btn_overwrite or btn_both:
        service = get_upload_service()
        action = "overwrite" if btn_overwrite else "keep_both"
        same_name = task.get("old_filename") == task.get("new_filename")
        try:
            with st.spinner("正在入库，请稍候…"):
                if action == "overwrite" and same_name:
                    service.delete_file(task["old_filename"])
                saved, _, _ = service.real_save_pdf(
                    task["new_filename"],
                    task["pdf_base64"],
                    time=task.get("time"),
                    permission=task.get("permission", "member"),
                )
                if saved is not None and action == "overwrite" and not same_name:
                    service.delete_file(task["old_filename"])
        except Exception as e:
            st.error("入库失败：%s: %s" % (type(e).__name__, e))
            return
        st.session_state.pending_task = None
        if saved is None:
            st.error("待入库的解析结果已丢失，请重新上传这个文件")
            return
        st.session_state.upload_flash = (
            "success",
            "操作完成：已覆盖旧文档，新文档入库成功！" if action == "overwrite"
            else "操作完成：新旧文档全部入库！",
        )
        load_docs_summary.clear()
        load_health.clear()
        st.session_state.structured_doc = None
        _clear_selected_file()
        st.rerun()


def _render_upload_tab():
    flash = st.session_state.pop("upload_flash", None)
    if flash:
        kind, text = flash
        (st.success if kind == "success" else st.warning)(text)

    st.markdown(
        '<div class="section-head"><h2>文档入库</h2>'
        "<p>上传 PDF 论文：解析 → MD5 查重 → 相似度判断 → 写入向量库与 BM25。命中相似文档时会先挂起，由你决定如何处理。</p></div>",
        unsafe_allow_html=True,
    )

    pending = st.session_state.pending_task
    nonce = int(st.session_state.get("uploader_nonce", 0))

    with st.container(key="upload_card"):
        file = st.file_uploader(
            "点击选择或拖拽 PDF 文件",
            type=["pdf"],
            accept_multiple_files=False,
            key="uploader_%d" % nonce,
            label_visibility="collapsed",
        )
        if file is not None:
            st.caption("已选择：%s · %.2f KB" % (file.name, file.size / 1024))

        f1, f2, f3 = st.columns(3)
        with f1:
            permission_label = st.selectbox("文档权限", PERMISSION_OPTIONS, index=1, key="up_permission")
        with f2:
            expiry_mode = st.selectbox(
                "存储期限", ["默认（7 天）", "指定过期时间", "永久"], key="up_expiry_mode"
            )
        with f3:
            if expiry_mode == "指定过期时间":
                expiry_time = st.date_input(
                    "过期时间（当天仍可使用）",
                    value=datetime.date.today() + datetime.timedelta(days=7),
                    min_value=datetime.date.today(),
                    key="up_date",
                ).isoformat()
            elif expiry_mode == "永久":
                expiry_time = "永久"
                st.markdown('<div class="upload-note" style="padding-top:28px">该文档不会过期</div>', unsafe_allow_html=True)
            else:
                expiry_time = None
                st.markdown('<div class="upload-note" style="padding-top:28px">入库之日起 7 天</div>', unsafe_allow_html=True)

        permission = PERMISSION_MAP[permission_label]
        b1, b2 = st.columns([1, 1])
        with b1:
            start = st.button(
                "开始入库",
                type="primary",
                key="upload_start",
                use_container_width=True,
                disabled=(file is None or pending is not None),
            )
        with b2:
            clear = st.button("清空选择", key="upload_clear", use_container_width=True, disabled=(file is None))
        st.markdown(
            '<div class="upload-note">入库需要解析 PDF、逐块向量化并做结构化抽取，可能要数十秒到约 1 分钟；'
            "命中相似文档时还会额外调用一次模型。期间请不要关闭页面或重复提交。</div>",
            unsafe_allow_html=True,
        )

    if clear:
        _clear_selected_file()
        st.rerun()

    if start and file is not None:
        name = file.name
        file_base_str = base64.b64encode(file.read()).decode("utf-8")
        service = get_upload_service()
        try:
            with st.spinner("文件导入中，请稍候…"):
                result, old_file_name, new_file_name = service.upload_str_pdf(
                    file_base_str,
                    filename=name,
                    time=expiry_time,
                    permission=permission,
                )
        except Exception as e:
            st.error("入库失败：%s: %s" % (type(e).__name__, e))
            result = None

        if result is False:
            st.session_state.upload_flash = ("warning", "该文件 MD5 已存在，内容完全重复，跳过本次上传")
            _clear_selected_file()
            st.rerun()
        elif result is True:
            st.session_state.upload_flash = ("success", "文档入库完成，无相似文档")
            load_docs_summary.clear()
            load_health.clear()
            st.session_state.structured_doc = None
            _clear_selected_file()
            st.rerun()
        elif result is not None:
            try:
                agent_raw_content = result["messages"][1].content
            except Exception:
                agent_raw_content = ""
            agent_json = parse_agent_json(agent_raw_content)
            if agent_json is not None:
                st.session_state.pending_task = {
                    "new_filename": new_file_name,
                    "old_filename": old_file_name,
                    "agent_suggest": "相似度判断：%s\n\n推荐操作：%s\n\n理由：%s" % (
                        agent_json["sim_desc"], agent_json["action"], agent_json["reason"]
                    ),
                    "pdf_base64": file_base_str,
                    "time": expiry_time,
                    "permission": permission,
                }
                st.rerun()
            else:
                st.error("智能体返回结果解析失败，请重试上传！")
                st.session_state.pending_task = None

    _render_pending_panel()


# ── 文献库 ────────────────────────────────────────────────────────────────
def _clear_structured_doc():
    st.session_state.structured_doc = None


@st.dialog("文档结构化结果", width="large", on_dismiss=_clear_structured_doc)
def _structured_dialog(name, user_level):
    st.markdown(
        '<div class="struct-sub" style="margin-bottom:6px">%s</div>' % esc(name),
        unsafe_allow_html=True,
    )
    info = get_vctor().get_structured_designate(name, user_level=user_level)
    if not info:
        st.warning("文献不存在、已过期或当前访问权限不可见")
    else:
        _render_doc_structured(info)
    if st.button("关闭", key="struct_dialog_close"):
        _clear_structured_doc()
        st.rerun()


def _render_doc_structured(d):
    """按 FastAPI 控制台的顺序渲染一篇文档的结构化结果。"""
    title = _field_value(d, "title", "")
    if title:
        st.subheader(str(title))
    authors = _field_value(d, "authors", []) or []
    if authors:
        st.caption("作者：" + "、".join(str(a) for a in authors))

    abstract = _field_value(d, "abstract", "")
    if abstract:
        with st.expander("摘要", expanded=True):
            st.write(abstract)
    keywords = _field_value(d, "keywords", []) or []
    if keywords:
        st.markdown("**关键词**：" + "、".join(str(k) for k in keywords))

    headings = d.get("headings") or {}
    tree = headings.get("tree") or [] if isinstance(headings, dict) else []
    st.markdown("#### 文档结构")
    for h in tree:
        num = ("%s " % h.get("number")) if h.get("number") else ""
        bold = "**" if h.get("kind") == "title" else ""
        level = max(1, int(h.get("level") or 1))
        st.markdown("%s%s%s%s%s" % ("　" * (level - 1), bold, num, h.get("title") or "", bold))

    tables = d.get("tables") or []
    if tables:
        st.markdown("#### 表格（%d）" % len(tables))
        for tb in tables:
            cap = tb.get("caption") or "（无题注）"
            if tb.get("rows"):
                st.markdown("**%s**　%s行×%s列" % (cap, tb.get("n_rows"), tb.get("n_cols")))
                header = []
                seen = {}
                for i, h in enumerate(tb.get("header") or []):
                    col = clean_cell(h).strip() or ("列%d" % (i + 1))
                    if col in seen:
                        seen[col] += 1
                        col = "%s_%d" % (col, seen[col])
                    else:
                        seen[col] = 1
                    header.append(col)
                ncol = len(header)
                body = []
                for row in tb["rows"][1:]:
                    new_row = [clean_cell(cell) for cell in row]
                    while len(new_row) < ncol:
                        new_row.append("")
                    if len(new_row) > ncol:
                        new_row = new_row[:ncol]
                    body.append(new_row)
                if body and ncol > 0:
                    frame = pd.DataFrame(body, columns=header)
                elif body:
                    frame = pd.DataFrame(body)
                else:
                    frame = pd.DataFrame(columns=header)
                st.dataframe(frame, width="stretch", hide_index=True)
            else:
                st.markdown("- %s（仅识别到题注，未取到表格数据）" % cap)

    formulas = d.get("formulas") or []
    if formulas:
        st.markdown("#### 公式（%d）" % len(formulas))
        for f in formulas:
            num = "　(%s)" % f.get("number") if f.get("number") else ""
            st.code((f.get("value") or "") + num, language=None)

    refs = d.get("references") or {}
    items = refs.get("items") or [] if isinstance(refs, dict) else []
    if items:
        st.markdown("#### 参考文献（%s）" % (refs.get("count") or len(items)))
        for i, it in enumerate(items, 1):
            st.markdown("%d. %s" % (i, it))

    for ap in d.get("appendices") or []:
        with st.expander("附录：%s" % (ap.get("title") or "")):
            st.write(ap.get("content") or "")

    warnings = d.get("warnings") or []
    if warnings:
        with st.expander("⚠️ 未能识别的字段（%d）" % len(warnings)):
            for w in warnings:
                st.write("· " + str(w))

    src = d.get("extract_source") or {}
    det = d.get("field_details") or {}
    if src or d.get("model_used"):
        cn = {
            "rule": "规则解析",
            "model": "模型补全",
            "both": "规则+模型一致",
            "rejected_hallucination": "模型答案未通过核对，已丢弃",
        }
        with st.expander("🔎 字段来源（可追溯）"):
            if d.get("model_used"):
                st.caption("模型：%s" % d["model_used"])
            for field, source in src.items():
                if field == "model_error":
                    st.write("· 模型调用失败：%s" % source)
                    continue
                extra = ""
                if source == "rejected_hallucination":
                    extra = "（模型曾给出：%s）" % (det.get(field, {}) or {}).get("model")
                elif source == "model" and (det.get(field, {}) or {}).get("rule"):
                    extra = "（规则原值：%s）" % det[field]["rule"]
                st.write("· %s：%s%s" % (field, cn.get(source, source), extra))


def _render_docs_tab(user_level):
    head_l, head_r = st.columns([5, 1], vertical_alignment="bottom")
    with head_l:
        st.markdown(
            '<div class="section-head"><h2>文献库</h2>'
            "<p>只展示当前访问权限可见的未过期文档；过期或权限不足的文档仅做逻辑隐藏，不会被物理删除。</p></div>",
            unsafe_allow_html=True,
        )
    with head_r:
        if st.button("刷新", key="docs_refresh", use_container_width=True):
            load_docs_summary.clear()
            load_health.clear()
            st.rerun()

    keyword = st.text_input(
        "按文件名或标题筛选",
        key="docs_kw",
        placeholder="按文件名或标题筛选…",
        label_visibility="collapsed",
    )

    try:
        docs = load_docs_summary(user_level)
    except Exception as e:
        st.error("读取文献列表失败：%s: %s" % (type(e).__name__, e))
        return

    kw = (keyword or "").strip().lower()
    shown = [
        d for d in docs
        if not kw or kw in str(d.get("name") or "").lower() or kw in str(d.get("title") or "").lower()
    ]

    if not docs:
        st.info("库里目前没有未过期的文献。")
    elif not shown:
        st.info("没有匹配「%s」的文献。" % kw)
    else:
        cols = st.columns(3)
        for i, d in enumerate(shown):
            with cols[i % 3]:
                with st.container(border=True, key="doccard_%s" % d["name"]):
                    pages = ("%s 页" % d["page_count"]) if d.get("page_count") is not None else "页数未知"
                    time_text = d.get("time") or "未标注"
                    title_html = (
                        '<div class="doc-title">%s</div>' % esc(d["title"])
                        if d.get("title")
                        else '<div class="doc-title none">（未识别出标题）</div>'
                    )
                    st.markdown(
                        '<div class="doc-top">%s<span class="doc-pages">%s</span></div>%s'
                        '<div class="doc-name">%s</div>'
                        '<div class="doc-foot">有效期至 %s</div>'
                        % (permission_badge(d.get("permission")), esc(pages), title_html, esc(d["name"]), esc(time_text)),
                        unsafe_allow_html=True,
                    )
                    if st.button("查看结构", key="structbtn_%s" % d["name"], use_container_width=True):
                        st.session_state.structured_doc = d["name"]
                        st.rerun()

    target = st.session_state.get("structured_doc")
    if target:
        _structured_dialog(target, user_level)


# ── 检索调试 ──────────────────────────────────────────────────────────────
def _pct(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if v != v:  # NaN
        return 0.0
    return max(0.0, min(1.0, v)) * 100


def _score_row(label, cls, value):
    try:
        num = float(value)
    except (TypeError, ValueError):
        num = 0.0
    return (
        '<div class="score-row"><span>%s</span>'
        '<div class="track"><span class="%s" style="width:%.1f%%"></span></div>'
        '<span>%.4f</span></div>' % (esc(label), cls, _pct(num), num)
    )


def _render_search_tab(user_level):
    st.markdown(
        '<div class="section-head"><h2>检索调试</h2>'
        "<p>只做向量 + BM25 混合召回与融合排序，不调用生成模型，零 token 费用、结果可复现。</p></div>",
        unsafe_allow_html=True,
    )
    with st.form("search_form"):
        c1, c2, c3 = st.columns([5, 1.2, 1])
        with c1:
            query = st.text_input(
                "查询",
                key="search_query",
                placeholder="输入问题或关键词，例如：LoRA low-rank adaptation",
                label_visibility="collapsed",
            )
        with c2:
            k = st.number_input(
                "Top-k", min_value=1, max_value=50, value=10, step=1, key="search_k", label_visibility="collapsed"
            )
        with c3:
            submitted = st.form_submit_button("检索", type="primary", use_container_width=True)

    if submitted:
        q = (query or "").strip()
        if not q:
            st.session_state.search_state = {"error": "请先输入查询内容。"}
        else:
            t0 = time.time()
            try:
                hits = get_vctor().result_search(q, k=int(k), user_level=user_level)
                rows = []
                for hit in hits:
                    md = hit.get("metadata") or {}
                    rows.append({
                        "final_score": round(hit["final_score"], 4),
                        "vec_score": round(hit["vec_score"], 4),
                        "bm25_score": round(hit["bm25_score"], 4),
                        "source": md.get("source"),
                        "page": md.get("page_number"),
                        "language": md.get("language"),
                        "time": md.get("time"),
                        "permission": md.get("permission"),
                        "text": hit.get("text") or "",
                    })
                st.session_state.search_state = {
                    "query": q, "elapsed": time.time() - t0, "hits": rows, "error": None
                }
            except Exception as e:
                st.session_state.search_state = {"error": "检索失败：%s: %s" % (type(e).__name__, e)}

    state = st.session_state.get("search_state")
    if not state:
        return
    if state.get("error"):
        st.error(state["error"])
        return

    hits = state.get("hits") or []
    st.markdown(
        '<div class="search-meta">查询「%s」 · 命中 %d 条 · 用时 %.2f 秒 · 融合分 = 0.20 × BM25 + 0.80 × 余弦</div>'
        % (esc(state.get("query") or ""), len(hits), state.get("elapsed") or 0),
        unsafe_allow_html=True,
    )
    if not hits:
        st.info("没有召回任何文本块，换个关键词试试。")
        return

    blocks = []
    for i, h in enumerate(hits, 1):
        chips = []
        if h.get("source"):
            chips.append('<span class="chip" title="%s">%s</span>' % (esc(h["source"]), esc(h["source"])))
        if h.get("page") is not None:
            chips.append('<span class="chip soft">第 %s 页</span>' % esc(h["page"]))
        if h.get("language"):
            chips.append('<span class="chip soft">%s</span>' % esc(h["language"]))
        if h.get("time"):
            chips.append('<span class="chip soft">有效期 %s</span>' % esc(h["time"]))
        if h.get("permission"):
            chips.append(permission_badge(h["permission"]))
        blocks.append(
            '<article class="hit-card">'
            '<div class="hit-head"><span class="hit-rank%s">#%d</span>%s'
            '<span class="hit-final">%.4f</span></div>'
            "%s%s%s"
            '<pre class="hit-text">%s</pre></article>'
            % (
                " top" if i == 1 else "",
                i,
                "".join(chips),
                float(h.get("final_score") or 0),
                _score_row("融合分", "f-final", h.get("final_score")),
                _score_row("向量余弦", "f-vec", h.get("vec_score")),
                _score_row("BM25", "f-bm25", h.get("bm25_score")),
                esc(h.get("text") or ""),
            )
        )
    st.markdown("".join(blocks), unsafe_allow_html=True)


# ── 库状态 ────────────────────────────────────────────────────────────────
def _render_status_tab():
    head_l, head_r = st.columns([5, 1], vertical_alignment="bottom")
    with head_l:
        st.markdown(
            '<div class="section-head"><h2>库状态</h2>'
            "<p>展示向量库块数、未过期文档数与当前对话模型；首次加载约 1～2 秒，之后走进程内单例。</p></div>",
            unsafe_allow_html=True,
        )
    with head_r:
        if st.button("重新检测", key="status_refresh", use_container_width=True):
            load_health.clear()
            st.rerun()

    try:
        health = load_health()
    except Exception as e:
        st.error("读取库状态失败：%s: %s" % (type(e).__name__, e))
        return

    cards = [
        ("服务状态", health.get("status") or "—", True),
        ("文本块 chunks", health.get("chunks"), False),
        ("未过期文档 documents", health.get("documents"), False),
        ("对话模型 model", health.get("model") or "—", True),
    ]
    cols = st.columns(4)
    for col, (label, value, is_text) in zip(cols, cards):
        with col:
            st.markdown(
                '<div class="stat-card"><div class="stat-label">%s</div>'
                '<div class="stat-value%s">%s</div></div>'
                % (esc(label), " text" if is_text else "", esc(value)),
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="note-card"><h3>独立运行说明</h3>'
        "<p>本页面直接调用 <code>app/</code> 下的业务模块（<code>Knolege</code>、<code>vctor</code>、"
        "<code>main_agent</code>、<code>chat_sessions</code>），不经过 HTTP，也不依赖 FastAPI 进程；"
        "部署到 Streamlit Cloud 时只需 <code>streamlit run web.py</code>。"
        "FastAPI 控制台（<code>/ui/</code>）与这里功能一致，两边共用同一份 sqlite.db 会话记录。</p></div>",
        unsafe_allow_html=True,
    )


# ── 入口 ──────────────────────────────────────────────────────────────────
def render_console():
    st.set_page_config(
        page_title="科研小助手 · 文献库问答控制台",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CONSOLE_CSS, unsafe_allow_html=True)

    ss = st.session_state
    if "thread_id" not in ss:
        ss.thread_id = uuid.uuid4().hex[:8]
    if "history" not in ss:
        ss.history = []
    if "pending_task" not in ss:
        ss.pending_task = None
    if "uploader_nonce" not in ss:
        ss.uploader_nonce = 0
    if "structured_doc" not in ss:
        ss.structured_doc = None
    if "search_state" not in ss:
        ss.search_state = None
    if "pending_question" not in ss:
        ss.pending_question = None
    if "session_notice" not in ss:
        ss.session_notice = None

    # 顶栏：品牌 + 访问权限（所有页签共用）
    with st.container(key="topbar"):
        brand_col, level_col = st.columns([8, 1.5], vertical_alignment="center")
        with brand_col:
            st.markdown(
                '<div class="brand-row"><div class="brand-mark">文</div>'
                '<span class="brand-name">科研小助手</span>'
                '<span class="brand-sub">文献库问答控制台</span></div>',
                unsafe_allow_html=True,
            )
        with level_col:
            level_label = st.selectbox(
                "访问权限",
                LEVEL_OPTIONS,
                index=1,
                key="level_pick",
                help="当前访问权限：只能检索和看到权限不高于该等级的未过期文献",
            )

    user_level = LEVEL_MAP[level_label]
    if ss.get("_last_level") != user_level:
        ss["_last_level"] = user_level
        ss.structured_doc = None
        load_docs_summary.clear()

    tab_chat, tab_upload, tab_docs, tab_search, tab_status = st.tabs(
        ["问答", "文档入库", "文献库", "检索调试", "库状态"]
    )
    with tab_chat:
        _render_chat_tab(user_level)
    with tab_upload:
        _render_upload_tab()
    with tab_docs:
        _render_docs_tab(user_level)
    with tab_search:
        _render_search_tab(user_level)
    with tab_status:
        _render_status_tab()


if __name__ == "__main__":
    render_console()
