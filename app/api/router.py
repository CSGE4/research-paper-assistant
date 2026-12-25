"""HTTP 路由：解析请求、调业务函数、把结果变成 JSON 或 SSE。

━━ 一次请求的完整路径 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    客户端 POST /search {"query": "LoRA", "k": 2}
        │
        ├─ uvicorn 收到 HTTP 请求
        ├─ Starlette 按路径找路由，找到下面 search() 这个函数
        ├─ FastAPI 把 JSON 体交给 schemas.SearchRequest 校验
        │     不合格 → 直接返回 422，函数体一行都不执行
        │     合格   → 得到一个 SearchRequest 对象
        ├─ 调用 _search_service().result_search(...)   ← 真正的业务
        ├─ 把返回的 list[dict] 拼成想要的 JSON 结构
        └─ FastAPI 转成 JSON、加 200、发回客户端

    这个文件只负责上面第 3 步到第 6 步之间的「翻译」工作，
    业务逻辑一行都没有：
        检索 在 app/rag/vctor.py
        问答 在 app/agent/qa.py
        智能体 在 app/agent/agent.py
        请求体的字段与约束 在 app/api/schemas.py

━━ 为什么本文件不自己造 app ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    这里只提供一个 router 对象，由 fastapi_web.py 挂到 app 上。
    好处有两个：
      1. 加 CORS、中间件、全局异常处理时，改的是装配层，不用在两百行路由里翻位置
      2. 测试可以把 router 挂到一个临时 app 上，不用启动整个入口

━━ 为什么所有业务 import 都写在函数里 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    vctor 被 import 的那一刻就会打开 Chroma、加载 bm25.pkl、建 DashScope 客户端；
    agent 被 import 的那一刻会建 sqlite 连接、造模型对象。
    如果写在模块顶层，会有两个后果：
      1. uvicorn --reload 每次改代码都重启进程，于是每改一个字就要重新付这 1~2 秒
         （打开向量库、读 1.2 MB 的 bm25.pkl、重新建 BM25 索引）
      2. .env 还没读就先建客户端，会拿到空 key，报一个跟真实原因无关的错
    所以用 lru_cache 做成「第一次真正用到才建」，见下面的单例区。
"""

import base64
import binascii
import functools
import json
import re
import threading
import typing
import uuid

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import RedirectResponse, StreamingResponse

from app.api.schemas import ChatRequest, SearchRequest, UploadConfirmRequest, UploadRequest
from app.rag.search_budget import LIMIT_NOTICE, is_refusal
# 会话与幂等账本：app.session 只依赖标准库，放顶层 import 没有启动成本
from app.session import get_session, idem_run

# 路由表本体。所有 @router.get / @router.post 都注册在这上面，
# 最后由 fastapi_web.py 里的 app.include_router(router) 挂出去。
router = APIRouter()


# ══════════════════════════════════════════════════════════════════
# SSE 实现
#
# SSE（Server-Sent Events）的协议就一句话：
#   一个 HTTP 响应不结束，服务端一直往里写「一条一条记录」，客户端读到一条处理一条。
#
# 一条记录的格式（注意空行是分隔符，不能省）：
#     event: delta\\n          ← 事件名，客户端按它决定怎么处理
#     data: {"text":"答"}\\n   ← 内容，必须是字符串（所以这里要 json.dumps）
#     \\n                      ← 空行 = 这条记录结束
#
# 实际发出去的字节长这样（一次 delta）：
#     event: delta\\ndata: {"text": "LoRA "}\\n\\n
#
# 和 WebSocket 的区别：SSE 是单向的（服务端 → 客户端）、纯文本、走普通 HTTP，
# 不需要握手升级、不需要心跳。这里只需要「服务端慢慢说」，用 SSE 就够了。
# ══════════════════════════════════════════════════════════════════

def _sse(event, data):
    """把一条事件拼成 SSE 的字节格式。

    data 用 ensure_ascii=False：中文直接发原文，不转成 \\uXXXX。
    转成转义序列虽然也合法，但抓包和日志里全是乱码，排查时很痛苦；
    而且体积会大 5 倍左右（一个汉字变成 6 个字符）。
    """
    return "event: %s\ndata: %s\n\n" % (event, json.dumps(data, ensure_ascii=False))


def _events(req, thread_id):
    """同步生成器：把 agent 的流式输出翻译成 SSE 事件。

    为什么这里不能写成 async def：
      agent.stream 是阻塞调用（内部同步等模型返回）。如果写成 async def，
      它会占住事件循环，整个服务在这几秒里没法处理别的请求。
      写成普通函数返回同步生成器，Starlette 会自动把它放进线程池逐条取，
      每条 yield 之间不占用事件循环。这是「用同步写法拿到并发安全」的标准做法。

    为什么只取 langgraph_node == "model"：
      stream_mode="messages" 会把图里每个节点产出的消息都吐出来。
      工具节点（local_search）产出的内容是检索到的原文块，几千字，
      用户不需要看到它们——直接转发的话页面上会先刷一大段论文原文。
      "model" 是真正生成回答的那个节点。

    为什么跳过带 tool_call_chunks 的块：
      模型决定调工具时也会产出正文，通常是「让我先查一下」这类过渡语。
      这些不进入最终答案，转发出去会变成一句莫名其妙的半截话。

    为什么撞上限的替换放在这里而不是每吐一条时判断：
      中间件那句英文提示是完整答案的一部分，只有等整段收完才知道它是不是「没答出来」。
      所以先攒进 answer，最后用和 qa.ask 完全相同的 is_refusal 判一次。
      两条路共用同一个判定函数，才不会出现「同步接口说人话、流式接口说英文」。
    """
    from langchain.messages import HumanMessage

    yield _sse("start", {"thread_id": thread_id, "use_web": req.use_web})

    answer = ""
    try:
        for chunk, meta in _main_agent().stream(
            {"messages": [HumanMessage(req.question)]},
            # config 里的 thread_id 决定接哪段记忆，和 /chat 的身份必须一致
            config={"configurable": {"thread_id": thread_id}},
            # context 是这一轮的行为开关，use_web 会被 pick_prompt 读走，
            # 决定用「只查库」还是「允许联网」那套提示词；
            # user_level 会被检索工具和输出校验读走，决定能看哪些权限的文档
            context={"use_web": req.use_web, "user_level": req.user_level},
            stream_mode="messages",
        ):
            # 只取 model 节点：工具节点的内容（检索到的原文块）不是给用户看的
            if meta.get("langgraph_node") != "model":
                continue
            # 带 tool_call_chunks 说明这一轮在点工具，它的正文只是「让我先查一下」这类过渡语
            if getattr(chunk, "tool_call_chunks", None):
                continue
            piece = chunk.content
            if not piece:
                continue
            # 有的模型把 content 返回成分段列表（多模态格式），统一转成字符串
            if not isinstance(piece, str):
                piece = str(piece)
            answer += piece
            yield _sse("delta", {"text": piece})
    except Exception as e:
        # 流已经开始了（200 和响应头都发出去了），没法再改 HTTP 状态码，
        # 只能用一条 error 事件告诉客户端「后面没有了，这是原因」。
        yield _sse("error", {"error": "%s: %s" % (type(e).__name__, e)})
        return

    # 和 qa.ask 用同一个判定函数：撞上限的提示只在一处定义，两条路口径才对得上
    if answer and is_refusal(answer):
        answer = LIMIT_NOTICE
    yield _sse("done", {"thread_id": thread_id, "answer": answer})


# ══════════════════════════════════════════════════════════════════
# 单例区
#
# lru_cache(maxsize=1) 在这里当「延迟加载的全局变量」用：
#   第一次调用 → 执行函数体，把结果缓存起来
#   之后每次调用 → 直接返回同一个对象，函数体不再执行
# maxsize=1 表示只缓存一个结果，正好对应「全局只有一个」。
#
# 为什么不直接写成模块级的 `SERVICE = build()`：
#   那就又回到「import 时就要构建」的老问题，--reload 一次付一次代价。
# 为什么不用全局变量 + if None 判断：
#   效果一样，但 lru_cache 不用自己管理状态，也没有「两个线程同时进来建两个」的竞态
#   （lru_cache 内部加锁；虽然这里单进程单线程也碰不到，但不必留这个坑）。
# ══════════════════════════════════════════════════════════════════
@functools.lru_cache(maxsize=1)
def _search_service():
    """检索层。构造一次要打开向量库、加载 bm25.pkl，所以全程只建一个。

    返回的是 vctor_story_search 的实例（注意它名字长得像函数，其实是个类）。
    这个实例内部持有着 Chroma 客户端和 BM25 索引，重建一次要 1~2 秒，
    所以绝对不能在每次请求里新建。
    """
    from app.rag import vctor
    return vctor.default_vctor()


@functools.lru_cache(maxsize=1)
def _main_agent():
    """智能体。agent.py 里 main_agent 已经是造好的对象，这里只是延迟 import。

    注意 import 这个动作本身就有成本：app.agent.agent 在模块级会连 sqlite、
    造 ChatOpenAI 对象。所以这里延迟的是 import，不是「造 agent」。
    """
    from app.agent.agent import main_agent
    return main_agent


# ══════════════════════════════════════════════════════════════════
# 会话 id
# ══════════════════════════════════════════════════════════════════
def _new_thread_id():
    """生成一个新的会话 id：8 位十六进制，例如 "a3f9c1d2"。

    这个 id 决定了「接哪一段对话记忆」——它会被传给 LangGraph 的 SqliteSaver，
    作为 sqlite.db 里 checkpoints / writes 两张表的分区键。
    同一个 id = 接上之前那段对话；换一个 = 完全失忆重来。
    （完整机制见 app/api/schemas.py 里 ChatRequest.thread_id 那段注释。）

    为什么取 8 位：
      uuid4 是 32 位十六进制，截前 8 位约 43 亿种可能，对单人使用的库完全够，
      而且日志、截图、手抄都方便。碰撞会导致两段对话串味，概率极低但不为零。

    为什么和 pages/app.py 保持一致：
      页面那边也用 `str(uuid.uuid4())[:8]`。两边格式一样，
      日志里看到 8 位 id 就能立刻判断是哪条路产生的。
    """
    return uuid.uuid4().hex[:8]


# ══════════════════════════════════════════════════════════════════
# 路由
#
# 一共 6 个。前 3 个只读、不花钱；后 3 个里 /chat 和 /chat/stream 会调模型。
#   GET  /            跳转到 /docs（方便手点，不进 OpenAPI 文档）
#   GET  /health      存活检查 + 库状态          不花钱
#   GET  /documents   列出库里有哪些文献          不花钱
#   POST /search      只检索，不生成              不花钱  ← 调检索参数时用这个
#   POST /chat        同步问答，等完整回答        花钱
#   POST /chat/stream 流式问答（SSE）             花钱
# ══════════════════════════════════════════════════════════════════
@router.get("/sessions", summary="列出所有对话会话")
def list_sessions():
    """列出 sqlite.db 检查点里的全部对话线程，按最近更新时间倒序。

    每条给出 thread_id、最后更新时间、消息数、首个问题（标题）和最后一条预览；
    只读检查点，不触发检索，也不改库。前端「问答」页左侧会话栏用它绘制列表。
    """
    from app.chat_sessions import list_sessions as read_sessions
    try:
        items = read_sessions()
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail="读取会话列表失败：%s: %s" % (type(e).__name__, e),
        )
    return {"count": len(items), "sessions": items}


@router.get("/sessions/{thread_id}/messages", summary="回放某个会话的历史问答")
def session_messages(thread_id: str):
    """按顺序返回某个 thread_id 的干净历史（只含用户消息和最终回答）。

    返回 {thread_id, count, messages: [{role, text}]}；线程不存在或没有问答时 404。
    拿到 thread_id 后前端把它填回 thread_id 继续提问，就能续接该会话的记忆。
    """
    from app.chat_sessions import get_session_messages
    try:
        messages = get_session_messages(thread_id)
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail="读取会话历史失败：%s: %s" % (type(e).__name__, e),
        )
    if not messages:
        raise HTTPException(status_code=404, detail="会话不存在或没有可回放的历史消息")
    return {"thread_id": thread_id, "count": len(messages), "messages": messages}


@router.get("/", include_in_schema=False)
def index():
    """根路径直接送去交互文档，访问 127.0.0.1:8000 不至于看到一片 404。

    `include_in_schema=False` 是把它排除在 /docs 的接口列表之外——
    它不是一个业务接口，只是个人工访问时的跳板，列进文档反而占位置。
    RedirectResponse 默认返回 307（临时重定向），会保留原来的请求方法，
    对 GET 来说和 302 没区别。
    """
    return RedirectResponse("/docs")


@router.get("/health", summary="存活检查 + 库状态")
def health():
    """给部署探针用的接口，顺便回答「库里有多少东西」。

    返回里三个字段的来历：
      chunks     向量库里实际有多少条记录（数 ids 的长度，不依赖文件）
      documents  结构化结果里有几篇未过期文档（期限取 Chroma metadata）
      model      当前用的对话模型名。这里是硬编码的字符串，改模型时记得同步改
                 （它只是个展示字段，不影响实际调用——真正用哪个模型在
                  app/agent/agent.py 里构造 ChatOpenAI 的地方）

    注意第一次调用有成本：会把向量库和 BM25 索引加载起来（约 1~2 秒），
    之后走 _search_service() 的单例，不再重复。所以探针第一次探可能稍慢，
    这是正常的，不是接口卡了。
    """
    service = _search_service()
    ids = service.get_all()["ids"]
    docs = service.get_structured_all()
    return {
        "status": "ok",
        "chunks": len(ids),
        "documents": len(docs),
        "model": "qwen3.8-flash",           #标记
    }


@router.get("/documents", summary="库里有哪些文献")
def documents(user_level: typing.Literal["public", "member", "internal"] = "member"):
    """读取结构化结果和 Chroma metadata，只列未过期、且当前访问权限可见的文档，不调生成模型。

    和 /health 一样会初始化检索层；过期或权限不足的文档只是不展示，不会在这里物理删除。
    user_level 是查询参数（public / member / internal），不传按默认 member（第二档）处理。

    返回里 title 可能为 None：结构化抽取认不出的标题就是 None，
    不要当成空字符串——前端据此决定要不要显示标题。
    """
    docs = _search_service().get_structured_all(user_level=user_level)
    items = []
    for name in sorted(docs):
        info = docs.get(name) or {}
        title = info.get("title") or {}
        items.append({
            "name": name,
            "title": (title.get("value") or "").strip() or None,
            "page_count": info.get("page_count"),
            "time": info.get("time"),
            "permission": info.get("permission"),
        })
    return {"count": len(items), "documents": items}


def _field_value(info, key, default):
    """结构化结果里的 title / authors / abstract / keywords 是 {"value": ...} 包装。"""
    field = info.get(key)
    if isinstance(field, dict):
        return field.get("value", default)
    return default if field is None else field


@router.get("/documents/{name}/structured", summary="某篇文献的结构化抽取结果")
def document_structured(
    name: str,
    user_level: typing.Literal["public", "member", "internal"] = "member",
):
    """读取某篇未过期、且当前访问权限可见文献的结构化结果（给控制台「查看结构」用）。

    复用 get_structured_designate 的过期 + 权限过滤：不存在、已过期或无权一律 404，
    不泄露文档是否存在。只返回展示需要的字段，不带 pages / sections / figures 等大块；
    不调生成模型，但和 /documents 一样会初始化检索层。
    """
    info = _search_service().get_structured_designate(name, user_level=user_level)
    if not info:
        raise HTTPException(status_code=404, detail="文献不存在、已过期或当前访问权限不可见")
    headings = info.get("headings") or {}
    references = info.get("references") or {}
    return {
        "name": name,
        "title": (_field_value(info, "title", "") or "").strip(),
        "authors": _field_value(info, "authors", []) or [],
        "abstract": _field_value(info, "abstract", "") or "",
        "keywords": _field_value(info, "keywords", []) or [],
        "page_count": info.get("page_count"),
        "time": info.get("time"),
        "permission": info.get("permission"),
        "headings": headings.get("tree") or [],
        "tables": info.get("tables") or [],
        "formulas": info.get("formulas") or [],
        "references": {
            "count": references.get("count") or 0,
            "items": references.get("items") or [],
        },
        "appendices": info.get("appendices") or [],
        "warnings": info.get("warnings") or [],
        "extract_source": info.get("extract_source") or {},
        "field_details": info.get("field_details") or {},
        "model_used": info.get("model_used"),
    }


@router.post("/search", summary="只检索，不生成回答")
def search(req: SearchRequest):
    """两路召回 + 融合排序，返回 Top-k 文本块。

    为什么这个接口值得单独存在：
      它不调用大模型，所以便宜、快（实测 0.5~1.3 秒），而且结果完全可复现。
      调 α、调切块、换 embedding 时，用它看「召回到底对不对」，
      比对着一段生成出来的答案猜要可靠得多。花不花钱这件事差别很大——
      /chat 一次可能 10~20 秒、几个 token 费用，这个接口一秒内出结果且零成本。

    返回三个分数的用途（结果看起来怪的时候靠它们定位问题）：
      final_score  = 0.2 × f(bm25) + 0.8 × 余弦，最终的排序依据
      vec_score    向量那一路的余弦相似度，0.7 以上通常算语义接近
      bm25_score   关键词那一路的原始分（已归一化过）。它会大量出现 0.0，
                   含义是「这块没被 BM25 那一路召回」，不是「完全不相关」

    出错时返回 502 而不是 500：
      检索失败几乎都是上游（向量库、embedding 接口）的问题，
      502 表达的是「我这个网关背后的下游坏了」，比自己内部出 bug 更准确。
      detail 里带上异常类型，方便区分是网络问题还是代码问题。
    """
    try:
        hits = _search_service().result_search(req.query, k=req.k, user_level=req.user_level)
    except Exception as e:
        raise HTTPException(status_code=502, detail="检索失败：%s: %s" % (type(e).__name__, e))

    return {
        "query": req.query,
        "count": len(hits),
        "results": [
            {
                "final_score": round(hit["final_score"], 4),
                "vec_score": round(hit["vec_score"], 4),
                "bm25_score": round(hit["bm25_score"], 4),
                "source": hit["metadata"].get("source"),
                "page": hit["metadata"].get("page_number"),
                "language": hit["metadata"].get("language"),
                "time": hit["metadata"].get("time"),
                "permission": hit["metadata"].get("permission"),
                "text": hit["text"],
            }
            for hit in hits
        ],
    }


# ══════════════════════════════════════════════════════════════════
# 文档入库
#
# 对应 Streamlit 首页 web.py 的「上传 PDF 并入库」流程，业务全部复用
# app/rag/knolege.py，这里只做三件事：
#   1) 校验请求（文件名、base64、期限、权限）
#   2) 调 upload_str_pdf / real_save_pdf，把三种返回形态翻译成 JSON
#   3) 撞到相似文档时把任务挂起，等 /upload/confirm 做决定
#
# 和 web.py 的一处差异：web.py 把 pending_task 存在 st.session_state；
# 这里挂在各会话自己的 session.pending_uploads 里（重启即丢失，丢的只是待确认
# 状态，不涉及任何已写入的数据）。任务按 session_id 隔离，confirm 只能看到本会话
# 的任务，别的会话拿到 upload_id 也确认不了。
# ══════════════════════════════════════════════════════════════════
@functools.lru_cache(maxsize=1)
def _upload_service():
    """入库用的 Knolege 实例。

    和 _search_service() 是两个对象：和项目原设计一致（web.py 每个会话一个
    Knolege，vctor.py 一个 Knolege）。共享状态（BM25 索引、块语言缓存）
    都挂在 Knolege 类属性上，所以入库后检索侧能立刻看到新块。
    """
    from app.rag.knolege import Knolege
    return Knolege()


# 挂起的相似文档任务挂在 session.pending_uploads 上：{upload_id: {...}}。
# 上传和确认都要改库（删旧文档、写新文档），用一把锁串行化，避免两个请求
# 同时入库把 md5.txt / embedding.json 写坏。只锁上传路径，不影响 /chat。
_UPLOAD_LOCK = threading.Lock()


def _clean_idempotency_key(value):
    """把幂等键收拾干净。

    FastAPI 请求里拿到的是 str 或 None；测试或脚本直接调用路由函数时，默认值是一个
    Header 对象，这里按「没传」处理，避免把 Header 当成 key 去调 .strip()。
    """
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _agent_message_text(result):
    """从 upload_str_pdf 返回的 agent 结果里取最后一条消息的文本。"""
    if isinstance(result, dict):
        messages = result.get("messages") or []
        if messages:
            last = messages[-1]
            content = last.get("content") if isinstance(last, dict) else getattr(last, "content", None)
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, str):
                        parts.append(part)
                    elif isinstance(part, dict) and part.get("text"):
                        parts.append(str(part["text"]))
                content = "".join(parts)
            if content is not None:
                return str(content)
    return str(result)


def _parse_agent_suggestion(text):
    """从模型回复里抠出 sim_desc / action / reason，失败返回 None。

    逻辑与 web.py 的 parse_agent_json 保持一致：先找 ```json 代码块，
    找不到再按大括号兜底；中文引号替换成英文引号后再解析。
    """
    match = re.search(r"```json(.*?)```", text, re.S)
    if match:
        candidate = match.group(1).strip()
    else:
        match = re.search(r"(\{.*?\})", text, re.S)
        if not match:
            return None
        candidate = match.group(1).strip()
    candidate = candidate.replace("“", '"').replace("”", '"')
    try:
        data = json.loads(candidate)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or not {"sim_desc", "action", "reason"}.issubset(data.keys()):
        return None
    return {key: str(data.get(key, "")) for key in ("sim_desc", "action", "reason")}


@router.post("/upload", summary="上传 PDF 并入库")
def upload(
    req: UploadRequest,
    idempotency_key: str | None = Header(
        default=None,
        alias="Idempotency-Key",
        description=(
            "可选幂等键。同会话内同一个 key 重复到达会直接重放首次响应，不再重复入库；"
            "不带时每次请求生成新 key（内容重复仍由 MD5 兜底）"
        ),
    ),
):
    """上传一份 PDF：解析 → 查重 → 相似度判断 → 入库或挂起等待确认。

    返回 status 有三种：
      duplicate  MD5 命中，内容完全重复，什么都没做
      saved      无相似文档，已经入库完成
      pending    命中相似文档（相似度 ≥ 0.8），还没写库；带 upload_id 和智能体建议，
                 由客户端调 /upload/confirm 三选一（overwrite / keep_both / cancel）

    耗时较长（解析 + embedding + 切块 + 结构化抽取，可能数十秒），
    前端需要提示用户不要重复提交。出错返回 502，detail 带异常类型。

    幂等：
      带 Idempotency-Key（或同一会话内同 key）重试时，直接返回账本里上次的响应，
      不重复解析、不重复调模型、不重复写库；首次失败（502 等）不缓存结果，可用同 key 重试。
      不带 key 时每次生成新 key，只靠 MD5 查重兜底状态不重复。
    """
    filename = req.filename.replace("\\", "/").split("/")[-1].strip()
    if not filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="目前仅支持 .pdf 文件入库（txt / csv 目前只是预留入口）")

    from app.rag.knolege import normalize_expiry
    try:
        expiry = normalize_expiry(req.time)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="过期时间格式不对：应为 YYYY-MM-DD 或「永久」")

    content = "".join(req.content.split())
    if content.startswith("data:") and "," in content:
        content = content.split(",", 1)[1]
    try:
        base64.b64decode(content, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="content 不是合法的 base64 字符串")

    # 会话隔离幂等账本；不传 session_id 时落到 default 会话（兼容老客户端）
    sess = get_session(req.session_id)
    # 不带 key 就每次生成新的：避免「删了再传同一篇」被误判成重放
    key = _clean_idempotency_key(idempotency_key) or uuid.uuid4().hex

    def _do_upload():
        with _UPLOAD_LOCK:
            try:
                result, old_file_name, new_file_name = _upload_service().upload_str_pdf(
                    content,
                    filename=filename,
                    time=expiry,
                    permission=req.permission,
                    # 业务层用同一个逻辑 key 的派生键记账：路由层负责重放完整响应，
                    # 业务层负责即使被别处直接调用也不重复写入
                    session=sess,
                    idempotency_key="%s:upload_str_pdf" % key,
                )
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(
                    status_code=502,
                    detail="入库失败：%s: %s" % (type(e).__name__, e),
                )

            # 形态一：MD5 命中，完全重复
            if result is False:
                return {
                    "status": "duplicate",
                    "filename": filename,
                    "session_id": sess.session_id,
                    "message": "该文件 MD5 已存在，内容完全重复，已跳过本次上传",
                }

            # 形态二：无相似文档，已经入库
            if result is True:
                return {
                    "status": "saved",
                    "filename": new_file_name,
                    "old_filename": None,
                    "time": expiry,
                    "permission": req.permission,
                    "session_id": sess.session_id,
                    "message": "文档入库完成，无相似文档",
                }

            # 形态三：命中相似文档，挂起等确认（还没有写库）
            raw_text = _agent_message_text(result)
            upload_id = uuid.uuid4().hex[:12]
            sess.pending_uploads[upload_id] = {
                "old_filename": old_file_name,
                "new_filename": new_file_name,
                "content": content,
                "time": expiry,
                "permission": req.permission,
            }
            return {
                "status": "pending",
                "upload_id": upload_id,
                "old_filename": old_file_name,
                "new_filename": new_file_name,
                "time": expiry,
                "permission": req.permission,
                "session_id": sess.session_id,
                "suggestion": _parse_agent_suggestion(raw_text),
                "suggestion_raw": raw_text[:1000],
                "message": "检测到相似文档，等待确认后再入库",
            }

    return idem_run(
        sess,
        key,
        "upload",
        {"filename": filename, "time": expiry, "permission": req.permission},
        _do_upload,
    )


@router.post("/upload/confirm", summary="确认相似文档的处理方式")
def upload_confirm(
    req: UploadConfirmRequest,
    idempotency_key: str | None = Header(
        default=None,
        alias="Idempotency-Key",
        description=(
            "可选幂等键。不传时默认用 confirm:{upload_id}:{action} 作为确定性 key，"
            "同一确认的重复点击 / 超时重试会重放首次响应"
        ),
    ),
):
    """对挂起任务做决定：

    overwrite  覆盖旧文档入库。同名必须「先删旧再写新」（块数可能变少，
               不删会残留旧的高编号块）；不同名反过来「先写新、成功后再删旧」。
    keep_both  两篇全部保留，直接入库。
    cancel     取消本次上传，什么都没写过，直接丢弃挂起任务。

    失败时把任务放回本会话的挂起表，允许用户重试或改选。
    任务不存在（或不属于本会话）返回 404。

    幂等：
      同 key 重复到达直接重放首次响应——任务已被消费也不会再报 404，也不会重复写库
      或重复删旧文档；失败时任务放回挂起表，账本记 UNKNOWN，可用同 key 重试，
      其中已成功的子步骤（如已写入的新文档）由业务层账本直接重放，不会重做。
    """
    sess = get_session(req.session_id)
    # 没带 key 时用 upload_id + action 兜底：一次确认只对应一个 upload_id，
    # 重复点击 / 超时重试自然命中同一条记录；换个 action 是不同的逻辑决定。
    key = _clean_idempotency_key(idempotency_key) or (
        "confirm:%s:%s" % (req.upload_id, req.action)
    )

    def _do_confirm():
        with _UPLOAD_LOCK:
            # 只在本会话的挂起表里找：别的会话即使拿到 upload_id 也只会得到 404
            task = sess.pending_uploads.pop(req.upload_id, None)
            if task is None:
                raise HTTPException(status_code=404, detail="待确认任务不存在或已失效，请重新上传该文件")

            service = _upload_service()
            if req.action == "cancel":
                # temp_pdf 按 session + 文件名存，取消时清的是本会话那一份
                from app.rag.knolege import temp_cache_key
                service.temp_pdf.pop(temp_cache_key(task["new_filename"], sess.session_id), None)
                return {
                    "status": "cancelled",
                    "action": "cancel",
                    "session_id": sess.session_id,
                    "message": "已取消，本次文件不会入库",
                }

            same_name = task["old_filename"] == task["new_filename"]
            try:
                if req.action == "overwrite" and same_name:
                    service.delete_file(
                        task["old_filename"],
                        session=sess,
                        idempotency_key="%s:delete_file" % key,
                    )
                saved, _, saved_name = service.real_save_pdf(
                    task["new_filename"],
                    task["content"],
                    time=task.get("time"),
                    permission=task.get("permission", "member"),
                    session=sess,
                    idempotency_key="%s:real_save_pdf" % key,
                )
                if saved is not None and req.action == "overwrite" and not same_name:
                    service.delete_file(
                        task["old_filename"],
                        session=sess,
                        idempotency_key="%s:delete_file" % key,
                    )
            except Exception as e:
                sess.pending_uploads[req.upload_id] = task
                raise HTTPException(
                    status_code=502,
                    detail="入库失败：%s: %s" % (type(e).__name__, e),
                )

            if saved is None:
                sess.pending_uploads[req.upload_id] = task
                raise HTTPException(status_code=502, detail="待入库的解析结果已丢失，请重新上传这个文件")

            return {
                "status": "saved",
                "action": req.action,
                "filename": saved_name,
                "removed_old": task["old_filename"] if req.action == "overwrite" else None,
                "session_id": sess.session_id,
                "message": "操作完成：已覆盖旧文档，新文档入库成功" if req.action == "overwrite"
                           else "操作完成：新旧文档全部入库",
            }

    return idem_run(
        sess,
        key,
        "upload_confirm",
        {"upload_id": req.upload_id, "action": req.action},
        _do_confirm,
    )


@router.post("/chat", summary="问一句，等完整回答")
def chat(req: ChatRequest):
    """同步问答：跑完一轮，一次性返回最后那句话。

    走 qa.ask() 而不是直接调 agent，原因是 qa.ask 多做了一件事：
    把「撞到检索次数上限」时中间件吐出的那句英文
        'local_search' tool call limit reached: run limit exceeded (7/6 calls)
    换成中文提示。不换的话那句话会直接变成最终答案显示给用户。

    返回 {thread_id, answer}：
      thread_id 一定要留着。下一轮多带对话时把它原样传回来，
      否则服务端会当成新会话，模型就「忘了」刚才聊过什么。
      （第一次请求不传它，这里会自动生成并返回。）

    耗时：一次问答实测 10~20 秒；要查表、反复换关键词的问题可能一分钟以上。
    所以这个接口不适合拿来做「输入即搜索」的交互，那种场景用 /chat/stream。

    出错时 502，detail 带上异常类型和消息。不吞异常：
    排查问题时最怕的是「返回了个看起来正常的空字符串」。
    """
    from app.agent.qa import ask

    # 客户端没带 id 就新开一个。注意 `or` 的含义：None 和 "" 都会走到新建分支——
    # 但 schemas 里已经把空串挡在 422 了，所以这里实际只会是 None 触发。
    thread_id = req.thread_id or _new_thread_id()
    try:
        answer = ask(req.question, thread_id, use_web=req.use_web, user_level=req.user_level)
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail="这一轮没有跑完：%s: %s" % (type(e).__name__, e),
        )
    return {"thread_id": thread_id, "answer": answer}


@router.post("/chat/stream", summary="问一句，边生成边返回（SSE）")
def chat_stream(req: ChatRequest):
    """流式问答，Content-Type 是 text/event-stream。

    ── 事件序列 ──────────────────────────────────────────────────
        start   {"thread_id": ..., "use_web": ...}   连接建立，先告诉你会话 id
        delta   {"text": "..."}                      正文片段，可能几十条
        done    {"thread_id": ..., "answer": "完整回答"}
        error   {"error": "..."}                     出错时替代 done

        start 一定要放在最前面：客户端可能在第一段正文之前就要显示会话 id，
        而且如果这一轮中途断了，也只有 start 里那个 id 能拿去续接。

    ── 客户端例子 ────────────────────────────────────────────────
        curl -N -X POST http://127.0.0.1:8000/chat/stream \\
             -H "Content-Type: application/json" \\
             -d "{\\"question\\":\\"LoRA 的秩 r 一般取多少？\\"}"
        -N 是关掉 curl 的缓冲，不加的话你看到的还是「一次性吐完」。

    ── 两个响应头各自解决什么 ────────────────────────────────────
        Cache-Control: no-cache    别让浏览器/中间层把这个流缓存下来，
                                   否则第二次请求可能收到上一次的旧内容
        X-Accel-Buffering: no      专给 nginx 的。不写它，nginx 会先把整个流
                                   缓冲完再一起发，症状和同步接口一模一样——
                                   日志里能看到分片生成，浏览器却干等到最后
    """
    thread_id = req.thread_id or _new_thread_id()
    return StreamingResponse(
        _events(req, thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )