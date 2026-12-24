"""权限筛选的离线自测：不调模型 / embedding，不碰正式 Chroma 与 sqlite.db。

覆盖整条流程的代码落点：
    1. 权限规则：三档等级、can_access、非法值拒绝
    2. 输出校验纯函数：越权/未知文件名拦截、无权原文片段拦截、通用句子不误报
    3. 检索第一道过滤：向量路扩大候选 + BM25 路先过滤后取满 k + 权限以最新 metadata 为准
    4. 二次校验 recheck_hits：权限收紧 / 已删除的块在输入模型前被丢弃
    5. vctor.check_output：按最新库状态放行或拦截
    6. get_structured_all(user_level)：文档列表按等级过滤
    7. Rag.get_answer：上下文只包含二次校验后剩余的块
    8. RoutedAgent 输出门：chat / retrieval、invoke / stream 的拦截与放行、异常保守拦截
    9. 工具透传：tool_3 / tool_4 从 runtime.context 读取 user_level

跑法（项目根目录下）：
    python tests\\test_permission.py
"""
import os
import sys
import tempfile
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# 导入 vctor 会在模块级执行 Knolege()（打开 Chroma、读 bm25.pkl），
# 先把路径指到临时目录，保证离线、不碰正式库。
from app import config
_TMP = tempfile.mkdtemp(prefix="permission_test_")
config.bm25_cache = os.path.join(_TMP, "bm25_test.pkl")
config.persist_directory = os.path.join(_TMP, "chroma")
config.file_path_embedding = os.path.join(_TMP, "embedding.json")
config.file_path_summary = os.path.join(_TMP, "summary.json")
config.file_path_structured = os.path.join(_TMP, "structured.json")

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from app.api.schemas import IntentResult
from app.agent.router_agent import RoutedAgent
from app.rag import permission as P
from app.rag.rag import Rag
from app.rag.vctor import vctor_story_search


def meta(source, permission="public", page=1, time="永久"):
    return {
        "source": source,
        "page_number": page,
        "permission": permission,
        "time": time,
        "language": "英文",
    }


def doc(source, permission="public", page=1, text="x"):
    return SimpleNamespace(metadata=meta(source, permission, page), page_content=text)


def new_stub():
    """不跑 vctor_story_search.__init__ 的壳实例，供逐个方法做单元测试。"""
    return object.__new__(vctor_story_search)


# ───────────────────────── 1. 权限规则 ─────────────────────────
def test_levels():
    assert P.normalize_user_level(None) == "member"
    assert P.normalize_user_level("") == "member"
    assert P.normalize_user_level("member") == "member"
    try:
        P.normalize_user_level("admin")
    except ValueError:
        pass
    else:
        raise AssertionError("非法等级应直接报错")
    assert P.allowed_permissions("public") == ("public",)
    assert P.allowed_permissions("member") == ("public", "member")
    assert P.allowed_permissions("internal") == ("public", "member", "internal")
    assert P.can_access("public", "public") and P.can_access("public", "internal")
    assert not P.can_access("member", "public")
    assert P.can_access("member", "member") and P.can_access("member", "internal")
    assert not P.can_access("internal", "member")
    assert P.can_access(None, "member") and not P.can_access(None, "public")  # 缺失按默认 member
    assert not P.can_access("secret", "internal")  # 未知权限一律不可见
    print("1. 权限等级与 can_access ✓")


# ───────────────────────── 2. 输出校验纯函数 ─────────────────────────
def test_check_answer_permission():
    allowed = {"1910.10683v4.pdf"}
    # 只引用可见文件 → 放行
    ok, why = P.check_answer_permission(
        "答案是 8 块。\n检索文件来源以及页码：1910.10683v4.pdf 第3页", allowed
    )
    assert ok and why == "", (ok, why)
    # 引用无权 / 过期 / 不存在的文件 → 拦截
    for bad in ("1706.03762v1.pdf", "ghost.pdf"):
        ok, why = P.check_answer_permission("见 %s 第1页" % bad, allowed)
        assert not ok and why.startswith("cited_not_allowed:"), (bad, ok, why)
    # 无权文档的原文句子（>=16 字）逐字出现 → 拦截
    secret = "本文提出一种基于低秩分解的参数高效微调方法"
    ok, why = P.check_answer_permission(
        "作者提出，%s，效果很好。\n检索文件来源以及页码：1910.10683v4.pdf 第3页" % secret,
        allowed,
        forbidden_texts=["前言。" + secret + "。"],
        allowed_texts=["公开文档内容。"],
    )
    assert not ok and why == "content_overlap", (ok, why)
    # 同一句话在可见文档里也有 → 通用内容，不误报
    ok, why = P.check_answer_permission(
        "作者提出，%s，效果很好。" % secret,
        allowed,
        forbidden_texts=["前言。" + secret + "。"],
        allowed_texts=["公开文档也写了：" + secret],
    )
    assert ok, (ok, why)
    # 过短的片段不算泄漏
    ok, _ = P.check_answer_permission(
        "结论是低秩分解。", allowed,
        forbidden_texts=["本文提出一种基于低秩分解的参数高效微调方法"],
    )
    assert ok
    # 空回答直接放行
    assert P.check_answer_permission("", allowed)[0]
    print("2. 输出校验纯函数（文件名 / 原文片段 / 误报排除）✓")


# ───────────────────────── 3. 检索两路过滤 ─────────────────────────
class FakeVectorStore:
    def __init__(self, docs):
        self.docs = docs
        self.k_calls = []

    def similarity_search_with_score(self, query, k=10):
        self.k_calls.append(k)
        return [(d, 0.3) for d in self.docs[:k]]


class FakeBM25:
    def __init__(self, scores):
        self.scores = scores

    def get_scores(self, tokens):
        return list(self.scores)


def test_vector_filter_overfetch():
    # 前 3 个都是 member，public 排在第 4、5 位：只取 k 个会被无权块占满
    docs = [
        doc("m1.pdf", "member"),
        doc("m2.pdf", "member"),
        doc("m3.pdf", "member"),
        doc("p1.pdf", "public"),
        doc("p2.pdf", "public"),
    ]
    stub = new_stub()
    stub.vector_story = FakeVectorStore(docs)
    stub.kno = SimpleNamespace(bm25=None, bm25_corpus=[])
    vec, bm = vctor_story_search.hybrid_search_two(stub, "问题", k=2, user_level="public")
    assert stub.vector_story.k_calls == [6], stub.vector_story.k_calls  # k*3 扩大候选
    assert [d.metadata["source"] for d, _ in vec] == ["p1.pdf", "p2.pdf"]
    assert bm == []
    # member 可同时看到两档
    vec_m, _ = vctor_story_search.hybrid_search_two(stub, "问题", k=2, user_level="member")
    assert [d.metadata["source"] for d, _ in vec_m] == ["m1.pdf", "m2.pdf"]
    print("3a. 向量路：扩大候选后过滤，public 不被 member 块挤空 ✓")


def test_bm25_filter_and_fresh_permission():
    # bm25.pkl 里对 internal.pdf 的旧权限是 public，Chroma 最新已改为 internal；
    # 且最高分块就是 internal.pdf：必须按最新权限过滤，并在取满 k 前过滤
    chunk_metas = [
        dict(meta("internal.pdf", "public"), page_number=1),  # 旧快照
        dict(meta("pub1.pdf", "public"), page_number=2),
        dict(meta("pub2.pdf", "public"), page_number=3),
    ]
    fresh = {
        "internal.pdf": meta("internal.pdf", "internal"),
        "pub1.pdf": meta("pub1.pdf", "public"),
        "pub2.pdf": meta("pub2.pdf", "public"),
    }
    stub = new_stub()
    stub.vector_story = FakeVectorStore([])
    stub.kno = SimpleNamespace(
        bm25=FakeBM25([5.0, 4.0, 3.0]),
        bm25_corpus=[["甲"], ["乙"], ["丙"]],
        bm25_chunk_source=chunk_metas,
    )
    stub._source_metadata = lambda: fresh
    _, bm = vctor_story_search.hybrid_search_two(stub, "问题", k=1, user_level="public")
    assert len(bm) == 1, bm
    assert bm[0]["metadata"]["source"] == "pub1.pdf", bm[0]["metadata"]
    assert bm[0]["metadata"]["permission"] == "public"
    # internal 用户可见最高分的 internal.pdf，且 metadata 权限为最新值
    _, bm_int = vctor_story_search.hybrid_search_two(stub, "问题", k=1, user_level="internal")
    assert bm_int[0]["metadata"]["source"] == "internal.pdf"
    assert bm_int[0]["metadata"]["permission"] == "internal"
    print("3b. BM25 路：先过滤后取满 k，权限以 Chroma 最新 metadata 为准 ✓")


# ───────────────────────── 4. 二次校验 recheck_hits ─────────────────────────
def test_recheck_hits():
    # 召回快照里 b.pdf 还是 public，但当前 Chroma 已收紧为 member；c.pdf 已被删除
    fresh = {
        "a.pdf": meta("a.pdf", "public"),
        "b.pdf": meta("b.pdf", "member"),
    }
    stub = new_stub()
    stub._source_metadata = lambda: fresh
    hits = [
        {"text": "a", "metadata": meta("a.pdf", "public", page=1)},
        {"text": "b", "metadata": meta("b.pdf", "public", page=2)},
        {"text": "c", "metadata": meta("c.pdf", "public", page=3)},
    ]
    kept = vctor_story_search.recheck_hits(stub, hits, user_level="public")
    assert [h["metadata"]["source"] for h in kept] == ["a.pdf"]
    # member 用户保留 a、b（b 的 metadata 被更新为最新权限），c 仍被丢弃
    hits2 = [
        {"text": "a", "metadata": meta("a.pdf", "public")},
        {"text": "b", "metadata": meta("b.pdf", "public")},
        {"text": "c", "metadata": meta("c.pdf", "public")},
    ]
    kept2 = vctor_story_search.recheck_hits(stub, hits2, user_level="member")
    assert [h["metadata"]["source"] for h in kept2] == ["a.pdf", "b.pdf"]
    assert kept2[1]["metadata"]["permission"] == "member"
    print("4. 二次校验：权限收紧 / 已删除的块在输入模型前被丢弃 ✓")


# ───────────────────────── 5. vctor.check_output ─────────────────────────
class FakeOutputStore:
    def __init__(self, docs, metas):
        self.docs = docs
        self.metas = metas

    def get(self, include=None):
        return {"documents": list(self.docs), "metadatas": list(self.metas)}


def test_vctor_check_output():
    secret = "这是一段只应该出现在内部文献里的机密原文内容"
    stub = new_stub()
    stub.vector_story = FakeOutputStore(
        docs=["公开文献的内容。", secret],
        metas=[
            {"source": "pub.pdf", "permission": "public", "time": "永久"},
            {"source": "mem.pdf", "permission": "member", "time": "永久"},
        ],
    )
    ok, _ = vctor_story_search.check_output(stub, "见 pub.pdf 第1页", "public")
    assert ok
    ok, why = vctor_story_search.check_output(stub, "见 mem.pdf 第1页", "public")
    assert not ok and why.startswith("cited_not_allowed"), (ok, why)
    ok, why = vctor_story_search.check_output(stub, "据原文：%s。" % secret, "public")
    assert not ok and why == "content_overlap", (ok, why)
    ok, _ = vctor_story_search.check_output(stub, "见 mem.pdf 第1页", "member")
    assert ok
    print("5. vctor.check_output：按最新库状态放行 / 拦截 ✓")


# ───────────────────────── 6. 文档列表按等级过滤 ─────────────────────────
def test_get_structured_all_filter():
    import app.extract.paper_extractor as pe

    orig = pe.load_structured
    pe.load_structured = lambda: {
        "pub.pdf": {"title": {"value": "公开"}, "page_count": 1},
        "mem.pdf": {"title": {"value": "会员"}, "page_count": 2},
        "int.pdf": {"title": {"value": "内部"}, "page_count": 3},
        "old.pdf": {"title": {"value": "过期"}, "page_count": 4},
    }
    try:
        stub = new_stub()
        stub._source_metadata = lambda: {
            "pub.pdf": meta("pub.pdf", "public"),
            "mem.pdf": meta("mem.pdf", "member"),
            "int.pdf": meta("int.pdf", "internal"),
            "old.pdf": meta("old.pdf", "public", time="2020-01-01"),
        }
        assert set(vctor_story_search.get_structured_all(stub)) == {"pub.pdf", "mem.pdf", "int.pdf"}
        assert set(vctor_story_search.get_structured_all(stub, "public")) == {"pub.pdf"}
        assert set(vctor_story_search.get_structured_all(stub, "member")) == {"pub.pdf", "mem.pdf"}
        assert set(vctor_story_search.get_structured_all(stub, "internal")) == {"pub.pdf", "mem.pdf", "int.pdf"}
        assert vctor_story_search.get_structured_designate(stub, "mem.pdf", user_level="public") is None
    finally:
        pe.load_structured = orig
    print("6. get_structured_all(user_level)：文档列表与指定文档按等级过滤 ✓")


# ───────────────────────── 7. Rag.get_answer 二次校验 ─────────────────────────
class FakeChain:
    def __init__(self):
        self.payload = None

    def invoke(self, payload):
        self.payload = payload
        return "模型回答"


def test_rag_get_answer_recheck():
    fresh = {
        "a.pdf": meta("a.pdf", "public"),
        "b.pdf": meta("b.pdf", "member"),
    }
    stub_v = new_stub()
    stub_v._source_metadata = lambda: fresh
    stub_v.recheck_hits = lambda hits, user_level="public": vctor_story_search.recheck_hits(
        stub_v, hits, user_level
    )
    recorded = {}

    def fake_result_search(query, k=10, user_level="public"):
        recorded["user_level"] = user_level
        return [
            {"text": "公开原文A", "metadata": meta("a.pdf", "public", page=1)},
            # 召回快照还是 public，但当前 Chroma 已收紧为 member
            {"text": "受限原文B", "metadata": meta("b.pdf", "public", page=2)},
        ]

    stub_v.result_search = fake_result_search
    rag = object.__new__(Rag)
    rag.vector_story = stub_v
    rag.chain = FakeChain()
    res = Rag.get_answer(rag, "问题", user_level="public")
    assert recorded["user_level"] == "public"
    ctx = rag.chain.payload["context"]
    assert "公开原文A" in ctx and "受限原文B" not in ctx, ctx
    assert set(res["sources"]) == {"a.pdf"}, res["sources"]
    print("7. Rag.get_answer：先把等级传给检索，合并后二次校验再拼上下文 ✓")


# ───────────────────────── 8. RoutedAgent 输出门 ─────────────────────────
class FakeClassifier:
    def __init__(self, intent):
        self.result = IntentResult(intent=intent, confidence=0.9, reason="权限离线测试")

    def classify(self, question, history=None):
        return self.result


class FakeChatModel:
    def __init__(self, text):
        self.text = text

    def invoke(self, messages):
        return AIMessage(content=self.text)

    def stream(self, messages):
        yield AIMessageChunk(content=self.text[:2])
        yield AIMessageChunk(content=self.text[2:])


class FakeRetrievalAgent:
    def __init__(self, text):
        self.text = text
        self.saved = []

    def get_state(self, config):
        return SimpleNamespace(values={"messages": []})

    def update_state(self, config, values):
        self.saved.append(values)

    def invoke(self, inputs, config=None, context=None, **kwargs):
        return {"messages": [*inputs["messages"], AIMessage(content=self.text)]}

    def stream(self, inputs, config=None, context=None, stream_mode="messages", **kwargs):
        yield AIMessageChunk(content=self.text), {"langgraph_node": "model"}


CONFIG = {"configurable": {"thread_id": "perm-test"}}


def make_router(intent, text, checker=None):
    retrieval = FakeRetrievalAgent(text)
    chat = FakeChatModel(text)
    if checker is None:
        def checker(answer, user_level):
            return ("SECRET" not in answer), "stub"
    router = RoutedAgent(
        retrieval_agent=retrieval,
        chat_model=chat,
        intent_classifier=FakeClassifier(intent),
        output_checker=checker,
    )
    return router, retrieval, chat


def test_output_gate():
    inputs = {"messages": [HumanMessage("问题")]}

    # 检索同步：放行
    router, _, _ = make_router("retrieval", "正常回答")
    res = router.invoke(inputs, config=CONFIG, context={"use_web": False, "user_level": "member"})
    assert res["messages"][-1].content == "正常回答"

    # 检索同步：违规 → 统一拦截文案，且 checker 收到的是 member
    seen = []
    def checker(answer, user_level):
        seen.append((answer, user_level))
        return ("SECRET" not in answer), "stub"
    router, _, _ = make_router("retrieval", "SECRET 泄露内容", checker)
    res = router.invoke(inputs, config=CONFIG, context={"use_web": False, "user_level": "member"})
    assert res["messages"][-1].content == P.PERMISSION_BLOCK_NOTICE
    assert seen[-1] == ("SECRET 泄露内容", "member")

    # 不传 user_level → 按默认 member 传给校验器
    router, _, _ = make_router("retrieval", "正常回答", checker)
    router.invoke(inputs, config=CONFIG, context={"use_web": False})
    assert seen[-1][1] == "member"

    # 检索流式：违规 → 只下发一块拦截文案，原始内容不出现
    router, _, _ = make_router("retrieval", "SECRET 泄露内容")
    events = list(router.stream(inputs, config=CONFIG, context={"use_web": False, "user_level": "public"}))
    assert len(events) == 1
    assert events[0][0].content == P.PERMISSION_BLOCK_NOTICE
    assert events[0][1] == {"langgraph_node": "model", "route": "retrieval"}

    # 检索流式：放行 → 原事件原样转发（meta 不变）
    router, _, _ = make_router("retrieval", "正常回答")
    events = list(router.stream(inputs, config=CONFIG, context={"use_web": False}))
    assert "".join(c.content for c, _ in events) == "正常回答"
    assert events[0][1] == {"langgraph_node": "model"}

    # 闲聊同步：违规 → 返回拦截文案，并写回记忆的是拦截后的文案
    router, _, _ = make_router("chat", "SECRET 闲聊泄露")
    res = router.invoke(inputs, config=CONFIG, context={"use_web": False})
    assert res["messages"][-1].content == P.PERMISSION_BLOCK_NOTICE
    saved = router._retrieval_agent.saved[0]["messages"]
    assert saved[-1].content == P.PERMISSION_BLOCK_NOTICE

    # 闲聊流式：违规 → 只下发一块拦截文案，route=chat，且记忆写入拦截文案
    router, _, _ = make_router("chat", "SECRET 闲聊泄露")
    events = list(router.stream(inputs, config=CONFIG, context={"use_web": False}))
    assert len(events) == 1 and events[0][0].content == P.PERMISSION_BLOCK_NOTICE
    assert events[0][1] == {"langgraph_node": "model", "route": "chat"}
    assert router._retrieval_agent.saved[0]["messages"][-1].content == P.PERMISSION_BLOCK_NOTICE

    # 校验器抛异常：保守拦截（fail closed）
    def broken(answer, user_level):
        raise RuntimeError("checker down")
    router, _, _ = make_router("retrieval", "正常回答", broken)
    res = router.invoke(inputs, config=CONFIG, context={"use_web": False})
    assert res["messages"][-1].content == P.PERMISSION_BLOCK_NOTICE
    print("8. RoutedAgent 输出门：chat/retrieval、invoke/stream、异常保守拦截 ✓")


# ───────────────────────── 9. 工具透传 user_level ─────────────────────────
def test_tools_pass_user_level():
    from app.agent import tool_3, tool_4
    import app.rag.vctor as vctor_mod

    # tool_3：runtime.context 里的 user_level 传给 Rag.get_answer
    class FakeRag:
        def __init__(self):
            self.received = None
            self.vector_story = SimpleNamespace(
                kno=SimpleNamespace(chunk_lang_table=lambda: (_ for _ in ()).throw(RuntimeError("offline")))
            )

        def get_answer(self, query, search_queries=None, user_level=None):
            self.received = (query, search_queries, user_level)
            return {"answer": "答", "sources": {"a.pdf": [1]}}

    old_rag = tool_3.rag_instance
    fake_rag = FakeRag()
    tool_3.rag_instance = fake_rag
    try:
        runtime = SimpleNamespace(context={"user_level": "member"}, state={"messages": []})
        out = tool_3.local_search("问题", runtime)
        assert fake_rag.received == ("问题", ["问题"], "member"), fake_rag.received
        assert "a.pdf" in out
        runtime_default = SimpleNamespace(context={}, state={"messages": []})
        tool_3.local_search("问题", runtime_default)
        assert fake_rag.received[2] == "member", fake_rag.received
    finally:
        tool_3.rag_instance = old_rag

    # tool_4：按等级列文献
    class DocStub:
        def __init__(self):
            self.seen = None

        def get_structured_all(self, user_level=None):
            self.seen = user_level
            return {"ok.pdf": {"title": {"value": "一篇文献"}, "page_count": 5}}

    stub = DocStub()
    old_default = vctor_mod.default_vctor
    vctor_mod.default_vctor = lambda: stub
    try:
        text = tool_4.list_documents(SimpleNamespace(context={"user_level": "member"}))
        assert stub.seen == "member"
        assert "ok.pdf" in text and "共 1 篇" in text
    finally:
        vctor_mod.default_vctor = old_default
    print("9. 工具透传：tool_3 把 user_level 交给 get_answer，tool_4 按等级列文献 ✓")


if __name__ == "__main__":
    test_levels()
    test_check_answer_permission()
    test_vector_filter_overfetch()
    test_bm25_filter_and_fresh_permission()
    test_recheck_hits()
    test_vctor_check_output()
    test_get_structured_all_filter()
    test_rag_get_answer_recheck()
    test_output_gate()
    test_tools_pass_user_level()
    print("权限筛选离线测试完成：9 组全部通过，未调用真实 API。")
