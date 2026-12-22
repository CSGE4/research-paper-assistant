"""离线自测：会话隔离 + 增删改幂等（不调 embedding / 模型 / Chroma）。

覆盖三层：
    1. app/session.py：session_manager、幂等账本 idem_run 的四种状态（PENDING/SUCCESS/UNKNOWN/FAILED）；
    2. app/rag/knolege.py：upload_str_pdf / real_save_pdf / delete_file 的幂等包装，
       以及 build_bm25 同文件名重写不重复追加；
    3. app/api/router.py：/upload、/upload/confirm 的幂等键重放、失败重试、会话隔离。

跑法（项目根目录下）：
    python tests\\test_session_idempotency.py
"""
import base64
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from app import config

# 必须在 import knolege 之前改掉：build_bm25 会按这个路径写 bm25.pkl。
# 指向临时目录，测试里所有落盘都不会碰项目的 bm25.pkl。
_TMPDIR = tempfile.mkdtemp(prefix="session_idem_test_")
config.bm25_cache = os.path.join(_TMPDIR, "bm25_test.pkl")

from fastapi import HTTPException

from app.session import (
    FAILED,
    SUCCESS,
    UNKNOWN,
    get_session,
    idem_run,
    session,
    session_manager,
)
from app.rag.knolege import Knolege, temp_cache_key
from app.api import router as router_module
from app.api.schemas import UploadConfirmRequest, UploadRequest

# 内容合法即可：upload 路由只校验 base64 格式，不会真的解析 PDF
CONTENT = base64.b64encode(b"fake pdf bytes").decode("utf-8")
_ORIG_UPLOAD_SERVICE = router_module._upload_service


def test_session_manager():
    m = session_manager()
    uid = m.create_session()
    s = m.get_session(uid)
    assert s.session_id == uid
    assert s.idempotency == {} and s.todo == [] and s.history == []

    # 指定 id 创建；重复创建报错；取不存在的会话报错
    assert m.create_session("fixed-id") == "fixed-id"
    try:
        m.create_session("fixed-id")
        raise AssertionError("重复 session_id 应报错")
    except ValueError:
        pass
    try:
        m.get_session("no-such-session")
        raise AssertionError("不存在的 session_id 应报错")
    except KeyError:
        pass

    # get_or_create 同一 id 拿到同一个对象
    assert m.get_or_create("fixed-id") is m.get_session("fixed-id")
    assert m.get_or_create("fresh-id").session_id == "fresh-id"
    print("1. session_manager 创建 / 读取 / 重复与不存在报错 ✓")


def test_idem_run_states():
    s = session("idem-states")
    calls = []

    def work():
        calls.append(1)
        return "ok"

    # 同 key 第一次执行，第二次直接重放，不再跑 work
    assert idem_run(s, "k1", "toolA", {}, work) == "ok"
    assert idem_run(s, "k1", "toolA", {}, work) == "ok"
    assert len(calls) == 1
    assert s.idempotency["k1"]["status"] == SUCCESS
    assert s.idempotency["k1"]["result"] == "ok"

    # 换一个 key = 一次新的逻辑调用，会真的再执行
    idem_run(s, "k2", "toolA", {}, work)
    assert len(calls) == 2

    # 同一个 key 不能跨工具复用
    try:
        idem_run(s, "k1", "toolB", {}, work)
        raise AssertionError("同 key 跨工具复用应报错")
    except ValueError:
        pass

    # 抛异常：记 UNKNOWN，不缓存结果；同 key 重试允许重新执行
    def boom():
        calls.append("boom")
        raise TimeoutError("等待响应超时")

    try:
        idem_run(s, "k3", "toolX", {}, boom)
        raise AssertionError("异常应原样抛出")
    except TimeoutError:
        pass
    assert s.idempotency["k3"]["status"] == UNKNOWN
    assert s.idempotency["k3"]["result"] is None
    assert idem_run(s, "k3", "toolX", {}, lambda: 42) == 42
    assert s.idempotency["k3"]["status"] == SUCCESS

    # is_success 判失败：记 FAILED，不缓存结果，同 key 可以重试
    first = {"n": 0}

    def maybe_fail():
        first["n"] += 1
        return (None, None, "a.pdf") if first["n"] == 1 else (True, None, "a.pdf")

    r = idem_run(s, "k4", "save", {}, maybe_fail, is_success=lambda r: r[0] is not None)
    assert r[0] is None and s.idempotency["k4"]["status"] == FAILED
    r = idem_run(s, "k4", "save", {}, maybe_fail, is_success=lambda r: r[0] is not None)
    assert r[0] is True and first["n"] == 2
    assert s.idempotency["k4"]["status"] == SUCCESS

    # 不传 session 或 key：直接执行，不记账（兼容旧调用）
    assert idem_run(None, "k5", "toolA", {}, work) == "ok"
    assert idem_run(s, None, "toolA", {}, work) == "ok"

    # 会话隔离：两个会话的账本互不影响，同 key 各自执行一次
    sa, sb = session("iso-a"), session("iso-b")
    counter = {"n": 0}

    def count():
        counter["n"] += 1
        return counter["n"]

    assert idem_run(sa, "same-key", "toolA", {}, count) == 1
    assert idem_run(sb, "same-key", "toolA", {}, count) == 2
    assert len(sa.idempotency) == 1 and len(sb.idempotency) == 1
    print("2. 幂等账本：SUCCESS 重放 / UNKNOWN 重试 / FAILED 重试 / 会话隔离 ✓")


def test_knolege_wrappers():
    """用 object.__new__ 绕开 __init__（不连 Chroma / embedding），
    把私有实现替换成假函数，测真实包装方法的记账与重放。"""
    k = object.__new__(Knolege)
    calls = {"upload": 0}
    cache_keys = []

    def fake_upload(base64_str, filename, time=None, permission="public", cache_key=None):
        calls["upload"] += 1
        cache_keys.append(cache_key)
        return (True, None, filename)

    k._upload_str_pdf = fake_upload
    s = session("kno-upload")
    r1 = k.upload_str_pdf("x", "a.pdf", session=s, idempotency_key="up-1")
    r2 = k.upload_str_pdf("x", "a.pdf", session=s, idempotency_key="up-1")
    assert r1 == r2 == (True, None, "a.pdf")
    assert calls["upload"] == 1                     # 同 key 重试没有重复解析 / 入库
    k.upload_str_pdf("x", "a.pdf", session=s, idempotency_key="up-2")
    assert calls["upload"] == 2                     # 新 key 是新的逻辑调用
    k.upload_str_pdf("x", "a.pdf", session=session("kno-other"), idempotency_key="up-1")
    assert calls["upload"] == 3                     # 另一个会话不共享账本
    assert cache_keys[0] == "kno-upload:a.pdf"      # temp_pdf 缓存键按会话隔离
    # 不传 session 的旧调用仍用文件名本身作缓存键
    k.upload_str_pdf("x", "a.pdf", idempotency_key="up-legacy")
    assert cache_keys[-1] == "a.pdf"

    # real_save_pdf：返回 saved is None 视为失败，不缓存，可同 key 重试
    k2 = object.__new__(Knolege)
    save_calls = {"n": 0}
    save_cache_keys = []

    def fake_save(filename, base64_str=None, time=None, permission="public", cache_key=None):
        save_calls["n"] += 1
        save_cache_keys.append(cache_key)
        if save_calls["n"] == 1:
            return (None, None, filename)
        return (True, None, filename)

    k2._real_save_pdf = fake_save
    s2 = session("kno-save")
    r = k2.real_save_pdf("a.pdf", session=s2, idempotency_key="save-1")
    assert r[0] is None and s2.idempotency["save-1"]["status"] == FAILED
    r = k2.real_save_pdf("a.pdf", session=s2, idempotency_key="save-1")
    assert r[0] is True and save_calls["n"] == 2
    assert s2.idempotency["save-1"]["status"] == SUCCESS
    k2.real_save_pdf("a.pdf", session=s2, idempotency_key="save-1")
    assert save_calls["n"] == 2                     # 成功后同 key 重放，不再写库
    assert save_cache_keys[0] == "kno-save:a.pdf"   # 取缓存用同一个会话前缀键

    # delete_file：成功后同 key 重放返回值，不再执行删除
    k3 = object.__new__(Knolege)
    del_calls = {"n": 0}

    def fake_delete(filename):
        del_calls["n"] += 1
        return ("emb", "sum", {"ids": ["x"]}, {"ids": []})

    k3._delete_file = fake_delete
    s3 = session("kno-delete")
    d1 = k3.delete_file("a.pdf", session=s3, idempotency_key="del-1")
    d2 = k3.delete_file("a.pdf", session=s3, idempotency_key="del-1")
    assert d1 == d2 and del_calls["n"] == 1
    print("3. Knolege 三个写方法：同 key 重放、失败可重试、跨会话隔离 ✓")


def test_build_bm25_replace_not_append():
    """同一文件名再次写入时替换旧块，而不是把块重复追加。"""
    Knolege.bm25 = None
    Knolege.bm25_corpus = []
    Knolege.bm25_chunk_source = []
    kn = object.__new__(Knolege)

    kn.build_bm25(["Transformer 训练用了 8 块 P100 GPU。"], "a.pdf", [1])
    kn.build_bm25(
        ["Transformer 训练用了 8 块 P100 GPU。", "LoRA 冻结原权重，只训练低秩矩阵。"],
        "a.pdf", [1, 5],
    )
    assert len(Knolege.bm25_corpus) == 2, len(Knolege.bm25_corpus)
    assert [m["source"] for m in Knolege.bm25_chunk_source] == ["a.pdf", "a.pdf"]
    assert [m["page_number"] for m in Knolege.bm25_chunk_source] == [1, 5]

    # 别的文档不受影响；再重写 a 时 b 保留、a 被整体替换
    kn.build_bm25(["另一篇论文的段落。"], "b.pdf", [2])
    kn.build_bm25(["重写后的 a。"], "a.pdf", [1])
    assert [m["source"] for m in Knolege.bm25_chunk_source] == ["b.pdf", "a.pdf"]
    assert len(Knolege.bm25_corpus) == 2
    print("4. build_bm25 同文件名重写替换旧块、不重复追加 ✓")


class FakeUploadService:
    """替身：只记录调用次数与参数，不碰真实向量库。"""

    def __init__(self, upload_result=True):
        self.upload_result = upload_result
        self.calls = {"upload": 0, "save": 0, "delete": 0}
        self.temp_pdf = {}
        self.fail_upload = False
        self.fail_save = False

    def upload_str_pdf(self, base64_str, filename, time=None, permission="public",
                       session=None, idempotency_key=None):
        self.calls["upload"] += 1
        if self.fail_upload:
            raise TimeoutError("upload timeout")
        return self.upload_result

    def real_save_pdf(self, filename, base64_str=None, time=None, permission="public",
                      session=None, idempotency_key=None):
        self.calls["save"] += 1
        if self.fail_save:
            raise TimeoutError("save timeout")
        return (True, None, filename)

    def delete_file(self, filename, session=None, idempotency_key=None):
        self.calls["delete"] += 1
        return ("emb", "sum", {}, {})


def _use_fake(svc):
    router_module._upload_service = lambda: svc


def test_upload_router_idempotency():
    svc = FakeUploadService(upload_result=(True, None, "new.pdf"))
    _use_fake(svc)
    req = UploadRequest(filename="new.pdf", content=CONTENT, session_id="route-upload-1")

    # 同会话 + 同 key：第二次直接重放首次响应，不再调业务
    r1 = router_module.upload(req, idempotency_key="idem-up-1")
    r2 = router_module.upload(req, idempotency_key="idem-up-1")
    assert r1 == r2
    assert r1["status"] == "saved" and r1["session_id"] == "route-upload-1"
    assert svc.calls["upload"] == 1

    # 新 key = 新的一次逻辑调用
    router_module.upload(req, idempotency_key="idem-up-2")
    assert svc.calls["upload"] == 2

    # 另一个会话用同一个 key，账本互不影响
    req_other = UploadRequest(filename="new.pdf", content=CONTENT, session_id="route-upload-2")
    router_module.upload(req_other, idempotency_key="idem-up-1")
    assert svc.calls["upload"] == 3

    # 首次执行抛异常：返回 502，账本记 UNKNOWN，不缓存；同 key 可重试成功
    svc.fail_upload = True
    req_fail = UploadRequest(filename="new.pdf", content=CONTENT, session_id="route-upload-fail")
    try:
        router_module.upload(req_fail, idempotency_key="idem-up-3")
        raise AssertionError("应返回 502")
    except HTTPException as e:
        assert e.status_code == 502
    from app.session import get_session
    rec = get_session("route-upload-fail").idempotency["idem-up-3"]
    assert rec["status"] == UNKNOWN
    svc.fail_upload = False
    r = router_module.upload(req_fail, idempotency_key="idem-up-3")
    assert r["status"] == "saved"
    assert get_session("route-upload-fail").idempotency["idem-up-3"]["status"] == SUCCESS
    print("5. /upload：同 key 重放 / 新 key 新执行 / 会话隔离 / 失败后同 key 重试 ✓")


def test_upload_pending_replay_same_upload_id():
    pending_result = ({
        "messages": [{
            "content": '```json\n{"sim_desc": "高度相似", "action": "两篇全部保留入库", "reason": "同一篇的预印本"}\n```'
        }]
    }, "old.pdf", "new.pdf")
    svc = FakeUploadService(upload_result=pending_result)
    _use_fake(svc)
    req = UploadRequest(filename="new.pdf", content=CONTENT, session_id="route-pending")

    r1 = router_module.upload(req, idempotency_key="idem-pending-1")
    r2 = router_module.upload(req, idempotency_key="idem-pending-1")
    assert r1["status"] == "pending" and r1["upload_id"] == r2["upload_id"]
    assert r1["old_filename"] == "old.pdf" and r1["new_filename"] == "new.pdf"
    assert svc.calls["upload"] == 1
    pend_sess = get_session("route-pending")
    assert len(pend_sess.pending_uploads) == 1   # 重试没有再挂起第二份任务，且挂在发起会话上
    pend_sess.pending_uploads.clear()
    print("6. /upload 命中相似文档：同 key 重试返回同一个 upload_id，不泄漏挂起任务 ✓")


def test_confirm_replay_after_success():
    svc = FakeUploadService()
    _use_fake(svc)
    sess = get_session("route-confirm-1")
    sess.pending_uploads["u1"] = {
        "old_filename": "old.pdf",
        "new_filename": "new.pdf",
        "content": CONTENT,
        "time": "2027-01-01",
        "permission": "public",
    }
    req = UploadConfirmRequest(upload_id="u1", action="overwrite", session_id="route-confirm-1")

    # 没带 Idempotency-Key：用 confirm:{upload_id}:{action} 作为确定性兜底 key
    r1 = router_module.upload_confirm(req, idempotency_key=None)
    r2 = router_module.upload_confirm(req, idempotency_key=None)
    assert r1 == r2
    assert r1["status"] == "saved" and r1["removed_old"] == "old.pdf"
    assert svc.calls["save"] == 1 and svc.calls["delete"] == 1   # 重试不会再写一遍 / 删一遍
    assert "u1" not in sess.pending_uploads
    print("7. /upload/confirm：成功后重试直接重放响应（不再 404、不重复写库）✓")


def test_confirm_failure_then_retry():
    svc = FakeUploadService()
    svc.fail_save = True
    _use_fake(svc)
    # 同名覆盖：先删旧再写新；写新失败时任务要放回挂起表
    sess = get_session("route-confirm-2")
    sess.pending_uploads["u2"] = {
        "old_filename": "same.pdf",
        "new_filename": "same.pdf",
        "content": CONTENT,
        "time": "2027-01-01",
        "permission": "public",
    }
    req = UploadConfirmRequest(upload_id="u2", action="overwrite", session_id="route-confirm-2")
    try:
        router_module.upload_confirm(req, idempotency_key=None)
        raise AssertionError("应返回 502")
    except HTTPException as e:
        assert e.status_code == 502
    assert "u2" in sess.pending_uploads     # 失败后任务放回本会话挂起表，允许重试
    assert get_session("route-confirm-2").idempotency["confirm:u2:overwrite"]["status"] == UNKNOWN

    svc.fail_save = False
    r = router_module.upload_confirm(req, idempotency_key=None)
    assert r["status"] == "saved" and r["filename"] == "same.pdf"
    assert svc.calls["save"] == 2
    assert get_session("route-confirm-2").idempotency["confirm:u2:overwrite"]["status"] == SUCCESS
    assert "u2" not in sess.pending_uploads
    print("8. /upload/confirm 失败：任务放回、账本记 UNKNOWN，同 key 重试可成功 ✓")


def test_pending_tasks_isolated_by_session():
    """挂起任务按会话隔离：B 拿到 A 的 upload_id 来确认只会 404，A 的任务不受影响。"""
    pending_result = ({
        "messages": [{
            "content": '```json\n{"sim_desc": "高度相似", "action": "覆盖旧文档入库", "reason": "同一篇"}\n```'
        }]
    }, "old.pdf", "new.pdf")
    svc = FakeUploadService(upload_result=pending_result)
    _use_fake(svc)

    resp = router_module.upload(
        UploadRequest(filename="new.pdf", content=CONTENT, session_id="iso-confirm-a"),
        idempotency_key="iso-up-1",
    )
    upload_id = resp["upload_id"]
    sess_a = get_session("iso-confirm-a")
    sess_b = get_session("iso-confirm-b")
    assert upload_id in sess_a.pending_uploads
    assert sess_b.pending_uploads == {}

    # 跨会话确认：B 用同一个 upload_id → 404，且不会动 A 的任务、不写库不删库
    req_b = UploadConfirmRequest(upload_id=upload_id, action="overwrite", session_id="iso-confirm-b")
    try:
        router_module.upload_confirm(req_b, idempotency_key=None)
        raise AssertionError("跨会话确认应返回 404")
    except HTTPException as e:
        assert e.status_code == 404
    assert upload_id in sess_a.pending_uploads
    assert svc.calls["save"] == 0 and svc.calls["delete"] == 0

    # A 自己确认：正常消费任务
    req_a = UploadConfirmRequest(upload_id=upload_id, action="overwrite", session_id="iso-confirm-a")
    r = router_module.upload_confirm(req_a, idempotency_key=None)
    assert r["status"] == "saved" and r["filename"] == "new.pdf"
    assert upload_id not in sess_a.pending_uploads
    print("9. 挂起任务按会话隔离：跨会话确认 404，本会话正常消费 ✓")


def test_temp_pdf_cache_key_and_cancel_isolation():
    assert temp_cache_key("c.pdf") == "c.pdf"
    assert temp_cache_key("c.pdf", None) == "c.pdf"
    assert temp_cache_key("c.pdf", "iso-cancel-a") == "iso-cancel-a:c.pdf"
    assert temp_cache_key("c.pdf", "iso-cancel-a") != temp_cache_key("c.pdf", "iso-cancel-b")

    svc = FakeUploadService()
    _use_fake(svc)
    sess = get_session("iso-cancel-a")
    svc.temp_pdf["iso-cancel-a:c.pdf"] = {"filename": "c.pdf"}
    svc.temp_pdf["iso-cancel-b:c.pdf"] = {"filename": "c.pdf"}
    sess.pending_uploads["u9"] = {
        "old_filename": "old.pdf",
        "new_filename": "c.pdf",
        "content": CONTENT,
        "time": "2027-01-01",
        "permission": "public",
    }
    req = UploadConfirmRequest(upload_id="u9", action="cancel", session_id="iso-cancel-a")
    r = router_module.upload_confirm(req, idempotency_key=None)
    assert r["status"] == "cancelled"
    assert "iso-cancel-a:c.pdf" not in svc.temp_pdf      # 只清本会话的解析缓存
    assert "iso-cancel-b:c.pdf" in svc.temp_pdf          # 别的会话同名文件不受影响
    assert "u9" not in sess.pending_uploads
    print("10. temp_pdf 缓存键按会话隔离，cancel 只清本会话那一份 ✓")


def run():
    passed = 0
    test_session_manager(); passed += 1
    test_idem_run_states(); passed += 1
    test_knolege_wrappers(); passed += 1
    test_build_bm25_replace_not_append(); passed += 1
    test_upload_router_idempotency(); passed += 1
    test_upload_pending_replay_same_upload_id(); passed += 1
    test_confirm_replay_after_success(); passed += 1
    test_confirm_failure_then_retry(); passed += 1
    test_pending_tasks_isolated_by_session(); passed += 1
    test_temp_pdf_cache_key_and_cancel_isolation(); passed += 1
    print("\n全部通过（%d 项）" % passed)
    print("临时目录：%s" % _TMPDIR)


if __name__ == "__main__":
    try:
        run()
    finally:
        router_module._upload_service = _ORIG_UPLOAD_SERVICE
