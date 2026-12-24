"""离线自测：同名重写入库时 Chroma 残留旧块清理（不连 Chroma / embedding / 模型）。

模拟「旧文档块数比新文档多」的重写场景（这里缩成 5 块 -> 3 块，等价于线上 60 -> 55）：
    - add_texts 是 upsert 语义，只覆盖 id 相同的块；
    - _save_to_all_db 在写入成功后删除「旧 id - 新 id」的差集；
    - 重叠 id 的 metadata（time / permission）必须更新为本次入库的值；
    - 别的文档不受影响；没有旧块时正常写入。

跑法（项目根目录下）：
    python tests\\test_chroma_stale_chunks.py
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from app import config

# 所有落盘路径指向临时目录，不碰项目正式数据文件
_TMPDIR = tempfile.mkdtemp(prefix="chroma_stale_test_")
config.md5_path = os.path.join(_TMPDIR, "md5.txt")
config.bm25_cache = os.path.join(_TMPDIR, "bm25.pkl")
config.file_path_summary = os.path.join(_TMPDIR, "chroma_summary.json")
config.file_path_embedding = os.path.join(_TMPDIR, "embedding.json")

from app.rag.knolege import Knolege


class FakeChroma:
    """只实现 _save_to_all_db 用到的 get / add_texts(upsert) / delete(ids)。"""

    def __init__(self):
        self.store = {}

    def get(self, where=None, include=None):
        source = (where or {}).get("source")
        ids = [i for i, item in self.store.items() if item["metadata"].get("source") == source]
        return {"ids": ids, "metadatas": [dict(self.store[i]["metadata"]) for i in ids]}

    def add_texts(self, texts, metadatas, ids):
        for text, meta, cid in zip(texts, metadatas, ids):
            # 与 langchain_chroma 的 add_texts 一致：upsert，同 id 直接覆盖
            self.store[cid] = {"metadata": dict(meta), "text": text}
        return ids

    def delete(self, ids=None, where=None):
        if ids is not None:
            for cid in ids:
                self.store.pop(cid, None)
        if where is not None:
            for cid in self.get(where=where)["ids"]:
                self.store.pop(cid, None)


def _make_kn():
    kn = object.__new__(Knolege)          # 绕开 __init__，不连 Chroma / embedding
    kn.chroma = FakeChroma()
    kn.summary_dict = {}
    kn.embeddings_dict = {}
    kn.temp_pdf = {}
    kn._save_structured_info = lambda filename, data: None
    kn._schedule = {}                     # 页文本 -> 该页切出的块列表
    kn.get_final_chunks = lambda text: list(kn._schedule.get(text, []))
    return kn


def _pages(kn, *specs):
    """specs: (页文本, 该页切出的块列表)，按顺序编号为第 1、2、3… 页。"""
    pages = []
    for idx, (text, chunks) in enumerate(specs, start=1):
        kn._schedule[text] = list(chunks)
        pages.append({"text": text, "metadata": {"page_number": idx}})
    return pages


def test_stale_tail_chunks_removed():
    kn = _make_kn()
    # 旧版：p1 两块、p2 两块、p3 一块，共 5 块；权限 internal + 永久
    res = kn._save_to_all_db(
        "doc.pdf",
        _pages(kn, ("old p1", ["a1", "a2"]), ("old p2", ["b1", "b2"]), ("old p3", ["c1"])),
        [[0.1]], "md5-old", time="永久", permission="internal",
    )
    assert res[0] is True
    assert set(kn.chroma.store) == {
        "doc.pdf_p1_0", "doc.pdf_p1_1", "doc.pdf_p2_0", "doc.pdf_p2_1", "doc.pdf_p3_0",
    }

    # 另一篇文档，确认清理只针对同名 source
    kn._save_to_all_db("other.pdf", _pages(kn, ("other p1", ["o1"])), [[0.2]], "md5-other",
                       time="2027-01-01", permission="public")

    # 新版同名重写：p1 两块、p2 一块（总块数变少），权限改 member / 2027-01-01
    res = kn._save_to_all_db(
        "doc.pdf",
        _pages(kn, ("new p1", ["x1", "x2"]), ("new p2", ["y1"])),
        [[0.3]], "md5-new", time="2027-01-01", permission="member",
    )
    assert res[0] is True

    doc_ids = {i for i, meta in kn.chroma.store.items() if meta["metadata"]["source"] == "doc.pdf"}
    assert doc_ids == {"doc.pdf_p1_0", "doc.pdf_p1_1", "doc.pdf_p2_0"}, doc_ids
    # 重叠 id 的 metadata 更新为新值（旧的高编号块 p2_1 / p3_0 已删除）
    for cid in ("doc.pdf_p1_0", "doc.pdf_p1_1", "doc.pdf_p2_0"):
        meta = kn.chroma.store[cid]["metadata"]
        assert meta["time"] == "2027-01-01" and meta["permission"] == "member", (cid, meta)
    # 别的文档原样保留
    assert "other.pdf_p1_0" in kn.chroma.store
    assert kn.chroma.store["other.pdf_p1_0"]["metadata"]["permission"] == "public"
    print("1. 同名重写块数变少：旧尾部块被清理、重叠块 metadata 更新、别篇不受影响 ✓")


def test_new_document_without_old_chunks():
    kn = _make_kn()
    res = kn._save_to_all_db("fresh.pdf", _pages(kn, ("p1", ["only one"])), [[0.1]], "md5-fresh",
                             time="永久", permission="public")
    assert res[0] is True
    assert set(kn.chroma.store) == {"fresh.pdf_p1_0"}
    print("2. 无同名旧块时正常写入，不额外删除 ✓")


def test_same_id_metadata_overwritten():
    """旧 internal + 永久 -> 新 public + 指定日期：同 id 覆盖后 metadata 必须是新值。"""
    kn = _make_kn()
    kn._save_to_all_db("t.pdf", _pages(kn, ("p1", ["old"])), [[0.1]], "m1",
                       time="永久", permission="internal")
    kn._save_to_all_db("t.pdf", _pages(kn, ("p1", ["new"])), [[0.2]], "m2",
                       time="2027-01-01", permission="public")
    assert list(kn.chroma.store) == ["t.pdf_p1_0"]
    meta = kn.chroma.store["t.pdf_p1_0"]["metadata"]
    assert meta["permission"] == "public" and meta["time"] == "2027-01-01"
    print("3. 同 id 权限 / 期限被新 metadata 覆盖，不残留旧 internal / 永久 ✓")


def run():
    test_stale_tail_chunks_removed()
    test_new_document_without_old_chunks()
    test_same_id_metadata_overwritten()
    print("\n全部通过（3 项）")
    print("临时目录：%s" % _TMPDIR)


if __name__ == "__main__":
    run()
