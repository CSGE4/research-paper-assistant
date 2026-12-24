# -*- coding: utf-8 -*-
"""doc_parser 离线自测：不联网、不读库、不花钱。

跑法（项目根目录下）：
    python tests\\test_doc_parser.py

覆盖：pages_from_elements 的分页/标题层级/跳过规则、parse_pdf_base64 的
textin→失败回退 legacy、DOC_PARSER=legacy 时不碰 TextIn。
"""
import base64
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from app.extract import doc_parser
from app.core.settings import setting


def run():
    passed = 0

    # ---------- 1. 分页 + 标题层级 + 跳过规则 ----------
    elements = [
        {"type": "Title", "page_number": 1, "text": "Attention Is All You Need",
         "metadata": {"category_depth": 0}},
        {"type": "NarrativeText", "page_number": 1, "text": "Abstract text."},
        {"type": "PageBreak", "page_number": 1, "text": "---"},
        {"type": "Footer", "page_number": 1, "text": "2"},
        {"type": "Title", "page_number": 2, "text": "2 Background",
         "metadata": {"category_depth": 1}},
        {"type": "Table", "page_number": 2, "text": "<table><tr><td>a</td></tr></table>"},
        {"type": "Formula", "page_number": 2, "text": "$$x=1$$"},
        {"type": "Image", "page_number": 3, "text": "MatMul SoftMax"},
        {"type": "FigureCaption", "page_number": 3, "text": "Figure 1: model."},
        {"type": "Footer", "page_number": 3, "text": "Published as a conference paper"},
    ]
    pages = doc_parser.pages_from_elements(elements)

    assert [p["metadata"]["page_number"] for p in pages] == [1, 2, 3], pages
    assert pages[0]["text"].startswith("# Attention Is All You Need"), pages[0]["text"]
    assert "Abstract text." in pages[0]["text"] and "---" not in pages[0]["text"], pages[0]["text"]
    assert "\n2\n" not in "\n%s\n" % pages[0]["text"], "纯数字页脚应被跳过：%r" % pages[0]["text"]
    assert "## 2 Background" in pages[1]["text"], pages[1]["text"]
    assert "<table>" in pages[1]["text"] and "$$x=1$$" in pages[1]["text"], pages[1]["text"]
    assert "MatMul SoftMax" in pages[2]["text"] and "Figure 1: model." in pages[2]["text"], pages[2]["text"]
    assert "Published as a conference paper" in pages[2]["text"], "非纯数字页脚应保留"
    print("  还原   分页/标题层级/表格公式/跳过规则 ✓")
    passed += 1

    # ---------- 2. 旧格式页码（metadata.page_number）与空输入 ----------
    old = [{"type": "NarrativeText", "metadata": {"page_number": 4}, "text": "old format"}]
    got = doc_parser.pages_from_elements(old)
    assert got == [{"text": "old format", "metadata": {"page_number": 4}}], got
    assert doc_parser.pages_from_elements([]) == []
    assert doc_parser.pages_from_elements(None) == []
    print("  兼容   旧格式页码 / 空输入 → [] ✓")
    passed += 1

    # ---------- 3. textin 成功时不走 legacy ----------
    fake_pages = [{"text": "# T", "metadata": {"page_number": 1}}]
    orig_call, orig_legacy = doc_parser._call_textin, doc_parser._legacy_parse
    orig_mode = setting.extract.doc_parser
    b64 = base64.b64encode(b"%PDF-1.4 fake").decode("utf-8")
    try:
        doc_parser._call_textin = lambda b, filename="x": fake_pages
        doc_parser._legacy_parse = lambda b: (_ for _ in ()).throw(AssertionError("不应走 legacy"))
        assert doc_parser.parse_pdf_base64(b64) == fake_pages
        print("  textin 成功 → 直接返回 TextIn 结果 ✓")
        passed += 1

        # ---------- 4. textin 抛异常 → 自动回退 legacy ----------
        def boom(b, filename="x"):
            raise RuntimeError("network down")
        legacy_out = [{"text": "legacy page", "metadata": {"page_number": 1}}]
        doc_parser._call_textin = boom
        doc_parser._legacy_parse = lambda b: legacy_out
        assert doc_parser.parse_pdf_base64(b64) == legacy_out
        print("  textin 失败 → 自动回退 pymupdf4llm ✓")
        passed += 1

        # ---------- 5. DOC_PARSER=legacy → 完全不碰 TextIn ----------
        setting.extract.doc_parser = "legacy"
        doc_parser._call_textin = lambda b, filename="x": (_ for _ in ()).throw(
            AssertionError("legacy 模式不应调用 TextIn"))
        assert doc_parser.parse_pdf_base64(b64) == legacy_out
        print("  DOC_PARSER=legacy → 只走旧解析 ✓")
        passed += 1
    finally:
        doc_parser._call_textin, doc_parser._legacy_parse = orig_call, orig_legacy
        setting.extract.doc_parser = orig_mode

    print("\n全部通过（%d 项）" % passed)


if __name__ == "__main__":
    run()
