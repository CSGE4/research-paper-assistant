# -*- coding: utf-8 -*-
"""paper_extractor 针对 TextIn markdown 的三处适配回归。

跑法（项目根目录下）：
    python tests\\test_paper_extractor.py

覆盖：
  1) 标题页元信息词（项目名称/代码仓库/在线演示）不再被当成中文作者名；
  2) TextIn 的 HTML <table> 能解析成表格条目，并与题注去重；
  3) $$...$$ 块级公式不会再被行内正则重复计数。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from app.extract.paper_extractor import DocumentParser, extract_from_pages


def run():
    passed = 0

    # ---------- 1. 作者：元信息词过滤，正常中文名仍保留 ----------
    assert DocumentParser._split_authors("项目名称 代码仓库 在线演示") == []
    assert DocumentParser._split_authors("项目名称、代码仓库、在线演示") == []
    assert DocumentParser._split_authors("张三，李四，王五") == ["张三", "李四", "王五"]
    assert DocumentParser._split_authors("Ashish Vaswani, Noam Shazeer") == [
        "Ashish Vaswani", "Noam Shazeer"]
    assert DocumentParser._names_from_bold_line(
        "**项目名称** **代码仓库** **在线演示**") == []
    assert DocumentParser._names_from_bold_line(
        "**Ashish Vaswani** **Noam Shazeer** Google Brain") == [
        "Ashish Vaswani", "Noam Shazeer"]
    print("  作者   元信息词被过滤，正常中英文名保留 ✓")
    passed += 1

    # ---------- 2. HTML 表格 ----------
    table_text = (
        "# Demo\n\n"
        "Table 1: Comparison\n\n"
        "<table><tr><th>A</th><th>B</th></tr>"
        "<tr><td>1</td><td>2</td></tr>"
        "<tr><td>3</td><td>4</td></tr></table>\n\n"
        "body text after table."
    )
    info = extract_from_pages([{"text": table_text, "metadata": {"page_number": 1}}], "demo.pdf")
    tables = info["tables"]
    assert len(tables) == 1, tables
    t = tables[0]
    assert t["type"] == "html" and t["n_rows"] == 3 and t["n_cols"] == 2, t
    assert t["rows"][0] == ["A", "B"] and t["rows"][1] == ["1", "2"], t
    assert "Table 1" in (t["caption"] or ""), t
    print("  HTML 表 解析为 1 张表、3 行 2 列，题注不重复计数 ✓")
    passed += 1

    # ---------- 3. 块级公式不重复计入 inline ----------
    formula_text = (
        "# Demo\n\n"
        "$$\nE = mc^2\n$$\n\n"
        "Inline $x + y = 3$ here.\n"
    )
    info = extract_from_pages([{"text": formula_text, "metadata": {"page_number": 1}}], "demo.pdf")
    fs = info["formulas"]
    emc = [f for f in fs if f["value"] == "E = mc^2"]
    assert len(emc) == 1 and emc[0]["type"] == "display", fs
    assert any(f["type"] == "inline" and f["value"] == "x + y = 3" for f in fs), fs
    print("  公式   块级公式只算 1 次，行内公式仍能识别 ✓")
    passed += 1

    print("\n全部通过（%d 项）" % passed)


if __name__ == "__main__":
    run()
