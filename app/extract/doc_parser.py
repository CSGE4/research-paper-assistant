# -*- coding: utf-8 -*-
"""doc_parser.py —— PDF → 按页 markdown 的统一解析出口。

为什么有这个文件：
    原来 knolege._parse_pdf_base64 直接用 pymupdf4llm 抽 PDF 文字层，图片型 /
    扫描件页面抽不出正文。现在改为先走 TextIn xParse（OCR + 版面分析，能读出
    图片里的文字、图题、表格、公式），失败自动回退到原来的 pymupdf4llm，入库不中断。

对下游的唯一契约不变（knolege / paper_extractor 都依赖它）：
    [{"text": 该页 markdown, "metadata": {"page_number": 页码(从 1 开始)}}, ...]
注意 TextIn 的输出形态与 paper_extractor 的规则是配套的：
    表格是 HTML <table>（table_view=html，由 paper_extractor._tables 的 html 分支解析），
    公式是 $$LaTeX$$（_formulas 已做遮罩去重），图内文字在 Image.text 里（_figures 抽取）。
换解析器或改 table_view 时，要同步检查 paper_extractor 并跑 tests/test_paper_extractor.py。

开关（写在 .env，经 app/core/settings.py 读入，代码里用 setting.extract.*）：
    DOC_PARSER=textin        先 TextIn，任何失败自动回退 pymupdf4llm（默认）
    DOC_PARSER=legacy        只用原来的 pymupdf4llm
    TEXTIN_APP_ID / TEXTIN_SECRET_CODE
                             都留空 → 免费接口（1000 页/天，单文件 ≤10MB，PDF/图片）；
                             都填了 → 付费接口（额度更高、文件上限更大）
    TEXTIN_TIMEOUT           单次请求超时秒数，默认 180

注意：TextIn 会把 PDF 上传到云端（api.textin.com）解析，不经过本地。
"""
import base64
import json
import re

import httpx

from app.core.settings import setting

__all__ = ["parse_pdf_base64", "pages_from_elements"]

# 免费接口（免凭证，官方 Dify 插件同款入口）与付费接口
TEXTIN_FREE_URL = "https://api.textin.com/api/v1/agent/parse/sync"
TEXTIN_PAID_URL = "https://api.textin.com/api/v1/xparse/parse/sync"

# 免费接口单文件上限 10MB
_FREE_MAX_BYTES = 10 * 1024 * 1024

# 标题最多 6 级（markdown 的 # 上限）
_HEADING_MAX = 6

# 纯页码的页脚（如 "2"、"- 3 -"）：对检索没价值，进库只会是噪声
_PAGE_NUM_FOOTER = re.compile(r"^[\s\-–—]*\d{1,4}[\s\-–—]*$")


def _endpoint():
    """有凭证走付费接口，没有走免费接口。

    X-From 是免费接口要求携带的来源标识，官方 Dify 插件传的也是 dify。
    """
    app_id = (setting.extract.textin_app_id or "").strip()
    secret = (setting.extract.textin_secret_code or "").strip()
    if app_id and secret:
        return TEXTIN_PAID_URL, {
            "x-ti-app-id": app_id,
            "x-ti-secret-code": secret,
            "X-From": "dify",
        }
    return TEXTIN_FREE_URL, {"X-From": "dify"}


def _element_page(el):
    """页码兼容两种格式：新格式在顶层 page_number，旧格式在 metadata.page_number。"""
    page = el.get("page_number")
    if page is None:
        page = (el.get("metadata") or {}).get("page_number")
    return page


def pages_from_elements(elements):
    """把 TextIn 的 elements 还原成「每页一个 markdown」的列表。

    - 按 page_number 分桶，桶内保持接口返回的阅读顺序；
    - Title 按 metadata.category_depth（0 开始）补上 # 号，还原标题层级；
    - Table / Formula / Image / FigureCaption 的 text 原样保留
      （表格是 HTML、公式是 $$LaTeX$$、Image 里是图内 OCR 文字）；
    - 跳过 PageBreak 与纯数字页脚，空页直接不出条目（页码仍准确）。
    """
    buckets = {}
    for el in elements or []:
        if not isinstance(el, dict):
            continue
        etype = el.get("type") or ""
        if etype == "PageBreak":
            continue
        text = (el.get("text") or "").strip()
        if not text:
            continue
        if etype == "Footer" and _PAGE_NUM_FOOTER.match(text):
            continue
        if etype == "Title" and not text.startswith("#"):
            depth = (el.get("metadata") or {}).get("category_depth")
            try:
                depth = int(depth)
            except (TypeError, ValueError):
                depth = 0
            depth = min(max(depth, 0), _HEADING_MAX - 1)
            text = "%s %s" % ("#" * (depth + 1), text)
        try:
            page = int(_element_page(el))
        except (TypeError, ValueError):
            page = 1
        buckets.setdefault(page, []).append(text)

    pages = []
    for page in sorted(buckets):
        md = "\n\n".join(buckets[page]).strip()
        if md:
            pages.append({"text": md, "metadata": {"page_number": page}})
    return pages


def _call_textin(pdf_bytes: bytes, filename: str = "document.pdf"):
    """调 TextIn xParse 同步解析，返回 pages；任何失败都抛异常由上层回退。

    config 里 table_view=html 是有意为之：TextIn 返回完整的 <table>，
    paper_extractor._tables 的 html 分支按行解析；若改成 markdown，
    表格会退回管道表形态，需同步调整抽取规则。
    """
    if not pdf_bytes:
        raise ValueError("空文件")
    url, headers = _endpoint()
    if url == TEXTIN_FREE_URL and len(pdf_bytes) > _FREE_MAX_BYTES:
        raise ValueError("文件 %.1fMB 超过免费接口 10MB 上限" % (len(pdf_bytes) / 1024.0 / 1024.0))
    config = {
        "capabilities": {
            "include_hierarchy": True,
            "pages": True,
            "title_tree": True,
            "table_view": "html",
        }
    }
    timeout = float(setting.extract.textin_timeout or 180)
    resp = httpx.post(
        url,
        headers=headers,
        timeout=timeout,
        files={
            "file": (filename, pdf_bytes, "application/pdf"),
            "config": (None, json.dumps(config, ensure_ascii=False), "application/json"),
        },
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") != 200:
        raise RuntimeError("TextIn 返回 code=%s: %s"
                           % (payload.get("code"), payload.get("message")))
    data = payload.get("data") or {}
    return pages_from_elements(data.get("elements") or [])


def _legacy_parse(pdf_bytes: bytes):
    """原来的本地解析：pymupdf4llm 按页转 markdown（只抽文字层）。"""
    import pymupdf
    import pymupdf4llm
    doc = pymupdf.open("pdf", pdf_bytes)
    try:
        return pymupdf4llm.to_markdown(doc, page_chunks=True)
    finally:
        doc.close()


def parse_pdf_base64(base64_str: str, filename: str = "document.pdf"):
    """对外唯一入口：base64 PDF → 按页 markdown 列表（结构与 pymupdf4llm 一致）。

    返回 [{"text": 该页 markdown, "metadata": {"page_number": 从 1 开始的页码}}]；
    空页不输出条目（页码仍准确）；filename 只用于给云端接口标记原文件名。
    """
    pdf_bytes = base64.b64decode(base64_str.encode("utf-8"))
    mode = (setting.extract.doc_parser or "textin").strip().lower()
    if mode != "legacy":
        try:
            pages = _call_textin(pdf_bytes, filename=filename)
            if pages:
                return pages
            raise ValueError("TextIn 返回空内容")
        except Exception as e:
            print("[doc_parser] TextIn 解析失败，回退 pymupdf4llm: %s" % e)
    return _legacy_parse(pdf_bytes)
