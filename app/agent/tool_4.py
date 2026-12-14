def list_documents():
    """列出本地文献库里有哪些文献（文件名、标题、页数）。
       不知道库里有什么、或者要覆盖多篇文献时，先调用这个再检索。
    """
    # 通过检索门面取未过期文档，与页面和 API 共用同一套期限判断。
    from app.rag.vctor import vctor_story_search
    docs = vctor_story_search().get_structured_all()
    if not docs:
        return "本地文献库是空的，一篇文献都没有。"
    lines = []
    for name in sorted(docs):
        info = docs.get(name) or {}
        title = ((info.get("title") or {}).get("value") or "").strip()
        pages = info.get("page_count")
        page_text = ""
        if pages:
            page_text = "  %s页" % pages
        if title:
            lines.append("%s  %s%s" % (name, title, page_text))
        else:
            lines.append("%s%s" % (name, page_text))
    return "本地文献库共 %d 篇：\n%s" % (len(docs), "\n".join(lines))