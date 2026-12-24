from langgraph.prebuilt import ToolRuntime

from app.rag.permission import normalize_user_level


def list_documents(runtime: ToolRuntime):
    """列出本地文献库里当前可访问的文献（文件名、标题、页数）。
       不知道库里有什么、或者要覆盖多篇文献时，先调用这个再检索。
    """
    # 通过检索门面取未过期、且当前访问等级可见的文档，与页面和 API 共用同一套判断。
    from app.rag.vctor import default_vctor
    context = getattr(runtime, "context", None) or {}
    user_level = normalize_user_level(context.get("user_level"))
    docs = default_vctor().get_structured_all(user_level=user_level)
    if not docs:
        return "本地文献库是空的，当前权限下没有可访问的文献。"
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
