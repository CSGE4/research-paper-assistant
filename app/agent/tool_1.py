from langgraph.prebuilt import ToolRuntime

from app.extract.translation import Translator
from app.rag.permission import normalize_user_level

# 这是交给智能体的两个工具之一：翻译。另一个是 tool_3 的本地检索。
#
# 两个工具的分工必须清清楚楚，因为模型是靠工具描述来决定用哪个的：
#   问"这篇讲了什么" → local_search（要答案）
#   说"把 Abstract 翻成中文" → translate_paper（要译文）
# 边界一模糊，模型就会拿翻译工具去回答内容问题，答案会缺结论。

# 懒加载单例：import 本模块时不连模型，第一次真正翻译才建。
# Translator 初始化要读 translate_cache.json，agent.py 一 import 就要建两个工具，
# 这里不懒加载的话，上传页（根本用不到翻译）也得跟着等一遍。
translator = None


def translate_paper(filename: str, runtime: ToolRuntime, section: str = ""):
    """把本地文献按章节翻译成中文，返回中文译文（含节标题和页码）。

    仅当用户明确要求「翻译 / 译成中文 / 中文版」时使用。
    用户问内容、问含义时不要用本工具，改用 local_search —— 本工具只给译文，不给结论。
    只能翻译当前访问权限可见、且未过期的文献。

    Args:
        filename: 论文文件名，必须与库中一致，如 1706.03762v1.pdf。
                  不确定时先调用一次，让报错信息列出可用文件，不要编造。
        section: 要翻译的节标题，如 Abstract、Introduction、Conclusion。
                 一次只传一节；用户要整篇时请按节分多次调用，不要留空。
    """
    global translator
    if translator is None:
        translator = Translator()

    # 权限筛选：翻译是绕过检索直接读原文的入口，必须按当前访问等级校验；
    # 无权 / 已过期 / 不存在统一一句口径，报错里只列当前可访问的文献，不泄漏无权文献是否存在。
    from app.rag.vctor import default_vctor
    context = getattr(runtime, "context", None) or {}
    user_level = normalize_user_level(context.get("user_level"))
    vctor = default_vctor()
    if vctor.get_structured_designate(filename, user_level=user_level) is None:
        allowed = sorted(vctor.get_structured_all(user_level=user_level))
        return "翻译失败：文献不存在、已过期，或当前权限无法访问该文献。当前可访问的文献：%s" % (
            "、".join(allowed) or "无"
        )

    # 不传节标题就等于要翻整篇，26 节一次返回会撑爆上下文，这里直接拦掉。
    # 拦成一句中文提示而不是抛异常：模型看到这句话会自己改成按节调用。
    if not section:
        return "请指定要翻译的节标题，例如 section='Abstract'；整篇请按节分多次调用。"

    try:
        data = translator.translate(filename, section)
    except ValueError as e:
        # 文件名或节标题写错时，把可用值回给模型，它会自己改参数重新调用
        return "翻译失败：%s" % e

    # 模型只认字符串，所以把 {标题: {page, zh}} 拼成一段带页码的文本。
    # 页码一定要带上：用户问「这句在哪页」时模型只能从这里拿到答案，
    # 它自己是没有能力去原文里找的。
    parts = []
    for title in data:
        item = data[title]
        parts.append("【%s】第 %s 页\n%s" % (title, item["page"], item["zh"]))
    return "\n\n".join(parts)
