"""Tavily 联网搜索（可选工具）。缺 key 时不要影响主流程。"""
# web_search 从 agent.py 搬过来之后，这两样必须跟着搬：
# ToolRuntime 在函数定义那一刻就要解析，over_budget 在真正联网前要调用。
from langgraph.prebuilt import ToolRuntime
from app.rag.search_budget import over_budget
from app.core.settings import setting

# 单独成文件是为了让"联网"这件事彻底可选：
# agent.py 只 import search_tools，没有 key 就拿到 None，整套本地功能照常跑。
# 如果直接在 agent.py 里 import langchain_tavily，没装这个包的人连本地版都启动不了。

_cache = None
# _loaded 和 _cache 是两个不同的东西，不能合并：
#   _loaded 记的是"已经查过了"，_cache 记的是"查到的结果"。
# 没配 key 时 _cache 永远是 None，只有靠 _loaded 才能保证那句提示只打印一次，
# 而不是每次调用都刷一遍屏。
_loaded = False


def search_tools():
    """返回 TavilySearch 实例；没配 TAVILY_API_KEY 时返回 None。"""
    global _cache, _loaded
    if _loaded:
        return _cache
    _loaded = True
    # 这里判断的是 settings 里的值，不再直接查环境变量。
    # 原来的写法查的是大写的 TAVILY_API_KEY，而 .env 里的键是小写的 tavily_api_key：
    # Windows 环境变量不区分大小写，所以本机一直「通」；线上 Linux 永远读不到。
    if not setting.model.tavily_api_key:
        print("[tool_2] 未配置 TAVILY_API_KEY，联网搜索已关闭（本地检索不受影响）")
        return None
    # 延迟 import：不联网的时候连这个包都不用加载
    from langchain_tavily import TavilySearch
    # max_results=5 是权衡结果：再多会把上下文挤掉本地文献的位置
    # api_key 必须显式传：不传的话 TavilySearch 会自己去 os.environ 里找，
    # 而我们已经不再 load_dotenv，那份 key 不在环境变量里。
    _cache = TavilySearch(max_results=5, topic="general",
                          tavily_api_key=setting.model.tavily_api_key)
    return _cache


# 联网工具只是包一层：没配 TAVILY_API_KEY 时返回一句话让模型退回去用本地检索，
# 而不是让整个问答页报错。返回拼好的纯文本，模型只认文本。
#
# 开关必须在工具内部再核一遍。web_search 一直挂在工具列表里（见下面的 main_agent），
# switch 关掉只是换了提示词——模型看到的 schema 没变，遇到库里没有的问题照样会调。
# 以前这里靠 os.getenv("TAVILY_API_KEY") 判断有没有配 key，而 .env 里的键是小写的
# tavily_api_key：Windows 不区分大小写，所以本机一直「通」，线上（Linux）却永远读不到，
# 同一份代码在两个环境行为不同。现在统一走 settings 的 alias，两边一致。
def web_search(query: str, runtime: ToolRuntime):
    """联网检索公开资料。只有本地文献库确实查不到相关内容时才使用。
        Args:
            query: 要在互联网上检索的关键词或问题
        """
    use_web = False
    if runtime.context:
        use_web = runtime.context.get("use_web", False)
    if not use_web:
        return ("联网搜索未开启（用户没有打开联网开关）。不要用你自己的知识回答，"
                "直接回答「库中没有相关资料」。")
    # 联网也占检索额度。不限制的话它一样能一轮搜二十几次（真发生过）。
    stop = over_budget(runtime)
    if stop:
        return stop
    tv = search_tools()
    if tv is None:
        return "联网搜索未开启（没有配置 TAVILY_API_KEY），只能依据本地检索结果作答。"
    data = tv.invoke({"query": query})
    items = []
    if isinstance(data, dict):
        items = data.get("results", [])
    if not items:
        return "联网搜索没有返回结果。"
    lines = []
    for i, it in enumerate(items, 1):
        content = it.get("content", "")
        if len(content) > 300:
            content = content[:300] + "…"
        lines.append("%d. %s\n%s\n%s" % (i, it.get("title", ""), it.get("url", ""), content))
    return "\n\n".join(lines)
