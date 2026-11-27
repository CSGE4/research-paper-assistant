from langgraph.prebuilt import ToolRuntime
from rag import Rag
from search_budget import over_budget
from tool_5 import plan_queries

# 这是交给智能体的两个工具之一：本地检索。另一个是 tool_1 的翻译。
#
# 它的职责边界很硬：只查本地库，不联网、不推断、不总结。
# 答案由 rag.py 那条链生成，这里只负责把结构化的结果【拼成模型能读的一段文本】。
#
# 它现在还多做一件事：决定这一问要发几路检索。
# 语料全英文、用户问中文时是两路（原问题 + 英文译文），其余情况只发一路、
# 和以前完全一样。判断逻辑在 tool_5.plan_queries，这里只负责把结论交给 rag。
rag_instance = None
def local_search(query:str, runtime: ToolRuntime):
    """在本地知识库检索文档，仅查询本地资料，不会联网搜索
        Args:
            query: 用户的查询问题
        """
    stop = over_budget(runtime)
    if stop:
        return stop
    # 单例：一次问答里模型可能连着调好几次这个工具，
    # 每次都 new 一个 Rag 等于每次都重新打开向量库，几秒钟就没了。
    global rag_instance
    if rag_instance is None:
        rag_instance=Rag()
    # 语言判断出任何问题都退回「只查原问题」：
    # 检索层不该因为一个辅助判断挂掉整个问答，宁可少一路召回。
    try:
        routes=plan_queries(query,rag_instance.vector_story.kno.chunk_lang_table())
        search_queries=[text for _,text in routes]
    except Exception as e:
        print("语言判断失败，退回单路检索：%s" % e)
        search_queries=[query]
    result=rag_instance.get_answer(query,search_queries=search_queries)

    # 模型只认文本，所以把 dict 拼成字符串。
    # 来源行固定成「检索文件来源以及页码：...」这个格式，
    # 提示词里要求模型原样保留的正是这一行，格式一改规则就失效了。
    #
    # 注意 sources 是 rag.py 从检索结果算出来的，不是从模型回答里解析的——
    # 模型自己写的页码不可信，真正给用户看的来源由检索层说了算。
    sources=[]
    for name in result["sources"]:
        pages=sorted(result["sources"][name])
        page_text=""
        for p in pages:
            if page_text:
                page_text=page_text+"、"
            page_text=page_text+"第%d页" % p
        sources.append("%s %s" % (name, page_text))
    # 一块都没检索到时也要给一行，否则模型可能自己编一个来源出来
    if not sources:
        sources.append("无")

    return "%s\n\n检索文件来源以及页码：%s" % (result["answer"], "；".join(sources))



rag_instance = None
def local_search_test(query:str):
    """在本地知识库检索文档，仅查询本地资料，不会联网搜索
        Args:
            query: 用户的查询问题
        """
    # 单例：一次问答里模型可能连着调好几次这个工具，
    # 每次都 new 一个 Rag 等于每次都重新打开向量库，几秒钟就没了。
    global rag_instance
    if rag_instance is None:
        rag_instance=Rag()
    # 语言判断出任何问题都退回「只查原问题」：
    # 检索层不该因为一个辅助判断挂掉整个问答，宁可少一路召回。
    try:
        routes=plan_queries(query,rag_instance.vector_story.kno.chunk_lang_table())
        search_queries=[text for _,text in routes]
    except Exception as e:
        print("语言判断失败，退回单路检索：%s" % e)
        search_queries=[query]
    print(search_queries)
    result=rag_instance.get_answer(query,search_queries=search_queries)

    # 模型只认文本，所以把 dict 拼成字符串。
    # 来源行固定成「检索文件来源以及页码：...」这个格式，
    # 提示词里要求模型原样保留的正是这一行，格式一改规则就失效了。
    #
    # 注意 sources 是 rag.py 从检索结果算出来的，不是从模型回答里解析的——
    # 模型自己写的页码不可信，真正给用户看的来源由检索层说了算。
    sources=[]
    for name in result["sources"]:
        pages=sorted(result["sources"][name])
        page_text=""
        for p in pages:
            if page_text:
                page_text=page_text+"、"
            page_text=page_text+"第%d页" % p
        sources.append("%s %s" % (name, page_text))
    # 一块都没检索到时也要给一行，否则模型可能自己编一个来源出来
    if not sources:
        sources.append("无")

    return "%s\n\n检索文件来源以及页码：%s" % (result["answer"], "；".join(sources))
if __name__=="__main__":
    # 单独跑可以验一次工具返回：注意这里问的是库里没有的东西，正常应回"未提及"
    a=local_search_test("BLEU 分数是多少？")
    print(a)
