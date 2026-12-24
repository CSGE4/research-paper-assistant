from langchain_core.output_parsers import StrOutputParser

from app.rag.permission import DEFAULT_USER_LEVEL, normalize_user_level
from app.rag.vctor import vctor_story_search
from langchain_core.prompts import ChatPromptTemplate

# 这一层是「检索 → 拼上下文 → 让模型照着原文答」的最小闭环。
# 它不负责对话记忆、不负责选工具，那些在 agent.py；
# 它的职责只有一件事：保证模型看到的是库里的原文，而不是它自己的常识。


def _merge_search(results, k=10):
    """把多路检索结果按名次交替合并、去重、截到 k 条。

    为什么交替而不是直接拼接：两路各自的第一名都该进上下文，
    直接拼接的话第一路的 10 条会把第二路整个挤出去，等于白查了一遍。

    为什么截到 k 条：单路时上下文就是 k 块，截到 k 保证多路时模型输入长度不变，
    延迟和费用不会因此额外上涨。

    去重按（文件名, 页码, 正文）三元组：两路查询不同语言，正常不会撞；
    撞了说明那块本身中英混排，只留一份。

    results = [
    [块, 块, 块, ...],   # 第 1 路，通常 10 条
    [块, 块, 块, ...],   # 第 2 路，通常 10 条
]
{
    "text": "……块的正文……",
    "final_score": 0.71,      # α·BM25_norm + (1-α)·cos
    "vec_score": 0.66,        # 原始余弦
    "bm25_score": 5.83,       # 原始 BM25 分（未归一化）
    "metadata": {
        "source": "1706.03762v1.pdf",
        "page_number": 3,
        "language": "英文",
        ...
    }
}
    """
    out = []
    seen = set()
    depth = max((len(r) for r in results), default=0)
    for rank in range(depth):
        for one in results:
            if rank >= len(one):
                continue
            item = one[rank]
            meta = item["metadata"]
            key = (meta.get("source"), meta.get("page_number"), item["text"])
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
            if len(out) >= k:
                return out
    return out


class Rag:
    def __init__(self):
        self.vector_story=vctor_story_search()
        from app.agent.agent import model
        from app.agent.promot import rag_prompt
        self.model=model

        # 提示词里那几条限制，每一条都是针对一个真实会犯的错：
        #   ① 只允许复述原文 —— 否则模型会用自己的知识补细节，答得对但库里没有；
        #   ② 页码只能取自 [文件名 第N页] —— 否则它会自己推算页码，看起来精确其实编的；
        #   ③ 禁止从文件名推断 —— 1706.03762 是 arXiv 编号，不是 2017 年；
        #   ④ 参考文献的年份不算本文 —— 被引文献的年份极易被误当成本文发表年；
        #   ⑤ 答不了就输出固定四个字 —— 给上层一个可靠的"无结果"信号。
        self.prompt=ChatPromptTemplate.from_messages(
            [
                ("system",rag_prompt),
                ("user", "请回答用户提问：{input}")
            ]
        )

        # 名字里的 no_retriever 是有意的：这条链上没挂 retriever，
        # 检索在 get_answer 里手动做完了。因为我们要的是"混合检索"，
        # langchain 的 retriever 接口只认单一检索器，塞不进两路融合。
        self.chain=self.__get_chain_no_retriever()

    def collection_source(self,result_search):
        """输入: [{"text":..., "metadata":{"source":..., "page_number":...}}, ...]
        输出: "1706.03762v1.pdf 第3页、第7页、第11页"""
        # 同一个文件可能有多块入选，所以用 set 去重，最后得到"文件 → 页码集合"
        ai = dict()
        for i in result_search:
            source = i["metadata"]["source"]
            page = i["metadata"]["page_number"]
            ai.setdefault(source, set())
            ai.get(source).add(page)
        return ai
    def __get_chain_no_retriever(self):
        """prompt → 模型 → 取纯文本，这条链就是一次普通的问答调用。"""
        chain=(
            self.prompt|self.model|StrOutputParser()
        )
        return chain
    def get_answer(self,query:str,search_queries=None,user_level=DEFAULT_USER_LEVEL):
        """检索 + 作答。返回 {"answer": 模型写的回答, "sources": {文件名: {页码}}}。

        关键设计：sources 是从【检索结果】里算的，不是从模型回答里解析的。
        模型自己写的页码不可信（它可能只用了 10 块里的 2 块，却把 10 块页码全写上），
        所以真正给用户看的来源，由检索层说了算。

        search_queries：真正拿去检索的查询，可以有 1 或 2 条（原文 + 译文，由 tool_3 决定）。
        不传或传 None 就是只用 query，和以前的行为完全一样。
        注意 prompt 里的 {input} 始终用 query（用户原话），不用译文——
        检索可以跨语言，作答还是要答给提问的人看。

        user_level：提问者访问等级。检索阶段先按它过滤一次；合并结果后、拼上下文前
        再调 recheck_hits 重读最新权限做二次校验，防止「检索之后权限被改」。
        """
        level = normalize_user_level(user_level)
        retriever=self.vector_story
        queries=search_queries or [query]
        if len(queries)==1:
            result=retriever.result_search(queries[0],user_level=level)
        else:
            # 多路时一路查一次，再交替合并
            per_route=[]
            for one_query in queries:
                per_route.append(retriever.result_search(one_query,user_level=level))
            result=_merge_search(per_route)
        # 二次校验：输入模型前重读 Chroma 最新权限/期限，丢掉权限已变更的块
        result=retriever.recheck_hits(result,user_level=level)
        sources=self.collection_source(result)
        # 每块前面加 [文件名 第N页]，一是让模型知道这段出自哪页可以被引用，
        # 二是让它在写"依据页码"时有可抄的东西，不用自己猜。
        # 文件名不能省：10 块可能来自 6 篇文献，只给页码的话模型分不清这句话是谁说的，
        # 只能揉成一段连续叙述——实测它把 CLIP 相关工作里提到的 Transformer
        # 说成了 Transformer 自己的训练方式，就是这么来的。
        context = "\n\n".join(
            "[%s 第%s页] %s" % (i["metadata"]["source"], i["metadata"]["page_number"], i["text"])
            for i in result)
        answer = self.chain.invoke({"input": query, "context": context})
        return {"answer": answer, "sources": sources}
if __name__=="__main__":
    sa=Rag().get_answer("BLEU 分数是多少？")
    print(sa)
