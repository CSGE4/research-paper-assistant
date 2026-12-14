from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from app.rag.knolege import Knolege, is_expired, metadata_with_defaults
from app import config
import jieba
from app.rag.bm25_score import hybrid_search
from app.core.raglogging import log, timed, new_request_id
from app.core.settings import setting

# 整个进程共用一份 Knolege。这么写有两个后果，都必须知道：
#   1) import 本模块的那一刻就会把 Chroma、DashScope 客户端、bm25.pkl 全部打开，
#      而 secrets 的注入在更早一步（settings.py 里 sync_streamlit_secrets()），
#      所以只要经由 settings 取配置就一定拿得到 key；
#   2) Streamlit 的每个会话共用这一个对象，谁改了它的状态，别人也跟着变。
global_knowledge=Knolege()
class vctor_story_search(object):
    """检索层的对外门面：向量召回、BM25 召回、两路融合，都从这里进。"""

    def __init__(self):
        # 检索要用入库时建好的 BM25 索引，所以直接复用上面那份 singleton，
        # 不重新读一遍 bm25.pkl（6 篇论文的词表重新加载一次要好几秒）。
        self.kno=global_knowledge
        # 这里又建了一个 DashScopeEmbeddings 和一个 Chroma，和 Knolege 内部那套指向
        # 同一个持久化目录、同一个 collection。能用，但等于同一个库开了两个客户端，
        # 内存和连接都是双份——Streamlit 免费实例的 1G 内存一部分就耗在这。
        self.embedding = DashScopeEmbeddings(model="text-embedding-v4",dashscope_api_key=setting.model.a_li_yun_api_key)
        self.vector_story=Chroma(
            collection_name=config.collections_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
        )
    def get_all(self):
        """把整库拿出来（ids / documents / metadatas），调试和统计块数时用。"""
        return self.vector_story.get()
    def _source_metadata(self):
        """每篇取一份 Chroma metadata，也给旧 BM25 块提供 create_time 兜底。"""
        data = self.vector_story.get(include=["metadatas"])
        result = {}
        for metadata in data.get("metadatas") or []:
            metadata = metadata or {}
            source = metadata.get("source")
            if source and source not in result:
                result[source] = metadata
        return result

    def get_structured_all(self):
        """返回未过期的结构化结果，并附上统一计算后的期限与权限。"""
        from app.extract.paper_extractor import load_structured
        docs = load_structured()
        source_metadata = self._source_metadata()
        result = {}
        for name, info in docs.items():
            """
            metadata:
                "source": filename,
                "text": marked_text,
                "page_start": min(numbered),
                "page_end": max(numbered),
                "page_count": len(set(numbered)),
                "pages": {p: "\n".join(t) for p, t in sorted(pages.items())},
                "chunks": [],
                "metadatas": metas,
            
            """
            metadata = metadata_with_defaults(source_metadata.get(name))
            if is_expired(metadata):
                continue
            item = dict(info)
            item["time"] = metadata["time"]
            item["permission"] = metadata["permission"]
            result[name] = item
        return result
    def get_structured_designate(self,filename):
        """取某一篇的结构化结果，没有就返回 None。"""
        return self.get_structured_all().get(filename)
    def get_designate(self,filename):
        """按文件名取该篇的全部块，用于展示或调试。"""
        return self.vector_story.get(where={"source":filename})
    def hybrid_search_two(self,query:str,k=10):
        """第一段召回：向量 Top-k + BM25 Top-k，两路各返回各的，还没合并。

        返回值是个二元组 (向量结果, BM25结果)，两边结构不一样：
          向量结果是 [(Document, 余弦相似度), ...]
          BM25 结果是 [{"text", "bm25_score", "metadata"}, ...]
        合并发生在 bm25_score.hybrid_search 里。
        """
        vector_res=self.vector_story.similarity_search_with_score(query,k=k)
        res = []
        for doc, d in vector_res:  # 打分
            doc.metadata = metadata_with_defaults(doc.metadata)
            if is_expired(doc.metadata):
                continue
            # similarity_search_with_score 给的是 L2 距离的平方，不是相似度。
            # 归一化向量的情况下 cos = 1 - d²/2，这一步把距离换回 0~1 的相似度，
            # 才能和 BM25 做加权（两者必须同量纲）。
            cos_sim = 1 - (d ** 2) / 2
            # 浮点误差可能算出 1.0000000002 或 -0.0000001，截断回 [0,1]
            cos_sim = max(min(cos_sim, 1.0), 0.0)
            res.append((doc, cos_sim))

        #BM25关键词召回
        # 库里还没有任何一篇（首次启动 / 全删光）时 BM25 是 None，直接只用向量那一路。
        # 第二个元素必须是空列表，不能塞字符串占位：下游 hybrid_search 会逐条按字典取
        # bm_item["text"]，塞占位符就会 string indices must be integers。
        # 早期写法是 ["bm25 is worry"]，那时数据一直在库里从没走到这个分支；
        # 一旦库是空的（重传之前），它就成了默认路径，一查就崩。
        if self.kno.bm25 is None or len(self.kno.bm25_corpus) == 0:
            return res, []
        tokenized_query = jieba.lcut(query)
        scores=self.kno.bm25.get_scores(tokenized_query)
        score_with_index = []
        for idx, score in enumerate(scores):
            # 存 (-分数, 下标) 再升序排，等价于按分数降序；
            # 带上 idx 是为了排序稳定，分数相同时保持原顺序。
            score_with_index.append((-score, idx))  # 负号，方便从小到大=分数从大到小
        score_with_index.sort()
        result = []
        source_metadata = self._source_metadata()
        for item in score_with_index[:k]:
            idx = item[1]
            score_val = scores[idx]
            # bm25_corpus 里存的是分词后的列表，拼回字符串才能当文本用
            chunk_text = "".join(self.kno.bm25_corpus[idx])
            meta_info = self.kno.bm25_chunk_source[idx]
            # 旧 BM25 块没有 create_time，用同篇 Chroma metadata 计算原来的 7 天期限。
            legacy_metadata = source_metadata.get(meta_info.get("source"), {})
            meta_info = metadata_with_defaults({**legacy_metadata, **meta_info})
            if is_expired(meta_info):
                continue
            result.append({
                "text": chunk_text,
                "bm25_score": float(score_val),
                "metadata": meta_info
            })
        return res,result  # bm25_res为纯文本
    def result_search(self,query,k=10):
        """对外的检索入口：两路召回 → 融合排序 → 返回 Top-k 带 metadata 的块。

        融合要重算 BM25 的绝对分，idf 来自全库分词结果（Knolege.bm25_corpus）。
        传分词不传原文：那份分词入库时就有、bm25.pkl 里存着，
        BM25Calculator 直接用，省掉每题 0.67 s 的重复切词（分数逐条不变）。
        """
        # 一次提问一个 id：这一问后续的所有日志都会自动带上它，
        # 出问题时能按 id 把一题的日志整段捞出来，不用靠时间戳去猜。
        new_request_id()
        with timed("retrieve", k=k):
            res=self.hybrid_search_two(query,k=k)
            vector_res = res[0]
            bm25_res= res[-1]
            final_result = hybrid_search(
                vector_res=vector_res,
                bm25_res=bm25_res,
                corpus_tokens=self.kno.bm25_corpus,
                query=query,
                k=k,
            )
        # 记「问了什么、召回了几条、最相关的是哪一页」——出问题时靠这三样回溯
        if final_result:
            top = final_result[0]["metadata"]
            log.info("retrieve.done", query=query, returned=len(final_result),
                     top1=top.get("source"), page=top.get("page_number"))
        else:
            log.warning("retrieve.empty", query=query)
        return final_result

if __name__=="__main__":
    # 单独跑本文件可以验一次召回：打印全库的块 id，用来确认入库是否成功
    a=vctor_story_search()
    print(a.get_designate("1706.03762v1.pdf"))
