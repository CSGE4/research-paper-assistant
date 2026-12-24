from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from app.rag.knolege import Knolege, is_expired, metadata_with_defaults
from app import config
import functools
import jieba
from app.rag.bm25_score import hybrid_search
from app.rag.permission import (
    DEFAULT_USER_LEVEL,
    can_access,
    check_answer_permission,
    normalize_user_level,
)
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

    def get_structured_all(self, user_level=None):
        """返回未过期的结构化结果，并附上统一计算后的期限与权限。

        传了 user_level 时只返回该等级可见的文档（默认 None 不过滤，给 /health 与
        上传页这类不面向读者的场景用）。
        """
        from app.extract.paper_extractor import load_structured
        level = normalize_user_level(user_level) if user_level is not None else None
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
            if level is not None and not can_access(metadata["permission"], level):
                continue
            item = dict(info)
            item["time"] = metadata["time"]
            item["permission"] = metadata["permission"]
            result[name] = item
        return result
    def get_structured_designate(self,filename,user_level=None):
        """取某一篇的结构化结果，没有（或当前等级不可见）就返回 None。"""
        return self.get_structured_all(user_level=user_level).get(filename)
    def get_designate(self,filename):
        """按文件名取该篇的全部块，用于展示或调试。"""
        return self.vector_story.get(where={"source":filename})
    def hybrid_search_two(self,query:str,k=10,user_level=DEFAULT_USER_LEVEL):
        """第一段召回：向量 Top-k + BM25 Top-k，两路各返回各的，还没合并。

        返回值是个二元组 (向量结果, BM25结果)，两边结构不一样：
          向量结果是 [(Document, 余弦相似度), ...]
          BM25 结果是 [{"text", "bm25_score", "metadata"}, ...]
        合并发生在 bm25_score.hybrid_search 里。

        权限筛选（第一道）：两路都在召回阶段按 user_level 过滤，只保留
        can_access(permission, user_level) 的块，和过期过滤并排。
          · 向量路：非 internal 时多取 3 倍候选再过滤截断，避免 top-k 被无权块占满后返回空；
          · BM25 路：先过滤再取满 k 条，权限/期限一律以 Chroma 最新 metadata 为准
            （bm25.pkl 里存的是入库时的旧权限，文档权限改过就会过时）。
        """
        level = normalize_user_level(user_level)
        # 非 internal 时扩大向量候选，避免 top-k 被无权块占满后过滤为空
        fetch_k = k if level == "internal" else k * 3
        vector_res=self.vector_story.similarity_search_with_score(query,k=fetch_k)
        res = []
        for doc, d in vector_res:  # 打分
            doc.metadata = metadata_with_defaults(doc.metadata)
            if is_expired(doc.metadata):
                continue
            if not can_access(doc.metadata.get("permission"), level):
                continue
            # similarity_search_with_score 给的是 L2 距离的平方，不是相似度。
            # 归一化向量的情况下 cos = 1 - d²/2，这一步把距离换回 0~1 的相似度，
            # 才能和 BM25 做加权（两者必须同量纲）。
            cos_sim = 1 - (d ** 2) / 2
            # 浮点误差可能算出 1.0000000002 或 -0.0000001，截断回 [0,1]
            cos_sim = max(min(cos_sim, 1.0), 0.0)
            res.append((doc, cos_sim))
            if len(res) >= k:
                break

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
        for item in score_with_index:
            idx = item[1]
            score_val = scores[idx]
            # bm25_corpus 里存的是分词后的列表，拼回字符串才能当文本用
            chunk_text = "".join(self.kno.bm25_corpus[idx])
            meta_info = self.kno.bm25_chunk_source[idx]
            # 权限与期限以 Chroma 最新 metadata 为准；旧 BM25 块没有 create_time，
            # 也靠同篇 Chroma metadata 计算原来的 7 天期限。
            fresh = source_metadata.get(meta_info.get("source"))
            meta_info = metadata_with_defaults({**meta_info, **fresh} if fresh else meta_info)
            if is_expired(meta_info):
                continue
            if not can_access(meta_info.get("permission"), level):
                continue
            result.append({
                "text": chunk_text,
                "bm25_score": float(score_val),
                "metadata": meta_info
            })
            if len(result) >= k:
                break
        return res,result  # bm25_res为纯文本
    def result_search(self,query,k=10,user_level=DEFAULT_USER_LEVEL):
        """对外的检索入口：两路召回 → 融合排序 → 返回 Top-k 带 metadata 的块。

        融合要重算 BM25 的绝对分，idf 来自全库分词结果（Knolege.bm25_corpus）。
        传分词不传原文：那份分词入库时就有、bm25.pkl 里存着，
        BM25Calculator 直接用，省掉每题 0.67 s 的重复切词（分数逐条不变）。
        user_level：提问者的访问等级，两路召回都只保留该等级可见的块。
        """
        level = normalize_user_level(user_level)
        # 一次提问一个 id：这一问后续的所有日志都会自动带上它，
        # 出问题时能按 id 把一题的日志整段捞出来，不用靠时间戳去猜。
        new_request_id()
        with timed("retrieve", k=k):
            res=self.hybrid_search_two(query,k=k,user_level=level)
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
            log.info("retrieve.done", query=query, user_level=level, returned=len(final_result),
                     top1=top.get("source"), page=top.get("page_number"))
        else:
            log.warning("retrieve.empty", query=query, user_level=level)
        return final_result
    def recheck_hits(self,hits,user_level=DEFAULT_USER_LEVEL):
        """二次校验（输入模型前）：重读 Chroma 最新 metadata，判断权限是否已变更。

        检索结果里的 metadata 是召回那一刻的快照（BM25 那路还可能是旧权限）。
        在拼上下文交给模型之前再过一道：实时重读每篇文档的权限与期限，
        已过期、权限已收紧、已从库里删除的块一律丢掉，并把最新权限写回 metadata。
        """
        level = normalize_user_level(user_level)
        latest = {}
        for name, raw in self._source_metadata().items():
            latest[name] = metadata_with_defaults(raw)
        kept = []
        dropped = set()
        for hit in hits or []:
            meta = hit.get("metadata") or {}
            source = meta.get("source")
            fresh = latest.get(source)
            if fresh is None or is_expired(fresh) or not can_access(fresh.get("permission"), level):
                dropped.add(source)
                continue
            meta["permission"] = fresh["permission"]
            meta["time"] = fresh["time"]
            hit["metadata"] = meta
            kept.append(hit)
        if dropped:
            log.warning("permission.recheck_dropped", user_level=level,
                        dropped=sorted(str(name) for name in dropped))
        return kept
    def check_output(self,answer,user_level=DEFAULT_USER_LEVEL):
        """输出校验：模型最终回答里不得出现越权/过期文献的文件名或原文片段。

        每次现读 Chroma（不缓存）：权限是可能在对话中途被改的，输出校验必须用
        当前最新的权限状态。返回 (ok, reason)，reason 只用于日志，不返回给用户。
        """
        level = normalize_user_level(user_level)
        data = self.vector_story.get(include=["documents", "metadatas"])
        texts = data.get("documents") or []
        metas = data.get("metadatas") or []
        allowed_names = set()
        allowed_texts = []
        forbidden_texts = []
        for text, raw in zip(texts, metas):
            meta = metadata_with_defaults(raw)
            source = meta.get("source")
            visible = (not is_expired(meta)) and can_access(meta.get("permission"), level)
            if visible:
                allowed_names.add(source)
                allowed_texts.append(text or "")
            else:
                forbidden_texts.append(text or "")
        ok, reason = check_answer_permission(
            answer,
            allowed_names,
            forbidden_texts=forbidden_texts,
            allowed_texts=allowed_texts,
        )
        if not ok:
            log.warning("permission.output_blocked", user_level=level, reason=reason)
        return ok, reason


@functools.lru_cache(maxsize=1)
def default_vctor():
    """进程级检索门面单例：工具、路由和输出校验共用，不重复开 Chroma 客户端。"""
    return vctor_story_search()

if __name__=="__main__":
    # 单独跑本文件可以验一次召回：打印全库的块 id，用来确认入库是否成功
    a=vctor_story_search()
    print(a.get_designate("1706.03762v1.pdf"))
