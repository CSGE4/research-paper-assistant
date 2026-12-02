"""pool=10/20 的真实检索耗时拆解（现状 Calculator vs 删掉 Calculator）。

拆成三段量：
  向量召回（含网络 embedding）
  BM25 召回（本地，727 块打分）
  融合（现状要把 727 块重新分词建索引；删掉那版直接用召回分数）
"""
import os
import statistics
import sys
import time

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
OUT = os.path.join(WS, "_eval_run")
sys.path.insert(0, P)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同目录公共模块
sys.dont_write_bytecode = True
os.chdir(P)

from app import config

config.persist_directory = os.path.join(OUT, "chroma_live")
config.sqlite_path = os.path.join(OUT, "ab_memory.db")

import jieba  # noqa: E402

jieba.setLogLevel(60)
from app.rag.vctor import vctor_story_search  # noqa: E402
from app.rag import bm25_score as cur  # noqa: E402

QS = [
    "Transformer 训练用了多少块 GPU？",
    "CLIP 在 ImageNet 上的 zero-shot 准确率是多少？",
    "LoRA 的 A 矩阵用什么方式初始化？",
    "FlashAttention 的反向传播为什么用重计算？",
    "RWKV 的 token shift 是什么？",
    "WebText2 数据集有多少 token？",
    "Table 3 里 Transformer big 的 dev perplexity 是多少？",
    "Scaling Laws 里 L(N, D) 指的是什么？",
    "LoRA 里 r = 64 的结果比 r = 4 好多少？",
    "E2E NLG Challenge 用的评估指标是什么？",
]


def sig(score, beta=4.0, scale=4.0, rt=0.5):
    import math
    if score < rt:
        return 0.0
    return 1.0 / (1.0 + math.exp(-(score - beta) / scale))


def fuse_nocalc(vec, bm, k, alpha=0.20):
    """删掉 Calculator：直接用召回那一步的 bm25_score（Okapi 原始分）。"""
    best = {}
    order = []
    for doc, cos in vec:
        best[doc.page_content] = [cos, 0.0, doc.metadata]
        order.append(doc.page_content)
    for item in bm:
        text = item["text"]
        if text in best:
            best[text][1] = item["bm25_score"]
        else:
            best[text] = [0.0, item["bm25_score"], item["metadata"]]
            order.append(text)
    rows = []
    for text in order:
        cos, raw, meta = best[text]
        rows.append((alpha * sig(raw, rt=0.0) + (1 - alpha) * cos, meta))
    rows.sort(key=lambda x: -x[0])
    return rows[:k]


def bench(k, n_round=3):
    vs = vctor_story_search()
    vec_t, bm_t, cur_t, nc_t = [], [], [], []
    for _r in range(n_round):
        for q in QS:
            t = time.time()
            vec, bm = vs.hybrid_search_two(q, k=k)
            both = time.time() - t
            # 再把两段拆开量一次（只量不占结果的第二次调用）
            t = time.time()
            v2 = vs.vector_story.similarity_search_with_score(q, k=k)
            vec_t.append(time.time() - t)
            t = time.time()
            sc = vs.kno.bm25.get_scores(jieba.lcut(q))
            order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))
            bm_t.append(time.time() - t)
            _ = both

            texts = vs.vector_story.get()["documents"]
            t = time.time()
            cur.hybrid_search(vec, bm, texts, q, k=k, alpha=0.20)
            cur_t.append(time.time() - t)

            t = time.time()
            fuse_nocalc(v2, bm, k)
            nc_t.append(time.time() - t)

    def stat(xs):
        return statistics.median(xs) * 1000

    print("pool=%-2d  向量召回 %6.0f ms | BM25 召回 %5.0f ms | 融合(现状) %6.0f ms | 融合(无Calculator) %5.1f ms"
          % (k, stat(vec_t), stat(bm_t), stat(cur_t), stat(nc_t)))
    return stat(vec_t), stat(bm_t), stat(cur_t), stat(nc_t)


def main():
    for k in (10, 20):
        bench(k)
    # 727 块建索引的固定成本
    vs = vctor_story_search()
    texts = vs.vector_story.get()["documents"]
    t = time.time()
    cur.BM25Calculator(texts)
    print("BM25Calculator 建索引一次：%.0f ms（每查一次重建一次）" % ((time.time() - t) * 1000))
    t = time.time()
    vs.vector_story.get()
    print("chroma get() 全库：%.0f ms" % ((time.time() - t) * 1000))


if __name__ == "__main__":
    main()
