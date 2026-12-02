"""把「梯度被压平」这件事量化：sigmoid 到底把分数压成了什么样。

三个问题
  1. BM25 候选（Top-10）的原始分跨度多大？压完之后剩多大？
  2. 这点剩下来的差异，跟向量那一路的差异比是什么量级？
  3. β=2 的结果和「进名单=1、没进=0」的结果，排序是不是实际上一样？
"""
import json
import math
import os
import sys

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
sys.path.insert(0, P)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同目录公共模块
sys.dont_write_bytecode = True
os.chdir(WS)

import jieba

jieba.setLogLevel(60)

from exp_tokenizer import load_corpus, load_cases  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402
import bm25_score_b as new  # noqa: E402


def sig(score, beta, scale=4.0, raw=0.0):
    if score < raw:
        return 0.0
    return 1.0 / (1.0 + math.exp(-(score - beta) / scale))


def main():
    texts, metas = load_corpus()
    cases = load_cases()
    with open(os.path.join(WS, "_tools", "retrieval_cache.json"), encoding="utf-8") as f:
        cache = json.load(f)

    tokenized = []
    for text in texts:
        tokenized.append(jieba.lcut(text))
    okapi = BM25Okapi(tokenized)

    print("=== 第 1 题逐条看（%s）===" % cases[0][0][:30])
    q = cases[0][0]
    scores = okapi.get_scores(jieba.lcut(q))
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    print("%-4s %10s %14s %14s" % ("名次", "原始分", "β=4 压完", "β=2 压完"))
    for rank, idx in enumerate(order[:10], 1):
        raw = float(scores[idx])
        print("%-4d %10.2f %14.4f %14.4f"
              % (rank, raw, sig(raw, 4.0, 4.0, 0.5), sig(raw, 2.0, 4.0, 0.0)))

    # 全库统计：候选内部的压缩幅度 vs 列表内外的差距
    print()
    spread_b2 = []
    spread_b4 = []
    in_min = []
    for q, fn, pages in cases:
        scores = okapi.get_scores(jieba.lcut(q))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        vals_b2 = []
        vals_b4 = []
        for idx in order[:10]:
            raw = float(scores[idx])
            vals_b2.append(sig(raw, 2.0, 4.0, 0.0))
            vals_b4.append(sig(raw, 4.0, 4.0, 0.5))
        spread_b2.append(max(vals_b2) - min(vals_b2))
        spread_b4.append(max(vals_b4) - min(vals_b4))
        in_min.append(min(vals_b2))

    print()
    print("=== 37 题：Top-10 内部压完之后的跨度（最大−最小）===")
    print("β=4（线上尺度）  平均 %.3f" % (sum(spread_b4) / len(spread_b4)))
    print("β=2（B 方案）    平均 %.3f" % (sum(spread_b2) / len(spread_b2)))
    print("「进名单」和「没进名单」的差距：%.3f（= 名单内最低分 %.3f − 名单外 %.3f）"
          % (sum(in_min) / len(in_min) - sig(0, 2.0, 4.0, 0.0),
             sum(in_min) / len(in_min), sig(0, 2.0, 4.0, 0.0)))

    # 向量那一路的跨度做对照
    vec_spread = []
    for q, fn, pages in cases:
        vs = []
        for x in cache[q]["vec"]:
            vs.append(x["score"])
        vec_spread.append(max(vs) - min(vs))
    print("向量那一路 Top-10 的跨度：平均 %.3f" % (sum(vec_spread) / len(vec_spread)))

    # β=2 和 0/1 名单加成，排出来的顺序是不是一样
    from langchain_core.documents import Document

    same = 0
    diffs = 0
    for q, fn, pages in cases:
        scores = okapi.get_scores(jieba.lcut(q))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        bm_list = []
        for idx in order[:10]:
            bm_list.append({"text": texts[idx], "bm25_score": float(scores[idx]),
                            "metadata": metas[idx]})
        vec_objs = []
        for x in cache[q]["vec"]:
            doc = Document(page_content=x["text"], metadata=x["meta"])
            vec_objs.append((doc, x["score"]))

        out = new.hybrid_search(vec_objs, bm_list, q, k=10, alpha=0.20,
                                beta=2.0, raw_threshold=0.0)
        ranks_b2 = [it["text"] for it in out]

        # 0/1 名单加成，alpha 也取 0.20
        cand = {}
        for doc, score in vec_objs:
            cand[doc.page_content] = {"vec": score, "hit": 0.0}
        for item in bm_list:
            rec = cand.setdefault(item["text"], {"vec": 0.0, "hit": 0.0})
            rec["hit"] = 1.0
        items = list(cand.items())
        scored = []
        for _text, rec in items:
            scored.append(0.20 * rec["hit"] + 0.8 * rec["vec"])
        order2 = sorted(range(len(items)), key=lambda i: (-scored[i], i))
        ranks_bin = []
        for i in order2[:10]:
            ranks_bin.append(items[i][0])

        if ranks_b2 == ranks_bin:
            same += 1
        else:
            diffs += 1

    print()
    print("β=2 与「0/1 名单加成」Top-10 顺序完全一致的题数：%d / %d（不一致 %d）"
          % (same, len(cases), diffs))


if __name__ == "__main__":
    main()
