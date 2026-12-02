"""测方案 B 的真实效果：同一批向量结果 + 同一批 BM25 召回，只换融合打分。

检查四件事
  1. 候选集是否完全一致（B 不该改变召回，只该改变排序）
  2. 37 题的 hit@1 / hit@10 / MRR 怎么变
  3. beta / alpha 各自的敏感性，确认 0.621 那个点是不是噪声
  4. 每题融合耗时（线上版 vs B 版），以及空库边界会不会崩
"""
import json
import math
import os
import random
import sys
import time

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
from langchain_core.documents import Document  # noqa: E402
from app.rag import bm25_score as cur  # noqa: E402
import bm25_score_b as new  # noqa: E402


def key_of(meta):
    try:
        return (meta.get("source"), int(meta.get("page_number")))
    except (TypeError, ValueError):
        return None


def rank_of(metas, expected):
    for i, m in enumerate(metas, 1):
        if key_of(m) in expected:
            return i
    return None


def score_of(ranks):
    n = len(ranks)
    hit1 = 0
    hit10 = 0
    total = 0.0
    for r in ranks:
        if r == 1:
            hit1 += 1
        if r:
            hit10 += 1
            total += 1.0 / r
    return hit1, hit10, total / n


def paired(base, other):
    diffs = []
    win = 0
    lose = 0
    same = 0
    for a, b in zip(base, other):
        ra = 1.0 / a if a else 0.0
        rb = 1.0 / b if b else 0.0
        diffs.append(rb - ra)
        if rb > ra:
            win += 1
        elif rb < ra:
            lose += 1
        else:
            same += 1
    mean = sum(diffs) / len(diffs)
    rng = random.Random(20261110)
    boots = []
    for _ in range(20000):
        s = 0.0
        for _i in range(len(diffs)):
            s += diffs[rng.randrange(len(diffs))]
        boots.append(s / len(diffs))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots))]
    return mean, lo, hi, win, lose, same


def main():
    t0 = time.time()
    texts, metas = load_corpus()
    cases = load_cases()
    with open(os.path.join(WS, "_tools", "retrieval_cache.json"), encoding="utf-8") as f:
        cache = json.load(f)
    print("语料 %d 块，题目 %d 道" % (len(texts), len(cases)))

    def cur_hs(vec_objs, bm_list, q, **kw):
        """线上签名多一个 all_doc_texts（全库原文，用来重建 BM25）。"""
        return cur.hybrid_search(vec_objs, bm_list, texts, q, **kw)

    tokenized = []
    for text in texts:
        tokenized.append(jieba.lcut(text))
    okapi = BM25Okapi(tokenized)

    packs = []
    for q, fn, pages in cases:
        expected = set((fn, p) for p in pages)
        scores = okapi.get_scores(jieba.lcut(q))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))

        bm_list = []
        for idx in order[:10]:
            bm_list.append({
                "text": texts[idx],
                "bm25_score": float(scores[idx]),
                "metadata": metas[idx],
            })

        vec_objs = []
        for x in cache[q]["vec"]:
            doc = Document(page_content=x["text"], metadata=x["meta"])
            vec_objs.append((doc, x["score"]))

        packs.append({"q": q, "expected": expected, "vec": vec_objs, "bm": bm_list})

    # ---------- 1. 候选集一致性 ----------
    same_set = 0
    for pack in packs:
        cur_out = cur_hs(pack["vec"], pack["bm"], pack["q"], k=10, alpha=0.20)
        new_out = new.hybrid_search(pack["vec"], pack["bm"], pack["q"], k=10, alpha=0.20)
        set_a = set()
        for it in cur_out:
            set_a.add(it["text"])
        set_b = set()
        for it in new_out:
            set_b.add(it["text"])
        if set_a == set_b:
            same_set += 1
    print("Top-10 候选集完全相同的题数：%d / %d" % (same_set, len(packs)))

    # ---------- 2. 37 题指标 ----------
    tb = time.time()
    ranks_cur = []
    for pack in packs:
        out = cur_hs(pack["vec"], pack["bm"], pack["q"], k=10, alpha=0.20)
        ranks_cur.append(rank_of([it["metadata"] for it in out], pack["expected"]))
    cur_sec = time.time() - tb

    tb = time.time()
    ranks_new = []
    for pack in packs:
        out = new.hybrid_search(pack["vec"], pack["bm"], pack["q"], k=10, alpha=0.20)
        ranks_new.append(rank_of([it["metadata"] for it in out], pack["expected"]))
    new_sec = time.time() - tb

    h1, h10, mrr = score_of(ranks_cur)
    print()
    print("=== alpha=0.20（现状参数）===")
    print("线上版  %2d/37  %2d/37  MRR %.3f   融合耗时 %.2fs（%.0f ms/题）"
          % (h1, h10, mrr, cur_sec, cur_sec / len(packs) * 1000))
    h1, h10, mrr = score_of(ranks_new)
    print("B 版    %2d/37  %2d/37  MRR %.3f   融合耗时 %.3fs（%.0f ms/题）"
          % (h1, h10, mrr, new_sec, new_sec / len(packs) * 1000))
    mean, lo, hi, win, lose, same = paired(ranks_cur, ranks_new)
    print("配对差 %+0.3f  95%%CI [%+0.3f, %+0.3f]  胜%d 负%d 平%d"
          % (mean, lo, hi, win, lose, same))

    # ---------- 3. 超参敏感性 ----------
    print()
    print("=== B 版对 beta 的敏感性（alpha 固定 0.20）===")
    for beta in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        ranks = []
        for pack in packs:
            out = new.hybrid_search(pack["vec"], pack["bm"], pack["q"], k=10,
                                    alpha=0.20, beta=beta)
            ranks.append(rank_of([it["metadata"] for it in out], pack["expected"]))
        h1, h10, mrr = score_of(ranks)
        print("beta=%.0f  %2d/37  %2d/37  MRR %.3f" % (beta, h1, h10, mrr))

    print()
    print("=== B 版对 alpha 的敏感性（beta=2, raw=0）===")
    for alpha in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
        ranks = []
        for pack in packs:
            out = new.hybrid_search(pack["vec"], pack["bm"], pack["q"], k=10, alpha=alpha)
            ranks.append(rank_of([it["metadata"] for it in out], pack["expected"]))
        h1, h10, mrr = score_of(ranks)
        print("alpha=%.2f  %2d/37  %2d/37  MRR %.3f" % (alpha, h1, h10, mrr))

    print()
    print("=== 线上版对 alpha 的敏感性（beta=4, raw=0.5）===")
    for alpha in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
        ranks = []
        for pack in packs:
            out = cur_hs(pack["vec"], pack["bm"], pack["q"], k=10, alpha=alpha)
            ranks.append(rank_of([it["metadata"] for it in out], pack["expected"]))
        h1, h10, mrr = score_of(ranks)
        print("alpha=%.2f  %2d/37  %2d/37  MRR %.3f" % (alpha, h1, h10, mrr))

    # ---------- 4. 边界：BM25 召回为空 ----------
    print()
    print("=== 边界：BM25 召回为空（空库）===")
    pack = packs[0]
    out = new.hybrid_search(pack["vec"], [], pack["q"], k=10, alpha=0.20)
    print("B 版   返回 %d 条，第一条 score=%.3f" % (len(out), out[0]["final_score"]))
    out = cur_hs(pack["vec"], [], pack["q"], k=10, alpha=0.20)
    print("线上版 返回 %d 条，第一条 score=%.3f" % (len(out), out[0]["final_score"]))

    print()
    print("总耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
