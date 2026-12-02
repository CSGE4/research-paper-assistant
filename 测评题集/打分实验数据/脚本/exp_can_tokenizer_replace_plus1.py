"""换分词器 + 重标 (beta, scale) 能不能替代 Calculator 的 +1？

四个组合：
  分词器  jieba（现状，会产生空格 token）/ 正则+停用词（不产生空格 token）
  IDF     Okapi（负值截断成 eps*avg_idf）/ Calculator（+1，恒正）
每个组合都扫 (alpha, beta, scale) 网格，取各自最优点再比——否则对 Okapi 不公平。

指标：中文 37 题、英文 37 题（页级 MRR）。
"""
import json
import math
import os
import sys

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
OUT = os.path.join(WS, "_eval_run")
sys.path.insert(0, P)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同目录公共模块
sys.dont_write_bytecode = True
os.chdir(WS)

import jieba

jieba.setLogLevel(60)

from exp_tokenizer import load_cases, ORIG_Lcut, tok_jieba, tok_word_stop  # noqa: E402
from probe_en_gradient import load_hand_en  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402
from app.rag.bm25_score import BM25Calculator  # noqa: E402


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


def mrr_of(ranks):
    n = len(ranks)
    total = 0.0
    for r in ranks:
        if r:
            total += 1.0 / r
    return total / n


def hits_of(ranks):
    h1 = 0
    h10 = 0
    for r in ranks:
        if r == 1:
            h1 += 1
        if r:
            h10 += 1
    return h1, h10


def sig(v, beta, scale, raw=0.5):
    if v < raw:
        return 0.0
    return 1.0 / (1.0 + math.exp(-(v - beta) / scale))


def main():
    import pickle

    with open(os.path.join(P, "bm25.pkl"), "rb") as f:
        pkl = pickle.load(f)
    texts = []
    for one in pkl["tokens"]:
        texts.append("".join(one))
    sources = pkl["source"]
    print("语料 %d 块" % len(texts))

    cases = load_cases()
    hand_en = load_hand_en()
    with open(os.path.join(WS, "_tools", "retrieval_cache.json"), encoding="utf-8") as f:
        zh_cache = json.load(f)
    with open(os.path.join(OUT, "vec_cache_en.json"), encoding="utf-8") as f:
        en_cache = json.load(f)

    zh = []
    for q, fn, pages in cases:
        zh.append({"q": q, "expected": set((fn, p) for p in pages),
                   "vec": zh_cache[q]["vec"]})
    en = []
    for (q_zh, fn, pages), q in zip(cases, hand_en):
        en.append({"q": q, "expected": set((fn, p) for p in pages),
                   "vec": en_cache[q]})
    sets = [("中文 37", zh), ("英文 37", en)]

    ALPHAS = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
    BETAS = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 40.0]
    SCALES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0]

    combos = [
        ("jieba + Calculator（现状）", tok_jieba, "calc"),
        ("jieba + Okapi", tok_jieba, "okapi"),
        ("正则+停用词 + Calculator", tok_word_stop, "calc"),
        ("正则+停用词 + Okapi", tok_word_stop, "okapi"),
    ]

    results = {}
    for label, tok, style in combos:
        print()
        print("=" * 70)
        print(label)
        print("-" * 70)

        # 建索引（分词器要临时替换，Calculator 内部也是 jieba.lcut）
        jieba.lcut = tok
        if style == "okapi":
            corpus_tokens = []
            for t in texts:
                corpus_tokens.append(tok(t))
            index = BM25Okapi(corpus_tokens)
            calc = None
        else:
            index = None
            calc = BM25Calculator(texts)

        for set_label, qs in sets:
            packs = []
            for item in qs:
                q = item["q"]
                if style == "okapi":
                    scores = index.get_scores(tok(q))
                else:
                    scores = None
                cand = {}
                for x in item["vec"]:
                    cand[x["text"]] = {"vec": x["score"], "bm25": 0.0,
                                       "meta": x["meta"]}
                if style == "okapi":
                    order = sorted(range(len(scores)),
                                   key=lambda i: (-scores[i], i))
                    for idx in order[:10]:
                        text = texts[idx]
                        rec = cand.setdefault(text, {"vec": 0.0, "bm25": 0.0,
                                                     "meta": sources[idx]})
                        if not rec["meta"]:
                            rec["meta"] = sources[idx]
                        rec["bm25"] = float(scores[idx])
                else:
                    # Calculator 没有全库打分接口，就按它自己的分数排全库取 Top-10
                    # （召回和打分用同一个口径，这样比较的是「最好能做到多少」）
                    scored = []
                    for i, text in enumerate(texts):
                        scored.append((-calc.get_score(q, text), i))
                    scored.sort()
                    for neg, idx in scored[:10]:
                        text = texts[idx]
                        rec = cand.setdefault(text, {"vec": 0.0, "bm25": 0.0,
                                                     "meta": sources[idx]})
                        if not rec["meta"]:
                            rec["meta"] = sources[idx]
                        rec["bm25"] = -neg
                packs.append({"expected": item["expected"], "cand": cand})

            best = None
            for alpha in ALPHAS:
                for beta in BETAS:
                    for scale in SCALES:
                        ranks = []
                        for pack in packs:
                            items = list(pack["cand"].items())
                            scored = []
                            for _text, rec in items:
                                norm = sig(rec["bm25"], beta, scale)
                                scored.append(alpha * norm + (1 - alpha) * rec["vec"])
                            order = sorted(range(len(items)),
                                           key=lambda i: (-scored[i], i))
                            ms = []
                            for i in order[:10]:
                                ms.append(items[i][1]["meta"])
                            ranks.append(rank_of(ms, pack["expected"]))
                        m = mrr_of(ranks)
                        if best is None or m > best[0]:
                            best = (m, alpha, beta, scale, ranks)
            h1, h10 = hits_of(best[4])
            print("  %-8s MRR %.3f  (α=%.2f β=%.0f scale=%.1f)  hit@1 %d/%d  hit@10 %d/%d"
                  % (set_label, best[0], best[1], best[2], best[3],
                     h1, len(packs), h10, len(packs)))
            results[(label, set_label)] = best

        jieba.lcut = ORIG_Lcut

    print()
    print("=" * 70)
    print("汇总：各自扫到最优参数后的 MRR")
    print("%-28s %-12s %-12s" % ("组合", "中文 37", "英文 37"))
    for label, _tok, style in combos:
        a = results.get((label, "中文 37"))
        b = results.get((label, "英文 37"))
        print("%-28s %-12s %-12s"
              % (label,
                 "%.3f" % a[0] if a else "-",
                 "%.3f" % b[0] if b else "-"))


if __name__ == "__main__":
    main()
