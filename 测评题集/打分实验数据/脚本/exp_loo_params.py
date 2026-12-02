"""留一法：每个组合的 (alpha, beta, scale) 到底能不能"学出来"。

做法
  1. 召回统一用 Okapi Top-10（和线上一致），只换「打分函数」和「分词器」
  2. 对每题、每组参数预先算好 1/rank，存成矩阵
  3. 留一法：用其余 36 题挑最优参数，再拿它测留出的那一题
  4. 同时给出「用全部 37 题挑参数」的 in-sample 值，两者差距就是过拟合幅度
"""
import json
import math
import os
import pickle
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

ALPHAS = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
BETAS = [0.0, 2.0, 4.0, 8.0, 16.0, 32.0]
SCALES = [0.5, 1.0, 2.0, 4.0, 8.0, 20.0]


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


def sig(v, beta, scale, raw=0.5):
    if v < raw:
        return 0.0
    return 1.0 / (1.0 + math.exp(-(v - beta) / scale))


def main():
    with open(os.path.join(P, "bm25.pkl"), "rb") as f:
        pkl = pickle.load(f)
    texts = []
    for one in pkl["tokens"]:
        texts.append("".join(one))
    sources = pkl["source"]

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

    combos = [
        ("jieba+Calculator", tok_jieba, "calc"),
        ("jieba+Okapi", tok_jieba, "okapi"),
        ("正则+Calculator", tok_word_stop, "calc"),
        ("正则+Okapi", tok_word_stop, "okapi"),
    ]

    params = []
    for alpha in ALPHAS:
        for beta in BETAS:
            for scale in SCALES:
                params.append((alpha, beta, scale))
    print("参数组合数：%d（%d α × %d β × %d scale）"
          % (len(params), len(ALPHAS), len(BETAS), len(SCALES)))

    summary = {}
    for label, tok, style in combos:
        print()
        print("=" * 72)
        print(label)
        jieba.lcut = tok
        corpus_tokens = []
        for t in texts:
            corpus_tokens.append(tok(t))
        okapi = BM25Okapi(corpus_tokens)
        calc = None
        if style == "calc":
            calc = BM25Calculator(texts)

        for set_label, qs in sets:
            packs = []
            for item in qs:
                q = item["q"]
                scores = okapi.get_scores(tok(q))
                order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
                cand = {}
                for x in item["vec"]:
                    cand[x["text"]] = {"vec": x["score"], "bm25": 0.0,
                                       "meta": x["meta"]}
                for idx in order[:10]:
                    text = texts[idx]
                    rec = cand.setdefault(text, {"vec": 0.0, "bm25": 0.0,
                                                 "meta": sources[idx]})
                    if not rec["meta"]:
                        rec["meta"] = sources[idx]
                    if style == "okapi":
                        rec["bm25"] = float(scores[idx])
                    else:
                        rec["bm25"] = calc.get_score(q, text)
                packs.append({"expected": item["expected"], "cand": cand})

            n = len(packs)
            # 预先算 R[q][参数] = 1/rank
            R = []
            for pack in packs:
                items = list(pack["cand"].items())
                vecs = []
                raws = []
                metas = []
                for _text, rec in items:
                    vecs.append(rec["vec"])
                    raws.append(rec["bm25"])
                    metas.append(rec["meta"])
                row = []
                for alpha, beta, scale in params:
                    scored = []
                    for i in range(len(items)):
                        norm = sig(raws[i], beta, scale)
                        scored.append(alpha * norm + (1 - alpha) * vecs[i])
                    order = sorted(range(len(items)),
                                   key=lambda i: (-scored[i], i))
                    ms = []
                    for i in order[:10]:
                        ms.append(metas[i])
                    r = rank_of(ms, pack["expected"])
                    row.append(1.0 / r if r else 0.0)
                R.append(row)

            # in-sample：全部题上挑最优
            best_all = None
            for p_idx, p in enumerate(params):
                total = 0.0
                for row in R:
                    total += row[p_idx]
                m = total / n
                if best_all is None or m > best_all[0]:
                    best_all = (m, p)
            # 留一法
            loo_total = 0.0
            for q_idx in range(n):
                best = None
                for p_idx, p in enumerate(params):
                    total = 0.0
                    for j in range(n):
                        if j == q_idx:
                            continue
                        total += R[j][p_idx]
                    m = total / (n - 1)
                    if best is None or m > best[0]:
                        best = (m, p_idx)
                loo_total += R[q_idx][best[1]]
            loo_mrr = loo_total / n

            print("  %-8s in-sample %.3f (α=%.2f β=%.0f scale=%.1f)   留一法 %.3f"
                  % (set_label, best_all[0], best_all[1][0], best_all[1][1],
                     best_all[1][2], loo_mrr))
            summary[(label, set_label)] = (best_all[0], loo_mrr)
        jieba.lcut = ORIG_Lcut

    print()
    print("=" * 72)
    print("%-18s %-24s %-24s" % ("组合", "中文 37 in/LOO", "英文 37 in/LOO"))
    for label, _tok, _style in combos:
        a = summary[(label, "中文 37")]
        b = summary[(label, "英文 37")]
        print("%-18s %.3f / %.3f            %.3f / %.3f"
              % (label, a[0], a[1], b[0], b[1]))


if __name__ == "__main__":
    main()
