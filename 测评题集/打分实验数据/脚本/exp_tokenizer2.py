"""分词器 × 融合参数 的二维扫描。

上一轮结论：换分词器后 BM25 单独用变好了（0.423→0.445），但融合反而变差（0.585→0.565）。
一个合理的反驳是"参数没跟着重标定"——BM25 归一化里 beta=4.0 和 raw_threshold=0.5 的锚点
是按 jieba 的分数分布定的，换分词器后 token 数变了，分布也变了。

所以这里把 (alpha, beta, raw_threshold) 一起扫，看新分词器能不能在某个参数点上翻盘。
注意：在 37 题上取网格最优是乐观值，只用来判断"还有没有空间"，不能当效果上报。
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
ORIG_Lcut = jieba.lcut

from exp_tokenizer import (  # noqa: E402
    load_corpus, load_cases, tok_jieba, tok_jieba_lower,
    tok_word, tok_word_stop, tok_word_stop_stem,
)

CASES = load_cases()
with open(os.path.join(WS, "_tools", "retrieval_cache.json"), encoding="utf-8") as f:
    CACHE = json.load(f)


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
    total = 0.0
    for r in ranks:
        if r:
            total += 1.0 / r
    return total / len(ranks)


def build_candidates(texts, metas, tokenizer):
    """跑一遍召回+打分，把原始分留下，后面参数怎么变都不用重算。"""
    from rank_bm25 import BM25Okapi
    from app.rag import bm25_score

    tokenized = []
    for text in texts:
        tokenized.append(tokenizer(text))
    okapi = BM25Okapi(tokenized)

    jieba.lcut = tokenizer
    bm25_score.jieba.lcut = tokenizer
    calc = bm25_score.BM25Calculator(texts)

    out = []
    for q, fn, pages in CASES:
        expected = set((fn, p) for p in pages)
        scores = okapi.get_scores(tokenizer(q))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        top = order[:10]

        c = CACHE[q]
        cand = {}
        for x in c["vec"]:
            cand[x["text"]] = {"vec": x["score"], "bm25": 0.0, "meta": x["meta"]}
        for idx in top:
            text = texts[idx]
            rec = cand.setdefault(text, {"vec": 0.0, "bm25": 0.0, "meta": metas[idx]})
            if not rec["meta"]:
                rec["meta"] = metas[idx]
            rec["bm25"] = calc.get_score(q, text)
        out.append({"q": q, "expected": expected, "cand": cand})

    jieba.lcut = ORIG_Lcut
    bm25_score.jieba.lcut = ORIG_Lcut
    return out


def sig(score, beta, scale=4.0, raw_threshold=0.5):
    if score < raw_threshold:
        return 0.0
    return 1.0 / (1.0 + math.exp(-(score - beta) / scale))


def rank_at(cand, expected, alpha, beta, raw_threshold):
    items = list(cand.items())
    scores = []
    for _text, rec in items:
        scores.append(alpha * sig(rec["bm25"], beta, 4.0, raw_threshold)
                      + (1 - alpha) * rec["vec"])
    order = sorted(range(len(items)), key=lambda i: (-scores[i], i))
    metas = []
    for i in order[:10]:
        metas.append(items[i][1]["meta"])
    return rank_of(metas, expected)


def run(tokenizer, label):
    packs = build_candidates(TEXTS, METAS, tokenizer)
    return label, packs


if __name__ == "__main__":
    t0 = time.time()
    TEXTS, METAS = load_corpus()
    print("语料 %d 块" % len(TEXTS))

    variants = [
        ("V0 jieba（现状）", tok_jieba),
        ("V3 词+停用词", tok_word_stop),
        ("V4 V3+词形", tok_word_stop_stem),
    ]
    packs = {}
    for label, tok in variants:
        _, packs[label] = run(tok, label)
        print("  已算原始分：%s" % label)

    ALPHAS = [0.10, 0.20, 0.30, 0.40, 0.50]
    BETAS = [2.0, 3.0, 4.0, 5.0, 6.0]
    RAWS = [0.5, 1.0, 2.0]

    print()
    print("=== 各分词器在「生产参数」alpha=0.20 beta=4.0 raw=0.5 的表现 ===")
    base_ranks = None
    base_label = variants[0][0]
    for label, _ in variants:
        ranks = []
        for p in packs[label]:
            ranks.append(rank_at(p["cand"], p["expected"], 0.20, 4.0, 0.5))
        print("%-18s MRR %.3f" % (label, mrr_of(ranks)))
        if base_ranks is None:
            base_ranks = ranks

    print()
    print("=== 网格最优（乐观值，用于判断还有没有空间）===")
    best = {}
    for label, _ in variants:
        rows = []
        for a in ALPHAS:
            for b in BETAS:
                for raw in RAWS:
                    ranks = []
                    for p in packs[label]:
                        ranks.append(rank_at(p["cand"], p["expected"], a, b, raw))
                    rows.append((mrr_of(ranks), a, b, raw, ranks))
        rows.sort(key=lambda x: -x[0])
        top = rows[0]
        best[label] = top
        h1 = len([r for r in top[4] if r == 1])
        h10 = len([r for r in top[4] if r])
        print("%-18s MRR %.3f (a=%.2f b=%.1f raw=%.1f)  hit@1 %d/37  hit@10 %d/37"
              % (label, top[0], top[1], top[2], top[3], h1, h10))

    # 配对检验：拿 V4 的最优点去比 V0 的生产点，看是否真的更好
    print()
    print("=== 配对检验：V4 网格最优 vs V0 生产参数 ===")
    v4 = best["V4 V3+词形"][4]
    diffs = []
    win = lose = same = 0
    for i, p in enumerate(packs[base_label]):
        ra = 1.0 / base_ranks[i] if base_ranks[i] else 0.0
        rb = 1.0 / v4[i] if v4[i] else 0.0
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
    print("MRR 差 %+0.3f  95%%CI [%+0.3f, %+0.3f]  胜%d 负%d 平%d"
          % (mean, lo, hi, win, lose, same))
    print()
    print("耗时 %.1fs" % (time.time() - t0))
