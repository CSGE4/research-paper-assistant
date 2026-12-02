"""BM25 打分系统对照：现状 vs 统一 IDF vs 补齐候选。

现在管线里其实有两套 BM25：
  召回：rank_bm25.BM25Okapi，IDF = log((N-df+0.5)/(df+0.5))
  打分：bm25_score.BM25Calculator，IDF = log((N-df+0.5)/(df+0.5) + 1)
同一个库里召回排序和融合打分用的不是同一个函数。

还有一个不对称：只有被 BM25 召回的块才算 bm25 分，只被向量召回的块 bm25 恒为 0，
于是"BM25 路进来的块"天生带 0.2*1.0 的加成，"向量路进来的块"永远拿不到。

四个管线，全部改用缓存里的向量结果（分词器和向量都没动，只对比分：
  P1 现状        ：union 候选，只给 BM25 召回的块打分（Calculator）
  P2 补齐候选    ：union 候选，所有候选都打分（Calculator）
  P3 统一IDF     ：union 候选，直接用 Okapi 的分数，不再二次打分
  P4 统一IDF+补齐：所有候选都用 Okapi 的分数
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


def sig(score, beta, scale=4.0, raw_threshold=0.5):
    """线上那套绝对锚点归一化。"""
    if score < raw_threshold:
        return 0.0
    return 1.0 / (1.0 + math.exp(-(score - beta) / scale))


def rank_with(cand, expected, alpha, beta, raw_threshold):
    items = list(cand.items())
    scores = []
    for _text, rec in items:
        norm = sig(rec["bm25"], beta, 4.0, raw_threshold)
        scores.append(alpha * norm + (1 - alpha) * rec["vec"])
    order = sorted(range(len(items)), key=lambda i: (-scores[i], i))
    metas = []
    for i in order[:10]:
        metas.append(items[i][1]["meta"])
    return rank_of(metas, expected)


def paired(base, cur, label):
    diffs = []
    win = 0
    lose = 0
    same = 0
    for a, b in zip(base, cur):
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
    print("%-22s %+0.3f  95%%CI [%+0.3f, %+0.3f]  胜%2d 负%2d 平%2d"
          % (label, mean, lo, hi, win, lose, same))


def main():
    t0 = time.time()
    texts, metas = load_corpus()
    cases = load_cases()
    with open(os.path.join(WS, "_tools", "retrieval_cache.json"), encoding="utf-8") as f:
        cache = json.load(f)
    print("语料 %d 块，题目 %d 道" % (len(texts), len(cases)))

    from rank_bm25 import BM25Okapi
    from app.rag.bm25_score import BM25Calculator

    # 全库索引：两套 IDF 各建一次
    tokenized = []
    for text in texts:
        tokenized.append(jieba.lcut(text))
    okapi = BM25Okapi(tokenized)
    t_calc = time.time()
    calc = BM25Calculator(texts)
    calc_sec = time.time() - t_calc

    # 同一份文本出现多次时，取第一次出现的下标（拼接 id 与 blocks 对齐）
    index_of = {}
    for idx, text in enumerate(texts):
        if text not in index_of:
            index_of[text] = idx

    packs = []
    for q, fn, pages in cases:
        expected = set((fn, p) for p in pages)
        okapi_scores = okapi.get_scores(jieba.lcut(q))
        order = sorted(range(len(okapi_scores)), key=lambda i: (-okapi_scores[i], i))
        bm_top = order[:10]

        c = cache[q]
        cand = {}
        for x in c["vec"]:
            cand[x["text"]] = {"vec": x["score"], "meta": x["meta"],
                               "okapi": 0.0, "calc": 0.0,
                               "in_bm25": False}
        for idx in bm_top:
            text = texts[idx]
            rec = cand.setdefault(text, {"vec": 0.0, "meta": metas[idx],
                                         "okapi": 0.0, "calc": 0.0,
                                         "in_bm25": False})
            if not rec["meta"]:
                rec["meta"] = metas[idx]
            rec["in_bm25"] = True

        for text, rec in cand.items():
            idx = index_of.get(text)
            if idx is None:
                rec["okapi"] = 0.0
            else:
                rec["okapi"] = float(okapi_scores[idx])
            rec["calc"] = calc.get_score(q, text)

        packs.append({"q": q, "expected": expected, "cand": cand})

    print("候选已备好，耗时 %.1fs" % (time.time() - t0))

    ALPHAS = [0.10, 0.20, 0.30, 0.50]
    BETAS = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]
    RAWS = [0.0, 0.5, 1.0, 2.0, 3.0]

    def build_pack(mode, pack):
        """按管线口径生成 (vec, bm25, meta) 三件套。"""
        out = {}
        for text, rec in pack["cand"].items():
            if mode in ("P1", "P3"):
                if not rec["in_bm25"]:
                    # 只被向量召回：bm25 记 0，和线上一样
                    bm = 0.0
                else:
                    if mode == "P1":
                        bm = rec["calc"]
                    else:
                        bm = rec["okapi"]
            else:
                if mode == "P2":
                    bm = rec["calc"]
                else:
                    bm = rec["okapi"]
            out[text] = {"vec": rec["vec"], "bm25": bm, "meta": rec["meta"]}
        return out

    modes = ["P1", "P2", "P3", "P4"]
    names = {
        "P1": "P1 现状",
        "P2": "P2 补齐候选",
        "P3": "P3 统一IDF",
        "P4": "P4 统一IDF+补齐",
    }

    prod_ranks = {}
    print()
    print("=== 生产参数 alpha=0.20 beta=4.0 raw=0.5 ===")
    for mode in modes:
        ranks = []
        for pack in packs:
            built = build_pack(mode, pack)
            ranks.append(rank_with(built, pack["expected"], 0.20, 4.0, 0.5))
        prod_ranks[mode] = ranks
        h1, h10, mrr = score_of(ranks)
        print("%-18s %2d/37  %2d/37  MRR %.3f" % (names[mode], h1, h10, mrr))

    print()
    print("=== 网格最优（乐观值）===")
    best = {}
    for mode in modes:
        built_all = []
        for pack in packs:
            built_all.append(build_pack(mode, pack))
        rows = []
        for a in ALPHAS:
            for b in BETAS:
                for raw in RAWS:
                    ranks = []
                    for i, pack in enumerate(packs):
                        ranks.append(rank_with(built_all[i], pack["expected"], a, b, raw))
                    rows.append((score_of(ranks)[2], a, b, raw, ranks))
        rows.sort(key=lambda x: -x[0])
        top = rows[0]
        best[mode] = top
        h1, h10, _ = score_of(top[4])
        print("%-18s MRR %.3f (a=%.2f b=%.0f raw=%.1f)  %2d/37  %2d/37"
              % (names[mode], top[0], top[1], top[2], top[3], h1, h10))

    print()
    print("=== 配对检验（相对 P1 在 alpha=0.20 的表现）===")
    base = prod_ranks["P1"]
    for mode in ("P2", "P3", "P4"):
        paired(base, prod_ranks[mode], names[mode])
    paired(base, best["P3"][4], "P3 网格最优点")

    print()
    print("=== 耗时口径 ===")
    print("重建一次 BM25Calculator(727 块)：%.2fs；P1/P2 每题都重建" % calc_sec)
    print("P3/P4 直接复用 Okapi 分数，不需要重算")
    print()
    print("总耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
