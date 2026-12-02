"""分析 pool×打分器 的网格结果：分语言、分老新、α 扫描、候选集上限、配对检验。"""
import json
import os
import random
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
OUT = os.path.join(WS, "_eval_run")

ALPHAS = [round(0.05 * i, 2) for i in range(18)]
BETAS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
SCALES = [1.5, 2.0, 3.0, 4.0, 6.0]
RTS = [0.0, 0.5]
PARAMS = [(a, b, s, r) for a in ALPHAS for b in BETAS for s in SCALES for r in RTS]


def mrr(rank_vec):
    return float(np.mean(np.where(rank_vec > 0, 1.0 / np.maximum(rank_vec, 1), 0.0)))


def mets(rank_vec):
    n = len(rank_vec)
    return (int((rank_vec == 1).sum()), int((rank_vec > 0).sum()), mrr(rank_vec), n)


def best(rank_mat, cols):
    sub = rank_mat[:, cols]
    vals = np.where(sub > 0, 1.0 / np.maximum(sub, 1), 0.0)
    m = vals.mean(axis=1)
    i = int(np.argmax(m))
    return i, PARAMS[i], float(m[i])


def loo_ranks(rank_mat, cols):
    got = np.zeros(len(cols), dtype=np.int8)
    idxs = []
    for j, c in enumerate(cols):
        mask = [x for x in cols if x != c]
        i, _p, _m = best(rank_mat, mask)
        got[j] = rank_mat[i, c]
        idxs.append(i)
    return got, idxs


def paired(base, other, seed=20261110):
    d = []
    w = l = s = 0
    for a, b in zip(base, other):
        ra = 1.0 / a if a > 0 else 0.0
        rb = 1.0 / b if b > 0 else 0.0
        d.append(rb - ra)
        if rb > ra:
            w += 1
        elif rb < ra:
            l += 1
        else:
            s += 1
    m = sum(d) / len(d)
    rng = random.Random(seed)
    boots = []
    for _ in range(20000):
        acc = 0.0
        for _i in range(len(d)):
            acc += d[rng.randrange(len(d))]
        boots.append(acc / len(d))
    boots.sort()
    return m, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))], w, l, s


def main():
    z = np.load(os.path.join(OUT, "pool_grid_raw.npz"))
    qs = json.load(open(os.path.join(OUT, "q80.json"), encoding="utf-8"))
    legacy = [it["legacy"] for it in qs]
    zh_cols = [i for i in range(len(qs) * 2) if i % 2 == 0]
    en_cols = [i for i in range(len(qs) * 2) if i % 2 == 1]
    old_cols = [i for i in range(len(qs) * 2) if legacy[i // 2]]
    new_cols = [i for i in range(len(qs) * 2) if not legacy[i // 2]]
    all_cols = list(range(len(qs) * 2))

    mats = {}
    for pool in (10, 20):
        for key, name in (("calc", "Calculator"), ("okapi", "无Calculator")):
            mats[(pool, key)] = z["pool%d_%s" % (pool, key)]
            mats[(pool, key)].flags.writeable = True

    print("=" * 78)
    print("一、四个组合的最优参数与效果（160 次查询 = 80 题 × 中英各一遍）")
    print("=" * 78)
    print("%-6s %-12s %-34s %-9s %-9s %-9s"
          % ("pool", "打分器", "参数", "hit@1", "hit@10", "MRR"))
    summary = {}
    for pool in (10, 20):
        for key, name in (("calc", "Calculator"), ("okapi", "无Calculator")):
            m = mats[(pool, key)]
            i, p, _ = best(m, all_cols)
            h1, h10, mr, n = mets(m[i])
            gi, _idxs = loo_ranks(m, all_cols)
            lh1, lh10, lmrr, _ = mets(gi)
            summary[(pool, key)] = (p, i, h1, h10, mr, lh1, lh10, lmrr)
            print("pool%-2d %-12s alpha=%.2f beta=%.1f scale=%.1f rt=%.1f  "
                  "%2d/%-4d %3d/%-4d %.3f"
                  % (pool, name, p[0], p[1], p[2], p[3], h1, n, h10, n, mr))
            print("%-19s 留一法 %29s %2d/%-4d %3d/%-4d %.3f"
                  % ("", "", lh1, n, lh10, n, lmrr))

    print()
    print("=" * 78)
    print("二、生产默认参数（alpha=0.20 beta=4 scale=4，rt 按各自实现）下的对照")
    print("=" * 78)
    for pool in (10, 20):
        for key, name, rt in (("calc", "Calculator", 0.5), ("okapi", "无Calculator", 0.0)):
            i = PARAMS.index((0.2, 4.0, 4.0, rt))
            h1, h10, mr, n = mets(mats[(pool, key)][i])
            print("pool%-2d %-12s hit@1 %2d/%-4d hit@10 %3d/%-4d MRR %.3f"
                  % (pool, name, h1, n, h10, n, mr))

    print()
    print("=" * 78)
    print("三、分语言 / 分老新（用各自网格最优参数）")
    print("=" * 78)
    print("%-6s %-12s %-16s %-16s" % ("pool", "打分器", "中文 MRR", "英文 MRR"))
    for pool in (10, 20):
        for key, name in (("calc", "Calculator"), ("okapi", "无Calculator")):
            m = mats[(pool, key)]
            i, p, _ = best(m, all_cols)
            print("pool%-2d %-12s %.3f (%2d/%2d)     %.3f (%2d/%2d)"
                  % (pool, name, mrr(m[i][zh_cols]), (m[i][zh_cols] == 1).sum(),
                     len(zh_cols), mrr(m[i][en_cols]), (m[i][en_cols] == 1).sum(),
                     len(en_cols)))
    print()
    print("%-6s %-12s %-16s %-16s" % ("pool", "打分器", "老37 MRR", "新43 MRR"))
    for pool in (10, 20):
        for key, name in (("calc", "Calculator"), ("okapi", "无Calculator")):
            m = mats[(pool, key)]
            i, p, _ = best(m, all_cols)
            print("pool%-2d %-12s %.3f (hit10 %2d/%2d)  %.3f (hit10 %2d/%2d)"
                  % (pool, name, mrr(m[i][old_cols]), (m[i][old_cols] > 0).sum(),
                     len(old_cols), mrr(m[i][new_cols]), (m[i][new_cols] > 0).sum(),
                     len(new_cols)))

    print()
    print("=" * 78)
    print("四、配对检验（逐查询 1/rank 差，bootstrap 20000 次）")
    print("=" * 78)
    def at(pool, key):
        m = mats[(pool, key)]
        i, _p, _ = best(m, all_cols)
        return m[i]

    pairs = [
        ("pool20 无Calc  vs  pool20 Calc", at(20, "okapi"), at(20, "calc")),
        ("pool20 Calc   vs  pool10 Calc", at(20, "calc"), at(10, "calc")),
        ("pool20 无Calc  vs  pool10 无Calc", at(20, "okapi"), at(10, "okapi")),
        ("pool10 无Calc  vs  pool10 Calc", at(10, "okapi"), at(10, "calc")),
    ]
    for label, a, b in pairs:
        m, lo, hi, w, l, s = paired(b, a)  # 正数表示后者更好
        print("%-34s %+0.3f  95%%CI [%+0.3f, %+0.3f]  胜%3d 负%3d 平%3d"
              % (label, m, lo, hi, w, l, s))

    print()
    print("=" * 78)
    print("五、alpha 扫描（beta=4 scale=4，rt 按各自实现；pool 固定）")
    print("=" * 78)
    print("%-6s %-6s %-6s | %-6s %-6s %-6s"
          % ("alpha", "p10现", "p10无", "p20现", "p20无", ""))
    for a in ALPHAS:
        row = []
        for pool, key, rt in ((10, "calc", 0.5), (10, "okapi", 0.0),
                              (20, "calc", 0.5), (20, "okapi", 0.0)):
            i = PARAMS.index((a, 4.0, 4.0, rt))
            row.append(mrr(mats[(pool, key)][i]))
        print("%-6.2f %-6.3f %-6.3f | %-6.3f %-6.3f" % (a, row[0], row[1], row[2], row[3]))

    print()
    print("=" * 78)
    print("六、候选集上限（金页是否出现在两路并集里，与排序无关）")
    print("=" * 78)
    cands = json.load(open(os.path.join(OUT, "cands_80.json"), encoding="utf-8"))
    pages = json.load(open(os.path.join(OUT, "anchor_pages.json"), encoding="utf-8"))
    import pickle
    pkl = pickle.load(open(os.path.join(os.path.dirname(WS), "bm25.pkl"), "rb"))
    metas = pkl["source"]
    for pool in (10, 20):
        hit_union = 0
        hit_vec = 0
        hit_bm = 0
        tot = 0
        for it in qs:
            gold = set()
            for fn, p in pages[it["id"]]:
                gold.add((fn, int(p)))
            for lang in ("zh", "en"):
                rec = cands["%s|%s" % (it["id"], lang)]
                uni = set()
                for i, _c in rec["vec"][:pool]:
                    uni.add(i)
                    m = metas[i]
                    if (m["source"], int(m["page_number"])) in gold:
                        hit_vec += 1
                for i in rec["bm"][:pool]:
                    uni.add(i)
                    m = metas[i]
                    if (m["source"], int(m["page_number"])) in gold:
                        hit_bm += 1
                tot += 1
                ok = False
                for i in uni:
                    m = metas[i]
                    if (m["source"], int(m["page_number"])) in gold:
                        ok = True
                        break
                if ok:
                    hit_union += 1
        print("pool%-2d 并集命中 %3d/%d = %.3f   （向量 %3d，BM25 %3d，双路计数不互斥）"
              % (pool, hit_union, tot, hit_union / tot, hit_vec, hit_bm))


if __name__ == "__main__":
    main()
