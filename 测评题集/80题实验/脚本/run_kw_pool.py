"""关键词 12 题的 pool=10/20 对照（同一个网格、同一套留一法）。"""
import json
import os
import pickle
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
OUT = os.path.join(WS, "_eval_run")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同目录公共模块
sys.dont_write_bytecode = True
os.chdir(WS)

import run_pool_grid as g  # noqa: E402


def main():
    with open(os.path.join(OUT, "q_kw.json"), encoding="utf-8") as f:
        qs = json.load(f)
    with open(os.path.join(OUT, "cands_kw.json"), encoding="utf-8") as f:
        cands = json.load(f)
    with open(os.path.join(OUT, "anchor_pages_kw.json"), encoding="utf-8") as f:
        pages = json.load(f)
    with open(os.path.join(P, "bm25.pkl"), "rb") as f:
        pkl = pickle.load(f)
    g.METAS = pkl["source"]

    for it in qs:
        it["_gold"] = set((fn, int(p)) for fn, p in pages[it["id"]])

    all_cols = list(range(len(qs) * 2))
    mats = {}
    print("%-6s %-13s %-34s %-13s %-13s" % ("pool", "打分器", "参数", "网格最优", "留一法"))
    for pool in (10, 20):
        for raw_key, name in (("calc", "Calculator"), ("okapi", "无Calculator")):
            rows = g.build_dataset(cands, qs, pool, raw_key)
            m = g.grid_ranks(rows, raw_key)
            mats[(pool, raw_key)] = m
            i, _bm = g.best_on(m)
            h1, h10, mr, n = g.metrics(m[i])
            got, _ch = g.loo(m)
            lh1, lh10, lmrr, _n = g.metrics(got)
            print("pool%-2d %-13s a=%.2f b=%.1f s=%.1f rt=%.1f  %2d/%d %.3f    %2d/%d %.3f"
                  % (pool, name, g.PARAMS[i][0], g.PARAMS[i][1], g.PARAMS[i][2],
                     g.PARAMS[i][3], h1, n, mr, lh1, n, lmrr))

    print()
    print("alpha 扫描（beta=4 scale=4，rt 按各自实现）")
    print("%-6s %-7s %-7s %-7s %-7s" % ("alpha", "p10现", "p10无", "p20现", "p20无"))
    for a in g.ALPHAS:
        row = []
        for pool, key, rt in ((10, "calc", 0.5), (10, "okapi", 0.0),
                              (20, "calc", 0.5), (20, "okapi", 0.0)):
            i = g.PARAMS.index((a, 4.0, 4.0, rt))
            row.append(g.metrics(mats[(pool, key)][i])[2])
        print("%-6.2f %-7.3f %-7.3f %-7.3f %-7.3f" % (a, row[0], row[1], row[2], row[3]))

    print()
    print("配对检验（逐查询 1/rank 差）")
    def at(pool, key):
        m = mats[(pool, key)]
        i, _b = g.best_on(m)
        return m[i]

    for label, a, b in (
        ("pool20 无Calc vs pool20 Calc", at(20, "okapi"), at(20, "calc")),
        ("pool20 Calc  vs pool10 Calc", at(20, "calc"), at(10, "calc")),
        ("pool20 无Calc vs pool10 无Calc", at(20, "okapi"), at(10, "okapi")),
    ):
        m, lo, hi, w, l, s = g.paired(b, a)
        print("%-32s %+0.3f  95%%CI [%+0.3f, %+0.3f]  胜%2d 负%2d 平%2d"
              % (label, m, lo, hi, w, l, s))

    np.savez(os.path.join(OUT, "kw_pool_raw.npz"),
             **{"pool%d_%s" % (p, k): v for (p, k), v in mats.items()})


if __name__ == "__main__":
    main()
