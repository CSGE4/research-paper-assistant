"""补充：参数平台有多平、hit@10 变化的 McNemar 检验、前几名参数组合。"""
import json
import math
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
OUT = os.path.join(WS, "_eval_run")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同目录公共模块
sys.dont_write_bytecode = True
os.chdir(WS)

import run_pool_grid as g  # noqa: E402


def mcnemar(a, b):
    """a/b 是 0/1 命中向量：返回 (a独有, b独有, 精确二项 p)。"""
    only_a = int(((a > 0) & (b == 0)).sum())
    only_b = int(((a == 0) & (b > 0)).sum())
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return only_a, only_b, min(1.0, p)


def main():
    z = np.load(os.path.join(OUT, "pool_grid_raw.npz"))
    qs = json.load(open(os.path.join(OUT, "q80.json"), encoding="utf-8"))
    all_cols = list(range(len(qs) * 2))

    mats = {}
    for pool in (10, 20):
        for key in ("calc", "okapi"):
            mats[(pool, key)] = z["pool%d_%s" % (pool, key)]

    print("=" * 74)
    print("一、参数平台：前 6 名组合 + 距最优 0.005 以内的组合数（共 1260 组）")
    print("=" * 74)
    for pool in (10, 20):
        for key, name in (("calc", "Calculator"), ("okapi", "无Calculator")):
            m = mats[(pool, key)]
            sub = m[:, all_cols]
            vals = np.where(sub > 0, 1.0 / np.maximum(sub, 1), 0.0).mean(axis=1)
            order = np.argsort(-vals)
            top = vals[order[0]]
            near = int((vals >= top - 0.005).sum())
            print()
            print("pool=%d  %s   最优 MRR %.3f，0.005 以内 %d 组"
                  % (pool, name, top, near))
            for r in range(6):
                i = order[r]
                a, b, s, rt = g.PARAMS[i]
                h1 = int((m[i] == 1).sum())
                print("   alpha=%.2f beta=%.1f scale=%.1f rt=%.1f  MRR %.3f  hit@1 %2d/160"
                      % (a, b, s, rt, vals[i], h1))

    print()
    print("=" * 74)
    print("二、hit@10 变化的 McNemar 精确检验（只统计一个口径命中、另一个没命中的题）")
    print("=" * 74)
    pairs = [
        ("pool20 Calc vs pool10 Calc", (20, "calc"), (10, "calc")),
        ("pool20 无Calc vs pool10 无Calc", (20, "okapi"), (10, "okapi")),
        ("pool20 无Calc vs pool20 Calc", (20, "okapi"), (20, "calc")),
    ]
    for label, k2, k1 in pairs:
        m2, m1 = mats[k2], mats[k1]
        i2 = int(np.argmax(np.where(m2 > 0, 1.0 / np.maximum(m2, 1), 0.0).mean(axis=1)))
        i1 = int(np.argmax(np.where(m1 > 0, 1.0 / np.maximum(m1, 1), 0.0).mean(axis=1)))
        oa, ob, p = mcnemar(m1[i1], m2[i2])
        print("%-34s 旧独有 %d 新独有 %d   p=%.3f" % (label, oa, ob, p))


if __name__ == "__main__":
    main()
