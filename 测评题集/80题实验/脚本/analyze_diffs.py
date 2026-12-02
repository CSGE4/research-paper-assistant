"""逐题差异：pool 变化、打分器变化分别改了哪些题的名次。"""
import json
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
OUT = os.path.join(WS, "_eval_run")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同目录公共模块
sys.dont_write_bytecode = True
os.chdir(WS)

import run_pool_grid as g  # noqa: E402


def ranks_at(mat, params):
    i = g.PARAMS.index(params)
    return mat[i]


def show(label, a, b, qs):
    print("=" * 72)
    print(label)
    print("-" * 72)
    win = lose = 0
    for j in range(len(a)):
        ra, rb = int(a[j]), int(b[j])
        if ra == rb:
            continue
        fa = 0.0 if ra == 0 else 1.0 / ra
        fb = 0.0 if rb == 0 else 1.0 / rb
        if fb > fa:
            win += 1
        else:
            lose += 1
    print("名次变化 %d 处，其中变好 %d、变差 %d" % (win + lose, win, lose))
    for j in range(len(a)):
        ra, rb = int(a[j]), int(b[j])
        if ra == rb:
            continue
        it = qs[j // 2]
        lang = "中" if j % 2 == 0 else "英"
        fa = 0.0 if ra == 0 else 1.0 / ra
        fb = 0.0 if rb == 0 else 1.0 / rb
        mark = "+" if fb > fa else "-"
        print("%s %-4s %s  %-2s → %-2s   %s"
              % (mark, it["id"], lang,
                 ra if ra else "—", rb if rb else "—", it["q_zh"][:38]))


def main():
    z = np.load(os.path.join(OUT, "pool_grid_raw.npz"))
    qs = json.load(open(os.path.join(OUT, "q80.json"), encoding="utf-8"))

    mats = {}
    for pool in (10, 20):
        for key in ("calc", "okapi"):
            mats[(pool, key)] = z["pool%d_%s" % (pool, key)]

    best = {}
    for k, m in mats.items():
        i, _v = g.best_on(m)
        best[k] = g.PARAMS[i]
        print("%-12s 最优参数 alpha=%.2f beta=%.1f scale=%.1f rt=%.1f"
              % (str(k), best[k][0], best[k][1], best[k][2], best[k][3]))
    print()

    show("A. pool 10 → 20（同一个打分器：Calculator，各自最优参数）",
         ranks_at(mats[(10, "calc")], best[(10, "calc")]),
         ranks_at(mats[(20, "calc")], best[(20, "calc")]), qs)
    print()
    show("B. pool 20：Calculator → 无 Calculator（各自最优参数）",
         ranks_at(mats[(20, "calc")], best[(20, "calc")]),
         ranks_at(mats[(20, "okapi")], best[(20, "okapi")]), qs)

    print()
    print("=" * 72)
    print("C. 彻底没命中的题（pool=20，Calculator 最优参数）")
    print("-" * 72)
    r = ranks_at(mats[(20, "calc")], best[(20, "calc")])
    for j in range(len(r)):
        if r[j] == 0:
            it = qs[j // 2]
            lang = "中" if j % 2 == 0 else "英"
            print("  %-4s %s  %s" % (it["id"], lang, it["q_zh"][:44]))


if __name__ == "__main__":
    main()
