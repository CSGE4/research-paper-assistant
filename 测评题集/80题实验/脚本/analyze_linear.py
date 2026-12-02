"""线性融合族：score = raw + c * cos。

为什么还要单独看这个族：sigmoid 的 scale 很大时它本身接近线性，
而 alpha 和 scale 会互相抵消（同一条排序可以由多组参数给出），
所以"哪一路原始分更好"这件事，用单一权重比 c 来比最干净。
c 越小越信 BM25，越大越信向量。
"""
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

CGRID = [0.05, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0,
         80.0, 120.0, 200.0, 400.0, 1000.0, 100000.0]


def build(cands, qs, pool, raw_key):
    out = []
    for it in qs:
        for lang in ("zh", "en"):
            rec = cands["%s|%s" % (it["id"], lang)]
            order = []
            seen = set()
            for i, _c in rec["vec"][:pool]:
                if i not in seen:
                    seen.add(i)
                    order.append(i)
            for i in rec["bm"][:pool]:
                if i not in seen:
                    seen.add(i)
                    order.append(i)
            cos = np.zeros(len(order))
            raw = np.zeros(len(order))
            in_bm = set(rec["bm"][:pool])
            for pos, i in enumerate(order):
                for vi, c in rec["vec"]:
                    if vi == i:
                        cos[pos] = c
                        break
                if i in in_bm:
                    raw[pos] = rec[raw_key][str(i)]
            gold = np.zeros(len(order), dtype=bool)
            for pos, i in enumerate(order):
                m = g.METAS[i]
                if (m["source"], int(m["page_number"])) in it["_gold"]:
                    gold[pos] = True
            out.append((cos, raw, gold))
    return out


def ranks(rows, c):
    got = np.zeros(len(rows), dtype=np.int8)
    for j, (cos, raw, gold) in enumerate(rows):
        f = raw + c * cos
        order = np.argsort(-f, kind="stable")
        for pos in range(min(10, len(order))):
            if gold[order[pos]]:
                got[j] = pos + 1
                break
    return got


def mrr(r):
    return float(np.mean(np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)))


def main():
    import pickle

    qs = json.load(open(os.path.join(OUT, "q80.json"), encoding="utf-8"))
    cands = json.load(open(os.path.join(OUT, "cands_80.json"), encoding="utf-8"))
    pages = json.load(open(os.path.join(OUT, "anchor_pages.json"), encoding="utf-8"))
    pkl = pickle.load(open(os.path.join(os.path.dirname(WS), "bm25.pkl"), "rb"))
    g.METAS = pkl["source"]
    for it in qs:
        it["_gold"] = set((fn, int(p)) for fn, p in pages[it["id"]])

    print("%-7s | %-26s | %-26s" % ("c", "Calculator (pool10/pool20)",
                                    "无Calculator (pool10/pool20)"))
    best = {}
    rows_by = {}
    for pool in (10, 20):
        for key in ("calc", "okapi"):
            rows_by[(pool, key)] = build(cands, qs, pool, key)

    for c in CGRID:
        line = []
        for key in ("calc", "okapi"):
            for pool in (10, 20):
                r = ranks(rows_by[(pool, key)], c)
                line.append(mrr(r))
                cur = best.get(key)
                if cur is None or line[-1] > cur[0]:
                    best[key] = (line[-1], c, pool)
        print("%-7.2f | %.3f (p10)  %.3f (p20)   | %.3f (p10)  %.3f (p20)"
              % (c, line[0], line[1], line[2], line[3]))

    print()
    for key, name in (("calc", "Calculator"), ("okapi", "无Calculator")):
        v, c, pool = best[key]
        print("%-13s 最优 c=%.2f pool=%d  MRR %.3f" % (name, c, pool, v))


if __name__ == "__main__":
    main()
