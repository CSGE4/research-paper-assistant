"""把几个候选配置放在同一张表里比：全 80 题、老 37、新 43、中文、英文。"""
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

CONFIGS = [
    ("生产现状 pool10 a.20 b4 s4", 10, "calc", (0.20, 4.0, 4.0, 0.5)),
    ("pool20 同参数", 20, "calc", (0.20, 4.0, 4.0, 0.5)),
    ("pool10 最优 a.65 b8 s12", 10, "calc", (0.65, 8.0, 12.0, 0.0)),
    ("pool20 最优 a.60 b12 s12", 20, "calc", (0.60, 12.0, 12.0, 0.0)),
    ("pool20 无Calc 最优 a.35 b7 s12", 20, "okapi", (0.35, 7.0, 12.0, 0.0)),
    ("pool10 无Calc 最优 a.10 b3 s2", 10, "okapi", (0.10, 3.0, 2.0, 0.0)),
]


def m(r):
    return float(np.mean(np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)))


def main():
    z = np.load(os.path.join(OUT, "pool_grid_raw.npz"))
    qs = json.load(open(os.path.join(OUT, "q80.json"), encoding="utf-8"))
    legacy = [it["legacy"] for it in qs]
    cols = {
        "全80": list(range(160)),
        "老37": [i for i in range(160) if legacy[i // 2]],
        "新43": [i for i in range(160) if not legacy[i // 2]],
        "中文": [i for i in range(160) if i % 2 == 0],
        "英文": [i for i in range(160) if i % 2 == 1],
    }
    print("%-30s %-8s %-8s %-8s %-8s %-8s %-8s" %
          ("配置", "全80", "老37", "新43", "中文", "英文", "hit@10"))
    for name, pool, key, params in CONFIGS:
        mat = z["pool%d_%s" % (pool, key)]
        i = g.PARAMS.index(params)
        r = mat[i]
        print("%-30s %-8.3f %-8.3f %-8.3f %-8.3f %-8.3f %d/160"
              % (name, m(r[cols["全80"]]), m(r[cols["老37"]]), m(r[cols["新43"]]),
                 m(r[cols["中文"]]), m(r[cols["英文"]]), int((r > 0).sum())))


    print()
    print("配对检验：pool20 最优 Calculator vs pool20 最优 无Calculator（分题集）")
    a = z["pool20_calc"][g.PARAMS.index((0.60, 12.0, 12.0, 0.0))]
    b = z["pool20_okapi"][g.PARAMS.index((0.35, 7.0, 12.0, 0.0))]
    for label, idx in cols.items():
        m2, lo, hi, w, l, s = g.paired(a[idx], b[idx])
        print("  %-5s 无Calc - Calc = %+0.3f  95%%CI [%+0.3f, %+0.3f]  胜%2d 负%2d 平%2d"
              % (label, m2, lo, hi, w, l, s))


if __name__ == "__main__":
    main()
