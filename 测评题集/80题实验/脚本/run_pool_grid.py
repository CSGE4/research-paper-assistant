"""pool=10/20 × 打分器（现状 Calculator / 删掉 Calculator）的参数网格 + 留一法。

口径说明：
  pool=k 表示向量取 Top-k、BM25 取 Top-k，两路并集拿去融合，最后仍只返回 Top-10。
  融合公式 final = alpha * sigmoid((raw - beta) / scale) + (1 - alpha) * cos，
  raw < raw_threshold 时归一化分记 0（现状是 0.5，删掉 Calculator 那版是 0.0）。
  "删掉 Calculator" 的 raw 用线上召回那一步已经算好的 BM25Okapi 分，不再重算。

两个指标都出：
  网格最优   —— 在全部题上挑最好的参数，这是过拟合上界，只能当"上限"看
  留一法     —— 留一道题，用其余 79 道挑参数，再在这道题上评，这是能对外说的数
"""
import json
import os
import random
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
OUT = os.path.join(WS, "_eval_run")

ALPHAS = [round(0.05 * i, 2) for i in range(18)]
BETAS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0]
SCALES = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
RTS = [0.0, 0.5]
PARAMS = []
for a in ALPHAS:
    for b in BETAS:
        for s in SCALES:
            for r in RTS:
                PARAMS.append((a, b, s, r))


def norm_sig(raw, beta, scale, rt):
    x = (raw - beta) / scale
    x = np.clip(x, -30.0, 30.0)
    out = 1.0 / (1.0 + np.exp(-x))
    return np.where(raw < rt, 0.0, out)


def build_dataset(cands, qs, pool, raw_key):
    """返回 [(id, lang, F, gold_mask, n_cand)]，F 形状 (n_cand, n_params)。"""
    rows = []
    for item in qs:
        for lang in ("zh", "en"):
            tag = "%s|%s" % (item["id"], lang)
            rec = cands[tag]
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
                # 只有落在 BM25 召回名单里的块才带 BM25 分；
                # 只被向量召回的块，两版实现都给它 0 分（这里必须照抄，否则会虚高）
                if i in in_bm:
                    raw[pos] = rec[raw_key][str(i)]
            gold = np.zeros(len(order), dtype=bool)
            for pos, i in enumerate(order):
                meta = METAS[i]
                key = (meta.get("source"), int(meta.get("page_number")))
                if key in item["_gold"]:
                    gold[pos] = True
            rows.append((item["id"], lang, cos, raw, gold))
    return rows


def ranks_for(rows, params_idx):
    """给定参数下标，返回每题名次（None 表示 Top-10 之外）。"""
    a, b, s, r = PARAMS[params_idx]
    ranks = []
    for _id, _lang, cos, raw, gold in rows:
        n = len(cos)
        nb = norm_sig(raw, b, s, r)
        f = a * nb + (1 - a) * cos
        order = np.argsort(-f, kind="stable")
        rank = None
        for pos in range(min(10, n)):
            if gold[order[pos]]:
                rank = pos + 1
                break
        ranks.append(rank)
    return ranks


def grid_ranks(rows, raw_key):
    """一次性把全部参数下的名次算出来：返回 (n_params, n_rows) 的 int 矩阵，0=未命中。"""
    n_params = len(PARAMS)
    out = np.zeros((n_params, len(rows)), dtype=np.int8)
    # 预先按参数把归一化分算好：beta/scale/rt 只影响 raw，与 alpha 无关
    bsc = []
    for b in BETAS:
        for s in SCALES:
            for r in RTS:
                bsc.append((b, s, r))
    for qi, (_id, _lang, cos, raw, gold) in enumerate(rows):
        nb_all = np.zeros((len(bsc), len(cos)))
        for bi, (b, s, r) in enumerate(bsc):
            nb_all[bi] = norm_sig(raw, b, s, r)
        for ai, a in enumerate(ALPHAS):
            for bi in range(len(bsc)):
                f = a * nb_all[bi] + (1 - a) * cos
                order = np.argsort(-f, kind="stable")
                rank = 0
                for pos in range(min(10, len(order))):
                    if gold[order[pos]]:
                        rank = pos + 1
                        break
                out[ai * len(bsc) + bi, qi] = rank
    return out


def metrics(rank_vec):
    n = len(rank_vec)
    hit1 = int(np.sum(rank_vec == 1))
    hit10 = int(np.sum(rank_vec > 0))
    mrr = float(np.mean(np.where(rank_vec > 0, 1.0 / np.maximum(rank_vec, 1), 0.0)))
    return hit1, hit10, mrr, n


def best_on(rank_mat, subset_mask=None):
    """在给定题子集上按 MRR 挑参数，返回 (参数下标, MRR)。"""
    if subset_mask is None:
        sub = rank_mat
    else:
        sub = rank_mat[:, subset_mask]
    vals = np.where(sub > 0, 1.0 / np.maximum(sub, 1), 0.0)
    mrr = vals.mean(axis=1)
    idx = int(np.argmax(mrr))
    return idx, float(mrr[idx])


def loo(rank_mat):
    """留一法：留出第 i 题，用其余题挑参数，看这题的名次。"""
    n = rank_mat.shape[1]
    got = np.zeros(n, dtype=np.int8)
    chosen = np.zeros(n, dtype=np.int32)
    total_mask = np.ones(n, dtype=bool)
    for i in range(n):
        mask = total_mask.copy()
        mask[i] = False
        idx, _m = best_on(rank_mat, mask)
        chosen[i] = idx
        got[i] = rank_mat[idx, i]
    return got, chosen


def paired(base, other, seed=20261110):
    diffs = []
    win = lose = same = 0
    for a, b in zip(base, other):
        ra = 1.0 / a if a > 0 else 0.0
        rb = 1.0 / b if b > 0 else 0.0
        diffs.append(rb - ra)
        if rb > ra:
            win += 1
        elif rb < ra:
            lose += 1
        else:
            same += 1
    mean = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    boots = []
    for _ in range(20000):
        s = 0.0
        for _i in range(len(diffs)):
            s += diffs[rng.randrange(len(diffs))]
        boots.append(s / len(diffs))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots))]
    return mean, lo, hi, win, lose, same


METAS = None


def main():
    global METAS
    import pickle

    with open(os.path.join(OUT, "q80.json"), encoding="utf-8") as f:
        qs = json.load(f)
    with open(os.path.join(OUT, "cands_80.json"), encoding="utf-8") as f:
        cands = json.load(f)
    with open(os.path.join(P, "bm25.pkl"), "rb") as f:
        pkl = pickle.load(f)
    METAS = pkl["source"]

    # 锚点反查出来的标准页集
    pages = json.load(open(os.path.join(OUT, "anchor_pages.json"), encoding="utf-8"))
    for item in qs:
        gold = set()
        for fn, p in pages[item["id"]]:
            gold.add((fn, int(p)))
        item["_gold"] = gold

    legacy_mask = np.array([it["legacy"] for it in qs])
    print("题目 %d 道（老集 %d / 新增 %d）" % (len(qs), legacy_mask.sum(),
                                          len(qs) - legacy_mask.sum()))

    results = {}
    for pool in (10, 20):
        for raw_key in ("calc", "okapi"):
            rows = build_dataset(cands, qs, pool, raw_key)
            # rows 顺序是 80 道 × (zh,en) 交错，展开成题目维度
            rank_mat = grid_ranks(rows, raw_key)
            tag = "pool%d_%s" % (pool, raw_key)
            results[tag] = rank_mat
            bi, bm = best_on(rank_mat)
            a, b, s, r = PARAMS[bi]
            h1, h10, mrr, n = metrics(rank_mat[bi])
            print()
            print("=" * 72)
            print("pool=%d  打分器=%s" % (pool, "Calculator(现状)" if raw_key == "calc"
                                        else "无 Calculator(复用召回分)"))
            print("  网格最优  alpha=%.2f beta=%.1f scale=%.1f rt=%.1f"
                  % (a, b, s, r))
            print("            hit@1 %2d/%d  hit@10 %2d/%d  MRR %.3f"
                  % (h1, n, h10, n, mrr))
            got, chosen = loo(rank_mat)
            h1, h10, mrr, n = metrics(got)
            print("  留一法    hit@1 %2d/%d  hit@10 %2d/%d  MRR %.3f"
                  % (h1, n, h10, n, mrr))
            # 生产默认参数 alpha=0.20, beta=4, scale=4, rt 按变体
            pi = PARAMS.index((0.2, 4.0, 4.0, 0.5 if raw_key == "calc" else 0.0))
            h1, h10, mrr, n = metrics(rank_mat[pi])
            print("  生产默认  alpha=0.20 beta=4 scale=4      "
                  "hit@1 %2d/%d  hit@10 %2d/%d  MRR %.3f"
                  % (h1, n, h10, n, mrr))
            # 只看老 37 题（和之前所有结论可比）
            sub = rank_mat[:, np.repeat(legacy_mask, 2)]
            bi2, _ = best_on(sub)
            h1, h10, mrr, n = metrics(sub[bi2])
            print("  老37题 网格最优  alpha=%.2f beta=%.1f scale=%.1f rt=%.1f  "
                  "hit@1 %2d/%d  hit@10 %2d/%d  MRR %.3f"
                  % (PARAMS[bi2] + (h1, n, h10, n, mrr)))

    with open(os.path.join(OUT, "pool_grid_raw.npz"), "wb") as f:
        np.savez(f, **results)
    print()
    print("已存 %s" % os.path.join(OUT, "pool_grid_raw.npz"))


if __name__ == "__main__":
    main()
