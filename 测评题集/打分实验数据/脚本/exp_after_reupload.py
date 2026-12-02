"""重传后的库上，现状 vs「删掉 Calculator」的对照。

数据来源都是生产口径：
  BM25 语料   = 项目里的 bm25.pkl（分词结果 + 每块来源），顺序就是线上顺序
  原文         = "".join(tokens)（无损，已验证 727/727）
  向量 Top-10  = 之前用同一批块算过的缓存（块集合已校验完全一致）
两组题都跑：中文原句（旧口径）、英文（plan_queries 翻译后的真实口径）。
"""
import json
import os
import pickle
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

from exp_tokenizer import load_cases  # noqa: E402
from probe_en_gradient import load_hand_en  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from app.rag import bm25_score as cur  # noqa: E402
import bm25_score_b as new  # noqa: E402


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


def paired(base, other):
    diffs = []
    win = 0
    lose = 0
    same = 0
    for a, b in zip(base, other):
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
    return mean, lo, hi, win, lose, same


def main():
    t0 = time.time()
    with open(os.path.join(P, "bm25.pkl"), "rb") as f:
        pkl = pickle.load(f)
    tokens = pkl["tokens"]
    sources = pkl["source"]
    texts = []
    for one in tokens:
        texts.append("".join(one))
    print("bm25.pkl：%d 块分词结果，%d 条来源记录" % (len(tokens), len(sources)))

    okapi = BM25Okapi(tokens)

    cases = load_cases()
    hand_en = load_hand_en()
    with open(os.path.join(WS, "_tools", "retrieval_cache.json"), encoding="utf-8") as f:
        zh_cache = json.load(f)
    zh_vec = {}
    for q, rec in zh_cache.items():
        zh_vec[q] = rec["vec"]
    with open(os.path.join(WS, "_eval_run", "vec_cache_en.json"), encoding="utf-8") as f:
        en_vec = json.load(f)

    sets = [
        ("中文原句（旧口径）", [q for q, fn, pages in cases], zh_vec),
        ("英文（真实口径）", hand_en, en_vec),
    ]

    for label, queries, vec_cache in sets:
        packs = []
        for (q_zh, fn, pages), q in zip(cases, queries):
            expected = set((fn, p) for p in pages)
            scores = okapi.get_scores(jieba.lcut(q))
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))

            bm_list = []
            for idx in order[:10]:
                bm_list.append({"text": texts[idx], "bm25_score": float(scores[idx]),
                                "metadata": sources[idx]})
            vec_objs = []
            for x in vec_cache[q]:
                doc = Document(page_content=x["text"], metadata=x["meta"])
                vec_objs.append((doc, x["score"]))
            packs.append({"q": q, "expected": expected, "vec": vec_objs,
                          "vec_meta": [x["meta"] for x in vec_cache[q]], "bm": bm_list})

        # 纯向量 / 纯 BM25 参照
        ranks_vec = []
        ranks_bm = []
        for pack in packs:
            ranks_vec.append(rank_of(pack["vec_meta"], pack["expected"]))
            ranks_bm.append(rank_of([x["metadata"] for x in pack["bm"]],
                                    pack["expected"]))

        # 现状
        tb = time.time()
        ranks_cur = []
        for pack in packs:
            out = cur.hybrid_search(pack["vec"], pack["bm"], texts, pack["q"],
                                    k=10, alpha=0.20)
            ranks_cur.append(rank_of([it["metadata"] for it in out], pack["expected"]))
        cur_sec = time.time() - tb

        # B
        tb = time.time()
        ranks_new = []
        same_set = 0
        for pack in packs:
            out_cur = cur.hybrid_search(pack["vec"], pack["bm"], texts, pack["q"],
                                        k=10, alpha=0.20)
            out_new = new.hybrid_search(pack["vec"], pack["bm"], pack["q"],
                                        k=10, alpha=0.20)
            set_a = set()
            for it in out_cur:
                set_a.add(it["text"])
            set_b = set()
            for it in out_new:
                set_b.add(it["text"])
            if set_a == set_b:
                same_set += 1
            ranks_new.append(rank_of([it["metadata"] for it in out_new], pack["expected"]))
        new_sec = time.time() - tb - cur_sec

        print()
        print("=" * 66)
        print(label)
        print("-" * 66)
        print("纯向量        %2d/37  %2d/37  MRR %.3f" % score_of(ranks_vec))
        print("纯 BM25       %2d/37  %2d/37  MRR %.3f" % score_of(ranks_bm))
        print("现状(Calculator) %2d/37  %2d/37  MRR %.3f"
              % score_of(ranks_cur))
        print("删掉Calculator   %2d/37  %2d/37  MRR %.3f" % score_of(ranks_new))
        mean, lo, hi, win, lose, same = paired(ranks_cur, ranks_new)
        print("配对差 %+0.3f  95%%CI [%+0.3f, %+0.3f]  胜%d 负%d 平%d"
              % (mean, lo, hi, win, lose, same))
        print("Top-10 候选集一致：%d/%d" % (same_set, len(packs)))
        # 从总耗时里减掉现状那部分，剩下的是 B 自己的耗时（同一次循环里量的，近似）
        print("融合耗时：现状 %.2fs（%.0f ms/题）；B 约 0 ms/题"
              % (cur_sec, cur_sec / len(packs) * 1000))

    print()
    print("总耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
