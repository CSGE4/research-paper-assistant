"""英文问句下 BM25 的坡度还在不在？

tool_3 已经接了 plan_queries：中文问句会被翻成语料语言（英文）再查一遍。
所以"BM25 的分数梯度有没有用"必须在英文问句上量，而不是只看中文。
三种问法都测：中文原句 / 机译英文 / 人工英文。
"""
import ast
import io
import json
import math
import os
import sys

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
sys.path.insert(0, P)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同目录公共模块
sys.dont_write_bytecode = True
os.chdir(WS)

import jieba

jieba.setLogLevel(60)

from exp_tokenizer import load_corpus, load_cases  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402


def sig(score, beta, scale=4.0, raw=0.0):
    if score < raw:
        return 0.0
    return 1.0 / (1.0 + math.exp(-(score - beta) / scale))


def key_of(meta):
    try:
        return (meta.get("source"), int(meta.get("page_number")))
    except (TypeError, ValueError):
        return None


def load_hand_en():
    src = io.open(os.path.join(WS, "_tools", "eval_en.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not isinstance(node.targets[0], ast.Name):
            continue
        if node.targets[0].id == "EN":
            return ast.literal_eval(node.value)
    raise RuntimeError("eval_en.py 里没找到 EN")


def eval_set(label, queries, cases, texts, metas, okapi):
    hit1 = 0
    hit10 = 0
    total = 0.0
    spread_b2 = []
    spread_b4 = []
    raw_span = []
    in_min = []

    for (q_zh, fn, pages), q in zip(cases, queries):
        expected = set((fn, p) for p in pages)
        scores = okapi.get_scores(jieba.lcut(q))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        top = order[:10]

        rank = None
        for i, idx in enumerate(top, 1):
            if key_of(metas[idx]) in expected:
                rank = i
                break
        if rank == 1:
            hit1 += 1
        if rank:
            hit10 += 1
            total += 1.0 / rank

        raws = []
        v2 = []
        v4 = []
        for idx in top:
            value = float(scores[idx])
            raws.append(value)
            v2.append(sig(value, 2.0, 4.0, 0.0))
            v4.append(sig(value, 4.0, 4.0, 0.5))
        spread_b2.append(max(v2) - min(v2))
        spread_b4.append(max(v4) - min(v4))
        raw_span.append(max(raws) - min(raws))
        in_min.append(min(v2))

    n = len(queries)
    print("%-10s BM25-only hit@1 %2d/%d  hit@10 %2d/%d  MRR %.3f"
          % (label, hit1, n, hit10, n, total / n))
    print("%-10s 原始分跨度 中位 %.1f  名单内跨度 β=2 %.3f / β=4 %.3f"
          % ("", sorted(raw_span)[len(raw_span) // 2],
             sum(spread_b2) / n, sum(spread_b4) / n))
    print()


def main():
    texts, metas = load_corpus()
    cases = load_cases()
    with open(os.path.join(WS, "_eval_run", "mt_cache.json"), encoding="utf-8") as f:
        mt = json.load(f)
    hand_en = load_hand_en()

    tokenized = []
    for text in texts:
        tokenized.append(jieba.lcut(text))
    okapi = BM25Okapi(tokenized)

    zh = []
    for q, fn, pages in cases:
        zh.append(q)
    mt_en = []
    for q in zh:
        mt_en.append(mt[q])
    assert len(hand_en) == len(zh)

    print("=== 三种问法（同一批 37 题、同一批标准答案）===")
    eval_set("中文原句", zh, cases, texts, metas, okapi)
    eval_set("机译英文", mt_en, cases, texts, metas, okapi)
    eval_set("人工英文", hand_en, cases, texts, metas, okapi)

    # 抽样看一条英文问句的 Top-10 分数，对比中文
    print("=== 同一题的 Top-10 原始分对比 ===")
    for tag, q in (("中文", zh[0]), ("英文(人工)", hand_en[0])):
        scores = okapi.get_scores(jieba.lcut(q))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        vals = []
        for idx in order[:10]:
            vals.append(round(float(scores[idx]), 1))
        print("%-8s %s" % (tag, vals))
        print("%-8s tokens=%s" % ("", jieba.lcut(q)))


if __name__ == "__main__":
    main()
