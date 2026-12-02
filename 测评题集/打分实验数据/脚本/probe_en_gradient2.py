"""英文问句下，两套打分器各自的坡度还剩多少。

上面的测量（probe_en_gradient）用的是 Okapi 分数：英文问句分数到 40~49，sigmoid 全部饱和，
压在 1.0 附近，坡度 0.000。但线上融合用的是 Calculator 的分数（IDF 不同、尺度小得多），
所以必须单独量它——否则"B 在英文下也没损失"这个结论就是拿错分数得出的。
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
from app.rag.bm25_score import BM25Calculator  # noqa: E402


def sig(score, beta, scale=4.0, raw=0.0):
    if score < raw:
        return 0.0
    return 1.0 / (1.0 + math.exp(-(score - beta) / scale))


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
    raise RuntimeError("没找到 EN")


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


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
    calc = BM25Calculator(texts)

    zh = []
    for q, fn, pages in cases:
        zh.append(q)
    mt_en = []
    for q in zh:
        mt_en.append(mt[q])

    sets = [("中文原句", zh), ("机译英文", mt_en), ("人工英文", hand_en)]

    print("%-10s | %-26s | %-26s" % ("问法", "Okapi 分数（B 用）", "Calculator 分数（现状用）"))
    print("%-10s | %10s %8s %8s | %10s %8s %8s"
          % ("", "中位分", "压完跨度", "名单内部", "中位分", "压完跨度", "名单内部"))
    print("-" * 78)

    for label, queries in sets:
        ok_raw = []
        ok_span = []
        ca_raw = []
        ca_span = []
        for (q_zh, fn, pages), q in zip(cases, queries):
            scores = okapi.get_scores(jieba.lcut(q))
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            top = order[:10]

            ok_vals = []
            ca_vals = []
            for idx in top:
                ok_vals.append(float(scores[idx]))
                ca_vals.append(calc.get_score(q, texts[idx]))
            ok_raw.append(median(ok_vals))
            ca_raw.append(median(ca_vals))

            ok_norm = []
            for v in ok_vals:
                ok_norm.append(sig(v, 2.0, 4.0, 0.0))
            ca_norm = []
            for v in ca_vals:
                ca_norm.append(sig(v, 4.0, 4.0, 0.5))
            ok_span.append(max(ok_norm) - min(ok_norm))
            ca_span.append(max(ca_norm) - min(ca_norm))

        print("%-10s | %10.1f %8.3f %8.3f | %10.1f %8.3f %8.3f"
              % (label, median(ok_raw), sum(ok_span) / len(ok_span),
                 median(ok_span), median(ca_raw), sum(ca_span) / len(ca_span),
                 median(ca_span)))


if __name__ == "__main__":
    main()
