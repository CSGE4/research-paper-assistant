"""验证一个零风险的提速改法：用已分好的词建 BM25Calculator，分数是否完全不变。

生产里 hybrid_search_two 已经从 bm25.pkl 拿到全库分词结果（Knolege.bm25_corpus），
但 hybrid_search 又用 BM25Calculator(all_doc_texts) 把同样 727 块重新 jieba 一遍。
如果「预分词版」和「原文重切版」产出的 idf / 分数完全一致，那就等于白等 0.67 秒。
"""
import os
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
from collections import Counter  # noqa: E402

from exp_tokenizer import load_corpus  # noqa: E402
from app.rag.bm25_score import BM25Calculator  # noqa: E402

texts, _ = load_corpus()
for text in texts[:20]:
    jieba.lcut(text)


def build_from_tokens(tokens):
    """照 BM25Calculator.__init__ 的算法，但跳过 jieba 分词。"""
    calc = object.__new__(BM25Calculator)
    docs = []
    for one in tokens:
        docs.append([w.lower() for w in one])
    calc.docs = docs
    calc.N = len(docs)
    total = 0
    for d in docs:
        total += len(d)
    if calc.N:
        calc.avgdl = total / calc.N
    else:
        calc.avgdl = 1
    calc.df = calc._compute_df()
    calc.idf = calc._compute_idf()
    calc.k1 = 1.5
    calc.b = 0.75
    return calc


# 原文重切版（现状）
t = time.time()
calc_a = BM25Calculator(texts)
sec_a = time.time() - t

# 预分词版（提案）
tokens = []
t = time.time()
for text in texts:
    tokens.append(jieba.lcut(text))
sec_tok = time.time() - t

t = time.time()
calc_b = build_from_tokens(tokens)
sec_b = time.time() - t

print("原文重切 %.3fs（其中 jieba %.3fs）；预分词建索引 %.4fs"
      % (sec_a, sec_tok, sec_b))
print("线上每题重建一次：%.3fs -> %.4fs，省 %.2fs/题"
      % (sec_a, sec_b, sec_a - sec_b))

print()
print("idf 表是否完全相同：%s（条目 %d vs %d）"
      % (calc_a.idf == calc_b.idf, len(calc_a.idf), len(calc_b.idf)))
print("avgdl 相同：%s（%.6f vs %.6f）"
      % (abs(calc_a.avgdl - calc_b.avgdl) < 1e-12, calc_a.avgdl, calc_b.avgdl))

qs = ["Transformer 训练用了多少块 GPU？", "CLIP 在 ImageNet 上的 zero-shot 准确率是多少？"]
diff = 0
for q in qs:
    for text in texts[:120]:
        sa = calc_a.get_score(q, text)
        sb = calc_b.get_score(q, text)
        if abs(sa - sb) > 1e-12:
            diff += 1
print("抽样打分差异条数：%d / %d" % (diff, len(qs) * 120))
