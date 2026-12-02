"""为什么 Calculator 的分数能用、Okapi 的就饱和：把两套 IDF 和量纲摊开看。

两套 BM25 的 tf/长度归一完全一样（k1=1.5, b=0.75），唯一差别在 IDF：
  Okapi      idf = ln((N-df+0.5)/(df+0.5))        ，负值被截断成 eps*avg_idf
  Calculator idf = ln((N-df+0.5)/(df+0.5) + 1)    ，恒为正
"""
import math
import os
import pickle
import sys

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
sys.path.insert(0, P)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同目录公共模块
sys.dont_write_bytecode = True
os.chdir(WS)

import jieba

jieba.setLogLevel(60)

with open(os.path.join(P, "bm25.pkl"), "rb") as f:
    pkl = pickle.load(f)
tokens = pkl["tokens"]
N = len(tokens)
print("N = %d 块" % N)

# 统计 df
df = {}
for one in tokens:
    for w in set(one):
        df[w] = df.get(w, 0) + 1


def idf_okapi(d):
    raw = math.log((N - d + 0.5) / (d + 0.5))
    return raw


def idf_calc(d):
    return math.log((N - d + 0.5) / (d + 0.5) + 1)


print()
print("=== 同一个 df，两套 IDF 差多少 ===")
print("%6s %10s %12s %12s" % ("df", "占语料", "Okapi", "Calculator"))
for d in (1, 2, 5, 10, 50, 100, 200, 300, 400, 500, 700):
    print("%6d %9.1f%% %12.3f %12.3f"
          % (d, d / N * 100, idf_okapi(d), idf_calc(d)))

# 平均 idf（Okapi 的负值截断要用）
avg_idf = sum(idf_okapi(d) for d in df.values()) / len(df)
eps = 0.25
print()
print("Okapi 的 avg_idf = %.3f，负值会被截断成 eps*avg_idf = %.3f" % (avg_idf, eps * avg_idf))
print("Calculator 不存在负值，所以没有这一步")

# 取一道真实中文问句，逐词看贡献
kv = dict()
for i, one in enumerate(tokens):
    for w in set(one):
        kv.setdefault(w, []).append(i)

QUERIES = [
    ("中文", "Transformer 训练用了多少块 GPU？"),
    ("英文", "How many GPUs were used to train the Transformer?"),
]

for tag, q in QUERIES:
    qs = jieba.lcut(q)
    print()
    print("=== %s查询：%s ===" % (tag, q))
    print("%-14s %6s %10s %12s %12s" % ("token", "df", "占语料", "Okapi IDF", "Calc IDF"))
    total_ok = 0.0
    total_ca = 0.0
    for w in qs:
        d = df.get(w, 0)
        if d == 0:
            print("%-14s %6d %9s %12s %12s" % (repr(w), 0, "-", "（语料里没有）", ""))
            continue
        a = idf_okapi(d)
        if a < 0:
            a = eps * avg_idf
        b = idf_calc(d)
        total_ok += a
        total_ca += b
        print("%-14s %6d %9.1f%% %12.3f %12.3f" % (repr(w), d, d / N * 100, a, b))
    print("%-14s %6s %9s %12.3f %12.3f" % ("IDF 之和", "", "", total_ok, total_ca))
    print("  → Okapi 的单位量级是 Calculator 的 %.1f 倍" % (total_ok / total_ca))

print()
print("=== sigmoid 的敏感区在哪 ===")
print("归一化：1/(1+exp(-(score-β)/scale))，β=4.0、scale=4.0")
for beta, scale in ((4.0, 4.0),):
    print("  β=%.1f scale=%.1f 时，斜率最大在 score=%.1f" % (beta, scale, beta))
    print("  score 0~8 之间斜率显著；score>20 之后基本贴在 1.0 上")
    for s in (0, 4, 8, 12, 20, 46):
        value = 1.0 / (1.0 + math.exp(-(s - beta) / scale))
        print("    score=%2d -> %.6f" % (s, value))
