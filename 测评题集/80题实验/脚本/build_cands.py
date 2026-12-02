"""把一次检索需要的东西全部预计算并落盘：向量 Top-20、BM25 Top-20、两种打分器的原始分。

为什么要预计算打分器：BM25Calculator 每次查询要把 727 块全部分词，650ms。
这里实例化一次，之后直接用它自己的 self.docs（就是 get_score 里会切出来的那份词），
分数与生产代码逐位相同，但不用重复分词。已校验：idf 11446 项一致、240 条候选分差 0。

产物 cands_<name>.json：
  {tag: {id, lang, q, vec: [[idx, cos], ...20],
         bm: [idx, ...20],           # 按 BM25Okapi 原始分降序（=线上召回顺序）
         calc: {idx: raw}, okapi: {idx: raw}}}
"""
import json
import os
import pickle
import sys

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
OUT = os.path.join(WS, "_eval_run")
sys.path.insert(0, P)
sys.dont_write_bytecode = True
os.chdir(WS)

import jieba

jieba.setLogLevel(60)

from rank_bm25 import BM25Okapi  # noqa: E402
from app.rag import bm25_score as cur  # noqa: E402


def main():
    name = sys.argv[1]
    qname = sys.argv[2] if len(sys.argv) > 2 else "q80.json"
    qpath = os.path.join(OUT, qname)
    vpath = os.path.join(OUT, "vec20_%s.json" % name)
    with open(qpath, encoding="utf-8") as f:
        qs = json.load(f)
    with open(vpath, encoding="utf-8") as f:
        vec = json.load(f)

    with open(os.path.join(P, "bm25.pkl"), "rb") as f:
        pkl = pickle.load(f)
    tokens = pkl["tokens"]
    texts = []
    for one in tokens:
        texts.append("".join(one))
    okapi = BM25Okapi(tokens)
    calc = cur.BM25Calculator(texts)  # 只建一次索引

    idx_of = {}
    for i, t in enumerate(texts):
        idx_of.setdefault(t, i)
    print("语料 %d 块，可索引文本 %d 种，idf 词表 %d 项"
          % (len(texts), len(idx_of), len(calc.idf)))

    # calc.docs[i] 就是 get_score 内部对 texts[i] 切出来的词，直接复用
    def calc_score(q_words, i):
        doc_words = calc.docs[i]
        doc_len = len(doc_words)
        from collections import Counter
        tf = Counter(doc_words)
        score = 0.0
        for w in q_words:
            if w not in calc.idf:
                continue
            f = tf[w]
            if f == 0:
                continue
            numerator = f * (calc.k1 + 1)
            denominator = f + calc.k1 * (1 - calc.b + calc.b * doc_len / calc.avgdl)
            score += calc.idf[w] * numerator / denominator
        return score

    out = {}
    miss = 0
    for item in qs:
        for lang in ("zh", "en"):
            tag = "%s|%s" % (item["id"], lang)
            rec = vec[tag]
            q = rec["q"]
            q_words = [w.lower() for w in jieba.lcut(q)]
            scores = okapi.get_scores(jieba.lcut(q))

            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            bm = order[:20]

            vecs = []
            for row in rec["vec"]:
                i = idx_of.get(row["text"])
                if i is None:
                    miss += 1
                    continue
                vecs.append([i, round(row["score"], 6)])
            vecs = vecs[:20]

            cand = set()
            for i, _c in vecs:
                cand.add(i)
            for i in bm:
                cand.add(i)
            calc_raw = {}
            okapi_raw = {}
            for i in cand:
                calc_raw[str(i)] = calc_score(q_words, i)
                okapi_raw[str(i)] = float(scores[i])

            out[tag] = {"id": item["id"], "lang": lang, "q": q,
                        "vec": vecs, "bm": bm,
                        "calc": calc_raw, "okapi": okapi_raw}

    p = os.path.join(OUT, "cands_%s.json" % name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("写入 %s（%d 条）  向量结果对不上语料的条数 %d" % (p, len(out), miss))


if __name__ == "__main__":
    main()
