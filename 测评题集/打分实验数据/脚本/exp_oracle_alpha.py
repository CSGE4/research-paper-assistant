"""oracle 分析：每道题的最优 alpha 是多少，分布长什么样。

三组题都算：中文 37、英文 37（生产口径）、关键词 12。
对每题扫 alpha（0~1），取 1/rank 最大的那个，看：
  1. 固定 0.20 的 MRR vs 每题 oracle 的 MRR（上界）
  2. 最优 alpha 的分布（关键词型是否真的偏高、语义型是否真的接近 0）
  3. 有没有一个不依赖答案的信号能分开它们（查询里是否含精确标识符）
"""
import json
import os
import re
import sys

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
OUT = os.path.join(WS, "_eval_run")
sys.path.insert(0, P)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同目录公共模块
sys.dont_write_bytecode = True
os.chdir(P)

from dotenv import load_dotenv

load_dotenv(os.path.join(P, ".env"))

from app import config

config.persist_directory = os.path.join(OUT, "chroma_live")
config.bm25_cache = os.path.join(P, "bm25.pkl")

import jieba

jieba.setLogLevel(60)

from exp_tokenizer import load_cases  # noqa: E402
from probe_en_gradient import load_hand_en  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from app.rag.bm25_score import BM25Calculator  # noqa: E402

KW = [
    ("KW1", "WebText2 数据集有多少 token？", "WebText2"),
    ("KW2", "CLIP 的 batch size 32,768 是怎么定的？", "32,768"),
    ("KW3", "ViT-L/14 里的 14 指的是什么？", "ViT-L/14"),
    ("KW4", "LoRA 里 r = 64 的结果比 r = 4 好多少？", "r = 64"),
    ("KW5", "HellaSwag 上 CLIP 的 zero-shot 准确率是多少？", "HellaSwag"),
    ("KW6", "Megatron-LM 实验用的是多大的模型？", "Megatron"),
    ("KW7", "The Pile 数据集有多大？", "The Pile"),
    ("KW8", "0.4 seconds 说的是每个 step 的什么？", "0.4 seconds"),
    ("KW9", "E2E NLG Challenge 用的评估指标是什么？", "E2E NLG"),
    ("KW10", "SST-2 上 CLIP 的表现如何？", "SST-2"),
    ("KW11", "8 NVIDIA P100 这句话说明什么？", "8 NVIDIA P100"),
    ("KW12", "300,000 steps 是哪个模型训练的步数？", "300,000"),
]

IDENT = re.compile(r"[A-Za-z][A-Za-z0-9]*[./\-][A-Za-z0-9]|\d[\d,.]*\d|\d")


def norm(s):
    return re.sub(r"\s+", " ", s or "").lower()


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


def sig(v, beta=4.0, scale=4.0, raw=0.5):
    import math
    if v < raw:
        return 0.0
    return 1.0 / (1.0 + math.exp(-(v - beta) / scale))


def main():
    with open(os.path.join(P, "bm25.pkl"), "rb") as f:
        pkl = f.read() and None
    import pickle
    with open(os.path.join(P, "bm25.pkl"), "rb") as f:
        pkl = pickle.load(f)
    tokens = pkl["tokens"]
    sources = pkl["source"]
    texts = []
    for one in tokens:
        texts.append("".join(one))
    okapi = BM25Okapi(tokens)
    calc = BM25Calculator(texts)

    cases = load_cases()
    hand_en = load_hand_en()
    with open(os.path.join(WS, "_tools", "retrieval_cache.json"), encoding="utf-8") as f:
        zh_cache = json.load(f)
    with open(os.path.join(OUT, "vec_cache_en.json"), encoding="utf-8") as f:
        en_cache = json.load(f)

    # 关键词 12 题的向量结果：缓存一份
    kw_cache_path = os.path.join(OUT, "vec_cache_kw.json")
    if os.path.exists(kw_cache_path):
        with open(kw_cache_path, encoding="utf-8") as f:
            kw_cache = json.load(f)
    else:
        from langchain_chroma import Chroma
        from langchain_community.embeddings import DashScopeEmbeddings
        store = Chroma(collection_name="knolege",
                       embedding_function=DashScopeEmbeddings(
                           model="text-embedding-v4",
                           dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")),
                       persist_directory=os.path.join(OUT, "chroma_live"))
        kw_cache = {}
        for cid, q, token in KW:
            raw = store.similarity_search_with_score(q, k=10)
            items = []
            for doc, d in raw:
                cos = 1 - (d ** 2) / 2
                cos = max(min(cos, 1.0), 0.0)
                items.append({"text": doc.page_content, "score": cos,
                              "meta": doc.metadata})
            kw_cache[q] = items
        with open(kw_cache_path, "w", encoding="utf-8") as f:
            json.dump(kw_cache, f, ensure_ascii=False)

    # 关键词题的标准页：由锚点 token 在原文里反查
    # 用绝对路径：上面 import 的模块会 os.chdir 到工作区，相对路径会指向错误的文件
    struct_path = os.path.join(P, "chroma_structured.json")
    with open(struct_path, encoding="utf-8") as f:
        raw = json.load(f)
    docs = raw.get("documents", raw)

    def pages_with(token):
        hit = set()
        for fn, d in docs.items():
            for p, txt in (d.get("pages") or {}).items():
                if norm(token) in norm(str(txt)):
                    hit.add((fn, int(p)))
        return hit

    sets = []

    zh_qs = []
    for q, fn, pages in cases:
        zh_qs.append({"q": q, "expected": set((fn, p) for p in pages),
                      "tag": "zh", "id": q[:10]})
    sets.append(("中文 37", zh_qs, {q: zh_cache[q]["vec"] for q, fn, p in cases}))

    en_qs = []
    for (q_zh, fn, pages), q in zip(cases, hand_en):
        en_qs.append({"q": q, "expected": set((fn, p) for p in pages),
                      "tag": "en", "id": q[:10]})
    sets.append(("英文 37", en_qs, en_cache))

    kw_qs = []
    for cid, q, token in KW:
        exp = pages_with(token)
        if not exp:
            continue
        kw_qs.append({"q": q, "expected": exp, "tag": "kw", "id": cid})
    sets.append(("关键词 12", kw_qs, kw_cache))

    ALPHAS = []
    step = 0
    while step <= 20:
        ALPHAS.append(step * 0.05)
        step += 1

    for label, qs, vec_cache in sets:
        rows = []
        for item in qs:
            q = item["q"]
            scores = okapi.get_scores(jieba.lcut(q))
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            cand = {}
            for x in vec_cache[q]:
                cand[x["text"]] = {"vec": x["score"], "bm25": 0.0, "meta": x["meta"]}
            for idx in order[:10]:
                text = texts[idx]
                rec = cand.setdefault(text, {"vec": 0.0, "bm25": 0.0,
                                             "meta": sources[idx]})
                if not rec["meta"]:
                    rec["meta"] = sources[idx]
                rec["bm25"] = calc.get_score(q, text)

            items = list(cand.items())
            norms = []
            for _text, rec in items:
                norms.append(sig(rec["bm25"]))
            vecs = []
            for _text, rec in items:
                vecs.append(rec["vec"])
            metas = []
            for _text, rec in items:
                metas.append(rec["meta"])

            best = (0.0, 0.20)
            fixed = None
            for a in ALPHAS:
                scored = []
                for i in range(len(items)):
                    scored.append(a * norms[i] + (1 - a) * vecs[i])
                order2 = sorted(range(len(items)), key=lambda i: (-scored[i], i))
                ms = []
                for i in order2[:10]:
                    ms.append(metas[i])
                r = rank_of(ms, item["expected"])
                reward = 1.0 / r if r else 0.0
                if abs(a - 0.20) < 1e-9:
                    fixed = r
                if reward > best[0] + 1e-12:
                    best = (reward, a)
            rows.append({"id": item["id"], "q": q, "fixed": fixed,
                         "best_rank": None if best[0] == 0 else int(round(1 / best[0])),
                         "best_alpha": best[1],
                         "has_ident": bool(IDENT.search(q))})

        n = len(rows)
        m_fixed = 0.0
        m_oracle = 0.0
        for r in rows:
            a = 1.0 / r["fixed"] if r["fixed"] else 0.0
            b = 1.0 / r["best_rank"] if r["best_rank"] else 0.0
            m_fixed += a
            m_oracle += b
        print()
        print("=" * 62)
        print("%s（n=%d）  固定 α=0.20 MRR %.3f   oracle MRR %.3f   上界差 %+.3f"
              % (label, n, m_fixed / n, m_oracle / n, (m_oracle - m_fixed) / n))

        buckets = {}
        for r in rows:
            buckets.setdefault(r["best_alpha"], []).append(r["id"])
        print("最优 α 分布：")
        for a in sorted(buckets):
            print("  α=%.2f  %2d 题  %s"
                  % (a, len(buckets[a]), " ".join(str(x)[:12] for x in buckets[a][:8])))

        hi = [r for r in rows if r["has_ident"]]
        lo = [r for r in rows if not r["has_ident"]]
        for tag, group in (("含精确标识符", hi), ("不含", lo)):
            if not group:
                continue
            avg_alpha = sum(r["best_alpha"] for r in group) / len(group)
            m = 0.0
            for r in group:
                m += 1.0 / r["fixed"] if r["fixed"] else 0.0
            m2 = 0.0
            for r in group:
                m2 += 1.0 / r["best_rank"] if r["best_rank"] else 0.0
            print("  %-12s n=%2d  平均最优α %.2f   固定 %.3f → oracle %.3f"
                  % (tag, len(group), avg_alpha, m / len(group), m2 / len(group)))


if __name__ == "__main__":
    main()
