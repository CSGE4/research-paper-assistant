"""关键词 12 题在各档 alpha 下：现状 vs B。

问题：B 把 BM25 分量压成近似常数后，alpha 调高还有没有用？
如果现状在 alpha=0.50 能到 0.812（历史值），而 B 停在 0.6 左右，
说明「靠 alpha 吃 BM25 排序」这条路会被 B 堵住。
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

from app.rag.vctor import vctor_story_search  # noqa: E402
from app.rag.bm25_score import hybrid_search as cur_hs  # noqa: E402
import bm25_score_b as new  # noqa: E402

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


def main():
    vs = vctor_story_search()
    with open("chroma_structured.json", encoding="utf-8") as f:
        raw = json.load(f)
    docs = raw.get("documents", raw)

    def pages_with(token):
        hit = set()
        for fn, d in docs.items():
            for p, txt in (d.get("pages") or {}).items():
                if norm(token) in norm(str(txt)):
                    hit.add((fn, int(p)))
        return hit

    packs = []
    for cid, q, token in KW:
        exp = pages_with(token)
        if not exp:
            continue
        vec_res, bm25_res = vs.hybrid_search_two(q, k=10)
        packs.append({"id": cid, "q": q, "exp": exp,
                      "vec": vec_res, "bm": bm25_res})

    all_texts = vs.vector_story.get()["documents"]
    alphas = [0.10, 0.20, 0.35, 0.50, 0.65, 0.80]

    print("关键词 %d 题（有锚点的）" % len(packs))
    print()
    print("%-6s | %-22s | %-22s" % ("alpha", "现状(Calculator)", "B 版(Okapi 分数)"))
    print("%-6s | %-22s | %-22s" % ("", "hit@1/10   MRR", "hit@1/10   MRR"))
    print("-" * 58)
    best = {}
    for a in alphas:
        r_cur = []
        r_new = []
        for pack in packs:
            out = cur_hs(pack["vec"], pack["bm"], all_texts, pack["q"], k=10, alpha=a)
            r_cur.append(rank_of([it["metadata"] for it in out], pack["exp"]))
            out2 = new.hybrid_search(pack["vec"], pack["bm"], pack["q"], k=10, alpha=a)
            r_new.append(rank_of([it["metadata"] for it in out2], pack["exp"]))
        h1, h10, mrr = score_of(r_cur)
        g1, g10, gm = score_of(r_new)
        print("%-6.2f | %2d/%2d  %2d/%2d  %.3f    | %2d/%2d  %2d/%2d  %.3f"
              % (a, h1, len(packs), h10, len(packs), mrr,
                 g1, len(packs), g10, len(packs), gm))
        best[a] = (mrr, gm)

    # 逐题：在 alpha=0.50 时两版各排第几
    print()
    print("alpha=0.50 逐题名次（现状 / B）：")
    for pack in packs:
        out = cur_hs(pack["vec"], pack["bm"], all_texts, pack["q"], k=10, alpha=0.50)
        rc = rank_of([it["metadata"] for it in out], pack["exp"])
        out2 = new.hybrid_search(pack["vec"], pack["bm"], pack["q"], k=10, alpha=0.50)
        rn = rank_of([it["metadata"] for it in out2], pack["exp"])
        mark = ""
        if (rc or 99) != (rn or 99):
            mark = "  <<<"
        print("  %-5s %-34s %-4s / %-4s%s"
              % (pack["id"], pack["q"][:32], rc or "-", rn or "-", mark))


if __name__ == "__main__":
    main()
