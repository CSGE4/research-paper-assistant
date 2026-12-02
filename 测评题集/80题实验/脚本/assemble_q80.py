"""合并成 80 题：老 37 题（中文 + 人工英文）+ 新增 43 题（锚点标页）。

老题的英文来自 eval_en.py 的 EN，顺序与 eval_v3.py 的 CASES 一一对应。
新题的页集 = 锚点在 6 篇论文里出现的全部页（和当初标老题同一套办法），
所以这里不去读子任务写的 page，而是重新反查一遍，避免人工写错页码。
"""
import json
import os
import re
import sys

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
OUT = os.path.join(WS, "_eval_run")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同目录公共模块
sys.dont_write_bytecode = True
os.chdir(WS)

from exp_tokenizer import load_cases  # noqa: E402
from probe_en_gradient import load_hand_en  # noqa: E402

FILES = ["1706.03762v1", "2001.08361v1", "2103.00020v1",
         "2106.09685v2", "2205.14135v2", "2305.13048v2"]
PAPER = {"1706.03762v1": "Transformer", "2001.08361v1": "Scaling Laws",
         "2103.00020v1": "CLIP", "2106.09685v2": "LoRA",
         "2205.14135v2": "FlashAttention", "2305.13048v2": "RWKV"}


def norm(s):
    return re.sub(r"\s+", " ", s or "").lower()


def main():
    with open(os.path.join(P, "chroma_structured.json"), encoding="utf-8") as f:
        raw = json.load(f)
    docs = raw.get("documents", raw)
    pages = {}
    for fn, d in docs.items():
        for p, txt in (d.get("pages") or {}).items():
            pages[(fn, int(p))] = norm(str(txt))

    cases = load_cases()
    en = load_hand_en()
    assert len(cases) == 37, len(cases)
    assert len(en) == 37, len(en)

    out = []
    gold = {}
    for i, ((q_zh, fn, plist), q_en) in enumerate(zip(cases, en), 1):
        qid = "A%02d" % i
        out.append({"id": qid, "paper": PAPER.get(fn.replace(".pdf", ""), fn),
                    "q_zh": q_zh, "q_en": q_en,
                    "anchor": None, "legacy": True})
        gold[qid] = [[fn, int(p)] for p in plist]

    n = 0
    for stem in FILES:
        with open(os.path.join(OUT, "qnew_%s.json" % stem), encoding="utf-8") as f:
            items = json.load(f)
        for it in items:
            a = norm(it["anchor"])
            hit = sorted([(fn, p) for (fn, p), txt in pages.items() if a in txt],
                         key=lambda x: (x[0], x[1]))
            if not hit:
                raise RuntimeError("%s 锚点没命中任何页" % it["id"])
            out.append({"id": it["id"], "paper": PAPER[stem],
                        "q_zh": it["q_zh"], "q_en": it["q_en"],
                        "anchor": it["anchor"], "legacy": False})
            gold[it["id"]] = [[fn, p] for fn, p in hit]
            n += 1

    with open(os.path.join(OUT, "q80.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "anchor_pages.json"), "w", encoding="utf-8") as f:
        json.dump(gold, f, ensure_ascii=False, indent=1)

    print("总题数 %d（老 %d / 新 %d）" % (len(out), 37, n))
    per = {}
    for it in out:
        per[it["paper"]] = per.get(it["paper"], 0) + 1
    for k, v in sorted(per.items(), key=lambda x: -x[1]):
        print("  %-16s %2d 题" % (k, v))
    multi = 0
    for qid, g in gold.items():
        if len(g) > 6:
            multi += 1
            print("  !! %s 页集 %d 页" % (qid, len(g)))
    print("页集超过 6 页的题：%d" % multi)


if __name__ == "__main__":
    main()
