"""关键词型 12 题：单独拉一组 pool=10/20 的对照（原来只测过 Top-10）。

题目沿用 exp_full_ab.py 里那 12 道，锚点就是那道题的关键词，
标准答案页 = 关键词在 6 篇论文里出现的全部页（和当初一致）。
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

from exp_full_ab import KW  # noqa: E402  (只取数据；该模块 import 时会连一次 chroma 副本，可接受)


EN = {
    "KW1": "How many tokens are in the WebText2 dataset?",
    "KW2": "How was CLIP's batch size of 32,768 determined?",
    "KW3": "What does the 14 in ViT-L/14 refer to?",
    "KW4": "How much better is r = 64 than r = 4 in LoRA?",
    "KW5": "What is CLIP's zero-shot accuracy on HellaSwag?",
    "KW6": "How large was the model used in the Megatron-LM experiments?",
    "KW7": "How large is The Pile dataset?",
    "KW8": "What does 0.4 seconds refer to for each step?",
    "KW9": "What evaluation metric was used for the E2E NLG Challenge?",
    "KW10": "How does CLIP perform on SST-2?",
    "KW11": "What does the phrase 8 NVIDIA P100 indicate?",
    "KW12": "The 300,000 steps refer to the training steps of which model?",
}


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

    out = []
    gold = {}
    for cid, q, token in KW:
        a = norm(token)
        hit = sorted([(fn, p) for (fn, p), txt in pages.items() if a in txt],
                     key=lambda x: (x[0], x[1]))
        out.append({"id": cid, "paper": "-", "q_zh": q, "q_en": EN[cid],
                    "anchor": token, "legacy": True})
        gold[cid] = [[fn, p] for fn, p in hit]
        print("%-5s %-2d 页  %s" % (cid, len(hit), token))

    with open(os.path.join(OUT, "q_kw.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "anchor_pages_kw.json"), "w", encoding="utf-8") as f:
        json.dump(gold, f, ensure_ascii=False, indent=1)
    print("写入 q_kw.json %d 题" % len(out))


if __name__ == "__main__":
    main()
