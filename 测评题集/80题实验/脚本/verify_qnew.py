"""校验新增题目：锚点在哪些页出现、quote 是否逐字在页内、问题里有没有漏锚点。"""
import json
import os
import re
import sys

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
OUT = os.path.join(WS, "_eval_run")
sys.dont_write_bytecode = True
os.chdir(P)

FILES = ["1706.03762v1", "2001.08361v1", "2103.00020v1",
         "2106.09685v2", "2205.14135v2", "2305.13048v2"]


def norm(s):
    return re.sub(r"\s+", " ", s or "").lower()


def main():
    with open("chroma_structured.json", encoding="utf-8") as f:
        raw = json.load(f)
    docs = raw.get("documents", raw)
    pages = {}
    for fn, d in docs.items():
        for p, txt in (d.get("pages") or {}).items():
            pages[(fn, int(p))] = norm(str(txt))

    total = 0
    bad = 0
    for stem in FILES:
        path = os.path.join(OUT, "qnew_%s.json" % stem)
        if not os.path.exists(path):
            print("缺文件：%s" % stem)
            continue
        with open(path, encoding="utf-8") as f:
            items = json.load(f)
        print("=" * 70)
        print("%s  %d 题" % (stem, len(items)))
        for it in items:
            total += 1
            a = norm(it["anchor"])
            hit = []
            for (fn, p), txt in pages.items():
                if a and a in txt:
                    hit.append((fn, p))
            claimed = (stem + ".pdf", int(it["page"]))
            problems = []
            if claimed not in hit:
                problems.append("锚点不在所标页")
            if len(hit) > 6:
                problems.append("出现页数 %d 太多" % len(hit))
            if a in norm(it["q_zh"]):
                problems.append("问题里含锚点")
            if norm(it["quote"]) not in pages.get(claimed, ""):
                problems.append("quote 不在该页原文里")
            if a not in norm(it["quote"]):
                problems.append("quote 不含锚点")
            flag = "OK " if not problems else "!! "
            if problems:
                bad += 1
            print("%s%-4s p%-3s 页数%-2d %-30s %s"
                  % (flag, it["id"], it["page"], len(hit),
                     it["anchor"][:28], "；".join(problems)))
            if problems:
                print("     命中页：%s" % hit[:8])
                print("     Q: %s" % it["q_zh"])
    print()
    print("合计 %d 题，有问题 %d 题" % (total, bad))


if __name__ == "__main__":
    main()
