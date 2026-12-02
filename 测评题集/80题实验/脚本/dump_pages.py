"""把 6 篇论文的逐页正文和"稀有锚点"导出，供人工出题。

稀有锚点定义：在整个 727 块语料里 df<=3 的 token（数字、缩写、专名），
它出现在哪一页，那一页就是这道题的标准答案页——和原 37 题同一套标页办法。
"""
import json
import os
import re
import sys
from collections import Counter

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
OUT = os.path.join(WS, "_eval_run")
sys.dont_write_bytecode = True
os.chdir(P)

TOK = re.compile(r"[A-Za-z][A-Za-z0-9\-\./]{2,}|\d[\d,\.]{1,}")
NUM = re.compile(r"\d[\d,\.]*")


def main():
    with open("chroma_structured.json", encoding="utf-8") as f:
        raw = json.load(f)
    docs = raw.get("documents", raw)

    # 逐页文本
    pages = {}
    for fn, d in docs.items():
        for p, txt in (d.get("pages") or {}).items():
            pages[(fn, int(p))] = str(txt)

    # 全库 df
    df = Counter()
    for txt in pages.values():
        seen = set()
        for t in TOK.findall(txt):
            t = t.strip(".-/").lower()
            if len(t) < 3:
                continue
            seen.add(t)
        for t in seen:
            df[t] += 1

    out = {}
    for fn in sorted(docs):
        n = max(p for (f, p) in pages if f == fn)
        rows = []
        for p in range(1, n + 1):
            txt = pages.get((fn, p), "")
            if not txt.strip():
                continue
            rare = []
            for t in set(TOK.findall(txt)):
                key = t.strip(".-/").lower()
                if len(key) < 3:
                    continue
                if df[key] <= 3:
                    rare.append((df[key], t))
            rare.sort()
            rows.append({"page": p, "chars": len(txt),
                         "rare": [t for _d, t in rare[:14]],
                         "text": txt})
        out[fn] = rows

    p = os.path.join(WS, "_eval_run", "pages_dump.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("写入 %s" % p)
    for fn, rows in out.items():
        print("%-24s %2d 页  平均 %5d 字符" % (fn, len(rows),
                                          sum(r["chars"] for r in rows) // max(1, len(rows))))


if __name__ == "__main__":
    main()
