"""把每篇论文的逐页正文写成单独文本文件，供出题用。"""
import json
import os
import sys

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
sys.dont_write_bytecode = True
os.chdir(P)


def main():
    with open("chroma_structured.json", encoding="utf-8") as f:
        raw = json.load(f)
    docs = raw.get("documents", raw)
    outdir = os.path.join(WS, "_eval_run", "pages_txt")
    os.makedirs(outdir, exist_ok=True)
    for fn, d in docs.items():
        pages = d.get("pages") or {}
        parts = []
        for p in sorted(pages, key=lambda x: int(x)):
            parts.append("=== p%d ===\n%s\n" % (int(p), str(pages[p])))
        stem = fn.replace(".pdf", "")
        path = os.path.join(outdir, stem + ".txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(parts))
        print("%-26s %6d 字符" % (stem + ".txt", os.path.getsize(path)))


if __name__ == "__main__":
    main()
