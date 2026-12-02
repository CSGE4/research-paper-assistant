"""给一批问题缓存「向量 Top-20」，中英各一遍。

为什么单独缓存：embedding 每次调用都要走网络，而 pool=10 / pool=20 两个口径必须
看同一批向量分，所以只调一次、存下来，后面所有融合实验都从这里读。
"""
import json
import os
import sys
import time

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
OUT = os.path.join(WS, "_eval_run")
sys.path.insert(0, P)
sys.dont_write_bytecode = True
os.chdir(P)

from app import config

config.persist_directory = os.path.join(OUT, "chroma_live")
config.sqlite_path = os.path.join(OUT, "ab_memory.db")

from app.rag.vctor import vctor_story_search  # noqa: E402


def main():
    qpath = sys.argv[1]
    opath = sys.argv[2]
    if not os.path.isabs(qpath):
        qpath = os.path.join(WS, qpath)
    if not os.path.isabs(opath):
        opath = os.path.join(WS, opath)
    with open(qpath, encoding="utf-8") as f:
        qs = json.load(f)

    vs = vctor_story_search()
    cache = vs.vector_story.get()
    n_chunk = len(cache["documents"])
    print("库内 %d 块，题目 %d 道，每题中英各一次，共 %d 次 embedding"
          % (n_chunk, len(qs), 2 * len(qs)))

    # 已经缓存过的直接跳过，方便中断后续跑
    if os.path.exists(opath):
        with open(opath, encoding="utf-8") as f:
            out = json.load(f)
        print("已有缓存 %d 条，跳过重复" % len(out))
    else:
        out = {}

    t0 = time.time()
    done = 0
    for item in qs:
        for lang, key in (("zh", "q_zh"), ("en", "q_en")):
            q = item[key]
            tag = "%s|%s" % (item["id"], lang)
            if tag in out:
                continue
            raw = vs.vector_story.similarity_search_with_score(q, k=20)
            rows = []
            for doc, d in raw:
                cos = 1 - (d ** 2) / 2
                cos = max(min(cos, 1.0), 0.0)
                rows.append({"text": doc.page_content,
                             "meta": doc.metadata,
                             "score": cos})
            out[tag] = {"q": q, "vec": rows}
            done += 1
            if done % 20 == 0:
                with open(opath, "w", encoding="utf-8") as f:
                    json.dump(out, f, ensure_ascii=False)
                print("  %d/%d  %.0fs" % (done, 2 * len(qs), time.time() - t0))
    with open(opath, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("写入 %s（%d 条）耗时 %.0fs" % (opath, len(out), time.time() - t0))


if __name__ == "__main__":
    main()
