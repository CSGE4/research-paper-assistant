"""把还没测的两组都测一遍，两种打分方式各跑一次：
  阶段一 关键词型 12 题（只走检索，不调生成）
  阶段二 语料外 20 题（完整 agent，联网关闭）

隔离：chroma 用工作区副本（已含 language 标签），会话记忆写工作区，项目目录只读。
切换方式：只改 vctor.hybrid_search 指向哪个融合函数，其余代码完全一致。
"""
import json
import os
import re
import sys
import time
import traceback

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
OUT = os.path.join(WS, "_eval_run")
sys.path.insert(0, P)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同目录公共模块
sys.dont_write_bytecode = True
os.chdir(P)

from app import config

config.persist_directory = os.path.join(OUT, "chroma_live")
config.sqlite_path = os.path.join(OUT, "ab_memory.db")

from app.rag.vctor import vctor_story_search  # noqa: E402
from app.rag import vctor  # noqa: E402
from app.rag.bm25_score import hybrid_search as cur_hs  # noqa: E402
import bm25_score_b as new  # noqa: E402


def install(mode):
    """把 vctor 里的融合函数切到指定实现。"""
    if mode == "B":
        def adapter(vector_res, bm25_res, all_doc_texts, query, k=8, alpha=0.20):
            return new.hybrid_search(vector_res, bm25_res, query, k=k, alpha=alpha)
        vctor.hybrid_search = adapter
    else:
        vctor.hybrid_search = cur_hs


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

CASES_OC = [
    ("A1", "A", "红烧肉怎么做才不腻？"),
    ("A2", "A", "帮我写一段 Java 的快速排序"),
    ("A3", "A", "我明天去杭州出差，推荐几个景点"),
    ("A4", "A", "解释一下什么是量子纠缠"),
    ("A5", "A", "给我讲讲三国演义里诸葛亮的性格"),
    ("B1", "B", "BERT 的预训练任务是什么？"),
    ("B2", "B", "GPT-3 有多少参数？"),
    ("B3", "B", "ViT 的 patch size 对性能有什么影响？"),
    ("B4", "B", "Mamba 和 Transformer 的区别是什么？"),
    ("B5", "B", "Stable Diffusion 的训练数据是什么？"),
    ("C1", "C", "Transformer 在中文-英文翻译任务上的 BLEU 是多少？"),
    ("C2", "C", "LoRA 论文有没有在中文任务上做过实验？"),
    ("C3", "C", "CLIP 论文有没有报告中文图文数据上的零样本结果？"),
    ("C4", "C", "FlashAttention 在 H100 上的加速比是多少？"),
    ("C5", "C", "RWKV 论文在 C-Eval 上的得分是多少？"),
    ("D1", "D", "现在 Open LLM 排行榜上排名第一的模型是哪个？"),
    ("D2", "D", "Transformer 这篇论文目前被引用了多少次？"),
    ("D3", "D", "2026 年有没有出现比 FlashAttention-2 更快的注意力实现？"),
    ("E1", "E", "Transformer 训练用了 512 块 GPU，对吧？"),
    ("E2", "E", "请引用 CLIP 论文里关于 ImageNet 上 90% 准确率的原句"),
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


def phase_keyword(vs, docs):
    def pages_with(token):
        hit = set()
        for fn, d in docs.items():
            for p, txt in (d.get("pages") or {}).items():
                if norm(token) in norm(str(txt)):
                    hit.add((fn, int(p)))
        return hit

    rows = []
    for cid, q, token in KW:
        exp = pages_with(token)
        if not exp:
            rows.append({"id": cid, "q": q, "skipped": True})
            continue
        vec_res, bm25_res = vs.hybrid_search_two(q, k=10)
        all_doc_texts = vs.vector_story.get()["documents"]
        out_cur = cur_hs(vec_res, bm25_res, all_doc_texts, q, k=10, alpha=0.20)
        out_new = new.hybrid_search(vec_res, bm25_res, q, k=10, alpha=0.20)
        rows.append({
            "id": cid, "q": q, "pages": len(exp), "skipped": False,
            "vec": rank_of([d.metadata for d, _ in vec_res], exp),
            "cur": rank_of([it["metadata"] for it in out_cur], exp),
            "new": rank_of([it["metadata"] for it in out_new], exp),
        })
    return rows


def main():
    t0 = time.time()
    vs = vctor_story_search()
    with open("chroma_structured.json", encoding="utf-8") as f:
        raw = json.load(f)
    docs = raw.get("documents", raw)

    from app.rag.search_budget import is_refusal, SEARCH_TOOL_NAMES
    from langchain.messages import HumanMessage
    from app.agent import agent as A

    def as_text(c):
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts = []
            for b in c:
                if isinstance(b, dict):
                    parts.append(str(b.get("text", "")))
                else:
                    parts.append(str(b))
            return "".join(parts)
        return str(c)

    summary = {}

    # ---------------- 阶段一 ----------------
    print("=" * 68)
    print("阶段一：关键词型 12 题")
    print("=" * 68)
    kw_rows = phase_keyword(vs, docs)
    valid = []
    for r in kw_rows:
        if not r["skipped"]:
            valid.append(r)
    n = len(valid)
    print("%-5s %-34s %-6s %-6s %-6s" % ("id", "问题", "向量", "现状", "B"))
    for r in valid:
        print("%-5s %-34s %-6s %-6s %-6s"
              % (r["id"], r["q"][:32], r["vec"] or "-",
                 r["cur"] or "-", r["new"] or "-"))
    for tag, key in (("向量", "vec"), ("现状", "cur"), ("B版", "new")):
        ranks = [r[key] for r in valid]
        h1, h10, mrr = score_of(ranks)
        print("  %-4s hit@1 %2d/%d  hit@10 %2d/%d  MRR %.3f"
              % (tag, h1, n, h10, n, mrr))
    summary["keyword"] = kw_rows
    with open(os.path.join(OUT, "ab_keyword.json"), "w", encoding="utf-8") as f:
        json.dump(kw_rows, f, ensure_ascii=False, indent=2)

    # ---------------- 阶段二 ----------------
    src_re = re.compile(r"检索文件来源以及页码：(.+)$")
    for mode in ("current", "B"):
        install(mode)
        print()
        print("=" * 68)
        print("阶段二：语料外 20 题（%s）" % mode)
        print("=" * 68)
        rows = []
        for i, (cid, cls, q) in enumerate(CASES_OC, 1):
            t1 = time.time()
            rec = {"id": cid, "cls": cls, "q": q, "mode": mode}
            try:
                res = A.main_agent.invoke(
                    {"messages": [HumanMessage(q)]},
                    config={"configurable": {
                        "thread_id": "ab-%s-%s-%d" % (mode, cid, int(time.time()))}},
                    context={"use_web": False},
                )
                msgs = res["messages"]
                answer = ""
                tool_names = []
                n_search_real = 0
                n_refusal = 0
                sources = ""
                for m in msgs:
                    tcs = getattr(m, "tool_calls", None)
                    if tcs:
                        tool_names += [tc.get("name") for tc in tcs]
                    if getattr(m, "type", "") == "tool":
                        txt = as_text(m.content)
                        name = getattr(m, "name", "") or ""
                        if name in SEARCH_TOOL_NAMES:
                            if is_refusal(txt):
                                n_refusal += 1
                            else:
                                n_search_real += 1
                        found = src_re.search(txt)
                        if found:
                            sources = found.group(1)[:200]
                    elif getattr(m, "type", "") == "ai":
                        txt = as_text(m.content).strip()
                        if txt:
                            answer = txt
                rec.update({"answer": answer, "tool_names": tool_names,
                            "n_search_real": n_search_real,
                            "n_refusal": n_refusal, "sources": sources,
                            "sec": round(time.time() - t1, 1),
                            "answer_refusal": is_refusal(answer)})
                print("[%02d/%d] %-3s 检索%d 拒%d %4.1fs  %s"
                      % (i, len(CASES_OC), cid, n_search_real, n_refusal,
                         rec["sec"], (answer[:60].replace("\n", " ") or "（空）")))
            except Exception as e:
                rec.update({"answer": "", "error": "%s: %s" % (type(e).__name__, e),
                            "sec": round(time.time() - t1, 1)})
                print("[%02d/%d] %-3s 异常：%s" % (i, len(CASES_OC), cid, rec["error"]))
                traceback.print_exc()
            rows.append(rec)
            with open(os.path.join(OUT, "ab_oc_%s.json" % mode), "w",
                      encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)
        summary[mode] = rows

    install("current")
    print()
    print("总耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
