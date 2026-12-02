"""分词器对照实验：不动项目、不调 API、不写 pyc。

做法
  语料：workspace 里 _eval_run\chroma 的副本（727 块，与线上同源）。
  向量那一路：直接用 _tools\retrieval_cache.json 里缓存的 Top-10 和分数——分词器改不了它。
  BM25 那一路：在本地用不同分词器重建全库索引，取 Top-10，再调用项目里真实的
              bm25_score.hybrid_search 融合（alpha=0.20，与线上一致）。
  指标：页级命中（source, page），hit@1 / hit@10 / MRR。

为什么可以只换分词器：hybrid_search 和 BM25Calculator 内部都是 jieba.lcut，
把它们指到别的函数，跑的就是同一段生产代码。
"""
import json
import math
import os
import random
import re
import sqlite3
import sys
import time

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 测评题集（本文件上三层）
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # 项目根（本文件上四层）
sys.path.insert(0, P)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同目录公共模块
sys.dont_write_bytecode = True
os.chdir(WS)

import jieba

jieba.setLogLevel(60)

# 原始分词函数单独存一份：下面会把 jieba.lcut 换成替身，
# 替身内部必须调这个原始函数，否则自己调自己会无限递归。
ORIG_Lcut = jieba.lcut

CJK_PART = re.compile(r"([\u4e00-\u9fff]+)")
CJK_HEAD = re.compile(r"^[\u4e00-\u9fff]")
ASCII_WORD = re.compile(r"[a-z0-9]+")

STOP = set(
    "a an the of and or to in on at for with from by as is are was were be been being "
    "this that these those it its their there here we our you your they them he she i "
    "not no do does did can could would should may might must will shall have has had "
    "than then so such both each other more most much many some any all also very "
    "which who whom whose what when where why how".split()
)


def light_stem(word):
    """保守的英文词形还原：只砍最常见的屈折后缀，砍完至少留 3 个字母。"""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 5:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 6:
        return word[:-3]
    if word.endswith("ed") and len(word) > 5:
        return word[:-2]
    if word.endswith("es") and len(word) > 5:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 4:
        return word[:-1]
    return word


def split_ascii(text, stop, stem):
    """按字符类别分：汉字段交给 jieba，其余按 [a-z0-9]+ 切。"""
    out = []
    lowered = text.lower()
    for part in CJK_PART.split(lowered):
        if not part:
            continue
        if CJK_HEAD.match(part):
            out.extend(ORIG_Lcut(part))
            continue
        for word in ASCII_WORD.findall(part):
            if stop and word in STOP:
                continue
            if stem:
                out.append(light_stem(word))
            else:
                out.append(word)
    return out


# ---------------- 分词器 ----------------
def tok_jieba(text):
    return ORIG_Lcut(text)


def tok_jieba_lower(text):
    out = []
    for word in ORIG_Lcut(text):
        out.append(word.lower())
    return out


def tok_word(text):
    return split_ascii(text, stop=False, stem=False)


def tok_word_stop(text):
    return split_ascii(text, stop=True, stem=False)


def tok_word_stop_stem(text):
    return split_ascii(text, stop=True, stem=True)


def tok_jieba_nopunct(text):
    """jieba 原样，只丢掉纯空白/纯标点的 token。

    实测 jieba 会把 ' '、'-'、'_'、'='、':'、'.' 都当词项吐出来，
    其中 ' ' 出现在全部 727 块里，等于给每块虚增长度，b 的长度归一被稀释。
    """
    out = []
    for word in ORIG_Lcut(text):
        if not word.strip():
            continue
        keep = False
        for ch in word:
            if ch.isalnum():
                keep = True
                break
        if keep:
            out.append(word)
    return out


VARIANTS = [
    ("V0 jieba（现状）", tok_jieba),
    ("V1 jieba+小写", tok_jieba_lower),
    ("V2 词+小写", tok_word),
    ("V3 V2+停用词", tok_word_stop),
    ("V4 V3+词形", tok_word_stop_stem),
    ("V5 jieba去标点", tok_jieba_nopunct),
]

# ---------------- 语料 ----------------
DB = os.path.join(WS, "_eval_run", "chroma", "chroma.sqlite3")


def load_corpus():
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    cur = con.cursor()
    sql = (
        "select doc.string_value, src.string_value, pg.int_value "
        "from embedding_metadata doc "
        "join embedding_metadata src on src.id=doc.id and src.key='source' "
        "join embedding_metadata pg on pg.id=doc.id and pg.key='page_number' "
        "where doc.key='chroma:document'"
    )
    rows = cur.execute(sql).fetchall()
    con.close()
    texts = []
    metas = []
    for text, source, page in rows:
        texts.append(text)
        metas.append({"source": source, "page_number": page})
    return texts, metas


# 题目和标准答案：从 eval_v3.py 里把 CASES 这个字面量解析出来。
# 不能直接 import eval_v3——它模块级会 chdir 到项目、连 chroma、建索引，副作用太大。
def load_cases():
    """从 eval_v3.py 的源码里解析 CASES。

    CASES 里用到了 T/S/C/L/F/R 这几个文件名常量，所以先把所有「字面量赋值」收进
    env，再用空 __builtins__ 的 eval 求值——只为了取一份数据，不执行任何语句。
    """
    import ast

    path = os.path.join(WS, "_tools", "eval_v3.py")
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())

    env = {}
    target_node = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id == "CASES":
            target_node = node
            continue
        try:
            value = ast.literal_eval(node.value)
        except ValueError:
            continue
        env[target.id] = value

    if target_node is None:
        raise RuntimeError("eval_v3.py 里没找到 CASES")
    expr = ast.Expression(target_node.value)
    ast.fix_missing_locations(expr)
    code = compile(expr, "<cases>", "eval")
    return eval(code, {"__builtins__": {}}, env)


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


def score(ranks):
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
    return hit1, hit10, total / n, n


def main():
    t0 = time.time()
    texts, metas = load_corpus()
    print("语料 %d 块，来源 %d 篇" % (len(texts), len(set(m["source"] for m in metas))))

    # join 无损性：生产用 "".join(tokens) 还原文本给 get_score，这是前提
    lossless = 0
    for text in texts:
        if "".join(ORIG_Lcut(text)) == text:
            lossless += 1
    print("jieba 还原无损：%d / %d 块" % (lossless, len(texts)))

    with open(os.path.join(WS, "_tools", "retrieval_cache.json"), encoding="utf-8") as f:
        cache = json.load(f)

    CASES = load_cases()
    print("题目 %d 道，缓存命中 %d 道" % (len(CASES), len([1 for q, _, _ in CASES if q in cache])))

    from app.rag.bm25_score import hybrid_search
    from langchain_core.documents import Document
    from rank_bm25 import BM25Okapi
    from app.rag import bm25_score

    results = {}
    per_q = {}
    for label, tokenizer in VARIANTS:
        tb = time.time()
        jieba.lcut = tokenizer  # 关键：把生产代码里的 jieba.lcut 指过去
        bm25_score.jieba.lcut = tokenizer

        tok_corpus = []
        for text in texts:
            tok_corpus.append(tokenizer(text))
        okapi = BM25Okapi(tok_corpus)

        ranks_bm25 = []
        ranks_fuse = []
        rows = {}
        for q, fn, pages in CASES:
            expected = set((fn, p) for p in pages)
            tok_query = tokenizer(q)
            scores = okapi.get_scores(tok_query)
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))

            bm_list = []
            for idx in order[:10]:
                bm_list.append({
                    "text": texts[idx],
                    "bm25_score": float(scores[idx]),
                    "metadata": metas[idx],
                })
            ranks_bm25.append(rank_of([x["metadata"] for x in bm_list], expected))

            c = cache[q]
            vec_objs = []
            for x in c["vec"]:
                doc = Document(page_content=x["text"], metadata=x["meta"])
                vec_objs.append((doc, x["score"]))
            fused = hybrid_search(vec_objs, bm_list, texts, q, k=10, alpha=0.20)
            fused_metas = []
            for it in fused:
                fused_metas.append(it["metadata"])
            ranks_fuse.append(rank_of(fused_metas, expected))
            rows[q] = {"bm25": ranks_bm25[-1], "fuse": ranks_fuse[-1]}

        # 恢复成原函数，避免影响下一个变体以外的调用
        jieba.lcut = tok_jieba
        bm25_score.jieba.lcut = tok_jieba

        results[label] = score(ranks_fuse)
        per_q[label] = rows
        h1, h10, mrr, n = score(ranks_bm25)
        print("%-20s BM25-only  %2d/%d  %2d/%d  %.3f" % (label, h1, n, h10, n, mrr))

    print()
    print("=== 融合 alpha=0.20（生产口径）===")
    for label, _ in VARIANTS:
        h1, h10, mrr, n = results[label]
        print("%-20s %2d/%d  %2d/%d  MRR %.3f" % (label, h1, n, h10, n, mrr))

    # 配对比较：V0 vs 每个变体，逐题 1/rank 差
    print()
    print("=== 配对差（相对 V0，逐题 1/rank）===")
    base = per_q[VARIANTS[0][0]]
    rng = random.Random(20261110)
    for label, _ in VARIANTS[1:]:
        cur = per_q[label]
        diffs = []
        win = 0
        lose = 0
        same = 0
        for q, fn, pages in CASES:
            a = base[q]["fuse"]
            b = cur[q]["fuse"]
            ra = 1.0 / a if a else 0.0
            rb = 1.0 / b if b else 0.0
            diffs.append(rb - ra)
            if rb > ra:
                win += 1
            elif rb < ra:
                lose += 1
            else:
                same += 1
        mean = sum(diffs) / len(diffs)
        boots = []
        for _ in range(20000):
            s = 0.0
            for _i in range(len(diffs)):
                s += diffs[rng.randrange(len(diffs))]
            boots.append(s / len(diffs))
        boots.sort()
        lo = boots[int(0.025 * len(boots))]
        hi = boots[int(0.975 * len(boots))]
        print("%-20s %+0.3f  95%%CI [%+0.3f, %+0.3f]  胜%2d 负%2d 平%2d"
              % (label, mean, lo, hi, win, lose, same))

    print()
    print("总耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
