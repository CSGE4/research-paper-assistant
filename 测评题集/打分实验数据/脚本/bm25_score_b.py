"""方案 B 的候选实现：删掉 BM25Calculator，直接用召回阶段算好的 Okapi 分数。

和线上版本的差别只有打分来源：
  线上：bm25_res 里带着 Okapi 分数，但不用，改由 BM25Calculator 重新算一遍
  这里：直接用 bm25_res["bm25_score"]
其余（并集、去重、归一化形状、排序、截断）保持原样。

参数 beta / raw_threshold 按 Okapi 的分数尺度改过：
  Okapi 中位分 14.87（Calculator 是 5.57），beta=4 会让 sigmoid 饱和。
"""
import math

BETA = 2.0
SCALE = 4.0
RAW_THRESHOLD = 0.0


def bm25_abs_normalize(score, beta, scale, raw_threshold):
    """绝对锚点归一化：原始分到 beta 附近算"有相关"，压进 sigmoid 后落在 0~1。"""
    if score < raw_threshold:
        return 0.0
    x = (score - beta) / scale
    return 1.0 / (1.0 + math.exp(-x))


def merge(vector_res, bm25_res, k, alpha, beta, scale, raw_threshold):
    """两路并集 → 加权 → 排序 → 取前 k。"""
    from collections import defaultdict

    score_map = defaultdict(lambda: {"vec": 0.0, "bm25": 0.0, "metadata": {}})

    for doc_item in vector_res:
        doc, vec_score = doc_item
        text = doc.page_content
        score_map[text]["vec"] = vec_score
        score_map[text]["metadata"] = doc.metadata

    for bm_item in bm25_res:
        text = bm_item["text"]
        # 唯一的功能改动：不再重算，直接用召回阶段的分数
        score_map[text]["bm25"] = bm_item["bm25_score"]
        if not score_map[text]["metadata"]:
            score_map[text]["metadata"] = bm_item["metadata"]

    contents = list(score_map.keys())
    score_list = []
    for text in contents:
        rec = score_map[text]
        norm = bm25_abs_normalize(rec["bm25"], beta, scale, raw_threshold)
        final_score = alpha * norm + (1 - alpha) * rec["vec"]
        score_list.append({
            "text": text,
            "final_score": final_score,
            "vec_score": rec["vec"],
            "bm25_score": rec["bm25"],
            "metadata": rec["metadata"],
        })

    score_list.sort(key=lambda x: x["final_score"], reverse=True)
    return score_list[:k]


def hybrid_search(vector_res, bm25_res, query, k=8, alpha=0.20,
                  beta=BETA, scale=SCALE, raw_threshold=RAW_THRESHOLD):
    """签名和线上兼容；query 保留只是为了不改调用方（B 里不再需要它分词）。"""
    return merge(vector_res, bm25_res, k, alpha, beta, scale, raw_threshold)
