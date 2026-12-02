"""语言判断：一块文本、一句查询是中文还是英文，以及整库的语言构成。

只依赖 re，不 import 项目里任何模块。所以 knolege（入库侧）和 tool_5（查询侧）
都能安全引用它，也不会出现循环导入；测试它不用拉起 chroma / pymupdf / openai。

为什么需要它：语料是英文、用户用中文提问时两条检索路都会掉分
（融合 MRR 0.585 → 查询机译成英文后 0.655）。但翻译成哪种语言不能拍死，
得先知道库里实际有哪几种语言，见 tool_5.decide_queries。
"""
import re

CJK = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]")

# 汉字占（汉字+字母）超过这个比例就算中文。
CJK_RATIO = 0.3

# 一个块里字母少到这个数以下就不判语言：纯公式页、表格页、图注页只有
# 零星几个字母，按比例硬判会把它们塞进英文，污染语料分布。
# 实测现有 727 块里有 7 块（1.0%）落在这里，都是「We are unsure whether」
# 这种碎句、「# **7. Broader Impacts**」这种纯标题、和整页数字表格。
MIN_UNITS = 20

# 中文疑问句里几乎必出现的虚词/疑问词。短查询里光看字符比例会错：
#   "RWKV 的 token shift 是什么？" 汉字 3 个、字母 15 个，比例 0.17 会被判成英文，
#   但它明明是中文问句。所以短文本先看有没有这些词。
ZH_MARKERS = ("的", "是", "了", "吗", "呢", "什么", "怎么", "多少", "哪",
              "为什么", "如何", "有没有", "是否", "这", "那")


def chunk_language(text, min_units=MIN_UNITS):
    """判断一个块的语言。判不出返回 None。

    入库时每个块调一次，结果写进 chroma 的 metadata["language"]。
    返回 "中文" / "英文" / None。
    """
    t = text or ""
    cjk = len(CJK.findall(t))
    latin = len(LATIN.findall(t))
    if cjk + latin < min_units:
        return None
    if cjk / (cjk + latin) > CJK_RATIO:
        return "中文"
    return "英文"


def query_language(query):
    """判断一句查询的语言。判不出返回 None。

    和 chunk_language 分开是因为输入形态不一样：块是 1500 字的长文本，看比例就够；
    查询只有十几个字，而且常夹着英文术语，比例会被术语稀释。所以查询先看疑问词。
    """
    t = query or ""
    cjk = len(CJK.findall(t))
    latin = len(LATIN.findall(t))
    if cjk == 0:
        if latin >= 2:
            return "英文"
        return None
    if cjk + latin < 2:
        return None
    if cjk >= 2 and any(m in t for m in ZH_MARKERS):
        return "中文"
    if cjk / (cjk + latin) > CJK_RATIO:
        return "中文"
    # 有汉字但比例很低、又没有疑问词：按中文处理更安全。
    # 英文句子里几乎不会出现汉字，出现了就是中英混排的中文。
    if cjk >= 2:
        return "中文"
    return "英文"


def corpus_langs(chunk_langs):
    """按块统计语料的语言构成。

    chunk_langs：{块id: "中文"/"英文"/None}（来自 chroma 的 metadata["language"]）
    返回 (占比字典, 未知块占比)。

    未知占比要单独看：如果一半以上的块都判不出，这个分布就不可信，
    调用方应该退回「只查原语言」，而不是拿着一半数据去决定发几路检索。
    """
    counts = {}
    unknown = 0
    for lang in chunk_langs.values():
        if lang:
            counts[lang] = counts.get(lang, 0) + 1
        else:
            unknown += 1
    total = sum(counts.values()) + unknown
    if not total:
        return {}, 0.0
    known = sum(counts.values())
    dist = {}
    if known:
        for one_lang, count in counts.items():
            dist[one_lang] = count / known
    return dist, unknown / total
