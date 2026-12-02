"""查询侧的语言处理：把查询翻译成语料的语言，以及决定「这一问要发几路检索」。

语言判断本身在 lang.py，这里只使用它的结论。

为什么目标语言不写死成英文：现在库里 6 篇全是英文（比赛给的文献就是英文），
但那只是当前的构成，正常的库一定是混语言的。写死英文的话，
以后再传中文论文，中文查询反而永远搜不到中文文档。
所以翻成哪种语言由 decide_queries 按实际语料构成决定。
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

from app.rag.lang import corpus_langs, query_language
from app.agent.promot import query_translate_prompt

load_dotenv()

MODEL_ID = "qwen3.8-flash"

# 实测翻译一句话 0.5~1.1 秒。给 15 秒已经够翻几十句。
# 重试必须是 0：和 agent.py 同一个理由——原来的 2 次会把一次卡住放大成
# 45×3=135 秒，而这个调用挂在问答链路上，卡住就是整个问答卡住。
TRANSLATE_TIMEOUT = 15

# 语料里某语言占比达到这个值，才为它单独发一路检索。
# 10% 这个数字是为小语料定的：6 篇里混进 1 篇别种语言的论文 = 16.7%，
# 越过 10% 就会被查；设成 20% 就会静默丢掉它，而且你无从察觉。
DEFAULT_THRESHOLD = 0.10

# 最多几种语言。每多一路，延迟线性增长（实测单路检索约 0.5 秒）；
# 出现第 3 种语言时按占比砍掉，这是明确的取舍，不是遗漏。
DEFAULT_MAX_LANGS = 2

# 判不出语言的块超过这个比例，语料分布就不可信，退回「只查原语言」。
DEFAULT_MAX_UNKNOWN = 0.5


def query_translate(query, language="英文"):
    """把查询翻译成指定语言。失败或结果可疑时返回原文。

    翻译是可选增强，不该有让整个问答挂掉的权力：翻不出来就用原问题继续查，
    比抛异常好，也比返回空串好（空串拿去检索等于白扔一次检索额度）。

    非流式：一句话的翻译用不上流式，而且流式下中途断了会拿到半句译文，
    半句英文去检索比不翻译更差。
    """
    if not query or not query.strip():
        return query
    # 同语言不翻：省一次调用，也挡掉「中文库 + 中文问」这种把中文翻成英文的荒谬情况
    if query_language(query) == language:
        return query

    prompt = query_translate_prompt.format(lang=language)
    client=OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("qwen_url"),
        timeout=15,
        max_retries=0,
    )
    try:
        resp = client.chat.completions.create(
            model=MODEL_ID,
            messages=[{"role": "system", "content": prompt},
                      {"role": "user", "content": query}],
            extra_body={"enable_thinking": False},
            timeout=15,
        )
        out = (resp.choices[0].message.content or "").strip()
    except Exception:
        # 网络、超时、限额……任何失败都退回原文，不往上抛
        return query

    out = out.strip().strip('"').strip("'").strip()
    # 可疑结果退回原文：空的，或者比原文长出三倍（模型开始解释自己了）
    if not out or len(out) > max(30, len(query) * 3):
        return query
    return out


def decide_queries(query, dist, threshold=DEFAULT_THRESHOLD,
                   max_langs=DEFAULT_MAX_LANGS, translate=None):
    """决定这次检索要发几个查询、分别是什么语言。

    dist：{语言: 占比}，来自 lang.corpus_langs
    translate：翻译函数，默认 query_translate；单测时换成不联网的假函数

    返回 [(语言 或 None, 查询文本), ...]，长度 1 或 2。

    规则只有一条：对语料里每一种「占比够分量」的语言，生成一个该语言的查询版本。
    同语言就用原文（等于不翻译），不同语言才调翻译。所以「不翻译」不是特殊分支，
    而是语言恰好相同的自然结果。
    """
    if translate is None:
        translate = query_translate
    q_lang = query_language(query)
    if q_lang is None:
        return [(None, query)]

    targets = [l for l, s in sorted(dist.items(), key=lambda kv: -kv[1])
               if s >= threshold][:max_langs]
    if not targets:
        return [(None, query)]

    out = []
    for lang in targets:
        if lang == q_lang:
            # 同语言：直接用原文，不调用翻译
            text = query
        else:
            text = translate(query, lang)
        out.append((lang, text))
    return out


def plan_queries(query, chunk_langs, threshold=DEFAULT_THRESHOLD,
                 max_langs=DEFAULT_MAX_LANGS, max_unknown=DEFAULT_MAX_UNKNOWN,
                 translate=None):
    """检索入口：从块语言表一路算到要发哪几路查询。

    local_search 只需要调这一个函数，不用关心中间两步。
    chunk_langs 就是 {块id: language} 那张表（来自 knolege.chunk_lang_table）。
    """
    dist, unknown = corpus_langs(chunk_langs)
    if not dist or unknown > max_unknown:
        # 分布不可信，别冒险：只查原语言
        return [(None, query)]
    return decide_queries(query, dist, threshold, max_langs, translate)
if __name__=="__main__":
    a=query_translate("BLEU 分数是多少？")
    print(a)