"""语言判断 + 查询路数决策的表驱动自测。

不联网、不读库、不花钱，一秒跑完。跑法（项目根目录下）：
    python tests\\test_lang.py

覆盖的范围：lang.chunk_language / lang.query_language / lang.corpus_langs、
tool_5.decide_queries / tool_5.plan_queries。
翻译全部用假函数替换，所以这里一次 API 都不会调。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import lang
import tool_5
from lang import chunk_language, corpus_langs, query_language
from tool_5 import decide_queries, plan_queries


def fake_translate(q, language, timeout=None):
    """假翻译：返回一个能看出「翻给了哪种语言」的串，不联网。"""
    return "[%s]%s" % (language, q)


def run():
    passed = 0

    # ---------- 1. 块语言 ----------
    chunk_cases = [
        ("中文正文块", "这是中文的正文内容，用来测试语言判断。" * 10, "中文"),
        ("英文正文块", "This is English body text used for testing. " * 10, "英文"),
        ("纯公式页", "L = (C/N)^alpha, N=1e9", None),
        ("纯数字表格", "43.2 55.3 53.0 85.4 16.4 83.5 86.4", None),
        ("空块", "", None),
        ("None 输入", None, None),
    ]
    for tag, text, want in chunk_cases:
        got = chunk_language(text)
        assert got == want, "块语言[%s] 期望 %r 得到 %r" % (tag, want, got)
        print("  块语言   %-10s → %r" % (tag, got))
        passed += 1

    # ---------- 2. 查询语言 ----------
    # 这一批是最容易判错的：中文问句里夹着英文术语
    query_cases = [
        ("CLIP 有多少参数？", "中文"),
        ("RWKV 的 token shift 是什么？", "中文"),          # 汉字只占 17%
        ("Transformer 训练用了多少块 GPU？", "中文"),
        ("L(N,D) 的表达式", "中文"),
        ("FlashAttention 的反向传播为什么用重计算？", "中文"),
        ("How many GPUs were used to train the Transformer?", "英文"),
        ("What is LoRA's rank r?", "英文"),
        ("", None),
        ("?!", None),
    ]
    for q, want in query_cases:
        got = query_language(q)
        assert got == want, "查询语言[%r] 期望 %r 得到 %r" % (q, want, got)
        print("  查询语言 %-44s → %r" % (q[:42], got))
        passed += 1

    # ---------- 3. 语料分布 ----------
    dist, unknown = corpus_langs({"a": "英文", "b": "英文", "c": "中文", "d": None})
    assert abs(dist["英文"] - 2 / 3) < 1e-9, dist
    assert abs(dist["中文"] - 1 / 3) < 1e-9, dist
    assert abs(unknown - 0.25) < 1e-9, unknown
    print("  语料分布 {英2 中1 未知1} → %s 未知 %.2f" % (dist, unknown))
    passed += 1

    empty_dist, empty_unknown = corpus_langs({})
    assert empty_dist == {} and empty_unknown == 0.0
    print("  语料分布 空表 → %r %r" % (empty_dist, empty_unknown))
    passed += 1

    # ---------- 4. 决策：发几路 ----------
    Q_CN = "Transformer 训练用了多少块 GPU？"
    plan_cases = [
        # (说明, 查询, 块语言表, 期望路数)
        ("全英文语料 + 中文问", Q_CN, {"a": "英文", "b": "英文"}, 1),
        ("全中文语料 + 中文问", Q_CN, {"a": "中文", "b": "中文"}, 1),
        ("英9中1 + 中文问", Q_CN,
         {"a": "英文", "b": "英文", "c": "英文", "d": "中文"}, 2),
        ("英95中5 + 中文问", Q_CN,
         dict([("e%d" % i, "英文") for i in range(19)] + [("z", "中文")]), 1),
        ("判不出的块占多数", Q_CN,
         {"a": None, "b": None, "c": None, "d": "英文"}, 1),
        ("英文问 + 全英文语料", "How many GPUs were used?",
         {"a": "英文", "b": "英文"}, 1),
        ("空表", Q_CN, {}, 1),
    ]
    for tag, q, table, want_n in plan_cases:
        got = plan_queries(q, table, translate=fake_translate)
        assert len(got) == want_n, \
            "%s 期望 %d 路，得到 %d 路：%s" % (tag, want_n, len(got), got)
        detail = " / ".join("%s:%s" % (l or "原", t[:20]) for l, t in got)
        print("  决策   %-20s → %d 路  %s" % (tag, len(got), detail))
        passed += 1

    # ---------- 5. 同语言不翻（关键行为） ----------
    called = []

    def spy(q, language, timeout=None):
        called.append(language)
        return "should not be called"

    # 全中文语料 + 中文问：一路，且必须是原文，绝不能调翻译
    got = plan_queries(Q_CN, {"a": "中文", "b": "中文"}, translate=spy)
    assert len(got) == 1, got
    assert got[0][1] == Q_CN, got
    assert not called, "同语言不该调翻译，实际调了：%s" % called
    print("  决策   全中文语料 + 中文问 → 原文，未调翻译 ✓")
    passed += 1

    # 全英文语料 + 英文问：一路，也必须是原文
    got = plan_queries("How many GPUs?", {"a": "英文"}, translate=spy)
    assert len(got) == 1 and got[0][1] == "How many GPUs?", got
    assert not called, "同语言不该调翻译，实际调了：%s" % called
    print("  决策   全英文语料 + 英文问 → 原文，未调翻译 ✓")
    passed += 1

    # 全英文语料 + 中文问：必须调一次翻译，且翻成英文
    called.clear()
    got = plan_queries(Q_CN, {"a": "英文"}, translate=spy)
    assert called == ["英文"], "期望翻成英文一次，实际：%s" % called
    print("  决策   全英文语料 + 中文问 → 调翻译 1 次，目标 英文 ✓")
    passed += 1

    # 英9中1 + 中文问：中文那路用原文，英文那路翻译
    called.clear()
    got = plan_queries(Q_CN, {"a": "英文", "b": "英文", "c": "英文", "d": "中文"},
                       translate=fake_translate)
    assert len(got) == 2, got
    by_lang = dict(got)
    assert by_lang["中文"] == Q_CN, "中文那路应该用原文：%s" % by_lang
    assert by_lang["英文"].startswith("[英文]"), "英文那路应该被翻译：%s" % by_lang
    print("  决策   英9中1 + 中文问 → 中文用原文 / 英文用译文 ✓")
    passed += 1

    # ---------- 6. 阈值可调 ----------
    table = dict([("e%d" % i, "英文") for i in range(18)] + [("z1", "中文"), ("z2", "中文")])
    two = plan_queries(Q_CN, table, threshold=0.05, translate=fake_translate)
    one = plan_queries(Q_CN, table, threshold=0.20, translate=fake_translate)
    assert len(two) == 2, "阈值 0.05 时中文 10%% 应达标：%s" % two
    assert len(one) == 1, "阈值 0.20 时中文 10%% 不应达标：%s" % one
    print("  阈值   中文占 10%% → 阈值0.05 两路 / 阈值0.20 一路 ✓")
    passed += 1

    # ---------- 7. 最多几路（第三语言按占比砍掉） ----------
    table3 = {"a": "英文", "b": "英文", "c": "中文", "d": "日文"}
    got = decide_queries(Q_CN, {"英文": 0.4, "中文": 0.3, "日文": 0.3},
                         max_langs=2, translate=fake_translate)
    assert len(got) == 2, "最多 2 路，实际 %d：%s" % (len(got), got)
    print("  上限   三种语言 → 只发前 2 路  %s" % ([l for l, _ in got],))
    passed += 1

    print("\n全部通过（%d 项）" % passed)


if __name__ == "__main__":
    run()
