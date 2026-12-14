"""回归测试：BM25 索引必须是全进程共享的一份。

背景（这个 bug 是真的发生过）：
    项目里同时有两个 Knolege——
        vctor.py:15   global_knowledge = Knolege()          检索用
        web.py:265    session_state["service"] = Knolege()  上传/删除用
    索引放实例属性时，上传更新的是自己那份，检索那份永远是旧的，
    而且不报错、不崩，只是新论文在重启前搜不到。
    实测：上传侧块数 728、用新词查 BM25 得分 10.843；
          检索侧块数 727、得分 0.000；重启后才恢复。

怎么测：
    用 object.__new__ 造一个不跑 __init__ 的实例——__init__ 会连 chroma、
    建 embedding 客户端，这里用不上。load_cache / build_bm25 只碰类属性和
    config.bm25_cache，所以这样测就是测真实代码路径。
    跑之前把 config.bm25_cache 指到临时目录，绝不覆盖项目里的 bm25.pkl。

覆盖不到的地方：delete_file 里的过滤逻辑没有单独抽成方法，要完整跑需要 chroma，
所以这里不测删除。那一段的正确性靠"两份列表一起过滤"的代码注释保证。

跑法（项目根目录下）：
    python tests\\test_bm25_shared.py
"""
import datetime
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from app import config

# 必须在 import knolege 之前改掉：Knolege.load_cache 会按这个路径读写。
# 指向临时目录，测试里所有落盘都不会碰项目的 bm25.pkl。
_TMPDIR = tempfile.mkdtemp(prefix="bm25_shared_test_")
config.bm25_cache = os.path.join(_TMPDIR, "bm25_test.pkl")

import jieba
from app.rag.knolege import (
    Knolege,
    is_expired,
    metadata_with_defaults,
    normalize_expiry,
    normalize_permission,
)


def test_metadata_helpers():
    """期限与权限字段的归一化、旧数据兜底、过期判断（不落盘、不联网）。"""
    today = datetime.date.today()
    # 默认 7 天：None 归一到基准日 + 7 天，未传基准日时才用今天
    assert normalize_expiry(None) == (today + datetime.timedelta(days=7)).isoformat()
    base = datetime.date(2026, 1, 2)
    assert normalize_expiry(None, base) == "2026-01-09"
    # 指定日期 / datetime / date 都归一到 ISO
    assert normalize_expiry("2026-12-31") == "2026-12-31"
    assert normalize_expiry(datetime.date(2026, 12, 31)) == "2026-12-31"
    assert normalize_expiry(datetime.datetime(2026, 12, 31, 8, 30)) == "2026-12-31"
    # 永久保持不变
    assert normalize_expiry("永久") == "永久"
    # 权限归一与非法值拒绝
    assert normalize_permission("member") == "member"
    try:
        normalize_permission("admin")
        raise AssertionError("非法权限未拒绝")
    except ValueError:
        pass

    # 旧数据兜底：缺少 time 时按 create_time 后 7 天计算
    created = today - datetime.timedelta(days=1)
    old = metadata_with_defaults({"source": "x.pdf", "create_time": created.isoformat()})
    assert old["permission"] == "public"
    assert old["time"] == (created + datetime.timedelta(days=7)).isoformat()
    # 旧数据缺少或损坏 create_time 时逻辑过期，禁止按今天滚动续期
    empty = metadata_with_defaults({})
    assert empty["permission"] == "public"
    assert empty["time"] == "1970-01-01"
    assert is_expired(empty) is True
    broken = metadata_with_defaults({"source": "bad.pdf", "create_time": "not-a-date"})
    assert broken["time"] == "1970-01-01"
    assert is_expired(broken) is True

    # 过期判断：昨天过期 / 今天仍可用 / 明天可用 / 永久不过期
    assert is_expired({"time": (today - datetime.timedelta(days=1)).isoformat()}) is True
    assert is_expired({"time": today.isoformat()}) is False
    assert is_expired({"time": (today + datetime.timedelta(days=1)).isoformat()}) is False
    assert is_expired({"time": "永久"}) is False
    print("8. 元数据归一化 / 旧数据兜底 / 过期判断 ✓")
    return 1


def reset():
    """把共享状态恢复到"刚启动"，用来模拟重启 / 保证每个用例从空库开始。"""
    Knolege.bm25 = None
    Knolege.bm25_corpus = []
    Knolege.bm25_chunk_source = []
    Knolege._bm25_ready = False


def new_instance():
    """不跑 __init__ 的实例：只测 load_cache / build_bm25 这条路径。"""
    return object.__new__(Knolege)


def run():
    passed = 0
    passed += test_metadata_helpers()
    reset()

    # 1. 冷启动：没有 pkl，索引为空，不报错
    a = new_instance()
    b = new_instance()          # 模拟 web.py 那个上传实例
    a.load_cache()
    b.load_cache()
    assert a.bm25 is None, a.bm25
    assert len(b.bm25_corpus) == 0
    print("1. 冷启动：索引为空，不报错 ✓")
    passed += 1

    # 2. 核心回归：一个实例入库，另一个实例立刻看到
    a.build_bm25(["Transformer 训练用了 8 块 P100 GPU。"], "t.pdf", [7])
    assert len(a.bm25_corpus) == 1, len(a.bm25_corpus)
    assert len(b.bm25_corpus) == 1, \
        "另一个实例应该立刻看到，实际 %d（说明又变回各存一份了）" % len(b.bm25_corpus)
    print("2. a 入库后 b 立刻看到，块数 %d ✓" % len(b.bm25_corpus))
    passed += 1

    # 3. 两个实例拿到的是同一个索引对象，不是各自重建的
    assert a.bm25 is b.bm25, "不是同一个 BM25Okapi 对象"
    print("3. 两个实例共用同一个 BM25Okapi 对象 ✓")
    passed += 1

    # 4. 用新词真的能查出来（不只是列表长度变了）
    #    语料至少 3 篇才有区分度：rank_bm25 的 idf = log(N-freq+0.5)-log(freq+0.5)，
    #    N=1 是负数、N=2 且 freq=1 时正好等于 0，都测不出高低。
    b.build_bm25(["RWKV 的时间衰减是一个衰减系数。"], "s.pdf", [2])
    b.build_bm25(["FlashAttention 用分块减少显存读写。"], "u.pdf", [4])
    s = b.bm25.get_scores(jieba.lcut("P100"))
    assert s[0] > s[1] and s[0] > s[2], "含 P100 的块应排最高，实际 %r" % (list(s),)
    print("4. 用新词 P100 查：含它的块 %.3f > 其余 %.3f / %.3f ✓" % (s[0], s[1], s[2]))
    passed += 1

    # 5. 再建实例复用同一份索引，不重读 pkl、不重建
    c = new_instance()
    c.load_cache()
    assert c.bm25 is a.bm25
    print("5. 新建实例复用同一份索引，没有重建 ✓")
    passed += 1

    # 6. 重启：新进程的新实例从 pkl 读回来，来源和页码都对
    reset()
    d = new_instance()
    d.load_cache()
    assert len(d.bm25_corpus) == 3, "重启后应读到 3 块，实际 %d" % len(d.bm25_corpus)
    sources = [m["source"] for m in d.bm25_chunk_source]
    assert sources == ["t.pdf", "s.pdf", "u.pdf"], sources
    assert d.bm25_chunk_source[0]["page_number"] == 7, d.bm25_chunk_source[0]
    print("6. 重启后从 pkl 读回 3 块，来源 %s、页码 %s ✓"
          % (sources, [m["page_number"] for m in d.bm25_chunk_source]))
    passed += 1

    # 7. 入库后检索侧实例能直接拿到（模拟真实调用顺序）
    e = new_instance()
    e.load_cache()
    a.build_bm25(["LoRA 的 A 矩阵用随机高斯初始化。"], "l.pdf", [5])
    assert len(e.bm25_corpus) == 4, "检索实例应该看到 4 块，实际 %d" % len(e.bm25_corpus)
    print("7. 入库后检索侧实例块数变成 %d ✓" % len(e.bm25_corpus))
    passed += 1

    # 9. build_bm25 写入 time 与 permission（默认 7 天 + public）
    reset()
    f = new_instance()
    f.load_cache()
    f.build_bm25(["新增字段测试块。"], "m.pdf", [1])
    meta = f.bm25_chunk_source[0]
    assert meta["permission"] == "public", meta
    assert meta["time"] == normalize_expiry(None), meta
    # 显式传入指定期限与权限也写入
    g = new_instance()
    g.load_cache()
    g.build_bm25(["指定期限测试块。"], "n.pdf", [1], time="2027-01-01", permission="internal")
    meta2 = g.bm25_chunk_source[-1]
    assert meta2["time"] == "2027-01-01", meta2
    assert meta2["permission"] == "internal", meta2
    print("9. build_bm25 写入 time 与 permission ✓")
    passed += 1

    print("\n全部通过（%d 项）" % passed)
    print("临时目录：%s" % _TMPDIR)


if __name__ == "__main__":
    run()
