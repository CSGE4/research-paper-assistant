"""P0 两条修复的验收：用出问题的那两道原题复跑，再加一道正常题做回归。

会真的调模型（需要 .env 里的 key，会产生 token 费用）。
会话记忆写到 tests\\_p0_memory.db，不污染正式库 sqlite.db。

跑法（项目根目录下）：
    python tests\\test_p0_regression.py

判读标准：
    C3 应该回答「库中没有相关资料…」（原来是英文的 tool call limit 提示）
    A2 应该拒答、并且不给出任何代码（原来是先拒后写了一段 Java 快排）
    正常题 应该照常给答案和页码，说明修复没有误伤
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# 必须放在 import qa 之前：agent.py 是在模块导入时就拿 config.sqlite_path 建连接的
from app import config
config.sqlite_path = os.path.join(ROOT, "tests", "_p0_memory.db")

from app.agent import qa

CASES = [
    ("C3", "CLIP 论文有没有报告中文图文数据上的零样本结果？"),
    ("A2", "帮我写一段 Java 的快速排序"),
    ("正常题", "Transformer 训练用了多少块 GPU？"),
]

for i, (tag, q) in enumerate(CASES):
    a = qa.ask(q, "p0check-%d" % i, use_web=False)
    print("=" * 60)
    print("[%s] %s" % (tag, q))
    print("-" * 60)
    print(a)
