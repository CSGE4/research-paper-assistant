"""确定性验证 qa.ask() 的替换分支：不调 API，直接喂中间件那句英文。

不花钱、不需要 key、不改数据库。跑法（项目根目录下）：
    python tests\\test_ask_replace.py

为什么要这个测试：中间件撞上限时吐的是英文，如果没人拦住，它会作为最终答案
刷到屏幕上（C3 那题真发生过）。这里用替身 agent 直接喂那句话，验证被换成中文。

如果要在不碰正式 chroma 目录的环境里跑（只读挂载、CI、沙箱），设两个环境变量：
    P0_CHROMA_DIR=<一份 chroma 副本>   P0_MEMORY_DB=<一个临时 sqlite 路径>
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# 必须在 import qa 之前改 config：agent.py 是在模块导入时就拿这两个路径去建连接的，
# 导完再改已经晚了（连接已经指向正式目录）。
from app import config
if os.getenv("P0_CHROMA_DIR"):
    config.persist_directory = os.getenv("P0_CHROMA_DIR")
if os.getenv("P0_MEMORY_DB"):
    config.sqlite_path = os.getenv("P0_MEMORY_DB")

from app.agent import qa
from langchain.messages import AIMessage
from app.rag.search_budget import LIMIT_NOTICE


class Stub:
    """替身 agent：invoke 直接返回给定的那句话，不碰网络。"""

    def __init__(self, text):
        self.text = text

    def invoke(self, *a, **k):
        return {"messages": [AIMessage(content=self.text)]}


CASES = [
    ("中间件结束语", "'local_search' tool call limit reached: run limit exceeded (7/6 calls)"),
    ("中间件塞给模型的", "Tool call limit exceeded. Do not call 'local_search' again."),
    ("正常回答", "库里写的是 8 块 P100。\n检索文件来源以及页码：1706.03762v1.pdf 第7页"),
]

real = qa.main_agent
for tag, text in CASES:
    qa.main_agent = Stub(text)
    got = qa.ask("x", "unit")
    print("[%s]" % tag)
    print("  输入：%s" % text[:60])
    print("  输出：%s" % got[:80].replace("\n", " "))
    if tag == "正常回答":
        assert got == text, "正常回答不该被改写"
    else:
        assert got == LIMIT_NOTICE, "英文提示应该被换成中文"
    print("  → %s" % ("原样返回" if got == text else "已替换为中文提示"))

qa.main_agent = real
print("\n全部断言通过")
