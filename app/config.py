"""运行期配置视图：所有值都来自 app/core/settings.py（也就是 .env）。

━━ 这个文件是什么 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    它不是配置的「来源」，只是配置的「视图」。
    真正声明字段和默认值的地方在 app/core/settings.py；值可以被 .env 覆盖。
    这里把 setting.paths / setting.rag 摊平成模块级变量，让全项目老写法继续可用：

        from app import config
        config.bm25_cache          # 实际等于 setting.paths.bm25_cache

━━ 为什么还要摊平这一层，不直接把 30 多处改成 setting.paths.xxx ━━━━
    1. 30 多处调用要全改，改错一处就是运行时 AttributeError，而且不容易发现——
       只有真的走到那段代码才报错。
    2. 更重要：测试和测评脚本靠「给模块变量重新赋值」来切换库副本，例如
           config.persist_directory = os.path.join(OUT, "chroma_live")
           config.bm25_cache = 临时文件
       这些地方读的是 `config.persist_directory`，所以只要改这个模块变量，
       全部读取点立刻跟着变。
       如果改成 `setting.paths.persist_directory`，值在启动时就固定了，
       这种「跑实验时切库」的手法直接失效——而 测评题集 里十几个脚本全靠它。
    摊平一层，既保住了切换能力，又只有一份真实值。

━━ 改配置该改哪里 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    想改某个路径 / 集合名 → 改 .env（或 settings.py 里的默认值）
    想加一个新的路径项   → settings.py 的 pathsetting 加字段，这里再摊平一行
    不要在这个文件里写死值——写了就等于有了第二份来源，两边会不一致。
"""

from app.core.settings import setting

# ── 路径与存储位置（来自 .env，读不到就用 settings.py 里的默认值）──────
md5_path = setting.paths.md5_path
bm25_cache = setting.paths.bm25_cache
file_path_embedding = setting.paths.file_path_embedding
file_path_summary = setting.paths.file_path_summary
file_path_structured = setting.paths.file_path_structured
sqlite_path = setting.paths.sqlite_path
CACHE_PATH = setting.paths.CACHE_PATH
RESULT_PATH = setting.paths.RESULT_PATH
collections_name = setting.paths.collections_name
persist_directory = setting.paths.persist_directory

# ── 切块尺寸（来自 .env）────────────────────────────────────────────
chunk_size = setting.rag.chunk_size
chunk_overlap = setting.rag.chunk_overlap

# ── 下面是「代码规则」，不是部署配置，所以不进 .env ──────────────────
#
# 分隔符的顺序就是优先级：从上往下依次尝试，切不动才用下一个。
# 英文论文的关键在于 ". " 后面那个空格——不带空格的话，
# "3.5"、"et al." 这类会被当成句子边界，把句子切成两半。
separators = [
    "\n\n",   # 论文段落/小节分隔符，最高优先级
    "\n",
    ". ", "! ", "? ",  # 英文句子结束，注意句号后面带空格，英文标准写法
    "; ",     # 分号分隔并列长句
    ", ",     # 逗号放到后面，迫不得已才切逗号，不切断复合句
    " ",
    "",
]

# 只给 app/agent/agent.py 的 __main__ 自测用；
# 页面和接口的会话 id 都是运行时生成的（pages/app.py 按浏览器会话，接口按请求）。
config_thread = {"configurable": {"thread_id": "1"}}
