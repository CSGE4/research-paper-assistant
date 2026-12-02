"""全项目的配置，唯一来源。

━━ 这个文件负责什么 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    所有「部署时才确定」的值都放这里：密钥、接口地址、文件路径、切块尺寸。
    每个字段都有默认值，`.env` 里写了就覆盖，没写就用默认值。

    谁在用：
        setting.model.*   调模型的地方（app/agent/agent.py、embedding、翻译）
        setting.web.*     /docs 页面的标题和版本（fastapi_web.py）
        setting.paths.*   文件与目录位置（经 app/config.py 摊平后给全项目用）
        setting.rag.*     切块参数

━━ 分层：为什么还有 app/config.py ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    本文件是「声明」——字段长什么样、默认值是什么、从哪个环境变量读。
    app/config.py 是「视图」——把 setting.paths / setting.rag 摊平成
    `config.bm25_cache` 这种模块级变量，让全项目 30 多处老写法继续可用。

    这么分的原因：测试和测评脚本靠 `config.persist_directory = 临时目录`
    来切换到向量库副本。如果那些地方改成 `setting.paths.persist_directory`，
    值就是启动时固定死的，跑实验没法再切换库。摊平一层反而保住了这个能力。

━━ .env 长什么样 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    键 = 值，不要引号、不要 `r"..."`、不要行尾 # 注释。
    下面这样是错的（会把引号和注释一起当成值的一部分）：

        md5_path="./md5.txt"      # 已入库文件的指纹

    正确的是：

        md5_path=./md5.txt

    检查有没有写错：`python -c "from app.core.settings import setting; print(setting.paths)"`
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录：app/core/settings.py 往上三层 = app/core -> app -> 项目
# .env 固定从项目根读，跟「从哪个目录启动」无关——这一点和 路径值 不同，见 pathsetting 的说明。
APP_ROOT = Path(__file__).resolve().parents[2]


class envsetting(BaseSettings):
    """所有配置类的基类：统一指定 .env 的位置和编码。

    extra="ignore"：.env 里有、但本类没声明的键，安静跳过。
    没有它的话，.env 里多写一个键就会报错——加个临时变量都得改代码，太脆。
    """

    model_config = SettingsConfigDict(
        env_file=APP_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


class modelsetting(envsetting):
    """模型与密钥。

    这 5 个都是必填（没有默认值），缺任何一个都会在 import 时就抛异常。
    这是故意的：缺 key 的后果是调模型时才报一个看不懂的 401，
    不如启动就明确告诉你「少了一个配置」。
    """

    deepseek_api_key: str = Field(alias="deepseek_api_key")
    deepseek_base_url: str = Field(alias="deepseek_url")
    # .env 里的键名是阿里云的官方写法 DASHSCOPE_API_KEY，
    # 这里的字段名换成了更清楚的名字，靠 alias 把两者对上。
    a_li_yun_api_key: str = Field(alias="DASHSCOPE_API_KEY")
    qwen_url: str = Field(alias="qwen_url")
    tavily_api_key: str = Field(alias="tavily_api_key")


class fastapisetting(envsetting):
    """只用 /docs 页面显示的元信息，全都有默认值。

    这三项不是密钥，没有「必须由环境提供」的理由。设成必填的后果是
    .env 里少一行，整个 app 就 import 失败——为了一个文档标题起不来不值。
    """

    title: str = Field("文献助手接口", alias="title")
    version: str = Field("0.1.0", alias="version")
    description: str = Field(
        "本地文献库的检索与问答。检索不消耗模型调用，问答会。",
        alias="description",
    )


class pathsetting(envsetting):
    """文件与目录位置。

    ⚠ 这些值都是「相对路径」，相对的是**启动时的工作目录**，不是本文件所在目录。
      所以 streamlit / uvicorn 必须在项目根启动。换个目录启动不会报错，
      但会在别处新建一套空库，看起来像「数据丢了」——这是本项目最容易踩的坑。

    为什么不用绝对路径：仓库要能在别人的机器上跑。写死 D:\\... 就绑死了一台机器。
    """

    md5_path: str = Field("./md5.txt", alias="md5_path")                              # 已入库文件的指纹，防重复上传
    bm25_cache: str = Field("./bm25.pkl", alias="bm25_cache")                         # BM25 分词结果 + 每块的文件/页码
    file_path_embedding: str = Field("./embedding.json", alias="file_path_embedding")  # 页级向量，入库时查重
    file_path_summary: str = Field("./chroma_summary.json", alias="file_path_summary")  # 每篇前 2000 字摘要
    file_path_structured: str = Field("./chroma_structured.json", alias="file_path_structured")  # 整篇结构化结果
    sqlite_path: str = Field("./sqlite.db", alias="sqlite_path")                      # 会话记忆（按 thread_id）
    CACHE_PATH: str = Field("./translate_cache.json", alias="CACHE_PATH")             # 翻译缓存
    RESULT_PATH: str = Field("./translate.json", alias="RESULT_PATH")                 # 整篇翻译结果
    collections_name: str = Field("knolege", alias="collections_name")                # Chroma 的 collection 名
    persist_directory: str = Field("./chroma", alias="persist_directory")             # 向量库目录


class ragsetting(envsetting):
    """切块参数。

    单块上限 1500 字符，相邻块重叠 150 字符。
    重叠是为了让被切断的跨块语义在两侧各留一段，Top-10 同时召回时能拼回来。

    注意：切分的分隔符顺序没有放进来，留在 app/config.py 里——
    那是一条有优先级和理由的解析规则（见那里的注释），不是「部署时想改就改」的开关。
    放进 .env 就得写成 JSON 数组，反而更难改对。
    """

    chunk_size: int = Field(1500, alias="chunk_size")
    chunk_overlap: int = Field(150, alias="chunk_overlap")


class settings(envsetting):
    """对外的唯一入口，按用途分成四组。

    用法：from app.core.settings import setting
          setting.model.qwen_url
          setting.paths.persist_directory
          setting.rag.chunk_size

    注意这里是用 `paths` 这个名字引用 pathsetting，不是 `pathsetting: pathsetting`——
    字段名和类型名同名时 pydantic 2.13 会直接报
    "field name clashing with a type annotation"，整个项目起不来。
    """

    model: modelsetting = Field(default_factory=modelsetting)
    web: fastapisetting = Field(default_factory=fastapisetting)
    paths: pathsetting = Field(default_factory=pathsetting)
    rag: ragsetting = Field(default_factory=ragsetting)


# 模块级单例：整个进程只读一次 .env
setting = settings()
