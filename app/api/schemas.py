"""HTTP 接口的数据契约（schema）。

这个文件只干一件事：定义「客户端发来的请求体，长什么样算合法」。

为什么从路由文件里拆出来：
    路由文件读起来应该像一串接口清单，而模型是「数据契约」——它的改动频率、
    改动理由、review 的人都不一样。混在一起时，改一个 min_length 要翻进几百行路由里找。

这个文件里的三个类：
    RequestBase    基类，放两个请求共用的约束（去空格、不许空、不许乱塞字段）
    SearchRequest  POST /search 的请求体
    ChatRequest    POST /chat 和 POST /chat/stream 共用的请求体

为什么约束要写在基类里：
    现在两个请求体都要求「必填、非空字符串」。这条约束不抽出来，同一句话要写两遍；
    将来加第三个接口还会写第三遍，然后某一处忘了写，就变成线上能传空串。
    `RequestBase` 把这条统一掉，子类只声明「我有哪些字段、分别是什么意思」。
"""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class RequestBase(BaseModel):
    """所有请求模型的基类，统一三条约束，子类不用重复。

    ── 约束 1：字符串先去掉首尾空格 ──────────────────────────────────
    `str_strip_whitespace=True` 让 "  LoRA  " 和 "LoRA" 变成同一个东西。
    没有它的话，用户在输入框末尾多敲一个空格，检索库里就会多一个 "LoRA " 这种查不到的词。
    注意它只作用于字符串字段，数字和布尔不受影响。

    ── 约束 2：去掉空格后不能是空串 ──────────────────────────────────
    分两层，缺一不可：
      a) 子类字段上的 `Field(min_length=1)` —— 会写进 OpenAPI，`/docs` 页面上
         能直接看到 "至少 1 个字符"，请求不合格时返回结构化的 422。
      b) 这里的 `_not_blank` —— 兜底。将来有人加了字符串字段却忘了写 min_length，
         也不会漏。它只对「空串」报警，不处理别的格式问题。

    为什么光靠 min_length 不够：`"   "` 的长度是 3，min_length=1 拦不住它。
    但配上 str_strip_whitespace 之后，空格先被剥掉变成 ""，长度 0，这才被 min_length 拦住。
    所以「纯空格」这条是通过 a + b 配合才生效的（见文件末尾的校验顺序说明）。

    ── 约束 3：拒绝未声明的字段 ──────────────────────────────────────
    `extra="forbid"`：请求体里出现模型没声明的字段，直接 422，而不是静默丢掉。
    为什么值得这么严：字段名拼错是最常见的调用错误（把 `k` 写成 `K`、把 `question`
    写成 `query`）。宽松模式下它会被当作「没传这个字段」，于是你用默认值跑，
    结果看着怪却查不出原因——这种 bug 平均要花半天。严格模式下它当次就报错，
    而且错误信息会直接指出是哪个字段。

    三条约束都写在 `model_config` 上，子类自动继承，不需要重复声明。
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,  # 约束 1：剥首尾空格
        extra="forbid",             # 约束 3：拒绝未声明字段
    )

    @field_validator("*")
    @classmethod
    def _not_blank(cls, value, info):
        """约束 2 的兜底：任何字符串字段都不允许是空串。

        `@field_validator("*")` 的意思是「对每一个字段都跑一遍」。进来的 `value`
        此时已经通过类型转换、并且被 str_strip_whitespace 剥过空格了，
        所以这里只需要判「是不是空串」。
        `info.field_name` 是出问题的字段名，带进错误信息里，不用猜是哪个字段错了。

        `isinstance(value, str)` 这个判断是必要的：这个校验器对所有字段都跑，
        而 `k` 是整数、`use_web` 是布尔、`thread_id` 还可能是 None，
        它们不是字符串就原样放行。
        """
        if isinstance(value, str) and not value:
            raise ValueError("%s 不能为空" % info.field_name)
        return value

class IntentResult(BaseModel):
    """意图识别的唯一返回格式，禁止模型额外夹带答案等字段。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    intent: Literal["chat", "retrieval"] = Field(
        description="chat=普通闲聊；retrieval=需要检索或处理文献/事实的问题"
    )
    # 注意：confidence 当前是模型「自报」的数字，不是程序计算出来的概率，
    # 因此并不可信，也【没有被任何路由逻辑使用】——routing 只看 intent。
    # 这里保留它仅是占位，用于日志/调试展示。后续若要做低置信度兜底或 FAQ 匹配，
    # 应改用 logprobs 或多次采样投票来真正算出概率，再决定是否依据它分流。
    confidence: float = Field(ge=0.0, le=1.0, description="判断置信度，范围 0 到 1")
    reason: str = Field(min_length=1, max_length=120, description="简短分类依据")

    @property
    def needs_retrieval(self) -> bool:
        """给后续路由使用的统一判断入口。"""
        return self.intent == "retrieval"

class SearchRequest(RequestBase):
    """POST /search 的请求体：只做检索，不生成回答。"""

    query: str = Field(
        ...,
        min_length=1,
        description="要查的问题或关键词。首尾空格会被自动去掉",
    )
    k: int = Field(
        10,
        ge=1,
        le=50,
        description=(
            "返回多少条，默认 10。"
            "上限设 50 是因为融合前两路各取 Top-k，k 太大时 BM25 那路会明显变慢"
        ),
    )
    user_level: Literal["public", "member", "internal"] = Field(
        "member",
        description=(
            "提问者的访问权限：public 公用 / member 会员 / internal 内部，默认 member（第二档）。"
            "只返回权限不高于该等级的未过期文块"
        ),
    )


class UploadRequest(RequestBase):
    """POST /upload 的请求体：上传一份 PDF 并入库。

    文件内容走 base64 字符串而不是 multipart：
    一是业务层 Knolege.upload_str_pdf 本来就收 base64，
    二是 multipart 需要额外装 python-multipart，这里不新增依赖。
    """

    filename: str = Field(..., min_length=1, description="PDF 文件名，只取最后一段，必须以 .pdf 结尾")
    content: str = Field(..., min_length=1, description="PDF 文件的 base64 编码（不含 data: 前缀也可）")
    permission: Literal["public", "member", "internal"] = Field(
        "member", description="文档权限：public 公用 / member 会员 / internal 内部，默认 member（第二档）"
    )
    time: str | None = Field(
        None,
        description="过期时间：YYYY-MM-DD 或字符串「永久」；不传则按今天起默认保留 7 天",
    )
    session_id: str | None = Field(
        None,
        description=(
            "会话 id，用于把幂等账本按会话隔离。"
            "不传时落到服务端默认会话；响应会回传实际使用的 session_id"
        ),
    )


class UploadConfirmRequest(RequestBase):
    """POST /upload/confirm 的请求体：对挂起的相似文档任务做决定。"""

    upload_id: str = Field(..., min_length=1, description="POST /upload 返回的待确认任务 id")
    action: Literal["overwrite", "keep_both", "cancel"] = Field(
        ..., description="overwrite 覆盖旧文档 / keep_both 两篇都保留 / cancel 取消本次上传"
    )
    session_id: str | None = Field(
        None,
        description=(
            "会话 id，必须与 POST /upload 返回的 session_id 一致；"
            "不传时落到服务端默认会话，脚本调用通常不需要传"
        ),
    )


class ChatRequest(RequestBase):
    """POST /chat 和 POST /chat/stream 共用的请求体：跑一整轮问答。

    两个接口用同一个模型，是为了让「同步」和「流式」的入参完全一致——
    客户端想从同步切到流式，只改 URL，不改请求体。
    """

    question: str = Field(
        ...,
        min_length=1,
        description="这一轮问的话。首尾空格会被自动去掉",
    )

    # ── thread_id 到底是什么 ──────────────────────────────────────────
    #
    # 一句话：它是「这段对话记忆的抽屉编号」。
    #
    # 具体机制：
    #   app/agent/agent.py 里造 agent 时挂了一个 SqliteSaver（LangGraph 的检查点
    #   存储器），它把每一轮对话的完整状态写进 sqlite.db。库里有两张表：
    #       checkpoints  75 行   每一步的完整状态快照
    #       writes      107 行   待写入/已写入的中间结果
    #   两张表都有 thread_id 这一列，读的时候就是「按 thread_id 把这个抽屉里的记录
    #   全捞出来」。所以同一个 id = 接上之前那段对话，换一个 id = 完全失忆重来。
    #
    # 现在库里实际有 5 个会话，最多的那个有 25 条记录——那就是一段聊了很多轮的对话。
    #
    # 怎么用（这是客户端最容易搞错的地方）：
    #   第一次请求：不传 thread_id。
    #      → 服务端 `_new_thread_id()` 生成一个 8 位 id（如 "a3f9c1d2"），
    #        在响应里返回（/chat 的 JSON、或 /chat/stream 的 start 事件）。
    #   第二次请求：必须把那个 id 原样传回来。
    #      → 不传的话服务端会当你是个新用户，再生成一个新 id，
    #        于是模型完全不知道上一轮聊了什么。表现是「它怎么不记得我刚才说的话」。
    #
    # 反例（最常见的误用）：
    #   第一轮问「Transformer 是哪一年提出的？」→ 返回 thread_id = "a3f9c1d2"
    #   第二轮问「它的作者是谁？」但没带 "a3f9c1d2" → 模型不知道「它」指什么，
    #   只能瞎猜或者反过来问你。这不是模型笨，是记忆没接上。
    #
    # 几个容易误解的点：
    #   · 它不是你随便填的字符串就行吗？——是，随便填。pages/app.py 用的是
    #     `str(uuid.uuid4())[:8]`，qa.py 的冒烟测试用的是字面量 "smoke-test"，
    #     两种都能用。它就是个分区键，没有格式要求。
    #   · 它是身份认证吗？——不是。谁拿到这个 id 都能读那段记忆，没有权限校验。
    #     所以别把不该给别人的内容靠它来隔离。
    #   · 换 id 会删掉旧记忆吗？——不会。旧记录还躺在 sqlite.db 里，
    #     只是不再被读到。想彻底清掉得手动删表或删文件。
    #   · 为什么是 8 位？——32 位十六进制里取前 8 位，约 43 亿种，
    #     对单人使用的库完全够，而且日志和截图里看着短。碰撞会导致两段对话串味，
    #     概率极低但不为零——真要严谨就传完整的 uuid4。
    #
    thread_id: str | None = Field(
        None,
        description=(
            "会话 id（这段对话的抽屉编号）。"
            "不传就新开一个，并在响应里返回；"
            "下一轮必须把它原样带回来，模型才记得上一轮说了什么。"
            "换了它就等于换一段新记忆，旧记忆不会被删除。"
        ),
    )

    use_web: bool = Field(
        False,
        description=(
            "是否允许联网搜索，默认只查本地库。"
            "打开后遇到本地查不到的问题会去调 Tavily，需要 .env 里配 TAVILY_API_KEY"
        ),
    )

    user_level: Literal["public", "member", "internal"] = Field(
        "member",
        description=(
            "提问者的访问权限：public 公用 / member 会员 / internal 内部，默认 member（第二档）。"
            "检索只召回权限不高于该等级的未过期文档，模型回答输出也会按它做权限校验"
        ),
    )


# ── pydantic 的校验顺序（理解上面几条约束为什么这么配）────────────────
#
#   1. 解析 JSON
#   2. 类型转换               "2" → 2，类型不对直接 422
#   3. str_strip_whitespace   字符串剥掉首尾空格（来自 RequestBase.model_config）
#   4. 字段自身的约束         min_length / ge / le（来自各字段的 Field(...)）
#   5. 自定义校验器           _not_blank（来自 RequestBase）
#   6. 额外字段检查           extra="forbid"（来自 RequestBase.model_config）
#
# 第 3 步在第 4 步之前，所以「纯空格」会先变成空串，再被 min_length 拦住。
# 这个顺序不是我们规定的，是 pydantic 的固定行为——但它决定了上面那套写法能不能生效，
# 换版本升级 pydantic 时值得回来确认一下（可以用最后那两条测试命令验收）。
