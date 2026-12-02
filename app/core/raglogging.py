"""结构化日志：一行一个 JSON，用来回答「这次为什么慢」「钱花在哪了」。

设计取舍（都是按这个项目定的，不是通用库）：

1. 只用标准库 logging。
   比赛期间不动 requirements；而且 uvicorn 和 Streamlit 本来就在用 logging，
   再引入 loguru 会出现两套 handler 抢同一个输出。

2. 一行一个 JSON，不用「漂亮的多行格式」。
   日志最终是给机器筛的（grep / jq / Loki），不是给人从头读到尾的。
   要肉眼读的时候，看 event 字段就能串起一次请求，不需要另写一套格式。

3. request_id 用 contextvars，不靠传参。
   一次提问要穿过 召回 → 融合 → 重排 → LLM → 工具 这么多层，
   一路把 id 当参数传会污染每个函数签名；contextvar 在普通函数、线程池、
   asyncio 任务里都会自动跟着上下文走，改一行都不用。

4. 默认只往 stdout 打，不写文件。
   容器和云平台会自己收 stdout（docker logs 就是），写文件反而要处理轮转、
   权限、以及容器重建后文件没了。本地想看文件时用 LOG_FILE 环境变量打开。

5. 每条日志自动带 module，记的是「哪个文件打的」。
   一次检索会穿过 vctor → bm25_score → rag 好几层，只看 event 分不出是谁在说话。
   这个字段由 _emit 往栈上找第一个不在本文件里的帧得到，调用点一个字都不用写。

本文件分成两块，读或改的时候先看这里：

    配置日志            —— 格式、handler、开关。决定日志长什么样、输出到哪。
                          平时不该动；要调级别、换格式、加文件，只改这一块。

    获取日志：对外接口    —— 其它模块只用这里的东西。log / timed / new_request_id
                          这些名字是稳定契约，下面的实现随便改，名字别动。

用法（三行就够）：

    from raglog import log, new_request_id, timed

    new_request_id()                       # 一次用户提问 = 一个 id
    with timed("retrieve.vector", k=10):   # 自动记耗时；抛异常也记
        ...
    log.info("answer.done", pages=3, tokens=812)

环境变量（都有默认值，不配也能跑）：
    LOG_LEVEL   默认 INFO
    LOG_FORMAT  默认 json，可设 text（本地开发时更好读）
    LOG_FILE    给了就额外写文件，自动轮转 10 MB × 5 份
    LOG_SERVICE 默认 rag，多进程时用它区分是 api 还是 ui
"""

import contextvars
import functools
import json
import logging
import logging.handlers
import os
import sys
import time
import uuid

__all__ = [
    "log", "configure", "new_request_id",
    "timed", "Binder",
]


# 配置日志

def _iso(ts):
    """本地时间、带毫秒和时区偏移。多机部署时区不一致时能一眼看出来。"""
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts)) + \
        ".%03d" % int((ts % 1) * 1000) + \
        time.strftime("%z", time.localtime(ts))


class JsonFormatter(logging.Formatter):
    """把一条 record 拍成一行 JSON。

    ensure_ascii=True 是故意的：Windows 控制台、容器 locale、CI 的编码各不相同，
    非 ASCII 直接输出有概率炸在 UnicodeEncodeError 上。
    转义成 \\uXXXX 之后任何环境都不会炸，读回来还是中文。
    """

    def format(self, record):
        fields = record.__dict__.get("fields")
        if fields is None:
            fields = {"event": record.getMessage()}
        data = {"ts": _iso(record.created), "level": record.levelname}
        data.update(fields)
        if record.exc_info:
            # 堆栈单独放一个字段，但仍然内嵌在同一行里，
            # 这样「一行 = 一个事件」的约定不破。
            data["traceback"] = self.formatException(record.exc_info).rstrip()
        return json.dumps(data, ensure_ascii=True, default=str)


class TextFormatter(logging.Formatter):
    """本地开发用的一行文本，字段直接拼在后面。

    这三样提到前面当列，其余 key=value 按字典序排（保证同一事件每次都长一样）：
        request_id  同一题的几行挨在一起
        module      哪个文件打的（vctor / rag / tool_3 …）
        event       什么事
    """

    def format(self, record):
        fields = dict(record.__dict__.get("fields") or {"event": record.getMessage()})
        rid = fields.pop("request_id", "-")
        # module 单独占一列，比塞进 key=value 里好找：出问题时先按模块筛
        module = fields.pop("module", "-")
        event = fields.pop("event", "-")
        parts = [
            _iso(record.created), "%-5s" % record.levelname,
            "[%s]" % rid, "%-12s" % module, event,
        ]
        for k in sorted(fields):
            v = fields[k]
            if isinstance(v, (dict, list)):
                v = json.dumps(v, ensure_ascii=True, default=str)
            parts.append("%s=%s" % (k, v))
        line = " ".join(parts)
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info).rstrip()
        return line


# 这三个是配置块自己的状态，接口块只读 _logger，不碰另外两个
_service = "rag"
_logger = logging.getLogger("rag")
_configured = False


def configure(level=None, json_mode=None, service=None, file=None):
    """装好 handler。调多次也安全（会先清空自己那套，不会重复输出）。

    默认值全部从环境变量读，所以线上不用改代码：
      LOG_LEVEL=DEBUG / LOG_FORMAT=text / LOG_FILE=logs/rag.log

    注意只配置本模块这一个 logger，不动 root。
    动 root 的后果是 httpx / openai / chromadb 的 INFO 全跟着放出来，
    一次问答能刷出十几行 HTTP Request，还会一起写进日志文件。
    """
    global _service, _configured
    level = level or os.getenv("LOG_LEVEL", "INFO").upper()
    if json_mode is None:
        json_mode = os.getenv("LOG_FORMAT", "json").lower() != "text"
    if service:
        _service = service
    else:
        _service = os.getenv("LOG_SERVICE", _service)
    if file is None:
        file = os.getenv("LOG_FILE") or None

    _logger.handlers.clear()
    _logger.setLevel(level)
    # propagate=False：否则 uvicorn/Streamlit 的 root handler 会再打一遍同样的内容。
    _logger.propagate = False

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(JsonFormatter() if json_mode else TextFormatter())
    _logger.addHandler(stream)

    if file:
        # 轮转必须有，否则一个跑一个月的 demo 能把磁盘写满。
        # delay=True：第一次写日志时才建文件，避免启动就产生空文件。
        fh = logging.handlers.RotatingFileHandler(
            file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8", delay=True)
        fh.setFormatter(JsonFormatter())
        _logger.addHandler(fh)

    _configured = True
    return _logger


# 获取日志：对外接口

# 请求上下文
# 为什么用 contextvar 而不是全局变量：Streamlit 每个会话一个线程，
# FastAPI 每个请求一个 asyncio task，全局变量会互相串号。
_request_id = contextvars.ContextVar("request_id", default=None)
_usage = contextvars.ContextVar("usage", default=None)


def new_request_id(prefix=""):
    """开一次新请求：生成 id、清零累计用量，返回 id。

    在 Streamlit 里应该在一轮对话开始时调用；在 FastAPI 里放中间件。
    用 8 位而不是完整 uuid：日志里够区分，人眼看/复制都不累。
    """
    rid = prefix + uuid.uuid4().hex[:8]
    _request_id.set(rid)
    _usage.set({"prompt_tokens": 0, "completion_tokens": 0, "calls": 0})
    return rid


# 脱敏
# 日志是唯一一种「写完就扩散」的数据：一旦把 key 打进去，它会被复制到
# 容器日志、采集系统、同事的终端里。所以这里主动挡一道，成本两个函数。
_SECRET_NAMES = {
    "key", "secret", "password", "passwd", "authorization",
    "api_key", "apikey", "access_key", "secret_key", "token", "cookie",
}
# 注意：不能把 "token" 当子串匹配，否则 tokens=812 这种正常字段会被打掉。


def _is_secret(name):
    low = str(name).lower()
    if low in _SECRET_NAMES:
        return True
    return low.endswith("_key") or low.endswith("_secret") or low.endswith("_token")


def _mask(value, depth=0):
    """递归把疑似密钥的字段值换成 ***，非 dict/list 原样返回。"""
    if depth > 4:
        return value
    if isinstance(value, dict):
        return {
            k: ("***" if _is_secret(k) and v not in (None, "") else _mask(v, depth + 1))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_mask(v, depth + 1) for v in value[:50]]  # 截断，避免日志爆炸
    return value


# 本模块自己的绝对路径：往上找调用者时，靠它跳过本文件里那些中间帧
_THIS_FILE = os.path.abspath(__file__)

# 本模块内部的"中间帧"函数名。这些帧一律跳过，否则每条日志的 module 都是 raglog。
# 以后在 Binder 和 _emit 之间再加一层，把函数名补进这个集合就行。
_INTERNAL_FUNCS = frozenset({
    "_caller_module", "_emit", "_log", "bind", "debug", "info", "warning",
    "error", "exception", "__exit__", "wrapper",
})


def _caller_module():
    """往栈上找第一个"不在本文件里"的帧，返回它的模块名。

    为什么不用 logging 自带的 %(module)s：
        那要靠 stacklevel 数帧。现在的调用链是 Binder.info → Binder._log → _emit
        三层，数错一格就永远报到 raglog 自己身上；以后中间插一层，还得重数一遍。
        这里改成按文件名跳过本模块的帧，加多少层都不用改。

    为什么取 __name__ 不取文件名：
        vctor、tool_3 这种顶层模块两者一样，但包里的模块（pages.app）
        只有 __name__ 才认得出来。

    为什么又要回退到文件名：
        直接 `python xxx.py` 跑的脚本，它自己的 __name__ 是 "__main__"，
        五个脚本全都报 __main__ 等于没报。这种情况退回去掉 .py 的文件名。
    """
    f = sys._getframe(1)
    while f is not None:
        code = f.f_code
        if code.co_filename != _THIS_FILE or code.co_name not in _INTERNAL_FUNCS:
            name = f.f_globals.get("__name__") or ""
            if name == "__main__":
                name = os.path.splitext(os.path.basename(code.co_filename))[0]
            return name
        f = f.f_back
    return ""


def _emit(level, event, fields, exc_info=None):
    """所有日志的唯一出口：合并上下文 → 脱敏 → 交给 logging。

    配置是惰性的：第一次要打日志时才调 configure()，
    这样「import 本模块」不会附带装 handler 的副作用。
    """
    if not _configured:
        configure()

    caller = _caller_module()
    payload = _mask(dict(fields))
    payload["event"] = event
    payload["service"] = _service
    if caller:
        payload["module"] = caller

    rid = _request_id.get()
    if rid:
        payload["request_id"] = rid

    # 有模型调用才带 usage，否则每条日志都拖一个 {0,0,0} 很吵。
    u = _usage.get()
    if u and u["calls"]:
        payload["usage"] = dict(u)

    _logger.log(level, "", extra={"fields": payload}, exc_info=exc_info, stacklevel=3)


class Binder:
    """把一组固定字段绑在 logger 上，用来区分模块。

        retrieval = log.bind(step="retrieve")
        retrieval.info("vector.done", hits=10, ms=431)

    绑定的字段会出现在每条日志里，省得每个调用点重复写。
    """

    __slots__ = ("_fields",)

    def __init__(self, fields=None):
        self._fields = dict(fields or {})

    def bind(self, **fields):
        merged = dict(self._fields)
        merged.update(fields)
        return Binder(merged)

    def _log(self, level, event, fields, exc_info=None):
        merged = dict(self._fields)
        merged.update(fields)
        _emit(level, event, merged, exc_info=exc_info)

    def info(self, event, **fields):
        self._log(logging.INFO, event, fields)

    def warning(self, event, **fields):
        self._log(logging.WARNING, event, fields)

    def error(self, event, exc_info=None, **fields):
        self._log(logging.ERROR, event, fields, exc_info=exc_info)


class _Span:
    """`timed(...)` 的返回值：既能 `with`，也能当装饰器。

    为什么异常时也要记：失败的那次往往才是要查的那次，
    只记成功路径的耗时等于只记录好消息。
    """

    __slots__ = ("event", "fields", "t0")

    def __init__(self, event, fields):
        self.event = event
        self.fields = dict(fields)
        self.t0 = None

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        ms = round((time.perf_counter() - self.t0) * 1000, 1)
        fields = dict(self.fields)
        fields["duration_ms"] = ms
        if exc_type is None:
            fields["ok"] = True
            _emit(logging.INFO, self.event, fields)
        else:
            fields["ok"] = False
            fields["error_type"] = exc_type.__name__
            fields["error"] = str(exc)[:500]  # 截断，避免把整段 JSON 灌进日志
            _emit(logging.ERROR, self.event, fields, exc_info=True)
        return False  # 不吞异常，让它继续往上抛

    def __call__(self, fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with _Span(self.event, self.fields):
                return fn(*args, **kwargs)
        return wrapper





# 全局唯一入口。其它模块拿到的就是它。
log = Binder()
def timed(event, **fields):
    """记一段代码的耗时。

        with timed("retrieve.fuse", candidates=20):
            ...

        @timed("retrieve.vector", k=10)
        def search(q): ...
    """
    return _Span(event, fields)
