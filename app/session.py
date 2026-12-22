"""会话层：按 session_id 隔离的会话状态与幂等账本。

沿用之前 session.py 的写法（session / session_manager），针对本项目补了两项：
    idempotency       幂等账本：key -> {"tool", "args", "status", "result"}
    pending_uploads   本会话的待确认上传任务

几条边界：
    - 进程内内存态，重启即清空（和原先的 _PENDING_UPLOADS 行为一致）；
    - 问答记忆仍由 LangGraph 检查点按 thread_id 管理，这里不重复存一份 history，
      避免同一份对话出现两个真相；
    - 幂等键由调用方（路由层）生成并传入，重试复用同一个 key，模型碰不到它。
"""
import threading
import uuid

# 幂等账本里一条记录的状态：
#   PENDING  已登记、正在执行
#   SUCCESS  执行成功，result 已写回；同 key 再来直接重放 result
#   UNKNOWN  执行抛了异常（超时等），结果未知；同 key 可以重试，但不重放
#   FAILED   业务返回了失败结果（如 saved is None）；同样允许重试，不缓存
PENDING = "PENDING"
SUCCESS = "SUCCESS"
UNKNOWN = "UNKNOWN"
FAILED = "FAILED"

# 不带 session_id 的请求统一落到这个会话（兼容老客户端；会话隔离改造时再替换）
DEFAULT_SESSION_ID = "default"


class session:
    def __init__(self, session_id):
        self.session_id = session_id
        self.history = []
        self.todo = []
        self.summary = ""
        self.trace = []
        self.idempotency = {}      # 幂等账本：key -> {"tool", "args", "status", "result"}
        self.pending_uploads = {}  # 本会话的待确认上传任务：upload_id -> task


class session_manager:
    def __init__(self):
        """{
            "uuid字符串1": session(
                session_id="uuid字符串1",
                history=[],
                todo=[],
                idempotency={},
                pending_uploads={},
            ),
            ...
            }"""
        self.sessions = {}
        self._lock = threading.Lock()

    def create_session(self, session_id=None):
        """新建会话；不传 id 时自动生成 uuid4。id 已存在时抛 ValueError。"""
        uid = session_id or str(uuid.uuid4())
        with self._lock:
            if uid in self.sessions:
                raise ValueError(f"session_id 已存在：{uid}")
            self.sessions[uid] = session(uid)
        return uid

    def get_session(self, uid):
        with self._lock:
            if uid not in self.sessions:
                raise KeyError(f"session_id:{uid}不存在")
            return self.sessions[uid]

    def get_or_create(self, session_id=None):
        """取会话，不存在就建一个。同一 id 永远拿到同一个对象。"""
        uid = session_id or str(uuid.uuid4())
        with self._lock:
            if uid not in self.sessions:
                self.sessions[uid] = session(uid)
            return self.sessions[uid]


# 进程级单例，和 Knolege、vctor 的单例同一个思路：全进程共用一份会话表
sessions = session_manager()


def get_session(session_id=None):
    """取会话：传了 session_id 就按它隔离；没传落到 DEFAULT_SESSION_ID。"""
    return sessions.get_or_create(session_id or DEFAULT_SESSION_ID)


def idem_begin(session_obj, key, tool, args=None):
    """查/登记一条幂等记录。

    - session_obj 或 key 为空：返回 None，调用方按无幂等保护执行（兼容旧调用）；
    - 同 key 已有记录：若工具不一致说明 key 被复用错，直接报错；否则返回原记录；
    - 没有记录：登记一条 PENDING 记录并返回。
    """
    if session_obj is None or not key:
        return None
    record = session_obj.idempotency.get(key)
    if record is not None:
        if record.get("tool") != tool:
            raise ValueError(
                "幂等键 %s 已被工具 %s 使用，不能复用于 %s"
                % (key, record.get("tool"), tool)
            )
        return record
    record = {"tool": tool, "args": args or {}, "status": PENDING, "result": None}
    session_obj.idempotency[key] = record
    return record


def idem_run(session_obj, key, tool, args, func, is_success=None):
    """按幂等键执行一次写操作，工具层与路由层共用这一个入口。

    行为：
        1) session_obj / key 为空：直接执行 func，不记账；
        2) 同 key 已有 SUCCESS 记录：直接返回上次结果，不再执行 func；
        3) 其他情况执行 func：
             成功        -> 记 SUCCESS + result；
             抛异常      -> 记 UNKNOWN 并原样抛出（只代表结果未知，同 key 可重试）；
             is_success 判失败 -> 记 FAILED（不缓存结果，允许重试）。
    """
    record = idem_begin(session_obj, key, tool, args)
    if record is not None and record.get("status") == SUCCESS:
        return record["result"]
    try:
        result = func()
    except Exception:
        if record is not None:
            record["status"] = UNKNOWN
        raise
    if record is not None:
        if is_success is None or is_success(result):
            record["status"] = SUCCESS
            record["result"] = result
        else:
            record["status"] = FAILED
    return result
