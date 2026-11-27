"""最小可用日志：带时间戳、带级别、能一键关掉的 print。

输出两处：终端（当场看）+ logs/rag.log（事后查）。

用法：
    from raglog import log, step

    log.info("检索完成 返回=%d", len(res))
    with step("检索"):
        ...

想少看日志：把下面的 INFO 改成 WARNING（warning/error 才输出）。
"""
import logging
import os
import time

FMT = "%(asctime)s  %(levelname)-5s  %(message)s"
DATE_FMT = "%H:%M:%S"

logging.basicConfig(level=logging.INFO, format=FMT, datefmt=DATE_FMT)

# 再挂一份到文件。单独 try：日志配置出问题不能把整个应用带崩，
# 打不了文件就只留终端，比程序起不来强。
try:
    LOG_FILE = os.path.join("logs", "rag.log")
    os.makedirs("logs", exist_ok=True)  # 目录不存在时 FileHandler 会直接抛异常
    _fh = logging.FileHandler(LOG_FILE, encoding="utf-8")  # Windows 默认 GBK，中文会乱码
    _fh.setFormatter(logging.Formatter(FMT, datefmt=DATE_FMT))
    logging.getLogger().addHandler(_fh)
except Exception as exc:  # noqa: BLE001
    logging.getLogger().warning("日志文件不可用，只输出到终端：%s", exc)

log = logging.getLogger(__name__)


def step(name):
    """量一段代码的耗时。

        with step("检索"):
            ...
        # 12:30:05  INFO   检索 完成 431.2ms
        # 抛异常也会打一行 ERROR，但异常照常往外抛
    """

    class _Timer:
        def __enter__(self):
            self.t0 = time.perf_counter()

        def __exit__(self, exc_type, exc, tb):
            ms = (time.perf_counter() - self.t0) * 1000
            if exc_type is None:
                log.info("%s 完成 %.1fms", name, ms)
            else:
                log.error("%s 失败 %.1fms: %s", name, ms, exc)
            return False  # 不吞异常

    return _Timer()
