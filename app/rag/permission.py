"""文档权限筛选：等级、可见性判断、回答输出校验的唯一入口。

权限分三档，等级递增：public(0) < member(1) < internal(2)。
用户等级 >= 文档等级才可见：public 只能看 public，member 能看 public + member，
internal 全部可见。不传等级按默认档 member（第二档）处理；要最小权限请显式传 public。

本模块只放纯规则，不 import 向量库 / 模型 / 配置，任何地方都可以放心引用：
    normalize_user_level  规范化用户等级，非法值直接报错
    allowed_permissions   某等级可见的文档权限集合
    can_access            单个文档是否可见
    check_answer_permission  对模型最终输出做权限校验（文件名 + 原文片段）
"""

import re

PERMISSION_LEVELS = {"public": 0, "member": 1, "internal": 2}
PERMISSION_CHOICES = ("public", "member", "internal")
DEFAULT_USER_LEVEL = "member"

# 输出校验命中时统一替换成的文案：只给结论，不透露具体是哪篇文档、哪句话
PERMISSION_BLOCK_NOTICE = (
    "抱歉，该回答涉及您当前权限无法访问的文献内容，已拦截。"
    "如需查看，请提升访问权限后重试。"
)

# 回答中出现的 PDF 文件名（arXiv 这类 ASCII 文件名足够覆盖；中文文件名由调用方
# 用库内已知文件名再做一次包含匹配）
_PDF_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*\.pdf", re.IGNORECASE)
# 按句切分：中英文句末标点、换行、分号、逗号、冒号都切，切碎后再按长度门槛过滤
_CLAUSE_SPLIT = re.compile(r"[\n\r。！？!?；;，,：:]+")
# 原文片段重合的最小长度：短于此的片段（术语、公式、通用短语）不算泄漏
MIN_OVERLAP_CHARS = 16


def normalize_user_level(user_level=None):
    """空值按默认档（member，第二档）；非三档取值直接报错，不静默放行。"""
    if user_level is None or user_level == "":
        return DEFAULT_USER_LEVEL
    if not isinstance(user_level, str) or user_level not in PERMISSION_LEVELS:
        raise ValueError("user_level 必须是 public、member 或 internal")
    return user_level


def allowed_permissions(user_level=None):
    """该等级可见的文档权限集合，按等级升序返回（public、member、internal）。"""
    level = normalize_user_level(user_level)
    limit = PERMISSION_LEVELS[level]
    return tuple(p for p in PERMISSION_CHOICES if PERMISSION_LEVELS[p] <= limit)


def can_access(doc_permission, user_level=None):
    """文档权限不高于用户等级才可见；文档权限缺失按 member；未知权限一律不可见。"""
    level = normalize_user_level(user_level)
    if doc_permission is None or doc_permission == "":
        doc_permission = "member"
    rank = PERMISSION_LEVELS.get(doc_permission)
    if rank is None:
        return False
    return rank <= PERMISSION_LEVELS[level]


def _normalize_text(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def check_answer_permission(answer, allowed_names, forbidden_texts=None, allowed_texts=None):
    """校验模型回答是否越权。返回 (ok, reason)。

    allowed_names：当前用户可见的未过期文件名集合（由调用方按最新 metadata 算好）。
    forbidden_texts：无权访问（或已过期）文档的原文块；allowed_texts：可见文档的原文块，
                     用来排除「两边都有的通用句子」造成的误报。

    两道检查：
      1) 回答里出现任何不在 allowed_names 里的 *.pdf 文件名（越权、过期、编造都算）→ 拦截；
      2) 回答按句切分后，存在足够长（>= MIN_OVERLAP_CHARS）的句子逐字出现在无权文档里、
         且不在可见文档里 → 拦截。
    """
    text = str(answer or "")
    if not text.strip():
        return True, ""

    allowed = set(allowed_names or ())
    # 1) 文件名 / 来源校验：正则抽 ASCII 文件名，再用库内已知文件名兜底中文名
    mentioned = set(_PDF_NAME.findall(text))
    for name in mentioned:
        if name not in allowed:
            return False, "cited_not_allowed:%s" % name

    # 2) 原文片段校验：只对无权文档做，可见文档里也有的句子视为通用内容放行
    if forbidden_texts:
        forbidden_pool = [_normalize_text(t) for t in forbidden_texts if t]
        allowed_pool = [_normalize_text(t) for t in (allowed_texts or []) if t]
        for raw_clause in _CLAUSE_SPLIT.split(text):
            clause = _normalize_text(raw_clause)
            if len(clause) < MIN_OVERLAP_CHARS:
                continue
            if any(clause in block for block in forbidden_pool):
                if any(clause in block for block in allowed_pool):
                    continue
                return False, "content_overlap"
    return True, ""
