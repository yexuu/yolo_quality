# -*- coding: utf-8 -*-
"""判定结果的通用契约，全部维度模块共用。

使用方法：
    from core.verdict import make_check, DimensionResult, LEVEL_WARN
    checks = [make_check("过暗", LEVEL_WARN, "占比 8%", findings)]
    result = DimensionResult("A", checks)
    print(result.score())

设计说明：判定层的每个维度都产出 DimensionResult，评分层只认这一
个结构，因此新增维度不需要改动评分逻辑。级别 "na"（不适用）不计入
评分分母，用于「无划分数据集跳过划分一致性」这类情形——把不适用
当作通过会虚高分数，当作失败则会冤枉数据集。
"""
from dataclasses import dataclass, field
from typing import List, Optional

from config.defaults import FATAL_MIN_COUNT, LEVEL_SCORES

LEVEL_PASS = "pass"
LEVEL_WARN = "warn"
LEVEL_FATAL = "fatal"
LEVEL_NA = "na"

_VALID_LEVELS = (LEVEL_PASS, LEVEL_WARN, LEVEL_FATAL, LEVEL_NA)


@dataclass
class Finding:
    """一条具体的问题记录，用于界面问题清单与定位。

    Attributes:
        item: 所属检查项名称。
        level: 级别，取 LEVEL_* 之一。
        detail: 问题描述，含具体数值。
        file: 相关文件路径，无则为空串。
        line_no: 标注文件中的行号，无则为 0。
        img_id: 所属图片的 img_id，无则为 -1。界面靠它从 images_df
            反查图片路径来渲染画框预览；用主键而非路径字符串，
            既快又不会被相对/绝对路径差异坑到。
            哨兵取 -1 而非 0：img_id 由 scanner 用 enumerate 生成，
            **从 0 开始**，0 是合法的第一张图。line_no 从 1 开始，
            所以它用 0 当哨兵是安全的——两者不一致是有原因的。
    """

    item: str
    level: str
    detail: str = ""
    file: str = ""
    line_no: int = 0
    img_id: int = -1


@dataclass
class CheckResult:
    """单个检查项的判定结果。

    Attributes:
        item: 检查项名称。
        level: 级别，取 LEVEL_* 之一。
        detail: 结论描述，含统计数值。
        findings: 具体问题列表，可能为空。
    """

    item: str
    level: str
    detail: str = ""
    findings: List[Finding] = field(default_factory=list)


@dataclass
class DimensionResult:
    """一个维度的全部检查结果。

    Attributes:
        dimension: 维度编号，如 "A" / "B"。
        checks: 该维度下的全部检查项。
    """

    dimension: str
    checks: List[CheckResult] = field(default_factory=list)

    def score(self) -> Optional[float]:
        """计算维度得分，不适用项不计入分母。

        Returns:
            [0, 1] 区间的得分；全部检查项均为「不适用」或无检查项
            时返回 None，由评分层跳过该维度。
        """
        scored = [c for c in self.checks if c.level != LEVEL_NA]
        if not scored:
            return None
        total = sum(LEVEL_SCORES[c.level] for c in scored)
        return total / len(scored)

    def has_fatal(self) -> bool:
        """判断该维度是否存在严重项。

        Returns:
            存在任一 LEVEL_FATAL 的检查项返回 True。
        """
        return any(c.level == LEVEL_FATAL for c in self.checks)

    def fatal_items(self) -> List[str]:
        """列出触发严重级别的检查项名称。

        Returns:
            严重项名称列表，用于界面显示熔断原因。
        """
        return [c.item for c in self.checks if c.level == LEVEL_FATAL]


def make_check(item: str, level: str, detail: str = "",
               findings: Optional[List[Finding]] = None
               ) -> CheckResult:
    """构造一个检查项结果，并校验级别取值合法。

    Args:
        item: 检查项名称。
        level: 级别，必须是 LEVEL_* 之一。
        detail: 结论描述。
        findings: 具体问题列表。

    Returns:
        CheckResult 实例。

    Raises:
        ValueError: level 不是合法取值。
    """
    if level not in _VALID_LEVELS:
        raise ValueError(
            f"非法级别 {level!r}，须为 {_VALID_LEVELS} 之一")
    return CheckResult(item=item, level=level, detail=detail,
                       findings=list(findings or []))


def ratio_level(ratio: float, warn_thresh: float,
                fatal_thresh: Optional[float] = None,
                hit_count: Optional[int] = None) -> str:
    """按占比与阈值判定级别。

    严格大于阈值才触发，恰好等于阈值视为通过。升级为「严重」采用
    双门槛：占比超过 fatal_thresh，且命中数达到 FATAL_MIN_COUNT。
    只看占比会让小数据集过度敏感——10 张图里 2 张重复即达 20%，
    会因超过 5% 的严重阈值直接熔断，与实际风险不相称。

    Args:
        ratio: 实际占比，取值 [0, 1]。
        warn_thresh: 告警阈值。
        fatal_thresh: 严重阈值，None 表示该项不会触发严重。
        hit_count: 命中的绝对数量。None 表示不施加数量门槛，
            此时仅按占比判定。

    Returns:
        LEVEL_PASS / LEVEL_WARN / LEVEL_FATAL 之一。
    """
    over_fatal = fatal_thresh is not None and ratio > fatal_thresh
    enough = hit_count is None or hit_count >= FATAL_MIN_COUNT
    if over_fatal and enough:
        return LEVEL_FATAL
    if ratio > warn_thresh:
        return LEVEL_WARN
    return LEVEL_PASS
