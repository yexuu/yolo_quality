# -*- coding: utf-8 -*-
"""质量评分：加权、熔断与分级。

使用方法：
    from core.scoring import score_dataset
    report = score_dataset("d-fire", [dim_a, dim_b, dim_c])
    print(report.total_score, report.weighted_score, report.fused)

设计说明：加权平均会稀释致命错误——5 万张图中混进 3 个坐标越界框，
加权后仍是 96 分，这个分数就没有决策价值了。因此引入熔断：任一项
判定为严重，总分强制封顶 59，使「≥ 60 分」真正等价于「无致命错误」。

但熔断只改总分，加权分原样保留并同时展示。加权分 78 而总分 59，说明
数据集整体健康、只是有个别致命错误值得修；加权分同样低，才说明数据
集整体质量差。这两种情况的处置完全不同。
"""
import logging
from dataclasses import dataclass, field
from typing import Dict, List

from config.defaults import (
    FUSE_CAP,
    GRADE_PASS,
    GRADE_WARN,
    normalize_weights,
)
from core.verdict import DimensionResult

logger = logging.getLogger(__name__)


@dataclass
class QualityReport:
    """一个数据集的完整质检结论。

    Attributes:
        dataset_name: 数据集名。
        dimensions: 各维度的判定结果。
        weighted_score: 加权分（0~100），不受熔断影响。
        total_score: 总分（0~100），存在严重项时封顶 FUSE_CAP。
        fused: 是否触发了熔断。
        grade: 分级，"pass" / "warn" / "fail"。
        fuse_reasons: 触发熔断的检查项描述列表。
        applied_weights: 实际参与计算的权重（已归一化）。
    """

    dataset_name: str
    dimensions: List[DimensionResult]
    weighted_score: float
    total_score: int
    fused: bool
    grade: str
    fuse_reasons: List[str] = field(default_factory=list)
    applied_weights: Dict[str, float] = field(default_factory=dict)


def grade_of(score: int) -> str:
    """按总分给出分级。

    Args:
        score: 总分，0~100。

    Returns:
        "pass"（≥80）/ "warn"（60~79）/ "fail"（<60）。
    """
    if score >= GRADE_PASS:
        return "pass"
    if score >= GRADE_WARN:
        return "warn"
    return "fail"


def _collect_scores(dimensions: List[DimensionResult]
                    ) -> Dict[str, float]:
    """取出各维度得分，剔除全部检查项均为不适用的维度。

    Args:
        dimensions: 各维度的判定结果列表。

    Returns:
        维度编号到得分（0~1）的映射。
    """
    scored: Dict[str, float] = {}
    for dim in dimensions:
        value = dim.score()
        if value is None:
            logger.info("维度 %s 全部检查项不适用，已剔除",
                        dim.dimension)
            continue
        scored[dim.dimension] = value
    return scored


def _collect_fuse_reasons(dimensions: List[DimensionResult]
                          ) -> List[str]:
    """汇总触发熔断的检查项描述。

    Args:
        dimensions: 各维度的判定结果列表。

    Returns:
        形如 ['B「坐标越界」'] 的描述列表，无严重项时为空。
    """
    reasons: List[str] = []
    for dim in dimensions:
        for item in dim.fatal_items():
            reasons.append(f"{dim.dimension}「{item}」")
    return reasons


def score_dataset(dataset_name: str,
                  dimensions: List[DimensionResult]
                  ) -> QualityReport:
    """汇总各维度结果，计算加权分、熔断后总分与分级。

    全部检查项均为「不适用」的维度会被剔除并对剩余权重重新归一化
    ——把这类维度按 0 分计会凭空拉低总分。

    Args:
        dataset_name: 数据集名。
        dimensions: 各维度的判定结果列表。

    Returns:
        QualityReport 实例。

    Raises:
        ValueError: 维度列表为空，或全部维度均无可评分的检查项。
    """
    if not dimensions:
        raise ValueError("维度列表为空，无法评分")

    scored = _collect_scores(dimensions)
    if not scored:
        raise ValueError("全部维度均无可评分的检查项，无法评分")

    weights = normalize_weights(sorted(scored))
    weighted = sum(weights[d] * scored[d] for d in scored) * 100.0

    reasons = _collect_fuse_reasons(dimensions)
    fused = bool(reasons)
    total = int(round(weighted))
    if fused:
        total = min(total, FUSE_CAP)

    report = QualityReport(
        dataset_name=dataset_name,
        dimensions=dimensions,
        weighted_score=round(weighted, 2),
        total_score=total,
        fused=fused,
        grade=grade_of(total),
        fuse_reasons=reasons,
        applied_weights=weights,
    )
    logger.info("数据集 %s 评分完成：总分 %d（加权分 %.2f），熔断=%s",
                dataset_name, total, weighted, fused)
    return report
