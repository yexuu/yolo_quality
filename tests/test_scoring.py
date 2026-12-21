# -*- coding: utf-8 -*-
"""评分、熔断与权重归一化测试。

运行方式：
    python -m pytest tests/test_scoring.py -v
"""
import pytest

from core.scoring import grade_of, score_dataset
from core.verdict import (
    LEVEL_FATAL,
    LEVEL_NA,
    LEVEL_PASS,
    LEVEL_WARN,
    DimensionResult,
    make_check,
)


def _dim(name: str, *levels: str) -> DimensionResult:
    """按给定级别序列构造一个维度结果。"""
    return DimensionResult(
        name, [make_check(f"{name}{i}", lv, "")
               for i, lv in enumerate(levels)])


def test_all_pass_is_100() -> None:
    """全部通过时总分为 100。"""
    dims = [_dim(n, LEVEL_PASS) for n in ("A", "B", "C", "D", "I")]
    report = score_dataset("ds", dims)
    assert report.total_score == 100
    assert report.weighted_score == pytest.approx(100.0)
    assert report.fused is False
    assert report.grade == "pass"


def test_fuse_caps_at_59() -> None:
    """存在严重项时总分封顶 59。"""
    dims = [_dim("A", LEVEL_PASS), _dim("B", LEVEL_FATAL),
            _dim("C", LEVEL_PASS), _dim("D", LEVEL_PASS),
            _dim("I", LEVEL_PASS)]
    report = score_dataset("ds", dims)
    assert report.total_score == 59
    assert report.fused is True
    assert report.grade == "fail"


def test_weighted_score_preserved_after_fuse() -> None:
    """熔断不抹掉加权分——这是判断「修还是弃」的依据。"""
    dims = [_dim("A", LEVEL_PASS), _dim("B", LEVEL_FATAL),
            _dim("C", LEVEL_PASS), _dim("D", LEVEL_PASS),
            _dim("I", LEVEL_PASS)]
    report = score_dataset("ds", dims)
    assert report.weighted_score > 59.0
    assert report.total_score == 59


def test_fuse_reasons_listed() -> None:
    """熔断原因列出触发的检查项名称。"""
    dims = [_dim("A", LEVEL_PASS),
            DimensionResult("B", [
                make_check("坐标越界", LEVEL_FATAL, "")]),
            _dim("C", LEVEL_PASS), _dim("D", LEVEL_PASS),
            _dim("I", LEVEL_PASS)]
    report = score_dataset("ds", dims)
    assert any("坐标越界" in r for r in report.fuse_reasons)


def test_no_fuse_when_only_warn() -> None:
    """只有告警时不熔断。"""
    dims = [_dim(n, LEVEL_WARN) for n in ("A", "B", "C", "D", "I")]
    report = score_dataset("ds", dims)
    assert report.fused is False
    assert report.total_score == 60      # 0.6 × 100
    assert report.grade == "warn"


def test_weights_normalized_for_subset() -> None:
    """只提供 5 个维度时权重归一化到 1.00。"""
    dims = [_dim(n, LEVEL_PASS) for n in ("A", "B", "C", "D", "I")]
    report = score_dataset("ds", dims)
    assert sum(report.applied_weights.values()) == pytest.approx(1.0)
    assert report.applied_weights["A"] == pytest.approx(0.125,
                                                        abs=1e-3)
    assert report.applied_weights["B"] == pytest.approx(0.350,
                                                        abs=1e-3)
    assert report.applied_weights["I"] == pytest.approx(0.075,
                                                        abs=1e-3)


def test_all_na_dimension_excluded() -> None:
    """全部检查项为不适用的维度被剔除，不按 0 分计。"""
    dims = [_dim("A", LEVEL_PASS), _dim("B", LEVEL_PASS),
            _dim("C", LEVEL_PASS), _dim("D", LEVEL_NA, LEVEL_NA),
            _dim("I", LEVEL_PASS)]
    report = score_dataset("ds", dims)
    assert "D" not in report.applied_weights
    assert report.total_score == 100
    assert sum(report.applied_weights.values()) == pytest.approx(1.0)


def test_seven_dimensions_use_original_weights() -> None:
    """七个维度齐全时使用原始权重。"""
    dims = [_dim(n, LEVEL_PASS)
            for n in ("A", "B", "C", "D", "E", "F", "I")]
    report = score_dataset("ds", dims)
    assert report.applied_weights["B"] == pytest.approx(0.28)
    assert report.applied_weights["F"] == pytest.approx(0.08)


def test_mixed_scores() -> None:
    """混合得分按权重加权。"""
    dims = [_dim("A", LEVEL_PASS), _dim("B", LEVEL_WARN),
            _dim("C", LEVEL_PASS), _dim("D", LEVEL_PASS),
            _dim("I", LEVEL_PASS)]
    report = score_dataset("ds", dims)
    expected = (0.125 + 0.35 * 0.6 + 0.225 + 0.225 + 0.075) * 100
    assert report.weighted_score == pytest.approx(expected, abs=0.5)


def test_grade_boundaries() -> None:
    """分级边界：80 通过，60 告警，59 不及格。"""
    assert grade_of(100) == "pass"
    assert grade_of(80) == "pass"
    assert grade_of(79) == "warn"
    assert grade_of(60) == "warn"
    assert grade_of(59) == "fail"
    assert grade_of(0) == "fail"


def test_empty_dimensions_raises() -> None:
    """无任何维度时报错，避免产出无意义的分数。"""
    with pytest.raises(ValueError):
        score_dataset("ds", [])


def test_all_dimensions_na_raises() -> None:
    """全部维度都不适用时报错，而非返回 0 分。"""
    with pytest.raises(ValueError):
        score_dataset("ds", [_dim("A", LEVEL_NA)])
