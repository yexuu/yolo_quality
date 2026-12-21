# -*- coding: utf-8 -*-
"""判定结果通用契约测试。

运行方式：
    python -m pytest tests/test_verdict.py -v
"""
import pytest

from config.defaults import FATAL_MIN_COUNT
from core.verdict import (
    LEVEL_FATAL,
    LEVEL_NA,
    LEVEL_PASS,
    LEVEL_WARN,
    DimensionResult,
    Finding,
    make_check,
    ratio_level,
)


def test_score_all_pass() -> None:
    """全部通过 → 维度得分 1.0。"""
    dim = DimensionResult("B", [
        make_check("x", LEVEL_PASS, ""),
        make_check("y", LEVEL_PASS, ""),
    ])
    assert dim.score() == pytest.approx(1.0)


def test_score_mixed() -> None:
    """通过与告警混合按 1.0 / 0.6 平均。"""
    dim = DimensionResult("B", [
        make_check("x", LEVEL_PASS, ""),
        make_check("y", LEVEL_WARN, ""),
    ])
    assert dim.score() == pytest.approx(0.8)


def test_score_fatal_is_zero_for_that_item() -> None:
    """严重项计 0 分。"""
    dim = DimensionResult("B", [
        make_check("x", LEVEL_PASS, ""),
        make_check("y", LEVEL_FATAL, ""),
    ])
    assert dim.score() == pytest.approx(0.5)


def test_na_excluded_from_denominator() -> None:
    """不适用项不计入分母。"""
    dim = DimensionResult("D", [
        make_check("x", LEVEL_PASS, ""),
        make_check("y", LEVEL_NA, "无划分，不适用"),
    ])
    assert dim.score() == pytest.approx(1.0)


def test_all_na_returns_none() -> None:
    """全部不适用时返回 None，由评分层跳过该维度。"""
    dim = DimensionResult("D", [
        make_check("x", LEVEL_NA, ""),
        make_check("y", LEVEL_NA, ""),
    ])
    assert dim.score() is None


def test_empty_checks_returns_none() -> None:
    """无检查项时返回 None。"""
    assert DimensionResult("D", []).score() is None


def test_has_fatal() -> None:
    """存在严重项时 has_fatal 为 True。"""
    assert DimensionResult("B", [
        make_check("x", LEVEL_FATAL, "")]).has_fatal() is True
    assert DimensionResult("B", [
        make_check("x", LEVEL_WARN, "")]).has_fatal() is False


def test_make_check_rejects_unknown_level() -> None:
    """未知级别必须报错，避免拼写错误静默降级。"""
    with pytest.raises(ValueError):
        make_check("x", "unknown_level", "")


def test_ratio_level_pass() -> None:
    """占比低于告警阈值 → 通过。"""
    assert ratio_level(0.01, 0.05) == LEVEL_PASS


def test_ratio_level_warn() -> None:
    """占比超过告警阈值 → 告警。"""
    assert ratio_level(0.08, 0.05) == LEVEL_WARN


def test_ratio_level_fatal() -> None:
    """占比超过严重阈值 → 严重。"""
    assert ratio_level(0.5, 0.05, 0.3) == LEVEL_FATAL


def test_ratio_level_boundary_is_pass() -> None:
    """恰好等于阈值不触发告警（严格大于才触发）。"""
    assert ratio_level(0.05, 0.05) == LEVEL_PASS


def test_ratio_level_fatal_blocked_by_min_count() -> None:
    """占比超严重阈值但命中数不足 → 降级为告警。

    10 张里 2 张重复占比 20%，远超 5% 的严重阈值，但只有 2 条问题，
    熔断封顶 59 分与实际风险不相称。
    """
    assert ratio_level(0.2, 0.0, 0.05, hit_count=2) == LEVEL_WARN


def test_ratio_level_fatal_when_count_reaches_min() -> None:
    """命中数达到 FATAL_MIN_COUNT 且占比超阈值 → 严重。"""
    assert (ratio_level(0.4, 0.0, 0.05, hit_count=FATAL_MIN_COUNT)
            == LEVEL_FATAL)


def test_ratio_level_min_count_not_applied_without_count() -> None:
    """不传 hit_count 时不施加数量门槛，行为与旧版一致。"""
    assert ratio_level(0.5, 0.05, 0.3) == LEVEL_FATAL


def test_finding_fields() -> None:
    """Finding 携带定位信息。"""
    finding = Finding(item="坐标越界", level=LEVEL_FATAL,
                      detail="x_c=1.3", file="a.txt", line_no=3)
    assert finding.line_no == 3
    assert finding.file == "a.txt"
