# -*- coding: utf-8 -*-
"""配置层单元测试。"""
import pytest

from config.defaults import (
    DIMENSION_INFO,
    DIMENSION_ORDER,
    DIMENSION_WEIGHTS,
    LEVEL_SCORES,
    FUSE_CAP,
    normalize_weights,
    check_param_valid,
)


def test_weights_sum_to_one():
    """七个维度权重之和必须为 1.00。"""
    total = sum(DIMENSION_WEIGHTS.values())
    assert abs(total - 1.0) < 1e-9


def test_weights_exact_values():
    """权重取值必须与设计文档一致。"""
    assert DIMENSION_WEIGHTS == {
        "A": 0.10, "B": 0.28, "C": 0.18,
        "D": 0.18, "E": 0.12, "F": 0.08, "I": 0.06,
    }


def test_dimension_info_matches_weights_keys():
    """DIMENSION_INFO/DIMENSION_ORDER 的维度集合与权重表一致。"""
    assert set(DIMENSION_INFO) == set(DIMENSION_WEIGHTS)
    assert set(DIMENSION_ORDER) == set(DIMENSION_WEIGHTS)


def test_level_scores():
    """分级得分固定为 1.0 / 0.6 / 0.0。"""
    assert LEVEL_SCORES == {"pass": 1.0, "warn": 0.6, "fatal": 0.0}


def test_fuse_cap_is_59():
    """熔断封顶值为 59。"""
    assert FUSE_CAP == 59


def test_normalize_weights_full():
    """全维度启用时归一化结果等于原权重。"""
    result = normalize_weights(["A", "B", "C", "D", "E", "F", "I"])
    assert abs(sum(result.values()) - 1.0) < 1e-9
    assert abs(result["B"] - 0.28) < 1e-9


def test_normalize_weights_without_ef():
    """关闭 E/F 后按剩余权重和重新归一化。"""
    result = normalize_weights(["A", "B", "C", "D", "I"])
    assert abs(sum(result.values()) - 1.0) < 1e-9
    assert abs(result["A"] - 0.125) < 1e-3
    assert abs(result["B"] - 0.350) < 1e-3
    assert abs(result["C"] - 0.225) < 1e-3
    assert abs(result["D"] - 0.225) < 1e-3
    assert abs(result["I"] - 0.075) < 1e-3
    assert "E" not in result and "F" not in result


def test_normalize_weights_empty_raises():
    """启用维度为空时必须报错，而非返回空字典。"""
    with pytest.raises(ValueError):
        normalize_weights([])


def test_normalize_weights_unknown_raises():
    """出现未知维度编号时必须报错。"""
    with pytest.raises(ValueError):
        normalize_weights(["A", "Z"])


def test_check_param_valid():
    """阈值参数校验：类型与区间。"""
    assert check_param_valid("wh_ratio_thresh", 15.0) is True
    assert check_param_valid("wh_ratio_thresh", 0.5) is False
    assert check_param_valid("anno_min_pixel", 50) is True
    assert check_param_valid("anno_min_pixel", 0) is False
    assert check_param_valid("not_exist_key", 1) is False


def test_check_param_rejects_bool():
    """bool 是 int 子类，不得被当作合法整数阈值。"""
    assert check_param_valid("anno_min_pixel", True) is False


def test_dimension_info_e_f_implemented():
    """E/F 维度经计划 3 实现后必须标记为 implemented=True。"""
    assert DIMENSION_INFO["E"]["implemented"] is True
    assert DIMENSION_INFO["F"]["implemented"] is True


def test_clip_thresholds_present_and_valid():
    """CLIP 相关阈值键齐全且默认值通过校验规则。"""
    from config.defaults import DEFAULT_THRESHOLDS

    keys = [
        "clip_sample_per_class", "e_silhouette_thresh",
        "e_cluster_cos_dist_thresh", "e_cross_class_cos_sim_thresh",
        "e_outlier_sigma", "e_outlier_ratio_warn",
        "e_size_bimodal_ratio_thresh", "e_size_bimodal_ratio_warn",
        "f_domain_k", "f_domain_dominant_ratio_warn",
        "f_domain_imbalance_ratio_warn", "f_reference_dist_warn",
    ]
    for key in keys:
        assert key in DEFAULT_THRESHOLDS
        assert check_param_valid(key, DEFAULT_THRESHOLDS[key]) is True
