# -*- coding: utf-8 -*-
"""特征空间散点图几何量分级测试。

运行方式：
    python3 -m pytest tests/test_feature_grade.py -v
"""
import numpy as np

from core.metrics.feature_grade import (
    LEVEL_BAD,
    LEVEL_EXCELLENT,
    LEVEL_FAIR,
    LEVEL_GOOD,
    LEVEL_NA,
    grade_class_separation,
    grade_split_mixing,
)


def _separated(n_per: int = 30, dim: int = 16) -> np.ndarray:
    """两组沿正交方向紧密分布的特征，前 n_per 个属第一组。"""
    rng = np.random.RandomState(0)
    a = np.zeros(dim)
    a[0] = 1.0
    b = np.zeros(dim)
    b[1] = 1.0
    emb = np.vstack([a + rng.normal(scale=0.01, size=(n_per, dim)),
                     b + rng.normal(scale=0.01, size=(n_per, dim))])
    return emb


def _mixed(n: int = 60, dim: int = 16) -> np.ndarray:
    """同一高斯分布的特征，任何标签划分都不可分。"""
    return np.random.RandomState(1).normal(size=(n, dim))


# ---------- E：类别可分性 ----------

def test_class_separation_excellent_for_tight_clusters() -> None:
    emb = _separated()
    cls = np.array([0] * 30 + [1] * 30)
    grade = grade_class_separation(emb, cls)
    assert grade.level == LEVEL_EXCELLENT
    assert grade.metric is not None and grade.metric > 0.3


def test_class_separation_bad_for_mixed_classes() -> None:
    emb = _mixed()
    cls = np.arange(60) % 2
    grade = grade_class_separation(emb, cls)
    assert grade.level == LEVEL_BAD
    assert grade.metric is not None and grade.metric < 0.05


def test_class_separation_na_for_single_class() -> None:
    grade = grade_class_separation(_mixed(), np.zeros(60, dtype=int))
    assert grade.level == LEVEL_NA
    assert grade.metric is None
    assert "类别" in grade.detail


def test_class_separation_na_for_too_few_samples() -> None:
    emb = _separated(n_per=4)
    grade = grade_class_separation(emb, np.array([0] * 4 + [1] * 4))
    assert grade.level == LEVEL_NA


def test_class_separation_threshold_override_maps_levels() -> None:
    """阈值可覆盖：把分界抬高后，原本「优秀」的数据落到「良好」。"""
    emb = _separated()
    cls = np.array([0] * 30 + [1] * 30)
    value = grade_class_separation(emb, cls).metric
    grade = grade_class_separation(emb, cls, {
        "plot_e_sil_excellent": value + 0.01,
        "plot_e_sil_good": value - 0.01,
        "plot_e_sil_fair": value - 0.02,
    })
    assert grade.level == LEVEL_GOOD
    grade = grade_class_separation(emb, cls, {
        "plot_e_sil_excellent": value + 0.02,
        "plot_e_sil_good": value + 0.01,
        "plot_e_sil_fair": value - 0.01,
    })
    assert grade.level == LEVEL_FAIR


# ---------- F：划分混合度 ----------

def test_split_mixing_excellent_when_splits_share_scenes() -> None:
    emb = _mixed()
    splits = np.array(["train", "val"] * 30)
    grade = grade_split_mixing(emb, splits)
    assert grade.level == LEVEL_EXCELLENT
    assert grade.metric is not None and grade.metric <= 0.02


def test_split_mixing_bad_when_splits_form_own_clusters() -> None:
    emb = _separated()
    splits = np.array(["train"] * 30 + ["val"] * 30)
    grade = grade_split_mixing(emb, splits)
    assert grade.level == LEVEL_BAD
    assert grade.metric is not None and grade.metric > 0.1


def test_split_mixing_na_for_single_split() -> None:
    grade = grade_split_mixing(_mixed(), np.array(["train"] * 60))
    assert grade.level == LEVEL_NA
    assert grade.metric is None
    assert "划分" in grade.detail


def test_split_mixing_handles_large_sample_by_subsampling() -> None:
    """超过抽样上限的样本量不应卡死，且结果确定。"""
    emb = np.random.RandomState(2).normal(size=(6000, 8))
    splits = np.array(["train", "val", "test"] * 2000)
    first = grade_split_mixing(emb, splits)
    second = grade_split_mixing(emb, splits)
    assert first.level == LEVEL_EXCELLENT
    assert first.metric == second.metric
