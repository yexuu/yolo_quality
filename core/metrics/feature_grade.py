# -*- coding: utf-8 -*-
"""特征空间散点图分级：把 E/F 两张 PCA 散点图「看上去好不好」量化为
差 / 一般 / 良好 / 优秀 四级，供页④ 特征空间直接展示。

使用方法：
    from core.metrics.feature_grade import (
        grade_class_separation, grade_split_mixing)
    e_grade = grade_class_separation(box_emb, cls_array)
    f_grade = grade_split_mixing(img_emb, split_array)
    print(e_grade.level, e_grade.metric, e_grade.detail)

设计说明：与结果页 E/F 维度的多项检查相互独立，本模块只用一个几何
量描述整张散点图——轮廓系数（Silhouette Score，余弦距离）。
E 图以类别为簇：各类别各自成团、团间分离时系数高，越高越好。
F 图以划分（train/val/test）为簇：各划分覆盖相同场景时系数接近
0，某划分单独成团（域偏移）时系数升高，越低越好。在原始 512 维
特征上计算，PCA 2 维只是展示投影；样本超过抽样上限时随机抽样，
避免 O(n²) 的距离计算卡住界面。
"""
import logging
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import silhouette_score

from config.defaults import DEFAULT_THRESHOLDS

logger = logging.getLogger(__name__)

LEVEL_EXCELLENT = "优秀"
LEVEL_GOOD = "良好"
LEVEL_FAIR = "一般"
LEVEL_BAD = "差"
LEVEL_NA = "不适用"

_MIN_SAMPLES = 10        # 少于此数轮廓系数无统计意义
_SAMPLE_CAP = 5000       # 轮廓系数抽样上限，控制 O(n²) 开销


@dataclass
class FeatureGrade:
    """一张散点图的分级结论。

    Attributes:
        level: LEVEL_* 之一。
        metric: 轮廓系数；不适用时为 None。
        detail: 面向用户的一句话说明。
    """

    level: str
    metric: Optional[float]
    detail: str


def _silhouette(emb: np.ndarray, labels: np.ndarray) -> float:
    """计算余弦距离下的轮廓系数，超过抽样上限时固定种子抽样。"""
    sample = _SAMPLE_CAP if len(emb) > _SAMPLE_CAP else None
    return float(silhouette_score(emb, labels, metric="cosine",
                                  sample_size=sample, random_state=0))


def _level_by_cutoffs(value: float, excellent: float, good: float,
                      fair: float, higher_is_better: bool) -> str:
    """按三个分界值把指标映射到四级。"""
    if higher_is_better:
        if value >= excellent:
            return LEVEL_EXCELLENT
        if value >= good:
            return LEVEL_GOOD
        if value >= fair:
            return LEVEL_FAIR
        return LEVEL_BAD
    if value <= excellent:
        return LEVEL_EXCELLENT
    if value <= good:
        return LEVEL_GOOD
    if value <= fair:
        return LEVEL_FAIR
    return LEVEL_BAD


def _merged(thresholds: Optional[Dict]) -> Dict:
    """默认阈值叠加用户覆盖。"""
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)
    return conf


def grade_class_separation(emb: np.ndarray, cls: Sequence[int],
                           thresholds: Optional[Dict] = None
                           ) -> FeatureGrade:
    """E 图分级：以类别为簇的轮廓系数，越高越好。

    Args:
        emb: 形状 (n, d) 的标注框特征。
        cls: 长度 n 的类别编号。
        thresholds: 阈值覆盖，键为 plot_e_sil_*；None 取默认。

    Returns:
        FeatureGrade；类别不足两个或样本不足时级别为不适用。
    """
    labels = np.asarray(cls)
    if len(emb) < _MIN_SAMPLES:
        return FeatureGrade(LEVEL_NA, None,
                            f"有效样本不足 {_MIN_SAMPLES} 个")
    if len(np.unique(labels)) < 2:
        return FeatureGrade(LEVEL_NA, None,
                            "只有一个类别，无法评估类间可分性")
    conf = _merged(thresholds)
    value = _silhouette(emb, labels)
    level = _level_by_cutoffs(
        value, conf["plot_e_sil_excellent"], conf["plot_e_sil_good"],
        conf["plot_e_sil_fair"], higher_is_better=True)
    logger.info("E 图分级 %s（类别轮廓系数 %.3f）", level, value)
    return FeatureGrade(level, value, f"类别轮廓系数 {value:.2f}")


def grade_split_mixing(emb: np.ndarray, splits: Sequence[str],
                       thresholds: Optional[Dict] = None
                       ) -> FeatureGrade:
    """F 图分级：以划分为簇的轮廓系数，越低越好。

    Args:
        emb: 形状 (n, d) 的整图特征。
        splits: 长度 n 的划分名（train/val/test）。
        thresholds: 阈值覆盖，键为 plot_f_sil_*；None 取默认。

    Returns:
        FeatureGrade；划分不足两个或样本不足时级别为不适用。
    """
    labels = np.asarray(splits)
    if len(emb) < _MIN_SAMPLES:
        return FeatureGrade(LEVEL_NA, None,
                            f"有效样本不足 {_MIN_SAMPLES} 个")
    if len(np.unique(labels)) < 2:
        return FeatureGrade(LEVEL_NA, None,
                            "只有一个划分，无法评估跨划分一致性")
    conf = _merged(thresholds)
    value = _silhouette(emb, labels)
    level = _level_by_cutoffs(
        value, conf["plot_f_sil_excellent"], conf["plot_f_sil_good"],
        conf["plot_f_sil_fair"], higher_is_better=False)
    logger.info("F 图分级 %s（划分轮廓系数 %.3f）", level, value)
    return FeatureGrade(level, value, f"划分轮廓系数 {value:.2f}")
