# -*- coding: utf-8 -*-
"""F 维度：场景与域适配性判定，基于 img_emb 的场景域聚类分析。

使用方法：
    from core.metrics.scene_domain import check_scene_domain
    dim = check_scene_domain(scan_result)

设计说明：域簇跨划分一致性复用 D 维度的 js_divergence 实现——类别
分布可以完全一致，但若 train 全是白天场景、val 全是夜晚场景，
验证结果毫无意义，这类问题只有在特征空间才看得见，是本维度最有
价值的一项。img_emb 为 None（特征提取阶段未运行）时，全部子项
标记为「不适用」。
"""
import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.cluster import KMeans

from config.defaults import DEFAULT_THRESHOLDS
from core.metrics.distribution import js_divergence
from core.scanner import ScanResult
from core.verdict import (
    LEVEL_FATAL,
    LEVEL_NA,
    LEVEL_PASS,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    make_check,
)

logger = logging.getLogger(__name__)

_ITEMS = ("场景域聚类", "域覆盖单一", "域簇样本量失衡",
         "域簇跨划分一致性", "与参考集的域差异")


def _valid_images(result: ScanResult):
    """取出已提特征的图片子表；特征不可用时返回 None。"""
    if result.img_emb is None:
        return None
    images = result.images_df
    return images[images["emb_idx"] >= 0]


def _fit_domains(emb: np.ndarray, k: int) -> np.ndarray:
    """对整图特征做 KMeans 聚类，k 大于样本数时自动降为样本数。"""
    k = max(1, min(k, len(emb)))
    if k <= 1:
        return np.zeros(len(emb), dtype=int)
    return KMeans(n_clusters=k, n_init=10,
                 random_state=0).fit_predict(emb)


def _check_cluster_overview(labels: np.ndarray) -> CheckResult:
    """场景域聚类：仅展示簇数与规模分布，不判级。"""
    item = "场景域聚类"
    sizes = np.bincount(labels)
    detail = f"{len(sizes)} 个域簇，规模 {sorted(sizes.tolist())}"
    return make_check(item, LEVEL_NA, detail)


def _check_dominant(labels: np.ndarray, conf: Dict) -> CheckResult:
    """域覆盖单一：单一簇占比超阈值时告警（泛化风险）。"""
    item = "域覆盖单一"
    sizes = np.bincount(labels)
    ratio = float(sizes.max()) / len(labels)
    detail = f"最大簇占比 {ratio:.1%}"
    level = (LEVEL_WARN if ratio > conf["f_domain_dominant_ratio_warn"]
             else LEVEL_PASS)
    return make_check(item, level, detail)


def _check_imbalance(labels: np.ndarray, conf: Dict) -> CheckResult:
    """域簇样本量失衡：最大簇/最小簇超阈值时告警。"""
    item = "域簇样本量失衡"
    sizes = np.bincount(labels)
    sizes = sizes[sizes > 0]
    ratio = float(sizes.max()) / float(sizes.min())
    detail = f"最大簇/最小簇 = {ratio:.1f}"
    level = (LEVEL_WARN
             if ratio > conf["f_domain_imbalance_ratio_warn"]
             else LEVEL_PASS)
    return make_check(item, level, detail)


def _check_cross_split(images, labels: np.ndarray,
                       conf: Dict) -> CheckResult:
    """域簇跨划分一致性：各域簇在各划分的占比分布做 JS 散度。"""
    item = "域簇跨划分一致性"
    splits = sorted(images["split"].unique())
    if len(splits) < 2:
        return make_check(item, LEVEL_NA, "划分不足两个，不适用")
    n_clusters = int(labels.max()) + 1 if len(labels) else 0
    groups: Dict[str, List[float]] = {}
    for split in splits:
        mask = (images["split"] == split).to_numpy()
        hist = np.bincount(labels[mask], minlength=n_clusters)
        groups[split] = hist.astype(float).tolist()
    names = list(groups)
    worst = 0.0
    worst_pair = ""
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            value = js_divergence(groups[names[i]], groups[names[j]])
            if value > worst:
                worst, worst_pair = value, f"{names[i]} vs {names[j]}"
    detail = f"最大 JS 散度 {worst:.3f}（{worst_pair}）"
    if worst > conf["js_fatal_thresh"]:
        return make_check(item, LEVEL_FATAL, detail)
    if worst > conf["js_warn_thresh"]:
        return make_check(item, LEVEL_WARN, detail)
    return make_check(item, LEVEL_PASS, detail)


def _check_reference(emb: np.ndarray, labels: np.ndarray,
                     model_k: int, reference_emb: Optional[np.ndarray],
                     conf: Dict) -> CheckResult:
    """与参考集的域差异：参考集图片分配到已有簇后比较占比分布。"""
    item = "与参考集的域差异"
    if reference_emb is None or len(reference_emb) == 0:
        return make_check(item, LEVEL_NA, "未配置参考集，不适用")
    centers = np.array([
        emb[labels == c].mean(axis=0)
        for c in range(int(labels.max()) + 1)])
    ref_labels = np.array([
        int(np.argmax(centers @ vec
                      / (np.linalg.norm(centers, axis=1)
                         * np.linalg.norm(vec) + 1e-12)))
        for vec in reference_emb])
    dataset_hist = np.bincount(
        labels, minlength=len(centers)).astype(float).tolist()
    ref_hist = np.bincount(
        ref_labels, minlength=len(centers)).astype(float).tolist()
    dist = js_divergence(dataset_hist, ref_hist)
    detail = f"数据集与参考集域分布 JS 散度 {dist:.3f}"
    level = (LEVEL_WARN if dist > conf["f_reference_dist_warn"]
             else LEVEL_PASS)
    return make_check(item, level, detail)


def check_scene_domain(result: ScanResult,
                       thresholds: Optional[Dict] = None,
                       reference_emb: Optional[np.ndarray] = None
                       ) -> DimensionResult:
    """执行 F 维度（场景与域适配性）的全部检查。

    Args:
        result: 扫描结果，须已跑过 core.embedder.extract_embeddings
            才有实质判定；未跑时全部子项为「不适用」。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。
        reference_emb: 用户指定的部署场景参考集整图特征，形状
            (m, 512)；None 表示未配置，对应子项标不适用。

    Returns:
        DimensionResult 实例，固定含 5 个检查项。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)

    images = _valid_images(result)
    if images is None or images.empty:
        checks = [make_check(item, LEVEL_NA, "未提取语义特征，不适用")
                 for item in _ITEMS]
        return DimensionResult("F", checks)

    emb = result.img_emb[images["emb_idx"].to_numpy()]
    labels = _fit_domains(emb, conf["f_domain_k"])

    checks = [
        _check_cluster_overview(labels),
        _check_dominant(labels, conf),
        _check_imbalance(labels, conf),
        _check_cross_split(images, labels, conf),
        _check_reference(emb, labels, conf["f_domain_k"],
                         reference_emb, conf),
    ]
    dim = DimensionResult("F", checks)
    logger.info("F 维度判定完成：得分 %s，严重项 %s",
               dim.score(), dim.fatal_items())
    return dim
