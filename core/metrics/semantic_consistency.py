# -*- coding: utf-8 -*-
"""E 维度：标注语义一致性判定，基于 box_emb 的类别内/类别间聚类
分析。

使用方法：
    from core.metrics.semantic_consistency import (
        check_semantic_consistency)
    dim = check_semantic_consistency(scan_result)

设计说明：全部子项只在 emb_idx >= 0（已成功提取特征）且
error_code 为空（标注本身合法）的框之间比较。box_emb 为 None
（特征提取阶段未运行）时，全部子项标记为「不适用」而非「通过」——
「没跑」与「跑了没问题」是两回事，直接给通过分会虚报健康度。

采样声明：无 GPU 环境下 core/embedder.py 已按类采样至多
clip_sample_per_class 个框，本模块只消费采样后的结果，不重复采样，
界面须自行说明该情形下结论是「线索」而非「判据」。
"""
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from config.defaults import DEFAULT_THRESHOLDS
from core.scanner import ScanResult
from core.verdict import (
    LEVEL_NA,
    LEVEL_PASS,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    Finding,
    make_check,
)

logger = logging.getLogger(__name__)

_MIN_CLUSTER_SAMPLES = 10   # 少于此数做二分聚类无统计意义
_ITEMS = ("类内语义分裂", "跨类语义混淆", "类内离群标注",
         "同类尺寸双峰", "单图内同类尺寸离群")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个向量的余弦相似度，模长为 0 时返回 0。"""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _valid_boxes(result: ScanResult) -> Optional[pd.DataFrame]:
    """取出已提特征且标注合法的框子表；特征不可用时返回 None。"""
    if result.box_emb is None:
        return None
    boxes = result.boxes_df
    return boxes[(boxes["emb_idx"] >= 0) & (boxes["cls"] >= 0)
                & (boxes["error_code"] == "")]


def _check_intra_class_split(boxes: pd.DataFrame, emb: np.ndarray,
                             conf: Dict) -> CheckResult:
    """类内语义分裂：每类做 KMeans(k=2)，轮廓系数与簇心余弦距离
    同时超阈值才判定该类内部存在两种语义标准。"""
    item = "类内语义分裂"
    findings: List[Finding] = []
    for cls_id, group in boxes.groupby("cls"):
        if len(group) < _MIN_CLUSTER_SAMPLES:
            continue
        vectors = emb[group["emb_idx"].to_numpy()]
        labels = KMeans(n_clusters=2, n_init=10,
                        random_state=0).fit_predict(vectors)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(vectors, labels)
        if score <= conf["e_silhouette_thresh"]:
            continue
        center_0 = vectors[labels == 0].mean(axis=0)
        center_1 = vectors[labels == 1].mean(axis=0)
        cos_dist = 1.0 - _cosine(center_0, center_1)
        if cos_dist <= conf["e_cluster_cos_dist_thresh"]:
            continue
        findings.append(Finding(
            item=item, level=LEVEL_WARN,
            detail=(f"类别 {cls_id} 轮廓系数 {score:.2f}，"
                   f"簇心余弦距离 {cos_dist:.2f}")))
    if not findings:
        return make_check(item, LEVEL_PASS, "各类别内部语义一致")
    return make_check(item, LEVEL_WARN,
                      f"{len(findings)} 个类别疑似语义分裂", findings)


def _class_centers(boxes: pd.DataFrame,
                   emb: np.ndarray) -> Dict[int, np.ndarray]:
    """计算每个类别的特征均值向量。"""
    centers: Dict[int, np.ndarray] = {}
    for cls_id, group in boxes.groupby("cls"):
        centers[int(cls_id)] = emb[
            group["emb_idx"].to_numpy()].mean(axis=0)
    return centers


def _check_cross_class_confusion(boxes: pd.DataFrame,
                                 emb: np.ndarray,
                                 conf: Dict) -> CheckResult:
    """跨类语义混淆：两个类别的特征簇心余弦相似度过高。"""
    item = "跨类语义混淆"
    centers = _class_centers(boxes, emb)
    ids = sorted(centers)
    findings: List[Finding] = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            sim = _cosine(centers[ids[i]], centers[ids[j]])
            if sim > conf["e_cross_class_cos_sim_thresh"]:
                findings.append(Finding(
                    item=item, level=LEVEL_WARN,
                    detail=(f"类别 {ids[i]} 与 {ids[j]} 簇心余弦"
                           f"相似度 {sim:.2f}")))
    if not findings:
        return make_check(item, LEVEL_PASS, "各类别语义可区分")
    return make_check(item, LEVEL_WARN,
                      f"{len(findings)} 对类别疑似混淆", findings)


def _check_intra_class_outlier(boxes: pd.DataFrame, emb: np.ndarray,
                               conf: Dict) -> CheckResult:
    """类内离群标注：单框特征与类别中心余弦距离超过均值+3σ。"""
    item = "类内离群标注"
    total = len(boxes)
    if total == 0:
        return make_check(item, LEVEL_PASS, "无可统计框")
    outlier_rows = []
    for cls_id, group in boxes.groupby("cls"):
        if len(group) < _MIN_CLUSTER_SAMPLES:
            continue
        idx = group["emb_idx"].to_numpy()
        vectors = emb[idx]
        center = vectors.mean(axis=0)
        dists = np.array([1.0 - _cosine(v, center) for v in vectors])
        mean, std = dists.mean(), dists.std()
        cutoff = mean + conf["e_outlier_sigma"] * std
        mask = dists > cutoff
        for row_id, is_out in zip(group["box_id"], mask):
            if is_out:
                outlier_rows.append(row_id)
    ratio = len(outlier_rows) / total
    if ratio <= conf["e_outlier_ratio_warn"]:
        return make_check(
            item, LEVEL_PASS,
            f"{len(outlier_rows)}/{total}（{ratio:.1%}）")
    findings = [Finding(item=item, level=LEVEL_WARN,
                        detail="疑似标错类别")
               for _ in outlier_rows[:500]]
    return make_check(
        item, LEVEL_WARN,
        f"{len(outlier_rows)}/{total}（{ratio:.1%}）", findings)


def _check_size_bimodal(boxes: pd.DataFrame,
                        conf: Dict) -> CheckResult:
    """同类尺寸双峰：同类框对数面积做 KMeans(k=2)，轮廓系数超阈值
    提示「标整车 vs 标车头」这类两套标注标准并存的问题。"""
    item = "同类尺寸双峰"
    findings: List[Finding] = []
    for cls_id, group in boxes.groupby("cls"):
        areas = group[group["px_area"] > 0]["px_area"]
        if len(areas) < _MIN_CLUSTER_SAMPLES:
            continue
        log_area = np.log10(areas.to_numpy()).reshape(-1, 1)
        labels = KMeans(n_clusters=2, n_init=10,
                        random_state=0).fit_predict(log_area)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(log_area, labels)
        if score > conf["e_silhouette_thresh"]:
            findings.append(Finding(
                item=item, level=LEVEL_WARN,
                detail=f"类别 {cls_id} 尺寸双峰，轮廓系数 {score:.2f}"))
    if not findings:
        return make_check(item, LEVEL_PASS, "各类别尺寸分布单峰")
    return make_check(item, LEVEL_WARN,
                      f"{len(findings)} 个类别尺寸双峰", findings)


def _check_size_outlier_in_image(boxes: pd.DataFrame,
                                 conf: Dict) -> CheckResult:
    """单图内同类尺寸离群：同图同类框面积最大/最小比超阈值。"""
    item = "单图内同类尺寸离群"
    total = len(boxes)
    if total == 0:
        return make_check(item, LEVEL_PASS, "无可统计框")
    hit_ids = []
    grouped = boxes[boxes["px_area"] > 0].groupby(["img_id", "cls"])
    for _, group in grouped:
        if len(group) < 2:
            continue
        ratio = group["px_area"].max() / group["px_area"].min()
        if ratio > conf["e_size_bimodal_ratio_thresh"]:
            hit_ids.extend(group["box_id"].tolist())
    ratio_all = len(hit_ids) / total
    if ratio_all <= conf["e_size_bimodal_ratio_warn"]:
        return make_check(
            item, LEVEL_PASS,
            f"{len(hit_ids)}/{total}（{ratio_all:.1%}）")
    findings = [Finding(item=item, level=LEVEL_WARN,
                        detail="同图同类尺寸差异过大")
               for _ in hit_ids[:500]]
    return make_check(
        item, LEVEL_WARN,
        f"{len(hit_ids)}/{total}（{ratio_all:.1%}）", findings)


def check_semantic_consistency(result: ScanResult,
                               thresholds: Optional[Dict] = None
                               ) -> DimensionResult:
    """执行 E 维度（标注语义一致性）的全部检查。

    Args:
        result: 扫描结果，须已跑过 core.embedder.extract_embeddings
            才有实质判定；未跑时全部子项为「不适用」。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。

    Returns:
        DimensionResult 实例，固定含 5 个检查项。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)

    boxes = _valid_boxes(result)
    if boxes is None:
        checks = [make_check(item, LEVEL_NA, "未提取语义特征，不适用")
                 for item in _ITEMS]
        return DimensionResult("E", checks)

    emb = result.box_emb
    checks = [
        _check_intra_class_split(boxes, emb, conf),
        _check_cross_class_confusion(boxes, emb, conf),
        _check_intra_class_outlier(boxes, emb, conf),
        _check_size_bimodal(boxes, conf),
        _check_size_outlier_in_image(boxes, conf),
    ]
    dim = DimensionResult("E", checks)
    logger.info("E 维度判定完成：得分 %s", dim.score())
    return dim
