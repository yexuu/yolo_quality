# -*- coding: utf-8 -*-
"""E 维度（标注语义一致性）判定测试，全部使用合成特征，不跑 CLIP。

运行方式：
    python -m pytest tests/test_semantic_consistency.py -v
"""
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from core.discovery import DatasetSpec
from core.metrics.semantic_consistency import check_semantic_consistency
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_NA, LEVEL_PASS, LEVEL_WARN


def _box_row(box_id: int, cls: int, px_area: float = 1000.0,
            error_code: str = "") -> dict:
    return {
        "box_id": box_id, "img_id": box_id, "dataset": "ds",
        "split": "train", "cls": cls, "x_c": 0.5, "y_c": 0.5,
        "w": 0.1, "h": 0.1, "px_area": px_area, "wh_ratio": 1.0,
        "is_out_of_bound": False, "is_touch_edge": False,
        "shape_type": "bbox", "n_vertices": 0, "poly_area": 0.0,
        "poly_self_intersect": False, "line_no": 1,
        "emb_idx": box_id, "error": "", "error_code": error_code,
    }


def _result(boxes: List[dict], emb: np.ndarray) -> ScanResult:
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={"all": (Path("."), Path("."))},
                       class_names=["a", "b"], nc=2,
                       nc_source="data.yaml")
    images = pd.DataFrame(columns=list(IMAGES_COLUMNS))
    return ScanResult(
        images_df=images,
        boxes_df=pd.DataFrame(boxes, columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec, box_emb=emb)


def _level_of(dim, item: str) -> str:
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


def test_no_embeddings_all_na() -> None:
    """未提取特征（box_emb 为 None）时全部子项不适用。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={}, class_names=[], nc=0,
                       nc_source="inferred")
    result = ScanResult(
        images_df=pd.DataFrame(columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)
    dim = check_semantic_consistency(result)
    assert dim.dimension == "E"
    assert len(dim.checks) == 5
    assert all(c.level == LEVEL_NA for c in dim.checks)


def test_has_five_checks() -> None:
    """固定产出 5 个检查项。"""
    boxes = [_box_row(i, 0) for i in range(12)]
    emb = np.random.RandomState(0).normal(size=(12, 512))
    dim = check_semantic_consistency(_result(boxes, emb))
    assert len(dim.checks) == 5


def test_intra_class_split_detected() -> None:
    """同一类别的两团明显分离的高斯簇判为类内语义分裂。"""
    rng = np.random.RandomState(1)
    cluster_a = rng.normal(loc=0.0, scale=0.1, size=(15, 512))
    cluster_b = rng.normal(loc=5.0, scale=0.1, size=(15, 512))
    emb = np.vstack([cluster_a, cluster_b])
    boxes = [_box_row(i, 0) for i in range(30)]
    dim = check_semantic_consistency(_result(boxes, emb))
    assert _level_of(dim, "类内语义分裂") == LEVEL_WARN


def test_single_gaussian_not_split() -> None:
    """单一高斯簇不误报类内语义分裂。"""
    rng = np.random.RandomState(2)
    emb = rng.normal(loc=0.0, scale=0.1, size=(30, 512))
    boxes = [_box_row(i, 0) for i in range(30)]
    dim = check_semantic_consistency(_result(boxes, emb))
    assert _level_of(dim, "类内语义分裂") == LEVEL_PASS


def test_cross_class_confusion_detected() -> None:
    """两个类别的特征簇心高度相似时判为跨类语义混淆。"""
    rng = np.random.RandomState(3)
    base = rng.normal(loc=0.0, scale=0.05, size=(15, 512))
    same_ish = base + rng.normal(scale=0.01, size=(15, 512))
    boxes = ([_box_row(i, 0) for i in range(15)]
            + [_box_row(15 + i, 1) for i in range(15)])
    emb = np.vstack([base, same_ish])
    dim = check_semantic_consistency(_result(boxes, emb))
    assert _level_of(dim, "跨类语义混淆") == LEVEL_WARN


def test_intra_class_outlier_detected() -> None:
    """单框特征远离类别中心时判为类内离群标注。

    正常样本须共享一个语义方向、只带小噪声才是有效的"同类簇"——
    若各正常样本方向各自独立随机（各向同性高斯），512 维空间下
    任意两向量的余弦相似度都会集中趋近于 0（维度诅咒），真假离群
    点到质心的余弦距离反而无法区分，这不是被测算法的缺陷，而是
    合成数据不能反映真实 CLIP 同类特征共享语义方向的聚类特性。
    """
    rng = np.random.RandomState(4)
    base = rng.normal(size=512)
    normal = base + rng.normal(scale=0.05, size=(98, 512))
    outliers = -base + rng.normal(scale=0.05, size=(2, 512))
    emb = np.vstack([normal, outliers])
    boxes = [_box_row(i, 0) for i in range(100)]
    dim = check_semantic_consistency(_result(boxes, emb))
    assert _level_of(dim, "类内离群标注") == LEVEL_WARN


def test_size_bimodal_detected() -> None:
    """同类框像素面积呈明显双峰时判为同类尺寸双峰。"""
    boxes = ([_box_row(i, 0, px_area=100.0) for i in range(15)]
            + [_box_row(15 + i, 0, px_area=100000.0)
               for i in range(15)])
    emb = np.random.RandomState(5).normal(size=(30, 512))
    dim = check_semantic_consistency(_result(boxes, emb))
    assert _level_of(dim, "同类尺寸双峰") == LEVEL_WARN


def test_error_boxes_excluded() -> None:
    """error_code 非空的框不参与聚类比较。"""
    boxes = [_box_row(i, 0, error_code="zero_wh") for i in range(12)]
    emb = np.random.RandomState(6).normal(size=(12, 512))
    dim = check_semantic_consistency(_result(boxes, emb))
    # 全部被排除，等价于无有效框，各项应为通过而非误报
    assert _level_of(dim, "类内语义分裂") == LEVEL_PASS
