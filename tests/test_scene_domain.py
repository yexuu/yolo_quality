# -*- coding: utf-8 -*-
"""F 维度（场景与域适配性）判定测试，全部使用合成特征，不跑 CLIP。

运行方式：
    python -m pytest tests/test_scene_domain.py -v
"""
from pathlib import Path

import numpy as np
import pandas as pd

from core.discovery import DatasetSpec
from core.metrics.scene_domain import check_scene_domain
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_FATAL, LEVEL_NA, LEVEL_PASS, LEVEL_WARN


def _img_row(img_id: int, split: str, emb_idx: int) -> dict:
    return {
        "img_id": img_id, "dataset": "ds", "split": split,
        "img_path": f"{img_id}.jpg", "label_path": f"{img_id}.txt",
        "width": 640, "height": 480, "channels": 3, "file_size": 1,
        "md5": f"m{img_id}", "phash": 0, "gray_mean": 128.0,
        "lap_var": 300.0, "entropy": 7.0, "is_gray": False,
        "is_corrupt": False, "has_label_file": True, "box_count": 1,
        "exif_orientation": 0, "exif_size_mismatch": False,
        "emb_idx": emb_idx, "scan_error": "",
    }


def _result(images, emb) -> ScanResult:
    spec = DatasetSpec(root=Path("."), name="ds", layout="split_inner",
                       splits={"train": (Path("."), Path(".")),
                              "val": (Path("."), Path("."))},
                       class_names=["a"], nc=1,
                       nc_source="data.yaml")
    return ScanResult(
        images_df=pd.DataFrame(images, columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame([], columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec, img_emb=emb)


def _level_of(dim, item: str) -> str:
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


def test_no_embeddings_all_na() -> None:
    """未提取特征时全部子项不适用。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={}, class_names=[], nc=0,
                       nc_source="inferred")
    result = ScanResult(
        images_df=pd.DataFrame(columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)
    dim = check_scene_domain(result)
    assert dim.dimension == "F"
    assert len(dim.checks) == 5
    assert all(c.level in (LEVEL_NA,) for c in dim.checks)


def test_has_five_checks() -> None:
    """固定产出 5 个检查项。"""
    rng = np.random.RandomState(0)
    emb = rng.normal(size=(20, 512))
    images = [_img_row(i, "train", i) for i in range(20)]
    dim = check_scene_domain(_result(images, emb))
    assert len(dim.checks) == 5


def test_single_domain_dominant_warns() -> None:
    """单一簇占比超过阈值时判为域覆盖单一。"""
    rng = np.random.RandomState(1)
    main = rng.normal(loc=0.0, scale=0.05, size=(90, 512))
    minor = rng.normal(loc=10.0, scale=0.05, size=(10, 512))
    emb = np.vstack([main, minor])
    images = [_img_row(i, "train", i) for i in range(100)]
    dim = check_scene_domain(_result(images, emb),
                             thresholds={"f_domain_k": 2})
    assert _level_of(dim, "域覆盖单一") == LEVEL_WARN


def test_balanced_domains_pass() -> None:
    """多个规模接近的簇不触发域覆盖单一或域簇失衡。"""
    rng = np.random.RandomState(2)
    clusters = [rng.normal(loc=float(i) * 8.0, scale=0.05,
                           size=(25, 512)) for i in range(4)]
    emb = np.vstack(clusters)
    images = [_img_row(i, "train", i) for i in range(100)]
    dim = check_scene_domain(_result(images, emb),
                             thresholds={"f_domain_k": 4})
    assert _level_of(dim, "域覆盖单一") == LEVEL_PASS
    assert _level_of(dim, "域簇样本量失衡") == LEVEL_PASS


def test_cross_split_domain_inconsistency_fatal() -> None:
    """train 全落一簇、val 全落另一簇时判为跨划分不一致（严重）。"""
    rng = np.random.RandomState(3)
    train_emb = rng.normal(loc=0.0, scale=0.05, size=(20, 512))
    val_emb = rng.normal(loc=10.0, scale=0.05, size=(20, 512))
    emb = np.vstack([train_emb, val_emb])
    images = ([_img_row(i, "train", i) for i in range(20)]
             + [_img_row(20 + i, "val", 20 + i) for i in range(20)])
    dim = check_scene_domain(_result(images, emb),
                             thresholds={"f_domain_k": 2})
    assert _level_of(dim, "域簇跨划分一致性") == LEVEL_FATAL


def test_reference_set_not_configured_is_na() -> None:
    """未提供参考集时该项标注不适用。"""
    rng = np.random.RandomState(4)
    emb = rng.normal(size=(20, 512))
    images = [_img_row(i, "train", i) for i in range(20)]
    dim = check_scene_domain(_result(images, emb))
    assert _level_of(dim, "与参考集的域差异") == LEVEL_NA


def test_reference_set_far_warns() -> None:
    """参考集特征分布与数据集差异过大时告警。"""
    rng = np.random.RandomState(5)
    emb = rng.normal(loc=0.0, scale=0.05, size=(20, 512))
    reference = rng.normal(loc=15.0, scale=0.05, size=(20, 512))
    images = [_img_row(i, "train", i) for i in range(20)]
    dim = check_scene_domain(_result(images, emb),
                             thresholds={"f_domain_k": 2},
                             reference_emb=reference)
    assert _level_of(dim, "与参考集的域差异") == LEVEL_WARN
