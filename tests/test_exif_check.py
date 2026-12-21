# -*- coding: utf-8 -*-
"""I 维度（EXIF 方向标记）判定测试。

运行命令：python -m pytest tests/test_exif_check.py -v
"""
from pathlib import Path
from typing import List

import pandas as pd

from core.discovery import DatasetSpec
from core.metrics.exif_check import check_exif
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_FATAL, LEVEL_PASS, LEVEL_WARN


def _img_row(img_id: int, orientation: int = 0,
             mismatch: bool = False) -> dict:
    """构造一行 images_df。

    Args:
        img_id: 图片 ID。
        orientation: EXIF 方向标记。
        mismatch: 是否尺寸不一致。

    Returns:
        包含所有必要字段的行字典。
    """
    return {
        "img_id": img_id, "dataset": "ds", "split": "train",
        "img_path": f"{img_id}.jpg", "label_path": f"{img_id}.txt",
        "width": 100, "height": 100, "channels": 3,
        "file_size": 1000, "md5": f"m{img_id}", "phash": img_id,
        "gray_mean": 128.0, "lap_var": 300.0, "entropy": 7.0,
        "is_gray": False, "is_corrupt": False,
        "has_label_file": True, "box_count": 1,
        "exif_orientation": orientation,
        "exif_size_mismatch": mismatch,
        "emb_idx": -1, "scan_error": "",
    }


def _result(images: List[dict]) -> ScanResult:
    """组装只含 images_df 的 ScanResult。

    Args:
        images: 图片行列表。

    Returns:
        ScanResult 实例。
    """
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={"all": (Path("."), Path("."))},
                       class_names=["a"], nc=1,
                       nc_source="data.yaml")
    return ScanResult(
        images_df=pd.DataFrame(images, columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame([], columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)


def _level_of(dim, item: str) -> str:
    """取出指定检查项的级别。

    Args:
        dim: DimensionResult 实例。
        item: 检查项名称。

    Returns:
        级别字符串。

    Raises:
        AssertionError: 如果未找到检查项。
    """
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


def test_no_exif_passes() -> None:
    """无 EXIF 的数据集满分。"""
    dim = check_exif(_result([_img_row(0), _img_row(1)]))
    assert dim.dimension == "I"
    assert dim.score() == 1.0
    assert dim.has_fatal() is False


def test_orientation_1_passes() -> None:
    """Orientation=1 为正向，不告警。"""
    dim = check_exif(_result([_img_row(0, orientation=1)]))
    assert _level_of(dim, "存在 EXIF 旋转标记") == LEVEL_PASS


def test_orientation_other_warns() -> None:
    """Orientation 为 3 等值时告警。"""
    dim = check_exif(_result([_img_row(0, orientation=3)]))
    assert _level_of(dim, "存在 EXIF 旋转标记") == LEVEL_WARN


def test_size_mismatch_is_fatal() -> None:
    """解码尺寸随 EXIF 变化判为严重，触发熔断。"""
    dim = check_exif(_result(
        [_img_row(0, orientation=6, mismatch=True)]))
    assert _level_of(dim, "解码尺寸随 EXIF 变化") == LEVEL_FATAL
    assert dim.has_fatal() is True


def test_findings_list_files() -> None:
    """问题记录列出具体文件，供人工核查。"""
    dim = check_exif(_result([
        _img_row(0, orientation=6, mismatch=True),
        _img_row(1),
    ]))
    for check in dim.checks:
        if check.item == "解码尺寸随 EXIF 变化":
            assert len(check.findings) == 1
            assert check.findings[0].file == "0.jpg"
            return
    raise AssertionError("未找到尺寸不一致检查项")


def test_empty_images_passes() -> None:
    """无图片时不报错。"""
    dim = check_exif(_result([]))
    assert dim.has_fatal() is False
    assert len(dim.checks) == 2
