# -*- coding: utf-8 -*-
"""B 维度（标注合法性）判定测试。

运行方式：
    cd /path/to/yolo_quality
    python -m pytest tests/test_label_validity.py -v
"""
from pathlib import Path
from typing import List, Optional

import pandas as pd

from core.discovery import DatasetSpec
from core.metrics.label_validity import check_label_validity
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_FATAL, LEVEL_NA, LEVEL_PASS, LEVEL_WARN


def _img_row(img_id: int, **kwargs) -> dict:
    """构造一行 images_df，未指定字段取健康默认值。"""
    row = {
        "img_id": img_id, "dataset": "ds", "split": "train",
        "img_path": f"{img_id}.jpg", "label_path": f"{img_id}.txt",
        "width": 100, "height": 100, "channels": 3,
        "file_size": 1000, "md5": f"m{img_id}", "phash": img_id,
        "gray_mean": 128.0, "lap_var": 300.0, "entropy": 7.0,
        "is_gray": False, "is_corrupt": False,
        "has_label_file": True, "box_count": 1,
        "exif_orientation": 0, "exif_size_mismatch": False,
        "emb_idx": -1, "scan_error": "",
    }
    row.update(kwargs)
    return row


def _box_row(box_id: int, img_id: int, **kwargs) -> dict:
    """构造一行 boxes_df，未指定字段取健康默认值。"""
    row = {
        "box_id": box_id, "img_id": img_id, "dataset": "ds",
        "split": "train", "cls": 0, "x_c": 0.5, "y_c": 0.5,
        "w": 0.2, "h": 0.2, "px_area": 400.0, "wh_ratio": 1.0,
        "is_out_of_bound": False, "is_touch_edge": False,
        "shape_type": "bbox", "n_vertices": 0, "poly_area": 0.0,
        "poly_self_intersect": False, "line_no": 1, "emb_idx": -1,
        "error": "", "error_code": "",
    }
    row.update(kwargs)
    return row


def _result(images: List[dict], boxes: List[dict], nc: int = 2,
            nc_source: str = "data.yaml",
            orphans: Optional[List[Path]] = None) -> ScanResult:
    """组装 ScanResult。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={"all": (Path("."), Path("."))},
                       class_names=["a", "b"], nc=nc,
                       nc_source=nc_source)
    return ScanResult(
        images_df=pd.DataFrame(images, columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(boxes, columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec,
        orphan_labels=list(orphans or []))


def _level_of(dim, item: str) -> str:
    """取出指定检查项的级别。"""
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


def test_all_healthy_passes() -> None:
    """健康数据集 B 维度满分。"""
    dim = check_label_validity(
        _result([_img_row(0)], [_box_row(0, 0)]))
    assert dim.dimension == "B"
    assert dim.score() == 1.0
    assert dim.has_fatal() is False


def test_format_error_is_fatal() -> None:
    """词法错误判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0, error_code="lex")]))
    assert _level_of(dim, "txt 格式错误") == LEVEL_FATAL
    assert dim.has_fatal() is True


def test_token_error_is_fatal() -> None:
    """token 数不符判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0, error_code="token")]))
    assert _level_of(dim, "txt 格式错误") == LEVEL_FATAL


def test_class_out_of_range_is_fatal() -> None:
    """类别号大于等于 nc 判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0, cls=5)], nc=2))
    assert _level_of(dim, "类别号越界") == LEVEL_FATAL


def test_negative_class_is_fatal() -> None:
    """类别号为负判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)],
        [_box_row(0, 0, cls=-1, error_code="neg_cls")], nc=2))
    assert _level_of(dim, "类别号越界") == LEVEL_FATAL


def test_class_check_na_when_nc_inferred() -> None:
    """nc 由推断得来时，类别越界判为不适用而非通过。

    失去权威类别数后报「通过」就是假阴性，必须显式标为不适用。
    """
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0, cls=99)],
        nc=100, nc_source="inferred"))
    assert _level_of(dim, "类别号越界") == LEVEL_NA


def test_na_excluded_from_score() -> None:
    """不适用项不拉低维度得分。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0)],
        nc=2, nc_source="inferred"))
    assert dim.score() == 1.0


def test_out_of_bound_is_fatal() -> None:
    """坐标越界判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0, is_out_of_bound=True)]))
    assert _level_of(dim, "归一化坐标越界") == LEVEL_FATAL


def test_zero_wh_is_fatal() -> None:
    """零面积框判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0, error_code="zero_wh")]))
    assert _level_of(dim, "零面积或负宽高框") == LEVEL_FATAL


def test_orphan_label_is_fatal() -> None:
    """有标注无图片判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0)],
        orphans=[Path("ghost.txt")]))
    assert _level_of(dim, "有标注无图片") == LEVEL_FATAL


def test_unlabeled_image_low_ratio_passes() -> None:
    """少量未标注图属正常负样本，不告警。"""
    images = [_img_row(i) for i in range(10)]
    images[0]["has_label_file"] = False
    images[0]["box_count"] = 0
    boxes = [_box_row(i, i) for i in range(1, 10)]
    dim = check_label_validity(_result(images, boxes))
    assert _level_of(dim, "未标注图") == LEVEL_PASS


def test_unlabeled_image_high_ratio_warns() -> None:
    """未标注图占比过高时告警。"""
    images = [_img_row(i, has_label_file=False, box_count=0)
              for i in range(10)]
    dim = check_label_validity(_result(images, []))
    assert _level_of(dim, "未标注图") == LEVEL_WARN


def test_encoding_issue_warns() -> None:
    """BOM 等编码异常判为告警。"""
    dim = check_label_validity(_result(
        [_img_row(0, scan_error="文件含 UTF-8 BOM")],
        [_box_row(0, 0)]))
    assert _level_of(dim, "文件编码异常") == LEVEL_WARN


def test_findings_carry_location() -> None:
    """问题记录携带文件与行号，供界面定位。"""
    dim = check_label_validity(_result(
        [_img_row(0)],
        [_box_row(0, 0, is_out_of_bound=True, line_no=7)]))
    for check in dim.checks:
        if check.item == "归一化坐标越界":
            assert check.findings
            assert check.findings[0].line_no == 7
            assert check.findings[0].file == "0.txt"
            return
    raise AssertionError("未找到坐标越界检查项")


def test_empty_dataset_has_seven_checks() -> None:
    """无论数据如何，固定产出 7 个检查项。"""
    dim = check_label_validity(_result([_img_row(0)], []))
    assert len(dim.checks) == 7
