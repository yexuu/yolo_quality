# -*- coding: utf-8 -*-
"""C 维度（标注几何合理性）判定测试。

运行方式：
    python -m pytest tests/test_label_geometry.py -v
"""
from pathlib import Path
from typing import List, Optional

import pandas as pd
import pytest

from core.discovery import DatasetSpec
from core.metrics.label_geometry import box_iou, check_label_geometry
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_FATAL, LEVEL_NA, LEVEL_PASS, LEVEL_WARN


def _img_row(img_id: int, box_count: int = 1) -> dict:
    """构造一行 images_df。"""
    return {
        "img_id": img_id, "dataset": "ds", "split": "train",
        "img_path": f"{img_id}.jpg", "label_path": f"{img_id}.txt",
        "width": 640, "height": 480, "channels": 3,
        "file_size": 1000, "md5": f"m{img_id}", "phash": img_id,
        "gray_mean": 128.0, "lap_var": 300.0, "entropy": 7.0,
        "is_gray": False, "is_corrupt": False,
        "has_label_file": True, "box_count": box_count,
        "exif_orientation": 0, "exif_size_mismatch": False,
        "emb_idx": -1, "scan_error": "",
    }


def _box_row(box_id: int, img_id: int = 0, **kwargs) -> dict:
    """构造一行健康的 boxes_df。"""
    row = {
        "box_id": box_id, "img_id": img_id, "dataset": "ds",
        "split": "train", "cls": 0, "x_c": 0.5, "y_c": 0.5,
        "w": 0.2, "h": 0.2, "px_area": 12288.0, "wh_ratio": 1.33,
        "is_out_of_bound": False, "is_touch_edge": False,
        "shape_type": "bbox", "n_vertices": 0, "poly_area": 0.0,
        "poly_self_intersect": False, "line_no": 1, "emb_idx": -1,
        "error": "", "error_code": "",
    }
    row.update(kwargs)
    return row


def _result(boxes: List[dict], task_type: str = "detect",
            images: Optional[List[dict]] = None) -> ScanResult:
    """组装 ScanResult。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={"all": (Path("."), Path("."))},
                       class_names=["a"], nc=1,
                       nc_source="data.yaml")
    img_rows = images if images is not None else [_img_row(0)]
    return ScanResult(
        images_df=pd.DataFrame(img_rows, columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(boxes, columns=list(BOXES_COLUMNS)),
        task_type=task_type, spec=spec)


def _level_of(dim: object, item: str) -> str:
    """取出指定检查项的级别。"""
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


# ---------- IoU ----------

def test_iou_identical_is_one() -> None:
    """完全重合的两个框 IoU 为 1。"""
    box = (0.5, 0.5, 0.2, 0.2)
    assert box_iou(box, box) == pytest.approx(1.0)


def test_iou_disjoint_is_zero() -> None:
    """完全不相交的两个框 IoU 为 0。"""
    assert box_iou((0.1, 0.1, 0.1, 0.1),
                   (0.9, 0.9, 0.1, 0.1)) == pytest.approx(0.0)


def test_iou_half_overlap() -> None:
    """半重叠时 IoU 为 1/3。"""
    left = (0.25, 0.5, 0.5, 0.5)
    right = (0.5, 0.5, 0.5, 0.5)
    assert box_iou(left, right) == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_iou_zero_size_is_zero() -> None:
    """零面积框的 IoU 为 0，不得除零。"""
    assert box_iou((0.5, 0.5, 0.0, 0.2),
                   (0.5, 0.5, 0.2, 0.2)) == 0.0


# ---------- 检测框检查项 ----------

def test_healthy_boxes_full_score() -> None:
    """健康标注 C 维度满分。

    20 个框按 5×4 网格铺开、两两不相交。不能沿用 _box_row 的默认
    坐标——默认全部落在 (0.5, 0.5, 0.2, 0.2) 且同图同类，按定义就是
    互为重复框，会真的触发「同类高 IoU 重复框」告警。
    """
    boxes = [_box_row(i,
                      x_c=0.1 + (i % 5) * 0.2,
                      y_c=0.125 + (i // 5) * 0.25)
             for i in range(20)]
    dim = check_label_geometry(
        _result(boxes, images=[_img_row(0, box_count=20)]))
    assert dim.dimension == "C"
    assert dim.score() == 1.0


def test_tiny_object_warns() -> None:
    """极小目标占比超过 10% 时告警。"""
    boxes = [_box_row(i) for i in range(10)]
    for i in range(3):
        boxes[i]["px_area"] = 20.0
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "极小目标") == LEVEL_WARN


def test_extreme_wh_ratio_warns() -> None:
    """异常宽高比占比超过 5% 时告警。"""
    boxes = [_box_row(i) for i in range(10)]
    boxes[0]["wh_ratio"] = 30.0
    boxes[1]["wh_ratio"] = 0.02
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "异常宽高比") == LEVEL_WARN


def test_duplicate_box_warns() -> None:
    """同图同类高 IoU 重复框告警。"""
    boxes = [
        _box_row(0, 0, cls=0, x_c=0.5, y_c=0.5, w=0.2, h=0.2),
        _box_row(1, 0, cls=0, x_c=0.5, y_c=0.5, w=0.2, h=0.2),
    ]
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "同类高 IoU 重复框") == LEVEL_WARN


def test_different_class_not_duplicate() -> None:
    """不同类别的重合框不算重复。"""
    boxes = [
        _box_row(0, 0, cls=0, x_c=0.5, y_c=0.5, w=0.2, h=0.2),
        _box_row(1, 0, cls=1, x_c=0.5, y_c=0.5, w=0.2, h=0.2),
    ]
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "同类高 IoU 重复框") == LEVEL_PASS


def test_different_image_not_duplicate() -> None:
    """不同图片的相同框不算重复。"""
    boxes = [
        _box_row(0, 0, x_c=0.5, y_c=0.5, w=0.2, h=0.2),
        _box_row(1, 1, x_c=0.5, y_c=0.5, w=0.2, h=0.2),
    ]
    dim = check_label_geometry(
        _result(boxes, images=[_img_row(0), _img_row(1)]))
    assert _level_of(dim, "同类高 IoU 重复框") == LEVEL_PASS


def test_containment_warns() -> None:
    """同类框完全包含时告警。"""
    boxes = [
        _box_row(0, 0, cls=0, x_c=0.5, y_c=0.5, w=0.6, h=0.6),
        _box_row(1, 0, cls=0, x_c=0.5, y_c=0.5, w=0.1, h=0.1),
    ]
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "同类框完全包含") == LEVEL_WARN


def test_touch_edge_warns() -> None:
    """贴边截断占比超过 20% 时告警。"""
    boxes = [_box_row(i) for i in range(10)]
    for i in range(3):
        boxes[i]["is_touch_edge"] = True
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "贴边截断") == LEVEL_WARN


def test_dense_image_warns() -> None:
    """单图框数超过阈值时告警。"""
    boxes = [_box_row(i, 0) for i in range(150)]
    dim = check_label_geometry(
        _result(boxes, images=[_img_row(0, box_count=150)]))
    assert _level_of(dim, "密集遮挡区") == LEVEL_WARN


# ---------- 分割专属检查项 ----------

def test_polygon_checks_na_for_detect() -> None:
    """检测数据集的多边形检查项标为不适用，不计入分母。"""
    dim = check_label_geometry(_result([_box_row(0)],
                                       task_type="detect"))
    assert _level_of(dim, "多边形顶点数不足") == LEVEL_NA
    assert dim.score() == 1.0


def test_polygon_few_vertices_fatal() -> None:
    """分割数据集顶点数不足判为严重。"""
    boxes = [_box_row(0, shape_type="polygon", n_vertices=2,
                      error_code="poly_few")]
    dim = check_label_geometry(_result(boxes, task_type="segment"))
    assert _level_of(dim, "多边形顶点数不足") == LEVEL_FATAL


def test_polygon_self_intersect_fatal() -> None:
    """分割数据集自交多边形判为严重。"""
    boxes = [_box_row(0, shape_type="polygon", n_vertices=4,
                      poly_self_intersect=True,
                      error_code="poly_self")]
    dim = check_label_geometry(_result(boxes, task_type="segment"))
    assert _level_of(dim, "多边形自交叉") == LEVEL_FATAL


def test_polygon_zero_area_fatal() -> None:
    """分割数据集零面积多边形判为严重。"""
    boxes = [_box_row(0, shape_type="polygon", n_vertices=3,
                      error_code="poly_zero")]
    dim = check_label_geometry(_result(boxes, task_type="segment"))
    assert _level_of(dim, "多边形面积为零") == LEVEL_FATAL


def test_polygon_out_of_bound_fatal() -> None:
    """分割数据集顶点越界判为严重。"""
    boxes = [_box_row(0, shape_type="polygon", n_vertices=4,
                      is_out_of_bound=True)]
    dim = check_label_geometry(_result(boxes, task_type="segment"))
    assert _level_of(dim, "多边形顶点越界") == LEVEL_FATAL


def test_ten_checks_always_present() -> None:
    """无论任务类型，固定产出 10 个检查项。"""
    assert len(check_label_geometry(
        _result([_box_row(0)])).checks) == 10
    assert len(check_label_geometry(
        _result([_box_row(0)], task_type="segment")).checks) == 10


def test_empty_boxes_no_crash() -> None:
    """无标注框时不抛异常。"""
    dim = check_label_geometry(_result([]))
    assert len(dim.checks) == 10
