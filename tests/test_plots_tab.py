# -*- coding: utf-8 -*-
"""特征空间可视化标签页测试。

运行方式：
    QT_QPA_PLATFORM=offscreen python -m pytest tests/test_plots_tab.py -v
"""
from pathlib import Path

import numpy as np
import pandas as pd

from core.discovery import DatasetSpec
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from ui.plots_tab import PlotsTab


def _result_with_embeddings() -> ScanResult:
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={"all": (Path("."), Path("."))},
                       class_names=["a", "b"], nc=2,
                       nc_source="data.yaml")
    images = pd.DataFrame([{
        "img_id": i, "dataset": "ds", "split": "train",
        "img_path": f"{i}.jpg", "label_path": f"{i}.txt",
        "width": 640, "height": 480, "channels": 3, "file_size": 1,
        "md5": f"m{i}", "phash": 0, "gray_mean": 128.0,
        "lap_var": 300.0, "entropy": 7.0, "is_gray": False,
        "is_corrupt": False, "has_label_file": True, "box_count": 1,
        "exif_orientation": 0, "exif_size_mismatch": False,
        "emb_idx": i, "scan_error": "",
    } for i in range(10)], columns=list(IMAGES_COLUMNS))
    boxes = pd.DataFrame([{
        "box_id": i, "img_id": i, "dataset": "ds", "split": "train",
        "cls": i % 2, "x_c": 0.5, "y_c": 0.5, "w": 0.1, "h": 0.1,
        "px_area": 1000.0, "wh_ratio": 1.0, "is_out_of_bound": False,
        "is_touch_edge": False, "shape_type": "bbox", "n_vertices": 0,
        "poly_area": 0.0, "poly_self_intersect": False, "line_no": 1,
        "emb_idx": i, "error": "", "error_code": "",
    } for i in range(10)], columns=list(BOXES_COLUMNS))
    rng = np.random.RandomState(0)
    return ScanResult(images_df=images, boxes_df=boxes,
                      task_type="detect", spec=spec,
                      img_emb=rng.normal(size=(10, 512)),
                      box_emb=rng.normal(size=(10, 512)))


def test_update_report_no_crash_with_embeddings(qapp) -> None:
    """有特征时刷新不抛异常。

    显式依赖 qapp fixture：matplotlib 的 Qt 后端在完全无头环境下
    自行探测 DISPLAY 时不认 QT_QPA_PLATFORM=offscreen，必须让
    PySide6 自己先建好 QApplication 单例，matplotlib 才会直接复用
    而不是走它自己的（在此环境下会失败的）探测逻辑。
    """
    tab = PlotsTab()
    tab.update_report(_result_with_embeddings())


def test_update_report_no_crash_without_embeddings(qapp) -> None:
    """无特征（img_emb 为 None）时刷新不抛异常，只是不画图。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={}, class_names=[], nc=0,
                       nc_source="inferred")
    result = ScanResult(
        images_df=pd.DataFrame(columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)
    tab = PlotsTab()
    tab.update_report(result)


def test_grade_labels_show_level_and_tooltip(qapp) -> None:
    """刷新后两张图各显示当前级别，且悬浮提示含判读标准。"""
    tab = PlotsTab()
    tab.update_report(_result_with_embeddings())
    e_text, f_text = tab.grade_texts()
    assert e_text.startswith("当前级别：")
    assert f_text.startswith("当前级别：")
    # 测试数据只有 train 一个划分，F 图应为不适用
    assert "不适用" in f_text
    e_tip, f_tip = tab.grade_tooltips()
    assert "优秀" in e_tip and "差" in e_tip
    assert "优秀" in f_tip and "差" in f_tip


def test_grade_labels_na_without_embeddings(qapp) -> None:
    """无特征时级别显示不适用，不抛异常。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={}, class_names=[], nc=0,
                       nc_source="inferred")
    result = ScanResult(
        images_df=pd.DataFrame(columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)
    tab = PlotsTab()
    tab.update_report(result)
    e_text, f_text = tab.grade_texts()
    assert "不适用" in e_text and "不适用" in f_text
