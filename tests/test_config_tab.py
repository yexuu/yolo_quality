# -*- coding: utf-8 -*-
"""页① 的测试：纯函数 + ConfigTab 控件树（PySide6 版）。

PySide6 控件需要一个存活的 QApplication 才能构造，qapp fixture
（tests/conftest.py）用 QT_QPA_PLATFORM=offscreen 提供无头环境；
依赖真实用户交互的目录选择回调（_on_pick_dir_click 等）不做单测，
因为弹原生对话框无法在测试里驱动，原因同 tkinter/Flet 版。

运行方式：
    python3 -m pytest tests/test_config_tab.py -v
"""
from pathlib import Path

import cv2
import numpy as np

from config.defaults import DIMENSION_INFO, DIMENSION_ORDER
from core.discovery import discover_datasets
from ui.config_tab import ConfigTab, format_dim_label, \
    format_spec_row, implemented_dims


def _build(root: Path) -> Path:
    """构造一个含 train/val 两个划分的数据集。

    Args:
        root: 父目录。

    Returns:
        数据集根目录。
    """
    target = root / "ds"
    rng = np.random.RandomState(0)
    for split in ("train", "val"):
        img_dir = target / split / "images"
        lbl_dir = target / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(img_dir / "0.jpg"),
            rng.randint(0, 255, (60, 60, 3)).astype(np.uint8))
        (lbl_dir / "0.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (target / "data.yaml").write_text(
        "nc: 1\nnames: ['a']\n", encoding="utf-8")
    return target


def test_row_shows_name_layout_and_splits(tmp_path: Path) -> None:
    """行文案含数据集名、布局与划分列表。"""
    spec = discover_datasets(_build(tmp_path))[0][0]
    name, layout, splits = format_spec_row(spec)
    assert name == "ds"
    assert layout in ("flat", "split_inner", "split_outer")
    assert "train" in splits and "val" in splits


def test_splits_are_sorted(tmp_path: Path) -> None:
    """划分按名称排序，保证每次显示顺序一致。"""
    spec = discover_datasets(_build(tmp_path))[0][0]
    _, _, splits = format_spec_row(spec)
    assert splits == ", ".join(sorted(spec.splits))


def test_implemented_dims_includes_e_and_f() -> None:
    """计划 3 后 E/F 已实现，默认全选列表含全部七个维度。"""
    dims = implemented_dims()
    assert dims == ["A", "B", "C", "D", "E", "F", "I"]


def test_implemented_dims_matches_dimension_info() -> None:
    """默认全选列表与 DIMENSION_INFO 的 implemented 标记一致。"""
    expected = [d for d in DIMENSION_ORDER
                if DIMENSION_INFO[d]["implemented"]]
    assert implemented_dims() == expected


def test_format_dim_label_no_unimplemented_marker() -> None:
    """七个维度均已实现，文案都不带「待实现」提示。"""
    for dim in DIMENSION_ORDER:
        assert "待实现" not in format_dim_label(dim)
    assert format_dim_label("A").startswith("A（")


def test_dim_chips_default_to_implemented_state(qapp) -> None:
    """已实现维度（含 E/F）默认勾选且可勾。"""
    tab = ConfigTab(on_start=lambda: None)
    assert tab._dim_chips["A"].isChecked() is True
    assert tab._dim_chips["E"].isChecked() is True
    assert tab._dim_chips["E"].isEnabled() is True


def test_apply_dir_populates_table_and_enables_start(
        tmp_path: Path, qapp) -> None:
    """识别到数据集后填表，且维度非空时解锁开始按钮。"""
    _build(tmp_path)
    tab = ConfigTab(on_start=lambda: None)
    tab._apply_dir(tmp_path)
    assert tab._table.rowCount() == 1
    assert tab._start_btn.isEnabled() is True


def test_apply_dir_with_no_dims_keeps_start_disabled(
        tmp_path: Path, qapp) -> None:
    """取消勾选全部维度后，即使有数据集也不能开始。"""
    _build(tmp_path)
    tab = ConfigTab(on_start=lambda: None)
    tab._apply_dir(tmp_path)
    for chip in tab._dim_chips.values():
        chip.setChecked(False)
    tab._update_start_state()
    assert tab._start_btn.isEnabled() is False
    assert tab._dim_hint.text() == "请至少勾选一个检测维度"


def test_enabled_dims_reflects_chip_selection(qapp) -> None:
    """enabled_dims 只返回勾选中的维度，顺序固定。"""
    tab = ConfigTab(on_start=lambda: None)
    tab._dim_chips["A"].setChecked(False)
    assert tab.enabled_dims() == ["B", "C", "D", "E", "F", "I"]


def test_selected_specs_only_returns_selected_rows(
        tmp_path: Path, qapp) -> None:
    """取消勾选表格行后，selected_specs 不再返回它。"""
    _build(tmp_path)
    tab = ConfigTab(on_start=lambda: None)
    tab._apply_dir(tmp_path)
    tab._table.clearSelection()
    assert tab.selected_specs() == []


def test_workers_returns_none_on_invalid_value(qapp) -> None:
    """线程数栏位非数字时返回 None，交给底层自动计算。"""
    tab = ConfigTab(on_start=lambda: None)
    tab._workers_field.setText("abc")
    assert tab.workers() is None


def test_cache_dir_none_when_blank(qapp) -> None:
    """缓存目录留空返回 None。"""
    tab = ConfigTab(on_start=lambda: None)
    assert tab.cache_dir() is None


def test_device_label_reports_cpu_or_cuda(qapp) -> None:
    """算力区展示的设备文案是 CPU 或 CUDA 之一。"""
    tab = ConfigTab(on_start=lambda: None)
    text = tab.device_label_text()
    assert "CPU" in text or "CUDA" in text


def test_scene_regex_field_default_empty(qapp) -> None:
    """视频来源正则默认留空，表示使用内置规则。"""
    assert ConfigTab(on_start=lambda: None).scene_regex() == ""


def test_scene_regex_field_strips_whitespace(qapp) -> None:
    """取值时去掉首尾空白。"""
    tab = ConfigTab(on_start=lambda: None)
    tab._scene_regex_field.setText("  -\\d+$  ")
    assert tab.scene_regex() == "-\\d+$"
