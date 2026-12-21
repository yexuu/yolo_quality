# -*- coding: utf-8 -*-
"""扫描结果缓存往返测试。

运行方式：
    python -m pytest tests/test_cache.py -v
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from core.cache import load_scan, save_scan
from core.discovery import DatasetSpec
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult


def _fake_result(tmp_path: Path) -> ScanResult:
    """构造一个最小的 ScanResult。"""
    spec = DatasetSpec(root=tmp_path, name="ds", layout="flat",
                       splits={"all": (tmp_path, tmp_path)},
                       class_names=["a"], nc=1,
                       nc_source="data.yaml")
    images = pd.DataFrame(
        [[0, "ds", "all", "a.jpg", "a.txt", 100, 100, 3, 10, "m",
          1, 128.0, 200.0, 7.0, False, False, True, 1, 0, False,
          -1, ""]],
        columns=list(IMAGES_COLUMNS))
    boxes = pd.DataFrame(
        [[0, 0, "ds", "all", 0, 0.5, 0.5, 0.2, 0.2, 400.0, 1.0,
          False, False, "bbox", 0, 0.0, False, 1, -1, "", ""]],
        columns=list(BOXES_COLUMNS))
    return ScanResult(images_df=images, boxes_df=boxes,
                      task_type="detect", spec=spec)


def test_save_creates_file(tmp_path: Path) -> None:
    """保存后文件存在。"""
    path = save_scan(_fake_result(tmp_path), tmp_path / "cache")
    assert path.is_file()


def test_roundtrip_preserves_tables(tmp_path: Path) -> None:
    """往返后两张表内容完全一致。"""
    original = _fake_result(tmp_path)
    path = save_scan(original, tmp_path / "cache")
    loaded = load_scan(path)
    pd.testing.assert_frame_equal(original.images_df,
                                  loaded.images_df)
    pd.testing.assert_frame_equal(original.boxes_df, loaded.boxes_df)


def test_roundtrip_preserves_meta(tmp_path: Path) -> None:
    """往返后任务类型与数据集描述保持一致。"""
    original = _fake_result(tmp_path)
    loaded = load_scan(save_scan(original, tmp_path / "cache"))
    assert loaded.task_type == "detect"
    assert loaded.spec.name == "ds"
    assert loaded.spec.nc == 1
    assert loaded.spec.nc_source == "data.yaml"


def test_save_creates_missing_dir(tmp_path: Path) -> None:
    """缓存目录不存在时自动创建。"""
    target = tmp_path / "deep" / "nested" / "cache"
    path = save_scan(_fake_result(tmp_path), target)
    assert path.parent == target


def test_load_missing_file_raises(tmp_path: Path) -> None:
    """缓存文件不存在时抛 FileNotFoundError。"""
    try:
        load_scan(tmp_path / "nope.pkl")
    except FileNotFoundError:
        return
    raise AssertionError("应抛出 FileNotFoundError")


def test_cache_roundtrip_keeps_px_samples(tmp_path: Path) -> None:
    """往返后像素采样矩阵逐元素一致。"""
    original = _fake_result(tmp_path)
    original.px_samples = np.arange(256, dtype=np.uint8).reshape(1, 256)
    loaded = load_scan(save_scan(original, tmp_path / "cache"))
    assert (loaded.px_samples == original.px_samples).all()


def test_load_old_cache_without_px_samples(tmp_path: Path) -> None:
    """旧版缓存没有像素采样键时读回为 None，不报错。"""
    original = _fake_result(tmp_path)
    path = tmp_path / "old.pkl"
    with open(path, "wb") as handle:
        pickle.dump({"images_df": original.images_df,
                     "boxes_df": original.boxes_df,
                     "task_type": "detect", "spec": original.spec},
                    handle)
    assert load_scan(path).px_samples is None
