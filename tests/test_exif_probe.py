# -*- coding: utf-8 -*-
"""EXIF 方向标记采集测试。

运行方式：
    cd /path/to/yolo_quality
    python3 -m pytest tests/test_exif_probe.py -v
"""
from pathlib import Path

import numpy as np
from PIL import Image

from core.exif_probe import probe_exif

_ORIENTATION_TAG = 0x0112


def _make_jpeg(path: Path, orientation: int = 0,
               width: int = 80, height: int = 40) -> Path:
    """生成一张 JPEG，可选写入 EXIF Orientation 标签。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    array = rng.randint(0, 255, (height, width, 3)).astype(np.uint8)
    image = Image.fromarray(array)
    if orientation:
        exif = image.getexif()
        exif[_ORIENTATION_TAG] = orientation
        image.save(path, format="JPEG", exif=exif)
    else:
        image.save(path, format="JPEG")
    return path


def test_no_exif_returns_zero(tmp_path: Path) -> None:
    """无 EXIF 的图片 orientation 记为 0。"""
    path = _make_jpeg(tmp_path / "plain.jpg")
    info = probe_exif(path)
    assert info.orientation == 0
    assert info.size_mismatch is False


def test_orientation_1_no_mismatch(tmp_path: Path) -> None:
    """Orientation=1 表示正向，尺寸不会变化。"""
    path = _make_jpeg(tmp_path / "up.jpg", orientation=1)
    info = probe_exif(path)
    assert info.orientation == 1
    assert info.size_mismatch is False


def test_orientation_6_causes_size_mismatch(tmp_path: Path) -> None:
    """Orientation=6 为旋转 90 度，宽高互换，必须检出不一致。"""
    path = _make_jpeg(tmp_path / "rot90.jpg", orientation=6,
                      width=80, height=40)
    info = probe_exif(path)
    assert info.orientation == 6
    assert info.size_mismatch is True


def test_orientation_3_no_size_change(tmp_path: Path) -> None:
    """Orientation=3 为旋转 180 度，宽高不变，不算尺寸不一致。"""
    path = _make_jpeg(tmp_path / "rot180.jpg", orientation=3)
    info = probe_exif(path)
    assert info.orientation == 3
    assert info.size_mismatch is False


def test_png_has_no_exif(tmp_path: Path) -> None:
    """PNG 无 EXIF，orientation 记为 0。"""
    path = tmp_path / "a.png"
    Image.fromarray(
        np.zeros((32, 32, 3), dtype=np.uint8)).save(path)
    info = probe_exif(path)
    assert info.orientation == 0
    assert info.size_mismatch is False


def test_broken_file_returns_default(tmp_path: Path) -> None:
    """损坏文件返回默认值且不抛异常。"""
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"garbage")
    info = probe_exif(path)
    assert info.orientation == 0
    assert info.size_mismatch is False


def test_missing_file_returns_default(tmp_path: Path) -> None:
    """文件不存在时返回默认值且不抛异常。"""
    info = probe_exif(tmp_path / "nope.jpg")
    assert info.orientation == 0
    assert info.size_mismatch is False
