# -*- coding: utf-8 -*-
"""数据集内部布局识别测试。

运行方法：
    python -m pytest tests/test_discovery_layout.py -v
"""
from pathlib import Path

from core.discovery import detect_layout


def _touch(path: Path, name: str) -> None:
    """在指定目录下创建一个空文件。

    Args:
        path: 目标目录。
        name: 待创建的文件名。
    """
    path.mkdir(parents=True, exist_ok=True)
    (path / name).write_text("", encoding="utf-8")


def test_layout_flat(tmp_path: Path) -> None:
    """L1 扁平：images/ 与 labels/ 直接含文件。"""
    _touch(tmp_path / "images", "a.jpg")
    _touch(tmp_path / "labels", "a.txt")
    result = detect_layout(tmp_path)
    assert result is not None
    layout, splits = result
    assert layout == "flat"
    assert set(splits.keys()) == {"all"}
    assert splits["all"][0] == tmp_path / "images"
    assert splits["all"][1] == tmp_path / "labels"


def test_layout_split_inner(tmp_path: Path) -> None:
    """L2 划分在内：images/train、labels/train。"""
    for split in ("train", "val"):
        _touch(tmp_path / "images" / split, "a.jpg")
        _touch(tmp_path / "labels" / split, "a.txt")
    result = detect_layout(tmp_path)
    assert result is not None
    layout, splits = result
    assert layout == "split_inner"
    assert set(splits.keys()) == {"train", "val"}
    assert splits["train"][0] == tmp_path / "images" / "train"


def test_layout_split_outer(tmp_path: Path) -> None:
    """L3 划分在外：train/images、train/labels。"""
    for split in ("train", "test"):
        _touch(tmp_path / split / "images", "a.jpg")
        _touch(tmp_path / split / "labels", "a.txt")
    result = detect_layout(tmp_path)
    assert result is not None
    layout, splits = result
    assert layout == "split_outer"
    assert set(splits.keys()) == {"train", "test"}
    assert splits["test"][0] == tmp_path / "test" / "images"


def test_valid_normalized_to_val(tmp_path: Path) -> None:
    """valid 目录名归一化为 val。"""
    _touch(tmp_path / "train" / "images", "a.jpg")
    _touch(tmp_path / "train" / "labels", "a.txt")
    _touch(tmp_path / "valid" / "images", "a.jpg")
    _touch(tmp_path / "valid" / "labels", "a.txt")
    result = detect_layout(tmp_path)
    assert result is not None
    _, splits = result
    assert "val" in splits
    assert "valid" not in splits


def test_split_inner_without_train_returns_none(tmp_path: Path) -> None:
    """L2 缺少 train 划分时不识别为该布局。"""
    _touch(tmp_path / "images" / "val", "a.jpg")
    _touch(tmp_path / "labels" / "val", "a.txt")
    assert detect_layout(tmp_path) is None


def test_split_outer_without_train_returns_none(tmp_path: Path) -> None:
    """L3 缺少 train 划分时不识别为该布局。"""
    _touch(tmp_path / "test" / "images", "a.jpg")
    _touch(tmp_path / "test" / "labels", "a.txt")
    assert detect_layout(tmp_path) is None


def test_split_outer_only_train_is_valid(tmp_path: Path) -> None:
    """L3 只有 train 时仍视为合法（test、val 可缺省）。"""
    _touch(tmp_path / "train" / "images", "a.jpg")
    _touch(tmp_path / "train" / "labels", "a.txt")
    result = detect_layout(tmp_path)
    assert result is not None
    layout, splits = result
    assert layout == "split_outer"
    assert set(splits.keys()) == {"train"}


def test_images_vis_not_matched(tmp_path: Path) -> None:
    """严格名称匹配：images_vis 不得被误认作 images。"""
    _touch(tmp_path / "images" / "train", "a.jpg")
    _touch(tmp_path / "labels" / "train", "a.txt")
    _touch(tmp_path / "images_vis" / "train", "a.jpg")
    result = detect_layout(tmp_path)
    assert result is not None
    _, splits = result
    assert splits["train"][0] == tmp_path / "images" / "train"
    relative = splits["train"][0].relative_to(tmp_path)
    assert "images_vis" not in str(relative)


def test_unrecognizable_returns_none(tmp_path: Path) -> None:
    """既无 images 也无划分目录时返回 None。"""
    _touch(tmp_path / "random_stuff", "a.bin")
    assert detect_layout(tmp_path) is None


def test_split_outer_missing_labels_skipped(tmp_path: Path) -> None:
    """L3 下缺少 labels 子目录的划分不计入 splits。"""
    _touch(tmp_path / "train" / "images", "a.jpg")
    _touch(tmp_path / "train" / "labels", "a.txt")
    _touch(tmp_path / "test" / "images", "a.jpg")   # 无 labels
    result = detect_layout(tmp_path)
    assert result is not None
    _, splits = result
    assert set(splits.keys()) == {"train"}


def test_nonexistent_dir_returns_none(tmp_path: Path) -> None:
    """目录不存在时返回 None 而非抛异常。"""
    assert detect_layout(tmp_path / "no_such_dir") is None
