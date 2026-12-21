# -*- coding: utf-8 -*-
"""数据集发现（一/二级）与 data.yaml 解析测试。

运行方式：
    python3 -m pytest tests/test_discovery_scan.py -v
"""
from pathlib import Path

import pytest

from core.discovery import discover_datasets, parse_data_yaml


def _make_dataset(root: Path, yaml_text: str = "") -> None:
    """构造一个 L3 布局的最小数据集。"""
    for split in ("train", "val"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        (root / split / "images" / "a.jpg").write_text(
            "", encoding="utf-8")
        (root / split / "labels" / "a.txt").write_text(
            "", encoding="utf-8")
    if yaml_text:
        (root / "data.yaml").write_text(yaml_text, encoding="utf-8")


def test_parse_names_list_format(tmp_path: Path) -> None:
    """names 为 list 格式。"""
    (tmp_path / "data.yaml").write_text(
        "nc: 2\nnames: ['fire', 'smoke']\n", encoding="utf-8")
    names, nc, source = parse_data_yaml(tmp_path)
    assert names == ["fire", "smoke"]
    assert nc == 2
    assert source == "data.yaml"


def test_parse_names_dict_format(tmp_path: Path) -> None:
    """names 为 dict 格式。"""
    (tmp_path / "data.yaml").write_text(
        "nc: 1\nnames:\n  0: person\n", encoding="utf-8")
    names, nc, source = parse_data_yaml(tmp_path)
    assert names == ["person"]
    assert nc == 1
    assert source == "data.yaml"


def test_parse_missing_yaml_infers(tmp_path: Path) -> None:
    """data.yaml 缺失时回退为 inferred。"""
    names, nc, source = parse_data_yaml(tmp_path)
    assert names == []
    assert nc == 0
    assert source == "inferred"


def test_parse_yaml_without_nc_infers(tmp_path: Path) -> None:
    """data.yaml 存在但缺 nc/names 时回退为 inferred。"""
    (tmp_path / "data.yaml").write_text(
        "train: images/train\nval: images/val\n", encoding="utf-8")
    _, _, source = parse_data_yaml(tmp_path)
    assert source == "inferred"


def test_parse_broken_yaml_infers(tmp_path: Path) -> None:
    """YAML 语法错误时不抛异常，回退为 inferred。"""
    (tmp_path / "data.yaml").write_text(
        "nc: [unclosed\n", encoding="utf-8")
    _, _, source = parse_data_yaml(tmp_path)
    assert source == "inferred"


def test_discover_single_dataset(tmp_path: Path) -> None:
    """选中目录自身是数据集 → 单数据集模式。"""
    _make_dataset(tmp_path, "nc: 2\nnames: ['a', 'b']\n")
    specs, skipped = discover_datasets(tmp_path)
    assert len(specs) == 1
    assert specs[0].name == tmp_path.name
    assert specs[0].layout == "split_outer"
    assert specs[0].nc == 2
    assert specs[0].nc_source == "data.yaml"
    assert skipped == []


def test_discover_batch_mode(tmp_path: Path) -> None:
    """选中目录的子目录是数据集 → 批量模式。"""
    for name in ("ds_a", "ds_b"):
        _make_dataset(tmp_path / name, "nc: 1\nnames: ['x']\n")
    specs, _ = discover_datasets(tmp_path)
    assert len(specs) == 2
    assert {s.name for s in specs} == {"ds_a", "ds_b"}


def test_discover_records_skipped(tmp_path: Path) -> None:
    """无法识别的子目录记入 skipped，不静默丢弃。"""
    _make_dataset(tmp_path / "ds_a", "nc: 1\nnames: ['x']\n")
    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "readme.md").write_text("hi", encoding="utf-8")
    specs, skipped = discover_datasets(tmp_path)
    assert len(specs) == 1
    assert len(skipped) == 1
    assert skipped[0].name == "junk"


def test_discover_does_not_recurse_two_levels(tmp_path: Path) -> None:
    """只下探一层：孙目录中的数据集不被发现。"""
    _make_dataset(tmp_path / "level1" / "level2",
                  "nc: 1\nnames: ['x']\n")
    specs, skipped = discover_datasets(tmp_path)
    assert specs == []
    assert len(skipped) == 1


def test_extra_dirs_collected(tmp_path: Path) -> None:
    """同级干扰目录收进 extra_dirs 供手动指定。"""
    _make_dataset(tmp_path, "nc: 1\nnames: ['x']\n")
    (tmp_path / "labels_water").mkdir()
    (tmp_path / "images_vis").mkdir()
    specs, _ = discover_datasets(tmp_path)
    extra_names = {p.name for p in specs[0].extra_dirs}
    assert "labels_water" in extra_names
    assert "images_vis" in extra_names
    # 已被识别为划分的目录不应出现在 extra_dirs
    assert "train" not in extra_names


def test_empty_dir_returns_nothing(tmp_path: Path) -> None:
    """空目录既无数据集也无跳过项。"""
    specs, skipped = discover_datasets(tmp_path)
    assert specs == []
    assert skipped == []


def test_discover_missing_target_raises(tmp_path: Path) -> None:
    """目标目录不存在时抛 ValueError。"""
    with pytest.raises(ValueError):
        discover_datasets(tmp_path / "no_such_dir")
