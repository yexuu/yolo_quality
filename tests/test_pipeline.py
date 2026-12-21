# -*- coding: utf-8 -*-
"""编排层测试：维度清单与单数据集全流程。

运行方式：
    python3 -m pytest tests/test_pipeline.py -v
"""
from pathlib import Path
from typing import List

import cv2
import numpy as np

from core.discovery import discover_datasets
from core.pipeline import inspect_one, run_all_dimensions
from core.scanner import scan_dataset


def _build(root: Path, name: str = "ds") -> Path:
    """构造一个可用的小数据集。

    Args:
        root: 父目录。
        name: 数据集目录名。

    Returns:
        数据集根目录。
    """
    target = root / name
    rng = np.random.RandomState(0)
    for split in ("train", "val"):
        img_dir = target / split / "images"
        lbl_dir = target / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            cv2.imwrite(
                str(img_dir / f"{split}_{i}.jpg"),
                rng.randint(0, 255, (120, 160, 3)).astype(np.uint8))
            (lbl_dir / f"{split}_{i}.txt").write_text(
                f"{i % 2} 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (target / "data.yaml").write_text(
        "nc: 2\nnames: ['a', 'b']\n", encoding="utf-8")
    return target


def _spec(tmp_path: Path):
    """构造数据集并返回其 DatasetSpec。

    Args:
        tmp_path: pytest 临时目录。

    Returns:
        DatasetSpec 实例。
    """
    return discover_datasets(_build(tmp_path))[0][0]


def test_run_all_dimensions_returns_seven(tmp_path: Path) -> None:
    """维度清单为 A/B/C/D/E/F/I 七项，顺序固定。"""
    result = scan_dataset(_spec(tmp_path), workers=2)
    dims = run_all_dimensions(result)
    assert ([d.dimension for d in dims]
           == ["A", "B", "C", "D", "E", "F", "I"])


def test_run_all_dimensions_filters_by_enabled(
        tmp_path: Path) -> None:
    """enabled 子集只跑对应维度，顺序仍固定。"""
    result = scan_dataset(_spec(tmp_path), workers=2)
    dims = run_all_dimensions(result, enabled=["D", "A"])
    assert [d.dimension for d in dims] == ["A", "D"]


def test_run_all_dimensions_ef_na_without_embeddings(
        tmp_path: Path) -> None:
    """E/F 现已实现、会被执行，但未跑特征提取时全部子项不适用。"""
    result = scan_dataset(_spec(tmp_path), workers=2)
    dims = run_all_dimensions(result, enabled=["B", "E", "F"])
    assert [d.dimension for d in dims] == ["B", "E", "F"]
    e_dim = next(d for d in dims if d.dimension == "E")
    f_dim = next(d for d in dims if d.dimension == "F")
    assert e_dim.score() is None   # 全部子项不适用 → 不参与评分
    assert f_dim.score() is None


def test_inspect_one_default_embed_false_no_torch_needed(
        tmp_path: Path) -> None:
    """embed 默认 False：即使 enabled 含 E/F 也不触发特征提取。"""
    result, report = inspect_one(_spec(tmp_path), workers=2,
                                 enabled=["A", "E"])
    assert result.img_emb is None
    assert 0 <= report.total_score <= 100


def test_inspect_one_returns_result_and_report(tmp_path: Path) -> None:
    """同时返回扫描结果与报告——界面画框要靠两张表。"""
    result, report = inspect_one(_spec(tmp_path), workers=2)
    assert not result.images_df.empty
    assert report.dataset_name == "ds"
    assert 0 <= report.total_score <= 100


def test_inspect_one_reports_progress(tmp_path: Path) -> None:
    """on_progress 在扫描与判定两个阶段都被回调。"""
    seen: List[str] = []
    inspect_one(_spec(tmp_path), workers=2,
                on_progress=seen.append)
    assert len(seen) >= 2
    assert any("ds" in text for text in seen)


def test_inspect_one_writes_cache(tmp_path: Path) -> None:
    """给了缓存目录就落盘，没给就不碰磁盘。"""
    cache = tmp_path / "cache"
    inspect_one(_spec(tmp_path), workers=2, cache_dir=cache)
    assert cache.is_dir()
    assert any(cache.iterdir())


def test_inspect_one_without_cache_writes_nothing(
        tmp_path: Path) -> None:
    """未指定缓存目录时不产生任何缓存文件。"""
    cache = tmp_path / "cache"
    inspect_one(_spec(tmp_path), workers=2)
    assert not cache.exists()
