# -*- coding: utf-8 -*-
"""CLI 端到端测试。

运行方式：
    python -m pytest tests/test_cli.py -v

全部数据写在 pytest 的 tmp_path 临时目录内，不触碰真实数据集。
"""
from pathlib import Path

import cv2
import numpy as np

from cli import inspect_target, main, run_all_dimensions
from core.discovery import discover_datasets
from core.scanner import scan_dataset


def _build(root: Path, name: str = "ds") -> Path:
    """构造一个可用的小数据集。"""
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


def test_run_all_dimensions_returns_seven(tmp_path: Path) -> None:
    """计划 3 后实现全部 7 个维度：A/B/C/D/E/F/I。"""
    target = _build(tmp_path)
    spec = discover_datasets(target)[0][0]
    dims = run_all_dimensions(scan_dataset(spec, workers=2))
    assert ([d.dimension for d in dims]
           == ["A", "B", "C", "D", "E", "F", "I"])


def test_inspect_single_dataset(tmp_path: Path) -> None:
    """单数据集模式产出 1 份报告。"""
    reports = inspect_target(_build(tmp_path), workers=2)
    assert len(reports) == 1
    assert reports[0].dataset_name == "ds"
    assert 0 <= reports[0].total_score <= 100


def test_inspect_batch_mode(tmp_path: Path) -> None:
    """批量模式产出多份报告。"""
    _build(tmp_path, "ds_a")
    _build(tmp_path, "ds_b")
    reports = inspect_target(tmp_path, workers=2)
    assert len(reports) == 2
    assert {r.dataset_name for r in reports} == {"ds_a", "ds_b"}


def test_healthy_dataset_not_fused(tmp_path: Path) -> None:
    """健康数据集不应触发熔断。"""
    reports = inspect_target(_build(tmp_path), workers=2)
    assert reports[0].fused is False, reports[0].fuse_reasons


def test_out_of_bound_triggers_fuse(tmp_path: Path) -> None:
    """注入坐标越界后必定熔断，且总分不超过 59。"""
    target = _build(tmp_path)
    (target / "train" / "labels" / "train_0.txt").write_text(
        "0 1.4 0.5 0.2 0.2\n", encoding="utf-8")
    reports = inspect_target(target, workers=2)
    assert reports[0].fused is True
    assert reports[0].total_score <= 59
    assert reports[0].weighted_score > reports[0].total_score


def test_cache_written(tmp_path: Path) -> None:
    """指定缓存目录时写出 pickle。"""
    cache = tmp_path / "cache"
    inspect_target(_build(tmp_path), workers=2, cache_dir=cache)
    assert list(cache.glob("*.pkl"))


def test_main_returns_zero(tmp_path: Path) -> None:
    """CLI 正常运行返回 0。"""
    assert main([str(_build(tmp_path)), "--workers", "2"]) == 0


def test_main_bad_path_returns_two(tmp_path: Path) -> None:
    """目标目录不存在时返回 2。"""
    assert main([str(tmp_path / "nope")]) == 2


def test_inspect_target_dims_filter(tmp_path: Path) -> None:
    """enabled 子集只跑对应维度。"""
    reports = inspect_target(_build(tmp_path), workers=2,
                             enabled=["A", "B"])
    assert [d.dimension for d in reports[0].dimensions] == ["A", "B"]


def test_inspect_target_embed_false_default_ef_na(
        tmp_path: Path) -> None:
    """embed 默认 False：E/F 维度以不适用呈现，不参与评分。

    额外启用 A 维度，避免全部维度都不适用导致 score_dataset 因
    无可评分项而拒绝出报告——那是评分层自身的合理防护，不是本用例
    要验证的行为。
    """
    reports = inspect_target(_build(tmp_path), workers=2,
                             enabled=["A", "E", "F"])
    dims = {d.dimension: d for d in reports[0].dimensions}
    assert dims["E"].score() is None
    assert dims["F"].score() is None


def test_main_dims_and_embed_args_forwarded(
        tmp_path: Path, monkeypatch) -> None:
    """--dims/--embed 被解析并原样透传给 inspect_target。"""
    import cli

    captured = {}
    original = cli.inspect_target

    def _spy(target, workers=None, cache_dir=None, clean_opts=None,
             enabled=None, embed=False, thresholds=None,
             external_links=True):
        captured["enabled"] = enabled
        captured["embed"] = embed
        return original(target, workers, cache_dir, clean_opts,
                        enabled, embed, thresholds, external_links)

    monkeypatch.setattr(cli, "inspect_target", _spy)
    assert main([str(_build(tmp_path)), "--workers", "2",
                "--dims", "A,B"]) == 0
    assert captured["enabled"] == ["A", "B"]
    assert captured["embed"] is False
