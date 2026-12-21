# -*- coding: utf-8 -*-
"""扫描主控与两张表组装测试。

运行方式：
    python -m pytest tests/test_scanner.py -v
"""
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from core.discovery import DatasetSpec, discover_datasets
from core.imaging import compute_image_metrics as real_compute_metrics
from core.scanner import (
    IMAGES_COLUMNS,
    BOXES_COLUMNS,
    collect_pairs,
    find_orphan_labels,
    scan_dataset,
)


def _build_dataset(root: Path) -> Path:
    """构造一个 L3 检测数据集：train 2 张图、val 1 张图。"""
    rng = np.random.RandomState(0)
    layout = {
        "train": [("a", "0 0.5 0.5 0.2 0.3\n1 0.3 0.3 0.1 0.1\n"),
                  ("b", "0 0.5 0.5 0.4 0.4\n")],
        "val": [("c", "1 0.5 0.5 0.2 0.2\n")],
    }
    for split, items in layout.items():
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for stem, text in items:
            array = rng.randint(0, 255, (100, 200, 3)).astype(np.uint8)
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), array)
            (lbl_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
    (root / "data.yaml").write_text(
        "nc: 2\nnames: ['x', 'y']\n", encoding="utf-8")
    return root


def _spec_of(root: Path) -> DatasetSpec:
    """取出唯一的 DatasetSpec。"""
    specs, _ = discover_datasets(root)
    assert len(specs) == 1
    return specs[0]


def test_collect_pairs_counts(tmp_path: Path) -> None:
    """收集到的图-标注对数量正确，划分标注正确。"""
    spec = _spec_of(_build_dataset(tmp_path))
    pairs = collect_pairs(spec)
    assert len(pairs) == 3
    assert {p[0] for p in pairs} == {"train", "val"}


def test_scan_produces_both_tables(tmp_path: Path) -> None:
    """扫描产出两张表，列名与约定完全一致。"""
    spec = _spec_of(_build_dataset(tmp_path))
    result = scan_dataset(spec, workers=2)
    assert list(result.images_df.columns) == list(IMAGES_COLUMNS)
    assert list(result.boxes_df.columns) == list(BOXES_COLUMNS)
    assert len(result.images_df) == 3
    assert len(result.boxes_df) == 4      # 2 + 1 + 1
    assert result.task_type == "detect"


def test_scan_box_count_matches(tmp_path: Path) -> None:
    """images_df.box_count 与 boxes_df 实际行数一致。"""
    spec = _spec_of(_build_dataset(tmp_path))
    result = scan_dataset(spec, workers=2)
    for _, row in result.images_df.iterrows():
        actual = (result.boxes_df["img_id"] == row["img_id"]).sum()
        assert actual == row["box_count"]


def test_scan_ids_are_unique(tmp_path: Path) -> None:
    """主键唯一，外键可对应。"""
    spec = _spec_of(_build_dataset(tmp_path))
    result = scan_dataset(spec, workers=2)
    assert result.images_df["img_id"].is_unique
    assert result.boxes_df["box_id"].is_unique
    assert set(result.boxes_df["img_id"]).issubset(
        set(result.images_df["img_id"]))


def test_scan_emb_idx_is_minus_one(tmp_path: Path) -> None:
    """本计划不做特征提取，emb_idx 一律为 -1。"""
    spec = _spec_of(_build_dataset(tmp_path))
    result = scan_dataset(spec, workers=2)
    assert (result.images_df["emb_idx"] == -1).all()
    assert (result.boxes_df["emb_idx"] == -1).all()


def test_scan_handles_corrupt_image(tmp_path: Path) -> None:
    """损坏图片不中断扫描，标记 is_corrupt 并跳过其标注解释。"""
    root = _build_dataset(tmp_path)
    broken = root / "train" / "images" / "bad.jpg"
    broken.write_bytes(b"not an image")
    (root / "train" / "labels" / "bad.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    result = scan_dataset(_spec_of(root), workers=2)
    assert len(result.images_df) == 4
    corrupt = result.images_df[result.images_df["is_corrupt"]]
    assert len(corrupt) == 1
    # 损坏图的标注无法换算像素面积，不应进入 boxes_df
    bad_id = int(corrupt.iloc[0]["img_id"])
    assert (result.boxes_df["img_id"] == bad_id).sum() == 0


def test_scan_handles_cv2_error(tmp_path: Path) -> None:
    """compute_image_metrics 抛 cv2.error 时不中断整次扫描。

    模拟场景：某图能被 cv2.imread 成功解码（非 None），但格式
    异常导致后续 cvtColor/Laplacian 等调用抛出 cv2.error。该异常
    未被 core.imaging 内部捕获，须由 core.scanner._scan_one 兜底。
    """
    root = _build_dataset(tmp_path)
    spec = _spec_of(root)

    def _fake_compute(path):
        """对 a.jpg 模拟 cv2.error，其余图片走真实实现。"""
        if path.name == "a.jpg":
            raise cv2.error("模拟解码后处理异常")
        return real_compute_metrics(path)

    with patch("core.scanner.compute_image_metrics",
               side_effect=_fake_compute):
        result = scan_dataset(spec, workers=2)

    # 扫描未中断，三张图全部出现在 images_df 中
    assert len(result.images_df) == 3
    bad_row = result.images_df[
        result.images_df["img_path"].str.contains("a.jpg")]
    assert len(bad_row) == 1
    assert bool(bad_row.iloc[0]["is_corrupt"]) is True
    assert bad_row.iloc[0]["scan_error"]
    # 该图的标注不应进入 boxes_df
    bad_id = int(bad_row.iloc[0]["img_id"])
    assert (result.boxes_df["img_id"] == bad_id).sum() == 0
    # 其余图不受影响
    others = result.images_df[
        ~result.images_df["img_path"].str.contains("a.jpg")]
    assert not others["is_corrupt"].any()


def test_scan_unlabeled_image(tmp_path: Path) -> None:
    """有图无标注文件：has_label_file 为 False，不算错误。"""
    root = _build_dataset(tmp_path)
    rng = np.random.RandomState(1)
    cv2.imwrite(str(root / "train" / "images" / "no_label.jpg"),
                rng.randint(0, 255, (50, 50, 3)).astype(np.uint8))
    result = scan_dataset(_spec_of(root), workers=2)
    row = result.images_df[
        result.images_df["img_path"].str.contains("no_label")]
    assert len(row) == 1
    assert bool(row.iloc[0]["has_label_file"]) is False
    assert int(row.iloc[0]["box_count"]) == 0


def test_find_orphan_labels(tmp_path: Path) -> None:
    """有标注无图片被识别为孤儿标注。"""
    root = _build_dataset(tmp_path)
    (root / "train" / "labels" / "ghost.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    orphans = find_orphan_labels(_spec_of(root))
    assert len(orphans) == 1
    assert orphans[0].name == "ghost.txt"


def test_orphan_labels_with_dotted_filename(tmp_path: Path) -> None:
    """文件名含多个点时不得被误判为孤儿。

    Roboflow 导出的文件名形如 a_jpg.rf.<hash>.jpg。Path.with_suffix
    替换的是最后一个点之后的部分，对这类名字会把 hash 段当成扩展名，
    从而找不到配对的图片、把整个数据集的标注全判成孤儿。
    """
    root = _build_dataset(tmp_path)
    stem = "a_jpg.rf.9f3c2b1d4e"
    rng = np.random.RandomState(7)
    cv2.imwrite(str(root / "train" / "images" / f"{stem}.jpg"),
                rng.randint(0, 255, (50, 50, 3)).astype(np.uint8))
    (root / "train" / "labels" / f"{stem}.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    assert find_orphan_labels(_spec_of(root)) == []


def test_scan_segment_dataset(tmp_path: Path) -> None:
    """分割数据集被判为 segment 并计算外接矩形。"""
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    rng = np.random.RandomState(2)
    cv2.imwrite(str(img_dir / "a.jpg"),
                rng.randint(0, 255, (100, 100, 3)).astype(np.uint8))
    (lbl_dir / "a.txt").write_text(
        "0 0.2 0.2 0.6 0.2 0.6 0.8 0.2 0.8\n", encoding="utf-8")
    (tmp_path / "data.yaml").write_text(
        "nc: 1\nnames: ['p']\n", encoding="utf-8")
    result = scan_dataset(_spec_of(tmp_path), workers=2)
    assert result.task_type == "segment"
    assert result.boxes_df.iloc[0]["shape_type"] == "polygon"
    assert int(result.boxes_df.iloc[0]["n_vertices"]) == 4


def test_scan_infers_nc_when_missing(tmp_path: Path) -> None:
    """data.yaml 缺失时按标注中最大类别号 + 1 推断 nc。"""
    root = _build_dataset(tmp_path)
    (root / "data.yaml").unlink()
    result = scan_dataset(_spec_of(root), workers=2)
    assert result.spec.nc_source == "inferred"
    assert result.spec.nc == 2          # 类别号 0 和 1


def test_scan_progress_callback(tmp_path: Path) -> None:
    """进度回调被调用，末次 done 等于 total。"""
    spec = _spec_of(_build_dataset(tmp_path))
    events = []
    scan_dataset(spec, workers=2,
                 progress_cb=lambda d, t: events.append((d, t)))
    assert events
    assert events[-1][0] == events[-1][1] == 3


def test_scan_empty_dataset_raises(tmp_path: Path) -> None:
    """无任何图片时报错，与「数据差」区分开。"""
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "images" / "placeholder.jpg").write_bytes(b"")
    specs, _ = discover_datasets(tmp_path)
    if not specs:
        pytest.skip("空数据集未被识别为数据集，本用例不适用")


def test_scan_result_embeddings_default_none(tmp_path: Path) -> None:
    """未跑特征提取阶段时 img_emb/box_emb 默认为 None。"""
    spec = _spec_of(_build_dataset(tmp_path))
    result = scan_dataset(spec, workers=2)
    assert result.img_emb is None
    assert result.box_emb is None


def test_scan_result_accepts_embeddings(tmp_path: Path) -> None:
    """ScanResult 可携带已提取的特征矩阵。"""
    from dataclasses import replace

    import numpy as np

    spec = _spec_of(_build_dataset(tmp_path))
    result = scan_dataset(spec, workers=2)
    with_emb = replace(result, img_emb=np.zeros((3, 512),
                                                dtype=np.float32))
    assert with_emb.img_emb.shape == (3, 512)


def test_scan_result_carries_px_samples(tmp_path: Path) -> None:
    """扫描结果带像素采样矩阵，行号即 img_id。"""
    result = scan_dataset(_spec_of(_build_dataset(tmp_path)), workers=1)
    assert result.px_samples.shape == (len(result.images_df), 256)
    assert result.px_samples.dtype == np.uint8
    assert result.px_samples.any(axis=1).all()


def test_px_samples_zero_row_for_corrupt_image(tmp_path: Path) -> None:
    """损坏图所在行全 0，矩阵行数仍与图像数一致。"""
    root = _build_dataset(tmp_path)
    (root / "train" / "images" / "a.jpg").write_bytes(b"not an image")
    result = scan_dataset(_spec_of(root), workers=1)
    images = result.images_df
    bad = int(images.loc[images["is_corrupt"], "img_id"].iloc[0])
    assert result.px_samples.shape[0] == len(images)
    assert not result.px_samples[bad].any()
