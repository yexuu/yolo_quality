# -*- coding: utf-8 -*-
"""A 维度（图像层质量）判定测试。

运行方式：
    python -m pytest tests/test_image_quality.py -v
"""
from pathlib import Path
from typing import List

import pandas as pd

from core.discovery import DatasetSpec
from core.metrics.image_quality import check_image_quality
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import (
    LEVEL_FATAL,
    LEVEL_PASS,
    LEVEL_WARN,
    DimensionResult,
)


def _img_row(img_id: int, **kwargs) -> dict:
    """构造一行健康的 images_df。

    phash 用 img_id 左移 56 位，保证 256 张以内两两高 16 位互不相同、
    汉明距离远大于 5。早期写法 img_id * 0x1111111111111111 % (1 << 64)
    在 img_id ≥ 16 时对 2^64 回绕，会与小 img_id 产生汉明距离为 1 的
    真近似重复，令「健康数据集」自带 40% 近似重复。
    """
    row = {
        "img_id": img_id, "dataset": "ds", "split": "train",
        "img_path": f"{img_id}.jpg", "label_path": f"{img_id}.txt",
        "width": 640, "height": 480, "channels": 3,
        "file_size": 1000, "md5": f"md5_{img_id}",
        "phash": img_id << 56,
        "gray_mean": 128.0, "lap_var": 300.0, "entropy": 7.0,
        "is_gray": False, "is_corrupt": False,
        "has_label_file": True, "box_count": 1,
        "exif_orientation": 0, "exif_size_mismatch": False,
        "emb_idx": -1, "scan_error": "",
    }
    row.update(kwargs)
    return row


def _result(images: List[dict]) -> ScanResult:
    """组装 ScanResult。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={"all": (Path("."), Path("."))},
                       class_names=["a"], nc=1,
                       nc_source="data.yaml")
    return ScanResult(
        images_df=pd.DataFrame(images, columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame([], columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)


def _level_of(dim: DimensionResult, item: str) -> str:
    """取出指定检查项的级别。"""
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


def test_healthy_dataset_full_score() -> None:
    """健康数据集 A 维度满分。"""
    dim = check_image_quality(
        _result([_img_row(i) for i in range(20)]))
    assert dim.dimension == "A"
    assert dim.score() == 1.0


def test_has_nine_checks() -> None:
    """固定产出 9 个检查项。"""
    dim = check_image_quality(_result([_img_row(0)]))
    assert len(dim.checks) == 9


def test_corrupt_single_warns_not_fatal() -> None:
    """100 张里 1 张损坏（1%）告警但不熔断。

    早期设计曾把「存在即严重」，那会让 5 万张图里 1 张坏图直接把
    数据集判成不及格，过于敏感，故改为按占比分级。
    """
    images = [_img_row(i) for i in range(100)]
    images[0]["is_corrupt"] = True
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "文件损坏") == LEVEL_WARN
    assert dim.has_fatal() is False


def test_corrupt_many_is_fatal() -> None:
    """损坏占比超过 0.5% 且数量多时熔断。"""
    images = [_img_row(i) for i in range(100)]
    for i in range(5):
        images[i]["is_corrupt"] = True
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "文件损坏") == LEVEL_FATAL


def test_exact_duplicate_detected() -> None:
    """相同 MD5 判为精确重复。"""
    images = [_img_row(i) for i in range(10)]
    images[1]["md5"] = images[0]["md5"]
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "精确重复") == LEVEL_WARN


def test_exact_duplicate_high_ratio_fatal() -> None:
    """精确重复占比超过 5% 时熔断。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(4):
        images[i]["md5"] = "same"
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "精确重复") == LEVEL_FATAL


def test_near_duplicate_detected() -> None:
    """pHash 相近的图判为近似重复。"""
    images = [_img_row(i) for i in range(10)]
    images[0]["phash"] = 0xFFFFFFFFFFFFFFFF
    images[1]["phash"] = 0xFFFFFFFFFFFFFFFE   # 汉明距离 1
    images[2]["phash"] = 0xFFFFFFFFFFFFFFFC   # 汉明距离 2
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "近似重复") == LEVEL_WARN


def test_near_duplicate_low_entropy_not_flagged() -> None:
    """低信息量图片即使 pHash 相同也不判为近似重复。

    纯色/大面积留白图片在 pHash 依赖的低频 DCT 上判别力极弱，
    内容完全不同的两张图也可能得到完全相同的哈希（实测独立生成
    的两张纯色背景图汉明距离为 0），纳入比较会产生误报。
    """
    images = [_img_row(i) for i in range(10)]
    images[0]["phash"] = 0xFFFFFFFFFFFFFFFF
    images[0]["entropy"] = 1.5
    images[1]["phash"] = 0xFFFFFFFFFFFFFFFF
    images[1]["entropy"] = 1.5
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "近似重复") == LEVEL_PASS


def test_near_duplicate_skipped_when_too_many() -> None:
    """图像数超过上限时跳过近似重复，并明示原因。"""
    images = [_img_row(i) for i in range(10)]
    dim = check_image_quality(
        _result(images), thresholds={"near_dup_max_images": 5})
    for check in dim.checks:
        if check.item == "近似重复":
            assert "跳过" in check.detail
            return
    raise AssertionError("未找到近似重复检查项")


def test_dark_images_warn() -> None:
    """过暗图占比超过 5% 时告警。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(2):
        images[i]["gray_mean"] = 20.0
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "过暗") == LEVEL_WARN


def test_bright_images_warn() -> None:
    """过曝图占比超过 5% 时告警。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(2):
        images[i]["gray_mean"] = 240.0
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "过曝") == LEVEL_WARN


def test_blur_images_warn() -> None:
    """模糊图占比超过 10% 时告警。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(3):
        images[i]["lap_var"] = 5.0
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "模糊") == LEVEL_WARN


def test_blur_plain_background_sharp_object_passes() -> None:
    """大面积纯色背景配清晰小目标不应被误判为模糊。

    实测：这类构图 lap_var 常落在 20～35，而真实虚焦模糊同场景
    实测低于 10，阈值下调后应能区分两者，消除误报。
    """
    images = [_img_row(i, lap_var=30.0) for i in range(10)]
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "模糊") == LEVEL_PASS


def test_partial_grayscale_warns() -> None:
    """部分为灰度图时告警。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(3):
        images[i]["is_gray"] = True
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "灰度图混入") == LEVEL_WARN


def test_all_grayscale_passes() -> None:
    """全部为灰度图属红外等场景的正常设计，不告警。"""
    images = [_img_row(i, is_gray=True) for i in range(10)]
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "灰度图混入") == LEVEL_PASS


def test_low_entropy_warns() -> None:
    """低信息量图占比超过 5% 时告警。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(2):
        images[i]["entropy"] = 2.0
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "低信息量") == LEVEL_WARN


def test_resolution_outlier_warns() -> None:
    """分辨率偏离中位数 4 倍以上时告警。"""
    images = [_img_row(i) for i in range(10)]
    images[0]["width"] = 6400
    images[0]["height"] = 4800
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "分辨率异常") == LEVEL_WARN


def test_resolution_legit_cluster_not_flagged() -> None:
    """足够大的合法分辨率簇不因偏离全局中位数而被误报。

    数据集混合两种相机/来源分辨率是常见合法场景，不应把整簇图片
    都判为「分辨率异常」。
    """
    images = [_img_row(i) for i in range(15)]
    for i in range(5):
        images[i]["width"] = 6400
        images[i]["height"] = 4800
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "分辨率异常") == LEVEL_PASS


def test_corrupt_excluded_from_other_checks() -> None:
    """损坏图不参与亮度等指标统计，避免 0 值污染结论。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(3):
        images[i]["is_corrupt"] = True
        images[i]["gray_mean"] = 0.0      # 损坏图指标无意义
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "过暗") == LEVEL_PASS


def test_empty_images_no_crash() -> None:
    """无图片时不抛异常。"""
    dim = check_image_quality(_result([]))
    assert len(dim.checks) == 9


def test_blur_pass_level_still_lists_findings() -> None:
    """模糊占比未达告警时，命中图仍逐张列出供人工复核。"""
    images = [_img_row(i) for i in range(20)]
    images[0]["lap_var"] = 5.0
    dim = check_image_quality(_result(images))
    check = next(c for c in dim.checks if c.item == "模糊")
    assert check.level == LEVEL_PASS
    assert [f.img_id for f in check.findings] == [0]


def test_dark_bright_entropy_pass_level_list_findings() -> None:
    """过暗/过曝/低信息量在通过级别同样列出命中图。"""
    images = [_img_row(i) for i in range(40)]
    images[1]["gray_mean"] = 10.0
    images[2]["gray_mean"] = 250.0
    images[3]["entropy"] = 1.0
    dim = check_image_quality(_result(images))
    by_item = {c.item: c for c in dim.checks}
    assert [f.img_id for f in by_item["过暗"].findings] == [1]
    assert [f.img_id for f in by_item["过曝"].findings] == [2]
    assert [f.img_id for f in by_item["低信息量"].findings] == [3]


def test_corrupt_pass_level_has_no_findings() -> None:
    """非图质四项（如文件损坏）通过时仍不列 findings，行为不变。"""
    images = [_img_row(i) for i in range(10)]
    dim = check_image_quality(_result(images))
    check = next(c for c in dim.checks if c.item == "文件损坏")
    assert check.findings == []
