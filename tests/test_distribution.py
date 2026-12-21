# -*- coding: utf-8 -*-
"""D 维度（分布与划分）判定与 JS 散度测试。

运行方式：
    python -m pytest tests/test_distribution.py -v
"""
from pathlib import Path
from typing import List, Optional

import pandas as pd
import pytest

from core.discovery import DatasetSpec
from core.metrics.distribution import (
    check_distribution,
    class_histogram,
    js_divergence,
)
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_FATAL, LEVEL_NA, LEVEL_PASS, LEVEL_WARN


def _img_row(img_id: int, split: str = "train",
             md5: Optional[str] = None) -> dict:
    """构造一行 images_df。"""
    return {
        "img_id": img_id, "dataset": "ds", "split": split,
        "img_path": f"{img_id}.jpg", "label_path": f"{img_id}.txt",
        "width": 640, "height": 480, "channels": 3,
        "file_size": 1000, "md5": md5 or f"md5_{img_id}",
        "phash": img_id, "gray_mean": 128.0, "lap_var": 300.0,
        "entropy": 7.0, "is_gray": False, "is_corrupt": False,
        "has_label_file": True, "box_count": 1,
        "exif_orientation": 0, "exif_size_mismatch": False,
        "emb_idx": -1, "scan_error": "",
    }


def _box_row(box_id: int, img_id: int, cls: int = 0,
             split: str = "train", px_area: float = 5000.0) -> dict:
    """构造一行 boxes_df。"""
    return {
        "box_id": box_id, "img_id": img_id, "dataset": "ds",
        "split": split, "cls": cls, "x_c": 0.5, "y_c": 0.5,
        "w": 0.2, "h": 0.2, "px_area": px_area, "wh_ratio": 1.0,
        "is_out_of_bound": False, "is_touch_edge": False,
        "shape_type": "bbox", "n_vertices": 0, "poly_area": 0.0,
        "poly_self_intersect": False, "line_no": 1, "emb_idx": -1,
        "error": "", "error_code": "",
    }


def _result(images: List[dict], boxes: List[dict], nc: int = 2,
            splits: Optional[List[str]] = None) -> ScanResult:
    """组装 ScanResult。"""
    names = splits or ["train", "val"]
    spec = DatasetSpec(
        root=Path("."), name="ds", layout="split_outer",
        splits={s: (Path("."), Path(".")) for s in names},
        class_names=[f"c{i}" for i in range(nc)], nc=nc,
        nc_source="data.yaml")
    return ScanResult(
        images_df=pd.DataFrame(images, columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(boxes, columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)


def _level_of(dim: object, item: str) -> str:
    """取出指定检查项的级别。"""
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


# ---------- JS 散度 ----------

def test_js_identical_is_zero() -> None:
    """相同分布的 JS 散度为 0。"""
    assert js_divergence([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)


def test_js_disjoint_is_one() -> None:
    """完全不相交的分布 JS 散度为 1。"""
    assert js_divergence([1, 0], [0, 1]) == pytest.approx(1.0)


def test_js_is_symmetric() -> None:
    """JS 散度对称。"""
    p, q = [3, 1, 1], [1, 3, 1]
    assert js_divergence(p, q) == pytest.approx(js_divergence(q, p))


def test_js_bounded() -> None:
    """JS 散度落在 [0, 1] 内。"""
    value = js_divergence([5, 1, 0, 2], [1, 1, 4, 0])
    assert 0.0 <= value <= 1.0


def test_js_ignores_scale() -> None:
    """只看比例，不受总量影响。"""
    assert js_divergence([1, 1], [100, 100]) == pytest.approx(0.0)


def test_js_zero_sum_returns_zero() -> None:
    """全零分布返回 0，不得除零。"""
    assert js_divergence([0, 0], [0, 0]) == 0.0


def test_js_length_mismatch_raises() -> None:
    """长度不一致时报错。"""
    with pytest.raises(ValueError):
        js_divergence([1, 2], [1, 2, 3])


# ---------- 类别直方图 ----------

def test_class_histogram_counts() -> None:
    """类别直方图按 nc 长度输出频次。"""
    boxes = pd.DataFrame(
        [_box_row(0, 0, cls=0), _box_row(1, 0, cls=0),
         _box_row(2, 0, cls=1)], columns=list(BOXES_COLUMNS))
    assert class_histogram(boxes, 3) == [2.0, 1.0, 0.0]


def test_class_histogram_empty() -> None:
    """空表返回全零。"""
    boxes = pd.DataFrame([], columns=list(BOXES_COLUMNS))
    assert class_histogram(boxes, 2) == [0.0, 0.0]


# ---------- D 维度 ----------

def test_balanced_dataset_passes() -> None:
    """类别均衡且划分一致的数据集不告警。"""
    images = [_img_row(i, "train") for i in range(10)]
    images += [_img_row(i + 10, "val") for i in range(10)]
    boxes = [_box_row(i, i, cls=i % 2, split="train")
             for i in range(10)]
    boxes += [_box_row(i + 10, i + 10, cls=i % 2, split="val")
              for i in range(10)]
    dim = check_distribution(_result(images, boxes))
    assert dim.dimension == "D"
    assert _level_of(dim, "类别不平衡") == LEVEL_PASS
    assert dim.has_fatal() is False


def test_class_imbalance_warns() -> None:
    """频次比超过 50 时告警。"""
    images = [_img_row(0)]
    boxes = [_box_row(i, 0, cls=0) for i in range(100)]
    boxes.append(_box_row(999, 0, cls=1))
    dim = check_distribution(_result(images, boxes))
    assert _level_of(dim, "类别不平衡") == LEVEL_WARN


def test_missing_class_warns() -> None:
    """存在零实例类别时告警。"""
    images = [_img_row(0)]
    boxes = [_box_row(i, 0, cls=0) for i in range(5)]
    dim = check_distribution(_result(images, boxes, nc=3))
    assert _level_of(dim, "类别缺失") == LEVEL_WARN


def test_display_only_items_are_na() -> None:
    """仅展示项标为不适用，不计入评分分母。"""
    images = [_img_row(0)]
    boxes = [_box_row(0, 0)]
    dim = check_distribution(_result(images, boxes, nc=1))
    assert _level_of(dim, "每图目标数分布") == LEVEL_NA
    assert _level_of(dim, "小中大目标占比") == LEVEL_NA


def test_display_only_items_carry_stats() -> None:
    """仅展示项仍需在 detail 里给出统计值。"""
    images = [_img_row(0)]
    boxes = [_box_row(i, 0) for i in range(5)]
    dim = check_distribution(_result(images, boxes, nc=1))
    for check in dim.checks:
        if check.item == "每图目标数分布":
            assert "均值" in check.detail
            return
    raise AssertionError("未找到每图目标数分布项")


def test_single_split_marks_na() -> None:
    """只有一个划分时，划分间一致性与泄漏检查标为不适用。"""
    images = [_img_row(i, "all") for i in range(5)]
    boxes = [_box_row(i, i, split="all") for i in range(5)]
    dim = check_distribution(
        _result(images, boxes, nc=1, splits=["all"]))
    assert _level_of(dim, "划分间类别分布一致性") == LEVEL_NA
    assert _level_of(dim, "跨划分图像泄漏") == LEVEL_NA


def test_class_shift_between_splits_warns() -> None:
    """train 与 val 的类别分布差异大时告警。"""
    images = [_img_row(i, "train") for i in range(10)]
    images += [_img_row(i + 10, "val") for i in range(10)]
    boxes = [_box_row(i, i, cls=0, split="train")
             for i in range(10)]
    boxes += [_box_row(i + 10, i + 10, cls=1, split="val")
              for i in range(10)]
    dim = check_distribution(_result(images, boxes))
    assert _level_of(dim, "划分间类别分布一致性") == LEVEL_FATAL


def test_size_shift_between_splits() -> None:
    """train 与 val 的目标尺寸分布差异大时触发。"""
    images = [_img_row(i, "train") for i in range(10)]
    images += [_img_row(i + 10, "val") for i in range(10)]
    boxes = [_box_row(i, i, split="train", px_area=200.0)
             for i in range(10)]
    boxes += [_box_row(i + 10, i + 10, split="val",
                       px_area=500000.0) for i in range(10)]
    dim = check_distribution(_result(images, boxes, nc=1))
    assert _level_of(dim, "划分间尺寸分布一致性") in (
        LEVEL_WARN, LEVEL_FATAL)


def test_cross_split_leak_is_fatal() -> None:
    """同一 MD5 出现在多个划分判为严重。"""
    images = [_img_row(0, "train", md5="same"),
              _img_row(1, "val", md5="same"),
              _img_row(2, "train"), _img_row(3, "val")]
    boxes = [_box_row(0, 0), _box_row(1, 1)]
    dim = check_distribution(_result(images, boxes, nc=1))
    assert _level_of(dim, "跨划分图像泄漏") == LEVEL_FATAL


def test_no_leak_passes() -> None:
    """MD5 各不相同则无泄漏。"""
    images = [_img_row(0, "train"), _img_row(1, "val")]
    boxes = [_box_row(0, 0), _box_row(1, 1)]
    dim = check_distribution(_result(images, boxes, nc=1))
    assert _level_of(dim, "跨划分图像泄漏") == LEVEL_PASS


def test_eight_checks_always() -> None:
    """固定产出 8 个检查项。"""
    dim = check_distribution(_result([_img_row(0)], [_box_row(0, 0)],
                                     nc=1))
    assert len(dim.checks) == 8


def test_empty_boxes_no_crash() -> None:
    """无标注框时不抛异常。"""
    dim = check_distribution(_result([_img_row(0)], [], nc=1))
    assert len(dim.checks) == 8


# ---------- 跨划分场景泄漏 ----------

_SCENE_ITEM = "跨划分场景泄漏"


def _named(img_id: int, split: str, name: str) -> dict:
    """构造一行指定文件名的 images_df。"""
    row = _img_row(img_id, split)
    row["img_path"] = f"/ds/images/{split}/{name}.jpg"
    return row


def _check_of(dim: object, item: str) -> object:
    """取出指定检查项。"""
    for check in dim.checks:
        if check.item == item:
            return check
    raise AssertionError(f"未找到检查项：{item}")


def test_scene_leak_fatal_when_same_video_spans_splits() -> None:
    """同一视频的帧分在两个划分且占比高，判为严重。"""
    images = [_named(i, "train" if i < 3 else "val",
                     f"vid_a_frame{i:04d}") for i in range(6)]
    images += [_named(i, "train", f"solo{i}") for i in range(6, 10)]
    check = _check_of(check_distribution(_result(images, [], nc=1)),
                      _SCENE_ITEM)
    assert check.level == LEVEL_FATAL
    assert len(check.findings) == 6
    assert "train/val" in check.findings[0].detail
    assert "6/10" in check.detail


def test_scene_leak_warn_below_fatal_ratio() -> None:
    """命中占比不超过 5% 时只告警。"""
    images = [_named(0, "train", "vid_frame1"),
              _named(1, "val", "vid_frame2")]
    images += [_named(i, "train", f"solo{i}") for i in range(2, 100)]
    dim = check_distribution(_result(images, [], nc=1))
    assert _level_of(dim, _SCENE_ITEM) == LEVEL_WARN


def test_scene_leak_pass_when_groups_stay_in_one_split() -> None:
    """同一视频的帧都在同一划分则通过。"""
    images = [_named(0, "train", "vid_frame1"),
              _named(1, "train", "vid_frame2"),
              _named(2, "val", "other_frame1")]
    dim = check_distribution(_result(images, [], nc=1))
    assert _level_of(dim, _SCENE_ITEM) == LEVEL_PASS


def test_scene_leak_na_for_single_split() -> None:
    """划分不足两个时不适用。"""
    images = [_named(0, "train", "vid_frame1")]
    dim = check_distribution(
        _result(images, [], nc=1, splits=["train"]))
    assert _level_of(dim, _SCENE_ITEM) == LEVEL_NA


def test_scene_leak_detail_mentions_skip_reason() -> None:
    """没有像素采样时，结论里说明画面相近判定被跳过。"""
    images = [_named(0, "train", "a"), _named(1, "val", "b")]
    check = _check_of(check_distribution(_result(images, [], nc=1)),
                      _SCENE_ITEM)
    assert "已跳过画面相近判定" in check.detail


def test_scene_leak_respects_custom_regex() -> None:
    """自定义来源正则对质检生效。"""
    images = [_named(0, "train", "clipA-1"),
              _named(1, "val", "clipA-2")]
    result = _result(images, [], nc=1)
    plain = check_distribution(result)
    custom = check_distribution(
        result, {"scene_source_regex": r"-\d+$"})
    assert _level_of(plain, _SCENE_ITEM) == LEVEL_PASS
    assert _level_of(custom, _SCENE_ITEM) != LEVEL_PASS


def test_scene_leak_uses_pixel_samples() -> None:
    """有像素采样时，画面相近的图横跨划分也算泄漏。"""
    import numpy as np
    images = [_named(0, "train", "a"), _named(1, "val", "b")]
    for row in images:
        row["phash"] = 0x0F0F0F0F0F0F0F0F
    result = _result(images, [], nc=1)
    result.px_samples = np.full((2, 256), 90, np.uint8)
    check = _check_of(check_distribution(result), _SCENE_ITEM)
    assert check.level != LEVEL_PASS
    assert "已跳过" not in check.detail


def test_scene_grouping_not_run_for_single_split(monkeypatch) -> None:
    """划分不足两个时该项不适用，不应白跑一次场景分组。"""
    import core.metrics.distribution as dist

    def boom(*args, **kwargs):
        raise AssertionError("不应调用场景分组")

    monkeypatch.setattr(dist, "build_scene_groups", boom)
    images = [_named(0, "train", "vid_frame1")]
    dim = check_distribution(
        _result(images, [], nc=1, splits=["train"]))
    assert _level_of(dim, _SCENE_ITEM) == LEVEL_NA
