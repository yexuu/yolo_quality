# -*- coding: utf-8 -*-
"""场景分组测试：来源视频绑定、pHash 初筛、像素比对确认。

运行方式：
    python -m pytest tests/test_scenes.py -v
"""
from typing import List, Optional

import numpy as np
import pandas as pd
import pytest

from core.scenes import (
    build_scene_groups,
    compile_source_regex,
    leaked_groups,
    pixel_similar,
    source_of,
)

_BASE_HASH = 0x0F0F0F0F0F0F0F0F


def _flip(value: int, bits: int) -> int:
    """翻转低位的若干 bit，得到与原值汉明距离为 bits 的哈希。"""
    return value ^ ((1 << bits) - 1)


def _images(rows: List[dict]) -> pd.DataFrame:
    """构造最小 images_df，img_id 取行号。"""
    data = []
    for img_id, row in enumerate(rows):
        data.append({
            "img_id": img_id,
            "split": row.get("split", "train"),
            "img_path": f"/ds/images/{row['name']}.jpg",
            "phash": row.get("phash", 0),
            "entropy": row.get("entropy", 7.0),
            "is_corrupt": row.get("corrupt", False),
        })
    return pd.DataFrame(data)


def _samples(values: List[int], count: int = 256) -> np.ndarray:
    """每张图一个常数灰度的采样矩阵。"""
    return np.array([[v] * count for v in values], np.uint8)


def _groups(rows: List[dict], samples: Optional[np.ndarray],
            thresholds: Optional[dict] = None) -> object:
    """跑一次分组。"""
    return build_scene_groups(_images(rows), samples, thresholds or {})


def test_source_of_builtin_suffixes() -> None:
    """内置规则识别帧号与秒数两种后缀。"""
    regex = compile_source_regex("")
    assert source_of("vid_a_frame00000026", regex) == "vid_a"
    assert source_of("DJI_0001_V_16.08s", regex) == "DJI_0001_V"
    assert source_of("DJI_0001_V_3s", regex) == "DJI_0001_V"
    assert source_of("AA00017", regex) is None


def test_source_of_custom_regex() -> None:
    """自定义正则覆盖内置规则。"""
    regex = compile_source_regex(r"-\d+$")
    assert source_of("clipA-12", regex) == "clipA"
    assert source_of("vid_a_frame0001", regex) is None


def test_source_of_empty_remainder_is_none() -> None:
    """正则把整个文件名吃掉时视为无来源，不能把全部图并成一组。"""
    assert source_of("anything", compile_source_regex(".*")) is None


def test_compile_invalid_regex_raises() -> None:
    """非法正则抛 ValueError，信息里带上原正则。"""
    with pytest.raises(ValueError, match=r"\(\["):
        compile_source_regex("([")


def test_pixel_similar_ratio_boundary() -> None:
    """相近点占比达到阈值即相近，差一点则不相近。"""
    left = np.zeros(10, np.uint8)
    right = np.array([0] * 8 + [200] * 2, np.uint8)
    assert pixel_similar(left, right, tol=16, ratio=0.8) is True
    assert pixel_similar(left, right, tol=16, ratio=0.81) is False


def test_pixel_similar_no_uint8_wraparound() -> None:
    """250 与 5 的差是 245，不能被无符号回绕算成 11。"""
    left = np.full(4, 250, np.uint8)
    right = np.full(4, 5, np.uint8)
    assert pixel_similar(left, right, tol=16, ratio=0.5) is False


def test_same_video_bound_even_if_pictures_differ() -> None:
    """同来源视频的帧整段绑定，与画面是否相近无关。"""
    rows = [{"name": "vid_frame0001", "phash": _BASE_HASH},
            {"name": "vid_frame0900", "phash": _flip(_BASE_HASH, 40)}]
    groups = _groups(rows, _samples([10, 240]))
    assert groups.group_of[0] == groups.group_of[1]


def test_phash_near_and_pixels_near_merge() -> None:
    """哈希相近且采样相近的两张图合并。"""
    rows = [{"name": "a", "phash": _BASE_HASH},
            {"name": "b", "phash": _flip(_BASE_HASH, 3)}]
    groups = _groups(rows, _samples([100, 105]))
    assert groups.group_of[0] == groups.group_of[1]
    assert groups.skipped == ""


def test_phash_near_but_pixels_far_not_merged() -> None:
    """哈希相近但采样点差异大的两张图不合并。"""
    rows = [{"name": "a", "phash": _BASE_HASH},
            {"name": "b", "phash": _flip(_BASE_HASH, 3)}]
    samples = _samples([100, 100])
    samples[1, :128] = 200
    groups = _groups(rows, samples)
    assert groups.group_of[0] != groups.group_of[1]


def test_phash_far_not_merged_even_if_pixels_equal() -> None:
    """初筛未过（距离 13 > 12）时，采样完全相同也不合并。"""
    rows = [{"name": "a", "phash": _BASE_HASH},
            {"name": "b", "phash": _flip(_BASE_HASH, 13)}]
    groups = _groups(rows, _samples([100, 100]))
    assert groups.group_of[0] != groups.group_of[1]


def test_phash_at_threshold_is_candidate() -> None:
    """距离恰为阈值 12 时仍是候选对。"""
    rows = [{"name": "a", "phash": _BASE_HASH},
            {"name": "b", "phash": _flip(_BASE_HASH, 12)}]
    groups = _groups(rows, _samples([100, 100]))
    assert groups.group_of[0] == groups.group_of[1]


def test_zero_phash_low_entropy_and_corrupt_excluded() -> None:
    """哈希失败、低信息量、损坏的图不参与画面相近比较。"""
    rows = [{"name": "z1", "phash": 0}, {"name": "z2", "phash": 0},
            {"name": "e1", "phash": _BASE_HASH, "entropy": 1.0},
            {"name": "e2", "phash": _BASE_HASH, "entropy": 1.0},
            {"name": "c1", "phash": _BASE_HASH, "corrupt": True},
            {"name": "c2", "phash": _BASE_HASH, "corrupt": True}]
    groups = _groups(rows, _samples([50] * 6))
    assert len(set(groups.group_of.values())) == 6


def test_missing_px_samples_skips_similarity() -> None:
    """没有像素采样时只保留来源绑定，并说明跳过原因。"""
    rows = [{"name": "vid_frame1", "phash": _BASE_HASH},
            {"name": "vid_frame2", "phash": _flip(_BASE_HASH, 40)},
            {"name": "a", "phash": _BASE_HASH},
            {"name": "b", "phash": _BASE_HASH}]
    groups = _groups(rows, None)
    assert groups.group_of[0] == groups.group_of[1]
    assert groups.group_of[2] != groups.group_of[3]
    assert "已跳过画面相近判定" in groups.skipped


def test_too_many_images_skips_similarity() -> None:
    """图像数超过上限时跳过画面相近判定并说明。"""
    rows = [{"name": n, "phash": _BASE_HASH} for n in "abc"]
    groups = _groups(rows, _samples([9, 9, 9]),
                     {"near_dup_max_images": 2})
    assert len(set(groups.group_of.values())) == 3
    assert "超过上限" in groups.skipped


def test_group_id_is_min_img_id_and_transitive() -> None:
    """A~B、B~C 则三者同组，组号为组内最小 img_id。"""
    rows = [{"name": "x", "phash": _flip(_BASE_HASH, 20)},
            {"name": "a", "phash": _BASE_HASH},
            {"name": "b", "phash": _flip(_BASE_HASH, 10)},
            {"name": "c", "phash": _flip(_BASE_HASH, 20) ^ (1 << 63)}]
    samples = _samples([0, 100, 100, 100])
    groups = _groups(rows, samples)
    assert groups.group_of[1] == groups.group_of[2] == 1
    assert groups.group_of[0] == 0


def test_custom_regex_from_thresholds() -> None:
    """阈值里的自定义正则生效。"""
    rows = [{"name": "clipA-1", "phash": _BASE_HASH},
            {"name": "clipA-2", "phash": _flip(_BASE_HASH, 40)}]
    plain = _groups(rows, _samples([10, 240]))
    custom = _groups(rows, _samples([10, 240]),
                     {"scene_source_regex": r"-\d+$"})
    assert plain.group_of[0] != plain.group_of[1]
    assert custom.group_of[0] == custom.group_of[1]


def test_uint64_high_bit_hash_supported() -> None:
    """最高位为 1 的 64 位哈希不溢出。"""
    high = (1 << 63) | _BASE_HASH
    rows = [{"name": "a", "phash": high},
            {"name": "b", "phash": _flip(high, 2)}]
    groups = _groups(rows, _samples([30, 30]))
    assert groups.group_of[0] == groups.group_of[1]


def test_empty_images() -> None:
    """空表不报错。"""
    groups = build_scene_groups(_images([]), None, {})
    assert groups.group_of == {}


def test_leaked_groups_reports_splits() -> None:
    """横跨划分的组报出其划分列表，单划分组不出现。"""
    rows = [{"name": "v_frame1", "split": "val"},
            {"name": "v_frame2", "split": "train"},
            {"name": "w_frame1", "split": "train"},
            {"name": "w_frame2", "split": "train"}]
    images = _images(rows)
    groups = build_scene_groups(images, None, {})
    assert leaked_groups(images, groups) == {0: ["train", "val"]}


def test_already_grouped_pairs_skip_pixel_compare(monkeypatch) -> None:
    """已在同一组的候选对不再做像素比对，避免高度相似数据上的平方开销。"""
    import core.scenes as scenes

    calls = []
    real = scenes.pixel_similar

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(scenes, "pixel_similar", counting)
    count = 40
    rows = [{"name": f"img{i}", "phash": _BASE_HASH}
            for i in range(count)]
    groups = _groups(rows, _samples([80] * count))
    assert len(set(groups.group_of.values())) == 1
    assert len(calls) == count - 1
