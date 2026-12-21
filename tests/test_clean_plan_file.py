# -*- coding: utf-8 -*-
"""文件级清洗规则与冲突仲裁测试。"""
from pathlib import Path

import pandas as pd

from core.cleaning.plan import (
    CleanOverrides,
    rule_blur,
    rule_dark,
    rule_exact_dup,
    rule_low_entropy,
    rule_overexposed,
    rule_near_dup,
    rule_orphan_label,
    rule_split_leak,
    rule_unlabeled_image,
)

_IMG_COLS = ["img_id", "split", "img_path", "label_path", "md5",
             "phash", "has_label_file", "box_count", "is_corrupt",
             "lap_var", "gray_mean", "entropy"]


def _images(rows):
    """构造最小可用的 images_df。

    Args:
        rows: 字典列表，每个字典对应一张图。

    Returns:
        含清洗所需列的 DataFrame，缺失字段填默认值。
    """
    if not rows:
        return pd.DataFrame(columns=_IMG_COLS)
    filled = []
    for row in rows:
        item = {"img_id": 0, "split": "train", "img_path": "",
                "label_path": "", "md5": "", "phash": 0,
                "has_label_file": True, "box_count": 1,
                "is_corrupt": False, "lap_var": 300.0,
                "gray_mean": 128.0, "entropy": 7.0}
        item.update(row)
        filled.append(item)
    return pd.DataFrame(filled)[_IMG_COLS]


def test_orphan_label_returns_all_paths():
    """全部孤儿标注文件都被标记为不拷贝。"""
    paths = [Path("/d/train/labels/a.txt"),
             Path("/d/train/labels/b.txt")]
    assert rule_orphan_label(paths) == set(paths)


def test_orphan_label_empty():
    """无孤儿标注时返回空集合。"""
    assert rule_orphan_label([]) == set()


def test_exact_dup_keeps_one_per_md5():
    """md5 相同的图只保留一张，其余标记删除。"""
    images = _images([
        {"img_id": 1, "md5": "aa"},
        {"img_id": 2, "md5": "aa"},
        {"img_id": 3, "md5": "bb"},
    ])
    assert rule_exact_dup(images) == {2}


def test_exact_dup_keeps_smallest_img_id():
    """保留 img_id 最小者，保证结果可重现。"""
    images = _images([
        {"img_id": 9, "md5": "aa"},
        {"img_id": 4, "md5": "aa"},
        {"img_id": 7, "md5": "aa"},
    ])
    assert rule_exact_dup(images) == {7, 9}


def test_exact_dup_ignores_empty_md5():
    """md5 为空（扫描失败）的图不参与去重。"""
    images = _images([
        {"img_id": 1, "md5": ""},
        {"img_id": 2, "md5": ""},
    ])
    assert rule_exact_dup(images) == set()


def test_split_leak_removes_val_side_only():
    """跨划分泄漏只删 val/test 侧，train 侧保留。"""
    images = _images([
        {"img_id": 1, "md5": "aa", "split": "train"},
        {"img_id": 2, "md5": "aa", "split": "val"},
    ])
    assert rule_split_leak(images) == {2}


def test_split_leak_prefers_val_over_test():
    """无 train 侧时按 train>val>test 优先级保留 val。"""
    images = _images([
        {"img_id": 1, "md5": "aa", "split": "test"},
        {"img_id": 2, "md5": "aa", "split": "val"},
    ])
    assert rule_split_leak(images) == {1}


def test_split_leak_ignores_non_leaked():
    """只出现在单个划分的图不受影响。"""
    images = _images([
        {"img_id": 1, "md5": "aa", "split": "train"},
        {"img_id": 2, "md5": "bb", "split": "val"},
    ])
    assert rule_split_leak(images) == set()


def test_near_dup_groups_by_hamming():
    """pHash 汉明距离在阈值内的图只保留一张。

    phash 为 int：1 与 3 二进制只差 1 位（1^3=2），距离 1<=5，
    判为近似重复；0xFFFF...FF 与 1 相差 63 位，远超阈值。
    """
    images = _images([
        {"img_id": 1, "phash": 1},
        {"img_id": 2, "phash": 3},
        {"img_id": 3, "phash": 0xFFFFFFFFFFFFFFFF},
    ])
    assert rule_near_dup(images, hamming=5,
                         max_images=1000) == {2}


def test_near_dup_skipped_over_limit():
    """图像数超过上限时整条规则跳过，与质检层保持一致。"""
    images = _images([
        {"img_id": 1, "phash": 1},
        {"img_id": 2, "phash": 3},
    ])
    assert rule_near_dup(images, hamming=5, max_images=1) == set()


def test_near_dup_ignores_zero_sentinel():
    """phash 为 0（扫描失败）的图不参与近似重复比较。"""
    images = _images([
        {"img_id": 1, "phash": 0},
        {"img_id": 2, "phash": 0},
    ])
    assert rule_near_dup(images, hamming=5,
                         max_images=1000) == set()


def test_unlabeled_image_hits_missing_and_empty():
    """无标注文件与标注为空的图都算未标注。"""
    images = _images([
        {"img_id": 1, "has_label_file": False, "box_count": 0},
        {"img_id": 2, "has_label_file": True, "box_count": 0},
        {"img_id": 3, "has_label_file": True, "box_count": 5},
    ])
    assert rule_unlabeled_image(images) == {1, 2}


from core.cleaning.plan import collect_file_drops


class _FakeSpec:
    """最小 DatasetSpec 替身，只提供清洗用到的字段。"""

    def __init__(self):
        self.nc = 2
        self.nc_source = "data.yaml"
        self.root = Path("/d")
        self.name = "demo"
        self.extra_dirs = []


class _FakeResult:
    """最小 ScanResult 替身。"""

    def __init__(self, images, orphans=None):
        self.images_df = images
        self.boxes_df = pd.DataFrame()
        self.orphan_labels = orphans or []
        self.task_type = "detect"
        self.spec = _FakeSpec()


_TH = {"phash_hamming_thresh": 5, "near_dup_max_images": 200000,
       "blur_lap_var_thresh": 15.0, "dark_mean_thresh": 40,
       "bright_mean_thresh": 215, "low_entropy_thresh": 4.0}


def test_split_leak_wins_over_exact_dup():
    """冲突 1：两条规则都想删同一张图时，归因记 split_leak。

    exact_dup 的「随便留一张」可能留下 val 那份导致泄漏未解除，
    split_leak 明确指定删 val/test 侧，语义更强，因此优先。
    """
    images = _images([
        {"img_id": 1, "md5": "aa", "split": "train"},
        {"img_id": 2, "md5": "aa", "split": "val"},
    ])
    drops = collect_file_drops(_FakeResult(images),
                               ["exact_dup", "split_leak"], _TH)
    assert drops.img_ids == {2}
    assert drops.reason_by_img[2] == "split_leak"


def test_only_enabled_rules_take_effect():
    """未启用的规则不产生任何删除。"""
    images = _images([
        {"img_id": 1, "md5": "aa", "split": "train"},
        {"img_id": 2, "md5": "aa", "split": "val"},
    ])
    drops = collect_file_drops(_FakeResult(images), ["coord_oob"],
                               _TH)
    assert drops.img_ids == set()


def test_orphan_labels_collected_when_enabled():
    """启用 orphan_label 时孤儿标注进入删除集合。"""
    orphans = [Path("/d/train/labels/x.txt")]
    drops = collect_file_drops(
        _FakeResult(_images([]), orphans=orphans),
        ["orphan_label"], _TH)
    assert drops.orphan_labels == set(orphans)


def test_blur_rule_hits_below_thresh():
    """lap_var 低于阈值的图被删，损坏图不参与。"""
    images = _images([
        {"img_id": 1, "lap_var": 5.0},
        {"img_id": 2, "lap_var": 50.0},
        {"img_id": 3, "lap_var": 1.0, "is_corrupt": True},
    ])
    assert rule_blur(images, 15.0) == {1}


def test_dark_and_overexposed_rules():
    """灰度均值低于/高于阈值分别命中过暗/过曝。"""
    images = _images([
        {"img_id": 1, "gray_mean": 20.0},
        {"img_id": 2, "gray_mean": 128.0},
        {"img_id": 3, "gray_mean": 240.0},
    ])
    assert rule_dark(images, 40) == {1}
    assert rule_overexposed(images, 215) == {3}


def test_low_entropy_rule():
    """熵低于阈值命中。"""
    images = _images([
        {"img_id": 1, "entropy": 2.0},
        {"img_id": 2, "entropy": 7.0},
    ])
    assert rule_low_entropy(images, 4.0) == {1}


def test_image_quality_rules_only_when_enabled():
    """未启用 blur 时模糊图不删；启用后归因为 blur。"""
    images = _images([{"img_id": 1, "lap_var": 5.0}])
    off = collect_file_drops(_FakeResult(images), ["exact_dup"], _TH)
    assert off.img_ids == set()
    on = collect_file_drops(_FakeResult(images), ["blur"], _TH)
    assert on.img_ids == {1}
    assert on.reason_by_img[1] == "blur"


def test_image_quality_rules_have_lowest_priority():
    """同图既是精确重复又模糊时归因为 exact_dup。"""
    images = _images([
        {"img_id": 1, "md5": "aa"},
        {"img_id": 2, "md5": "aa", "lap_var": 5.0},
    ])
    drops = collect_file_drops(_FakeResult(images),
                               ["exact_dup", "blur"], _TH)
    assert drops.reason_by_img[2] == "exact_dup"


def test_overrides_exempt_file_drop():
    """人工否决 (img_id, rule_id) 后该图不再删除。"""
    images = _images([
        {"img_id": 1, "md5": "aa"},
        {"img_id": 2, "md5": "aa"},
    ])
    ov = CleanOverrides(files={(2, "exact_dup")})
    drops = collect_file_drops(_FakeResult(images), ["exact_dup"],
                               _TH, ov)
    assert drops.img_ids == set()


def test_overrides_only_match_same_rule():
    """否决的是 near_dup，不影响 exact_dup 对同图的删除。"""
    images = _images([
        {"img_id": 1, "md5": "aa"},
        {"img_id": 2, "md5": "aa"},
    ])
    ov = CleanOverrides(files={(2, "near_dup")})
    drops = collect_file_drops(_FakeResult(images), ["exact_dup"],
                               _TH, ov)
    assert drops.img_ids == {2}


def test_overrides_exempt_orphan_label():
    """否决的孤儿标注路径不再列入删除。"""
    keep = Path("/d/train/labels/a.txt")
    drop = Path("/d/train/labels/b.txt")
    ov = CleanOverrides(label_paths={keep})
    drops = collect_file_drops(
        _FakeResult(_images([]), [keep, drop]), ["orphan_label"],
        _TH, ov)
    assert drops.orphan_labels == {drop}
