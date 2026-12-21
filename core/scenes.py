# -*- coding: utf-8 -*-
"""场景分组：把「同一场景」的图归为一组，供泄漏检查与重划分共用。

使用方法：
    from core.scenes import build_scene_groups, leaked_groups
    groups = build_scene_groups(result.images_df, result.px_samples,
                                thresholds)
    leaked = leaked_groups(result.images_df, groups)

设计说明：场景 = 同一来源视频的全部帧 ∪ 画面相近的图。画面相近分
两步，都成立才合并：先用 pHash 汉明距离初筛出候选对，再比较两张图
在同一批采样点上的灰度值确认。只用哈希容易把构图相似的不同场景
误并；只做像素比对则要全量两两比较采样矩阵，代价高一个数量级。

质检（D 维度）与清洗（重划分）必须调用本模块的同一个入口，否则会
出现「质检说有泄漏、清洗却没修掉」。
"""
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Pattern

import numpy as np
import pandas as pd

from config.defaults import DEFAULT_THRESHOLDS

logger = logging.getLogger(__name__)

# 视频抽帧文件名的帧号后缀：_frame000123 或 _12.5s。去掉后即来源名。
DEFAULT_SOURCE_REGEX = r"_(frame\d+|\d+(?:\.\d+)?s)$"

_POPCOUNT = np.array([bin(v).count("1") for v in range(256)], np.uint8)


def compile_source_regex(pattern: str) -> Pattern[str]:
    """编译用于识别帧号后缀的正则。

    Args:
        pattern: 用户提供的正则，空串表示使用内置规则。

    Returns:
        已编译的正则对象。

    Raises:
        ValueError: 正则语法非法，信息含原正则与原因。
    """
    try:
        return re.compile(pattern or DEFAULT_SOURCE_REGEX)
    except re.error as exc:
        raise ValueError(
            f"视频来源正则非法：{pattern}（{exc}）") from exc


def source_of(stem: str, regex: Pattern[str]) -> Optional[str]:
    """从文件名（不含扩展名）取出来源视频名。

    Args:
        stem: 文件名主干。
        regex: 匹配帧号后缀的正则。

    Returns:
        去掉后缀后的来源名；未匹配，或去掉后为空串时返回 None。
        空串不算来源——否则一条过宽的正则会把全部图并成一组。
    """
    source, hits = regex.subn("", stem, count=1)
    if not hits or not source:
        return None
    return source


def pixel_similar(left: np.ndarray, right: np.ndarray, tol: int,
                  ratio: float) -> bool:
    """比较两张图在同一批采样点上的灰度值是否相近。

    Args:
        left: 第一张图的采样，uint8。
        right: 第二张图的采样，点位与 left 相同。
        tol: 单点灰度差的容差。
        ratio: 判定相近所需的「容差内点数占比」下限。

    Returns:
        容差内的点占比不低于 ratio 返回 True。
    """
    # 先转有符号再相减，uint8 直接相减会回绕（250 - 5 变成 11）
    diff = np.abs(left.astype(np.int16) - right.astype(np.int16))
    return bool((diff <= tol).mean() >= ratio)


@dataclass
class SceneGroups:
    """场景分组结果。

    Attributes:
        group_of: img_id 到组号的映射，组号取组内最小 img_id。
        skipped: 画面相近判定未执行的原因，已执行为空串。
    """

    group_of: Dict[int, int] = field(default_factory=dict)
    skipped: str = ""


class _UnionFind:
    """并查集（Union-Find），按表内行位置合并。"""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        """返回 x 所在集合的根，并做路径压缩。"""
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        """合并 a、b 所在集合。"""
        self.parent[self.find(b)] = self.find(a)


def _union_sources(images: pd.DataFrame, regex: Pattern[str],
                   uf: _UnionFind) -> None:
    """把同一来源视频的图合并。

    Args:
        images: 图片表，需含 img_path 列。
        regex: 匹配帧号后缀的正则。
        uf: 并查集，就地修改。
    """
    first_of: Dict[str, int] = {}
    for pos, path in enumerate(images["img_path"]):
        source = source_of(Path(str(path)).stem, regex)
        if source is not None:
            uf.union(first_of.setdefault(source, pos), pos)


def _comparable_positions(images: pd.DataFrame, px_rows: int,
                          min_entropy: float) -> np.ndarray:
    """选出可参与画面相近比较的行位置。

    哈希计算失败（值为 0）、损坏、低信息量的图不参与：低信息量图
    的 pHash 判别力极弱，内容不同也可能相同，理由与「近似重复」
    检查一致。表里没有 entropy / is_corrupt 列时视为全部合格。

    Args:
        images: 图片表。
        px_rows: 采样矩阵行数，img_id 超出的图没有采样，不参与。
        min_entropy: 信息熵下限。

    Returns:
        合格行的位置数组。
    """
    ok = np.array([int(v) != 0 for v in images["phash"]], bool)
    ok &= images["img_id"].to_numpy(dtype=np.int64) < px_rows
    if "is_corrupt" in images.columns:
        ok &= ~images["is_corrupt"].to_numpy(dtype=bool)
    if "entropy" in images.columns:
        ok &= images["entropy"].to_numpy(dtype=float) >= min_entropy
    return np.nonzero(ok)[0]


def _union_similar(images: pd.DataFrame, px_samples: np.ndarray,
                   conf: Dict, uf: _UnionFind) -> None:
    """pHash 初筛出候选对，像素比对确认后合并。

    逐行与其后所有行做向量化异或，不写 Python 双重循环。

    Args:
        images: 图片表。
        px_samples: 采样矩阵，行号即 img_id。
        conf: 已合并默认值的阈值字典。
        uf: 并查集，就地修改。
    """
    positions = _comparable_positions(
        images, len(px_samples), conf["low_entropy_thresh"])
    if len(positions) < 2:
        return
    ids = images["img_id"].to_numpy(dtype=np.int64)[positions]
    hashes = np.array(
        [int(images["phash"].iloc[p]) for p in positions], np.uint64)
    as_bytes = hashes.view(np.uint8).reshape(-1, 8)
    max_dist = conf["scene_hamming_thresh"]
    tol, ratio = conf["pixel_diff_tol"], conf["pixel_match_ratio"]
    for i in range(len(positions) - 1):
        dist = _POPCOUNT[as_bytes[i + 1:] ^ as_bytes[i]].sum(axis=1)
        for offset in np.nonzero(dist <= max_dist)[0]:
            j = i + 1 + int(offset)
            left, right = int(positions[i]), int(positions[j])
            # 已在同一组的不再比像素：固定机位的视频里几千帧互为
            # 候选，逐对比对是平方开销，而结果不会因此改变。
            if uf.find(left) == uf.find(right):
                continue
            if pixel_similar(px_samples[ids[i]], px_samples[ids[j]],
                             tol, ratio):
                uf.union(left, right)


def _skip_reason(total: int, px_samples: Optional[np.ndarray],
                 limit: int) -> str:
    """判断画面相近判定是否需要跳过。

    Args:
        total: 图像数。
        px_samples: 采样矩阵，None 表示扫描结果里没有。
        limit: 图像数上限。

    Returns:
        跳过原因；无需跳过返回空串。
    """
    if px_samples is None:
        return "扫描结果不含像素采样（旧缓存），已跳过画面相近判定"
    if total > limit:
        return (f"图像数 {total} 超过上限 {limit}，"
                f"已跳过画面相近判定")
    return ""


def build_scene_groups(images: pd.DataFrame,
                       px_samples: Optional[np.ndarray],
                       thresholds: Optional[Dict]) -> SceneGroups:
    """把图片归入场景组。

    Args:
        images: 图片表，需含 img_id / img_path / phash 列。
        px_samples: 采样矩阵，行号即 img_id；None 时只做来源绑定。
        thresholds: 阈值覆盖字典，缺省项取默认值。

    Returns:
        SceneGroups 实例。

    Raises:
        ValueError: 自定义来源正则非法。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    conf.update(thresholds or {})
    if images.empty:
        return SceneGroups()

    uf = _UnionFind(len(images))
    _union_sources(images, compile_source_regex(
        conf["scene_source_regex"]), uf)
    skipped = _skip_reason(len(images), px_samples,
                           conf["near_dup_max_images"])
    if skipped:
        logger.warning("%s", skipped)
    else:
        _union_similar(images, px_samples, conf, uf)

    ids = [int(v) for v in images["img_id"]]
    lowest: Dict[int, int] = {}
    for pos, img_id in enumerate(ids):
        root = uf.find(pos)
        lowest[root] = min(lowest.get(root, img_id), img_id)
    group_of = {img_id: lowest[uf.find(pos)]
                for pos, img_id in enumerate(ids)}
    logger.info("场景分组：%d 张图归为 %d 组", len(ids),
                len(set(group_of.values())))
    return SceneGroups(group_of=group_of, skipped=skipped)


def leaked_groups(images: pd.DataFrame,
                  groups: SceneGroups) -> Dict[int, List[str]]:
    """找出横跨多个划分的场景组。

    Args:
        images: 图片表，需含 img_id / split 列。
        groups: 场景分组结果。

    Returns:
        组号到其所在划分（已排序）的映射，只含横跨两个及以上划分
        的组。
    """
    splits: Dict[int, set] = {}
    for img_id, split in zip(images["img_id"], images["split"]):
        splits.setdefault(groups.group_of[int(img_id)],
                          set()).add(str(split))
    return {gid: sorted(found) for gid, found in splits.items()
            if len(found) > 1}
