# -*- coding: utf-8 -*-
"""图像级问题的分块定位与判定说明。

使用方法：
    from core.localize import localize, explain
    loc = localize(gray, "模糊", thresh=15.0)
    text = explain("模糊", lap_var, 15.0, loc)

设计说明：整图指标（拉普拉斯方差、灰度均值、直方图熵）只能说
「这张图有问题」，说不出「哪里有问题」。这里把图切成网格，逐块
用与整图完全相同的指标与阈值再判一次，命中块在预览上覆红。指标
口径与阈值不另起一套，保证「整图判模糊」与「块判模糊」可互相
印证。模糊的块判定对平坦区域（天空、墙面）有固有误报，说明文字
里明确提示。
"""
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import cv2
import numpy as np

from core.imaging import compute_entropy

ITEM_BLUR = "模糊"
ITEM_DARK = "过暗"
ITEM_BRIGHT = "过曝"
ITEM_LOW_ENTROPY = "低信息量"

LOCALIZABLE_ITEMS: Tuple[str, ...] = (
    ITEM_BLUR, ITEM_DARK, ITEM_BRIGHT, ITEM_LOW_ENTROPY)

# 检查项 → DEFAULT_THRESHOLDS 键 / images_df 数值列，供结果页取值。
THRESH_KEY_BY_ITEM: Dict[str, str] = {
    ITEM_BLUR: "blur_lap_var_thresh",
    ITEM_DARK: "dark_mean_thresh",
    ITEM_BRIGHT: "bright_mean_thresh",
    ITEM_LOW_ENTROPY: "low_entropy_thresh",
}
VALUE_COL_BY_ITEM: Dict[str, str] = {
    ITEM_BLUR: "lap_var",
    ITEM_DARK: "gray_mean",
    ITEM_BRIGHT: "gray_mean",
    ITEM_LOW_ENTROPY: "entropy",
}


@dataclass
class Localization:
    """分块定位结果。

    Attributes:
        mask: 形状 (rows, cols) 的布尔数组，True 为命中块。
        hit_ratio: 命中块占比，[0, 1]。
        grid: (rows, cols)。
    """

    mask: np.ndarray
    hit_ratio: float
    grid: Tuple[int, int]


def _tile_metric(item: str) -> Callable[[np.ndarray], float]:
    """按检查项返回块指标函数，口径与 core.imaging 整图指标一致。

    Args:
        item: 检查项名称。

    Returns:
        接收灰度块、返回标量的函数。

    Raises:
        ValueError: 不是可定位的四项之一。
    """
    if item == ITEM_BLUR:
        return lambda t: float(cv2.Laplacian(t, cv2.CV_64F).var())
    if item in (ITEM_DARK, ITEM_BRIGHT):
        return lambda t: float(t.mean())
    if item == ITEM_LOW_ENTROPY:
        return compute_entropy
    raise ValueError(
        f"检查项 {item!r} 不支持分块定位，仅支持 {LOCALIZABLE_ITEMS}")


def _is_hit(item: str, value: float, thresh: float) -> bool:
    """按检查项方向比较：过曝为大于阈值，其余为小于阈值。

    Args:
        item: 检查项名称。
        value: 块指标值。
        thresh: 阈值。

    Returns:
        命中返回 True。
    """
    if item == ITEM_BRIGHT:
        return value > thresh
    return value < thresh


def localize(gray: np.ndarray, item: str, thresh: float,
             max_grid: int = 8, min_tile: int = 16) -> Localization:
    """把灰度图切成网格，逐块按整图口径判定，返回命中掩码。

    Args:
        gray: 单通道灰度图。
        item: 检查项名称，须为 LOCALIZABLE_ITEMS 之一。
        thresh: 与整图判定相同的阈值。
        max_grid: 网格每边最多块数。
        min_tile: 块的最小边长（像素），小图据此缩减网格。

    Returns:
        Localization 实例。

    Raises:
        ValueError: item 不支持，或 gray 不是二维数组。
    """
    if gray.ndim != 2:
        raise ValueError(f"需要单通道灰度图，实际维度 {gray.ndim}")
    metric = _tile_metric(item)
    h, w = gray.shape
    rows = max(1, min(max_grid, h // min_tile))
    cols = max(1, min(max_grid, w // min_tile))
    row_edges = np.linspace(0, h, rows + 1, dtype=int)
    col_edges = np.linspace(0, w, cols + 1, dtype=int)
    mask = np.zeros((rows, cols), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            tile = gray[row_edges[r]:row_edges[r + 1],
                        col_edges[c]:col_edges[c + 1]]
            mask[r, c] = _is_hit(item, metric(tile), thresh)
    return Localization(mask=mask,
                        hit_ratio=float(mask.mean()),
                        grid=(rows, cols))


def explain(item: str, value: float, thresh: float,
            loc: Localization) -> str:
    """生成一句判定依据说明。

    Args:
        item: 检查项名称。
        value: 整图指标值（来自 images_df）。
        thresh: 阈值。
        loc: 分块定位结果。

    Returns:
        中文说明文本。

    Raises:
        ValueError: item 不支持。
    """
    ratio = f"{loc.hit_ratio:.0%}"
    if item == ITEM_BLUR:
        return (f"拉普拉斯方差 {value:.1f} < 阈值 {thresh}，判定为模糊"
                f"（值越小越模糊）。红色为局部方差低于阈值的块，占 "
                f"{ratio}。平坦区域（天空、墙面）方差天然偏低，请结合"
                f"有纹理的物体区域判断。")
    if item == ITEM_DARK:
        return (f"灰度均值 {value:.1f} < 阈值 {thresh}，判定为过暗。"
                f"红色为局部均值低于阈值的块，占 {ratio}。")
    if item == ITEM_BRIGHT:
        return (f"灰度均值 {value:.1f} > 阈值 {thresh}，判定为过曝。"
                f"红色为局部均值高于阈值的块，占 {ratio}。")
    if item == ITEM_LOW_ENTROPY:
        return (f"直方图熵 {value:.1f} < 阈值 {thresh}，判定为低信息量"
                f"（值越小画面越单调）。红色为局部熵低于阈值的块，占 "
                f"{ratio}。")
    raise ValueError(f"检查项 {item!r} 没有判定说明模板")
