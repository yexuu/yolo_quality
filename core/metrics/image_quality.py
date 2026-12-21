# -*- coding: utf-8 -*-
"""A 维度：图像层质量判定。

使用方法：
    from core.metrics.image_quality import check_image_quality
    dim = check_image_quality(scan_result)

设计说明：除「文件损坏」外，所有检查都先剔除损坏图再统计——损坏图
的亮度、模糊度等指标全为 0，若一并统计会把「过暗」等结论完全污染。
占比分母统一为图像总数。
"""
import logging
from typing import Dict, List, Optional

import pandas as pd

from config.defaults import DEFAULT_THRESHOLDS
from core.imaging import hamming_distance
from core.scanner import ScanResult
from core.verdict import (
    LEVEL_PASS,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    Finding,
    make_check,
    ratio_level,
)

logger = logging.getLogger(__name__)

_MAX_FINDINGS = 500
_PHASH_BUCKET_SHIFT = 48      # 取 pHash 高 16 位分桶


def _findings_from(hit: pd.DataFrame, item: str, level: str,
                   detail_col: Optional[str] = None) -> List[Finding]:
    """把命中的图片行转成 Finding 列表。

    Args:
        hit: 命中的 images_df 子表。
        item: 检查项名称。
        level: 级别。
        detail_col: 用作描述的列名，None 表示不附数值。

    Returns:
        Finding 列表，最多 _MAX_FINDINGS 条。
    """
    findings: List[Finding] = []
    for _, row in hit.head(_MAX_FINDINGS).iterrows():
        detail = ""
        if detail_col is not None:
            detail = f"{detail_col}={row[detail_col]:.1f}"
        findings.append(Finding(item=item, level=level, detail=detail,
                                file=str(row["img_path"]),
                                img_id=int(row["img_id"])))
    return findings


def _ratio_check(item: str, hit: pd.DataFrame, total: int,
                 warn: float, fatal: Optional[float] = None,
                 detail_col: Optional[str] = None,
                 always_list: bool = False) -> CheckResult:
    """通用占比型检查：按命中占比判级。

    升级为「严重」还需命中数达到 FATAL_MIN_COUNT，避免小数据集里
    一两张问题图就把整个数据集熔断。

    Args:
        item: 检查项名称。
        hit: 命中的子表。
        total: 分母，图像总数。
        warn: 告警占比阈值。
        fatal: 严重占比阈值，None 表示不会触发严重。
        detail_col: 用于问题描述的列名。
        always_list: 通过级别也附带逐图 findings，供人工复核。

    Returns:
        CheckResult 实例。
    """
    if total <= 0:
        return make_check(item, LEVEL_PASS, "无可统计图片")
    ratio = len(hit) / total
    level = ratio_level(ratio, warn, fatal, hit_count=len(hit))
    detail = f"{len(hit)}/{total}（{ratio:.1%}）"
    if level == LEVEL_PASS and not always_list:
        return make_check(item, level, detail)
    return make_check(item, level, detail,
                      _findings_from(hit, item, level, detail_col))


def _check_exact_dup(images: pd.DataFrame, total: int,
                     thresholds: Dict) -> CheckResult:
    """按 MD5 分组检出精确重复。

    Args:
        images: 有效图片子表。
        total: 图像总数。
        thresholds: 阈值字典。

    Returns:
        CheckResult 实例。
    """
    item = "精确重复"
    if images.empty:
        return make_check(item, LEVEL_PASS, "无可统计图片")
    valid = images[images["md5"].astype(str) != ""]
    hit = valid[valid.duplicated(subset=["md5"], keep=False)]
    return _ratio_check(item, hit, total, warn=0.0, fatal=0.05)


def _check_near_dup(images: pd.DataFrame, total: int,
                    thresholds: Dict) -> CheckResult:
    """按 pHash 高位分桶检出近似重复。

    分桶后仅在桶内两两比较，避免全量 O(N²)。图像数超过上限时整项
    跳过，并在 detail 中明示，不静默略过。

    Args:
        images: 有效图片子表。
        total: 图像总数。
        thresholds: 阈值字典。

    Returns:
        CheckResult 实例。
    """
    item = "近似重复"
    limit = thresholds["near_dup_max_images"]
    if total > limit:
        return make_check(
            item, LEVEL_PASS,
            f"已跳过：图像数 {total} 超过上限 {limit}，"
            f"两两比较代价过高")
    if images.empty:
        return make_check(item, LEVEL_PASS, "无可统计图片")

    # 低信息量（纯色/大面积留白）图片在 pHash 依赖的低频 DCT 上
    # 判别力极弱，内容完全不同的两张图也可能落到相同哈希，纳入比较
    # 会把它们误判为近似重复。只在有足够信息量的图片间比较。
    comparable = images[
        images["entropy"] >= thresholds["low_entropy_thresh"]]

    max_distance = thresholds["phash_hamming_thresh"]
    buckets: Dict[int, List[int]] = {}
    for idx, value in zip(comparable.index, comparable["phash"]):
        buckets.setdefault(int(value) >> _PHASH_BUCKET_SHIFT,
                           []).append(idx)

    duplicated = set()
    for members in buckets.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                left = int(comparable.at[members[i], "phash"])
                right = int(comparable.at[members[j], "phash"])
                if hamming_distance(left, right) <= max_distance:
                    duplicated.add(members[i])
                    duplicated.add(members[j])
    hit = comparable.loc[sorted(duplicated)]
    return _ratio_check(item, hit, total, warn=0.02)


def _check_grayscale(images: pd.DataFrame, total: int) -> CheckResult:
    """检出灰度图混入。

    全部为灰度是红外等场景的正常设计，只在部分为灰度时告警。

    Args:
        images: 有效图片子表。
        total: 图像总数。

    Returns:
        CheckResult 实例。
    """
    item = "灰度图混入"
    if images.empty:
        return make_check(item, LEVEL_PASS, "无可统计图片")
    hit = images[images["is_gray"]]
    ratio = len(hit) / len(images)
    if ratio <= 0.0 or ratio >= 1.0:
        return make_check(item, LEVEL_PASS,
                          f"灰度图占比 {ratio:.1%}，无混用")
    detail = f"{len(hit)}/{len(images)} 为灰度图（{ratio:.1%}），彩色与灰度混用"
    return make_check(item, LEVEL_WARN, detail,
                      _findings_from(hit, item, LEVEL_WARN))


def _check_resolution(images: pd.DataFrame, total: int,
                      thresholds: Dict) -> CheckResult:
    """检出分辨率显著偏离中位数的图片。

    Args:
        images: 有效图片子表。
        total: 图像总数。
        thresholds: 阈值字典。

    Returns:
        CheckResult 实例。
    """
    item = "分辨率异常"
    if images.empty:
        return make_check(item, LEVEL_PASS, "无可统计图片")
    area = images["width"] * images["height"]
    median = float(area.median())
    if median <= 0:
        return make_check(item, LEVEL_PASS, "无有效分辨率")
    ratio_limit = thresholds["resolution_deviation_ratio"]
    deviation = area / median
    candidate = images[(deviation > ratio_limit)
                       | (deviation < 1.0 / ratio_limit)]
    if candidate.empty:
        return _ratio_check(item, candidate, total, warn=0.05)

    # 某一分辨率若被足够多图片共用，视为数据集里存在的另一种合法
    # 分辨率（如混合了两种相机/来源），即使与全局中位数偏离很大也
    # 不算异常，避免整簇合法图片被误报。
    min_count = thresholds["resolution_cluster_min_count"]
    cluster_size = images.groupby(["width", "height"]).size()
    keys = list(zip(candidate["width"], candidate["height"]))
    is_outlier = [cluster_size[key] < min_count for key in keys]
    hit = candidate[is_outlier]
    return _ratio_check(item, hit, total, warn=0.05)


def check_image_quality(result: ScanResult,
                        thresholds: Optional[Dict] = None
                        ) -> DimensionResult:
    """执行 A 维度（图像层质量）的全部检查。

    Args:
        result: 扫描结果。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。

    Returns:
        DimensionResult 实例，固定含 9 个检查项。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)

    images = result.images_df
    total = len(images)
    corrupt = images[images["is_corrupt"]] if total else images
    valid = images[~images["is_corrupt"]] if total else images

    checks = [
        _ratio_check("文件损坏", corrupt, total, warn=0.0,
                     fatal=0.005),
        _check_exact_dup(valid, total, conf),
        _check_near_dup(valid, total, conf),
        _ratio_check("过暗",
                     valid[valid["gray_mean"]
                           < conf["dark_mean_thresh"]],
                     total, warn=0.05, detail_col="gray_mean",
                     always_list=True),
        _ratio_check("过曝",
                     valid[valid["gray_mean"]
                           > conf["bright_mean_thresh"]],
                     total, warn=0.05, detail_col="gray_mean",
                     always_list=True),
        _ratio_check("模糊",
                     valid[valid["lap_var"]
                           < conf["blur_lap_var_thresh"]],
                     total, warn=0.10, detail_col="lap_var",
                     always_list=True),
        _check_grayscale(valid, total),
        _ratio_check("低信息量",
                     valid[valid["entropy"]
                           < conf["low_entropy_thresh"]],
                     total, warn=0.05, detail_col="entropy",
                     always_list=True),
        _check_resolution(valid, total, conf),
    ]
    dim = DimensionResult("A", checks)
    logger.info("A 维度判定完成：得分 %s，严重项 %s",
                dim.score(), dim.fatal_items())
    return dim
