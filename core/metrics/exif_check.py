# -*- coding: utf-8 -*-
"""I 维度：EXIF 方向标记判定。

使用方法：
    from core.metrics.exif_check import check_exif
    dim = check_exif(scan_result)

设计说明：「解码尺寸随 EXIF 变化」定为严重，是因为一旦成立，说明
该图在「应用 EXIF」与「忽略 EXIF」两种读法下宽高不同。标注工具与
训练框架只要有一方与另一方不一致，标注框就是错位的，而训练全程不
报任何错，只表现为 mAP 莫名偏低——属于极难排查的静默错误。
"""
import logging
from typing import List

import pandas as pd

from core.scanner import ScanResult
from core.verdict import (
    LEVEL_FATAL,
    LEVEL_PASS,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    Finding,
    make_check,
)

logger = logging.getLogger(__name__)

_MAX_FINDINGS = 500


def _to_findings(hit: pd.DataFrame, item: str, level: str,
                 detail: str) -> List[Finding]:
    """把命中的图片行转成 Finding 列表。

    Args:
        hit: 命中的 images_df 子表。
        item: 检查项名称。
        level: 级别。
        detail: 问题描述模板。

    Returns:
        Finding 列表，最多 _MAX_FINDINGS 条。
    """
    return [
        Finding(item=item, level=level,
                detail=f"{detail}（Orientation="
                       f"{int(row['exif_orientation'])}）",
                file=str(row["img_path"]),
                img_id=int(row["img_id"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]


def _check_has_orientation(images: pd.DataFrame) -> CheckResult:
    """检查是否存在非正向的 EXIF 旋转标记。

    Args:
        images: images_df。

    Returns:
        CheckResult 实例。
    """
    item = "存在 EXIF 旋转标记"
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    hit = images[~images["exif_orientation"].isin([0, 1])]
    if hit.empty:
        return make_check(item, LEVEL_PASS, "未发现 EXIF 旋转标记")
    ratio = len(hit) / len(images)
    detail = (f"{len(hit)}/{len(images)} 张带旋转标记"
              f"（{ratio:.1%}），不同框架读法可能不一致")
    return make_check(item, LEVEL_WARN, detail,
                      _to_findings(hit, item, LEVEL_WARN,
                                   "存在 EXIF 旋转标记"))


def _check_size_mismatch(images: pd.DataFrame) -> CheckResult:
    """检查解码尺寸是否随 EXIF 设置而变化。

    Args:
        images: images_df。

    Returns:
        CheckResult 实例。命中即为严重。
    """
    item = "解码尺寸随 EXIF 变化"
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    hit = images[images["exif_size_mismatch"]]
    if hit.empty:
        return make_check(item, LEVEL_PASS, "两种读法尺寸一致")
    detail = (f"{len(hit)} 张图在应用与忽略 EXIF 两种读法下宽高不同，"
              f"标注框必然错位")
    return make_check(item, LEVEL_FATAL, detail,
                      _to_findings(hit, item, LEVEL_FATAL,
                                   "应用与忽略 EXIF 的尺寸不一致"))


def check_exif(result: ScanResult) -> DimensionResult:
    """执行 I 维度（EXIF 方向标记）的全部检查。

    Args:
        result: 扫描结果。

    Returns:
        DimensionResult 实例，固定含 2 个检查项。
    """
    images = result.images_df
    dim = DimensionResult("I", [
        _check_has_orientation(images),
        _check_size_mismatch(images),
    ])
    logger.info("I 维度判定完成：得分 %s，严重项 %s",
                dim.score(), dim.fatal_items())
    return dim
