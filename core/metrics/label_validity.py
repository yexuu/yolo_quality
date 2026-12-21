# -*- coding: utf-8 -*-
"""B 维度：标注合法性判定。

使用方法：
    from core.metrics.label_validity import check_label_validity
    dim = check_label_validity(scan_result)
    print(dim.score(), dim.has_fatal())

设计说明：本维度权重最高（0.28），因为其中全部是硬错误——坐标越界
或类别号越界的数据集直接就是不能用的。判据一律基于 error_code 与
布尔列，绝不匹配 error 文本内容。
"""
import logging
from typing import List

import pandas as pd

from core.labels import (
    ERR_LEX,
    ERR_NEG_CLS,
    ERR_POLY_ODD,
    ERR_TOKEN,
    ERR_ZERO_WH,
)
from core.scanner import ScanResult
from core.verdict import (
    LEVEL_FATAL,
    LEVEL_NA,
    LEVEL_PASS,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    Finding,
    make_check,
)

logger = logging.getLogger(__name__)

_MAX_FINDINGS = 500          # 单个检查项最多保留的问题记录数
_UNLABELED_WARN_RATIO = 0.2  # 未标注图占比告警阈值
_FORMAT_ERROR_CODES = (ERR_LEX, ERR_TOKEN, ERR_POLY_ODD)


def _box_findings(boxes: pd.DataFrame, images: pd.DataFrame,
                  item: str, level: str) -> List[Finding]:
    """把问题框转成 Finding 列表，附带文件路径与行号。

    Args:
        boxes: 已筛选出的问题框子表。
        images: 完整的 images_df，用于反查标注文件路径。
        item: 检查项名称。
        level: 级别。

    Returns:
        Finding 列表，最多 _MAX_FINDINGS 条。
    """
    if boxes.empty:
        return []
    label_map = dict(zip(images["img_id"], images["label_path"]))
    findings: List[Finding] = []
    for _, row in boxes.head(_MAX_FINDINGS).iterrows():
        findings.append(Finding(
            item=item,
            level=level,
            detail=str(row["error"]) or f"类别号 {row['cls']}",
            file=str(label_map.get(row["img_id"], "")),
            line_no=int(row["line_no"]),
            img_id=int(row["img_id"]),
        ))
    return findings


def _check_by_error_code(result: ScanResult, item: str,
                         codes: tuple) -> CheckResult:
    """按错误码集合筛出问题框并生成检查项结果。

    Args:
        result: 扫描结果。
        item: 检查项名称。
        codes: 命中的错误码元组。

    Returns:
        CheckResult 实例。命中任意一条即判为严重。
    """
    boxes = result.boxes_df
    if boxes.empty:
        return make_check(item, LEVEL_PASS, "无标注框")
    hit = boxes[boxes["error_code"].isin(codes)]
    if hit.empty:
        return make_check(item, LEVEL_PASS, "未发现问题")
    detail = f"发现 {len(hit)} 处（共 {len(boxes)} 个标注框）"
    return make_check(item, LEVEL_FATAL, detail,
                      _box_findings(hit, result.images_df, item,
                                    LEVEL_FATAL))


def _check_class_range(result: ScanResult) -> CheckResult:
    """检查类别号是否越界。

    nc 由推断得来时判为不适用——失去权威类别数后报「通过」是假阴性。

    Args:
        result: 扫描结果。

    Returns:
        CheckResult 实例。
    """
    item = "类别号越界"
    if result.spec.nc_source != "data.yaml":
        return make_check(item, LEVEL_NA,
                          "data.yaml 缺失，无权威类别数，无法判定")
    boxes = result.boxes_df
    if boxes.empty:
        return make_check(item, LEVEL_PASS, "无标注框")
    nc = result.spec.nc
    hit = boxes[(boxes["cls"] >= nc)
                | (boxes["error_code"] == ERR_NEG_CLS)]
    if hit.empty:
        return make_check(item, LEVEL_PASS, f"全部类别号落在 [0, {nc})")
    detail = f"发现 {len(hit)} 处越界（nc={nc}）"
    return make_check(item, LEVEL_FATAL, detail,
                      _box_findings(hit, result.images_df, item,
                                    LEVEL_FATAL))


def _check_out_of_bound(result: ScanResult) -> CheckResult:
    """检查归一化坐标是否越界 [0, 1]。

    Args:
        result: 扫描结果。

    Returns:
        CheckResult 实例。
    """
    item = "归一化坐标越界"
    boxes = result.boxes_df
    if boxes.empty:
        return make_check(item, LEVEL_PASS, "无标注框")
    hit = boxes[boxes["is_out_of_bound"]]
    if hit.empty:
        return make_check(item, LEVEL_PASS, "坐标均在 [0, 1] 内")
    return make_check(item, LEVEL_FATAL,
                      f"发现 {len(hit)} 处坐标越界",
                      _box_findings(hit, result.images_df, item,
                                    LEVEL_FATAL))


def _check_orphan_labels(result: ScanResult) -> CheckResult:
    """检查是否存在有标注但无对应图片的文件。

    Args:
        result: 扫描结果。

    Returns:
        CheckResult 实例。
    """
    item = "有标注无图片"
    orphans = result.orphan_labels
    if not orphans:
        return make_check(item, LEVEL_PASS, "标注与图片一一对应")
    findings = [
        Finding(item=item, level=LEVEL_FATAL,
                detail="该标注文件没有同名图片", file=str(path))
        for path in orphans[:_MAX_FINDINGS]
    ]
    return make_check(item, LEVEL_FATAL,
                      f"发现 {len(orphans)} 个孤儿标注文件", findings)


def _check_unlabeled(result: ScanResult) -> CheckResult:
    """检查未标注图占比。

    负样本是合理设计，只在占比过高时告警。

    Args:
        result: 扫描结果。

    Returns:
        CheckResult 实例。
    """
    item = "未标注图"
    images = result.images_df
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    hit = images[(~images["has_label_file"])
                 | (images["box_count"] == 0)]
    ratio = len(hit) / len(images)
    detail = f"{len(hit)}/{len(images)} 张未标注（{ratio:.1%}）"
    level = LEVEL_WARN if ratio > _UNLABELED_WARN_RATIO else LEVEL_PASS
    findings = [
        Finding(item=item, level=level, detail="无标注或标注为空",
                file=str(row["img_path"]),
                img_id=int(row["img_id"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]
    return make_check(item, level, detail, findings)


def _check_encoding(result: ScanResult) -> CheckResult:
    """检查标注文件是否存在 BOM 或编码异常。

    Args:
        result: 扫描结果。

    Returns:
        CheckResult 实例。
    """
    item = "文件编码异常"
    images = result.images_df
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    mask = images["scan_error"].astype(str).str.contains(
        "BOM|编码", regex=True, na=False)
    hit = images[mask]
    if hit.empty:
        return make_check(item, LEVEL_PASS, "编码正常")
    findings = [
        Finding(item=item, level=LEVEL_WARN,
                detail=str(row["scan_error"]),
                file=str(row["label_path"]),
                img_id=int(row["img_id"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]
    return make_check(item, LEVEL_WARN,
                      f"发现 {len(hit)} 个文件编码异常", findings)


def check_label_validity(result: ScanResult) -> DimensionResult:
    """执行 B 维度（标注合法性）的全部检查。

    Args:
        result: 扫描结果。

    Returns:
        DimensionResult 实例，固定含 7 个检查项。
    """
    checks = [
        _check_by_error_code(result, "txt 格式错误",
                             _FORMAT_ERROR_CODES),
        _check_class_range(result),
        _check_out_of_bound(result),
        _check_by_error_code(result, "零面积或负宽高框",
                             (ERR_ZERO_WH,)),
        _check_orphan_labels(result),
        _check_unlabeled(result),
        _check_encoding(result),
    ]
    dim = DimensionResult("B", checks)
    logger.info("B 维度判定完成：得分 %s，严重项 %s",
                dim.score(), dim.fatal_items())
    return dim
