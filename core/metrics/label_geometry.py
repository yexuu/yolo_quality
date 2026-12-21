# -*- coding: utf-8 -*-
"""C 维度：标注几何合理性判定。

使用方法：
    from core.metrics.label_geometry import check_label_geometry
    dim = check_label_geometry(scan_result)

设计说明：重复框与包含关系的检测只在「同一张图、同一类别」内两两
比较。绝大多数图的框数在几十以内，O(n²) 完全可接受；对超密集图先
按框数阈值告警，避免个别极端图拖慢整体。分割专属的四项在检测数据
集上标为「不适用」，不计入评分分母。
"""
import logging
from typing import Dict, List, Optional, Tuple

import pandas as pd

from config.defaults import DEFAULT_THRESHOLDS
from core.labels import ERR_POLY_FEW, ERR_POLY_SELF, ERR_POLY_ZERO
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
    ratio_level,
)

logger = logging.getLogger(__name__)

_MAX_FINDINGS = 500
_MAX_PAIRWISE_BOXES = 300     # 单图同类框数超过此值时跳过两两比较

Box = Tuple[float, float, float, float]


def box_iou(left: Box, right: Box) -> float:
    """计算两个归一化边界框的 IoU。

    Args:
        left: 第一个框，(x_c, y_c, w, h)，归一化坐标。
        right: 第二个框，格式同上。

    Returns:
        交并比，取值 [0, 1]。任一框面积为 0 时返回 0。
    """
    l_x1, l_y1 = left[0] - left[2] / 2.0, left[1] - left[3] / 2.0
    l_x2, l_y2 = left[0] + left[2] / 2.0, left[1] + left[3] / 2.0
    r_x1, r_y1 = right[0] - right[2] / 2.0, right[1] - right[3] / 2.0
    r_x2, r_y2 = right[0] + right[2] / 2.0, right[1] + right[3] / 2.0

    inter_w = min(l_x2, r_x2) - max(l_x1, r_x1)
    inter_h = min(l_y2, r_y2) - max(l_y1, r_y1)
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    area_l = max(0.0, l_x2 - l_x1) * max(0.0, l_y2 - l_y1)
    area_r = max(0.0, r_x2 - r_x1) * max(0.0, r_y2 - r_y1)
    union = area_l + area_r - inter
    if union <= 0:
        return 0.0
    return inter / union


def _contains(outer: Box, inner: Box) -> bool:
    """判断 outer 是否完全包含 inner。

    Args:
        outer: 外框，(x_c, y_c, w, h)。
        inner: 内框，格式同上。

    Returns:
        完全包含返回 True。面积相等的重合框不算包含。
    """
    o_x1, o_y1 = outer[0] - outer[2] / 2.0, outer[1] - outer[3] / 2.0
    o_x2, o_y2 = outer[0] + outer[2] / 2.0, outer[1] + outer[3] / 2.0
    i_x1, i_y1 = inner[0] - inner[2] / 2.0, inner[1] - inner[3] / 2.0
    i_x2, i_y2 = inner[0] + inner[2] / 2.0, inner[1] + inner[3] / 2.0
    if outer[2] * outer[3] <= inner[2] * inner[3]:
        return False
    return (o_x1 <= i_x1 and o_y1 <= i_y1
            and o_x2 >= i_x2 and o_y2 >= i_y2)


def _ratio_check(item: str, hit: pd.DataFrame, total: int,
                 warn: float) -> CheckResult:
    """通用占比型检查，分母为有效标注框总数。

    Args:
        item: 检查项名称。
        hit: 命中的框子表。
        total: 有效标注框总数。
        warn: 告警占比阈值。

    Returns:
        CheckResult 实例。
    """
    if total <= 0:
        return make_check(item, LEVEL_PASS, "无标注框")
    ratio = len(hit) / total
    level = ratio_level(ratio, warn)
    detail = f"{len(hit)}/{total}（{ratio:.1%}）"
    if level == LEVEL_PASS:
        return make_check(item, level, detail)
    findings = [
        Finding(item=item, level=level,
                detail=f"box_id={int(row['box_id'])}",
                line_no=int(row["line_no"]),
                img_id=int(row["img_id"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]
    return make_check(item, level, detail, findings)


def _scan_group(img_id: int, cls: int, records: List[Dict],
                iou_thresh: float) -> Tuple[List[Finding],
                                            List[Finding]]:
    """对单图单类的框做两两比较。

    Args:
        img_id: 图片编号，用于问题描述。
        cls: 类别号，用于问题描述。
        records: 该组框记录，含 box_id / x_c / y_c / w / h / line_no。
        iou_thresh: 判定重复的 IoU 阈值。

    Returns:
        (重复框问题列表, 包含关系问题列表)。
    """
    dup: List[Finding] = []
    contain: List[Finding] = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            a_rec, b_rec = records[i], records[j]
            box_a = (a_rec["x_c"], a_rec["y_c"],
                     a_rec["w"], a_rec["h"])
            box_b = (b_rec["x_c"], b_rec["y_c"],
                     b_rec["w"], b_rec["h"])
            pair = (f"img_id={img_id} cls={cls} "
                    f"box {a_rec['box_id']} 与 {b_rec['box_id']}")
            if box_iou(box_a, box_b) > iou_thresh:
                dup.append(Finding(
                    item="同类高 IoU 重复框", level=LEVEL_WARN,
                    detail=f"{pair} 高度重合",
                    line_no=int(a_rec["line_no"]),
                    img_id=int(img_id)))
            elif _contains(box_a, box_b) or _contains(box_b, box_a):
                contain.append(Finding(
                    item="同类框完全包含", level=LEVEL_WARN,
                    detail=f"{pair} 存在包含关系",
                    line_no=int(a_rec["line_no"]),
                    img_id=int(img_id)))
    return dup, contain


def _pairwise_scan(boxes: pd.DataFrame,
                   iou_thresh: float) -> Tuple[List[Finding],
                                               List[Finding]]:
    """在同图同类内两两比较，找出重复框与包含关系。

    单组框数超过 _MAX_PAIRWISE_BOXES 时跳过该组，避免个别极端密集
    的图把整体扫描拖慢。这类图已由「密集遮挡区」单独告警。

    Args:
        boxes: 有效标注框子表。
        iou_thresh: 判定重复的 IoU 阈值。

    Returns:
        (重复框问题列表, 包含关系问题列表)，各自最多 _MAX_FINDINGS 条。
    """
    dup: List[Finding] = []
    contain: List[Finding] = []
    if boxes.empty:
        return dup, contain

    for (img_id, cls), group in boxes.groupby(["img_id", "cls"]):
        if len(group) < 2:
            continue
        if len(group) > _MAX_PAIRWISE_BOXES:
            logger.warning("img_id=%s cls=%s 框数 %d 超过两两比较上限 "
                           "%d，已跳过重复框检查",
                           img_id, cls, len(group),
                           _MAX_PAIRWISE_BOXES)
            continue
        records = group[["box_id", "x_c", "y_c", "w", "h",
                         "line_no"]].to_dict("records")
        group_dup, group_contain = _scan_group(
            int(img_id), int(cls), records, iou_thresh)
        dup.extend(group_dup)
        contain.extend(group_contain)
    return dup[:_MAX_FINDINGS], contain[:_MAX_FINDINGS]


def _presence_check(item: str, findings: List[Finding],
                    level: str) -> CheckResult:
    """按「存在即触发」生成检查项结果。

    Args:
        item: 检查项名称。
        findings: 问题列表。
        level: 命中时的级别。

    Returns:
        CheckResult 实例。
    """
    if not findings:
        return make_check(item, LEVEL_PASS, "未发现问题")
    return make_check(item, level, f"发现 {len(findings)} 处",
                      findings)


def _polygon_check(item: str, boxes: pd.DataFrame, is_segment: bool,
                   mask: Optional[pd.Series]) -> CheckResult:
    """生成分割专属检查项，检测数据集上标为不适用。

    Args:
        item: 检查项名称。
        boxes: 全部标注框表。
        is_segment: 数据集是否为分割任务。
        mask: 命中掩码，boxes 为空时为 None。

    Returns:
        CheckResult 实例。
    """
    if not is_segment:
        return make_check(item, LEVEL_NA, "非分割数据集，不适用")
    if boxes.empty or mask is None:
        return make_check(item, LEVEL_PASS, "无标注框")
    hit = boxes[mask]
    if hit.empty:
        return make_check(item, LEVEL_PASS, "未发现问题")
    findings = [
        Finding(item=item, level=LEVEL_FATAL,
                detail=str(row["error"]) or item,
                line_no=int(row["line_no"]),
                img_id=int(row["img_id"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]
    return make_check(item, LEVEL_FATAL, f"发现 {len(hit)} 处",
                      findings)


def _check_dense(result: ScanResult, thresholds: Dict) -> CheckResult:
    """检出单图框数过多的密集遮挡区。

    Args:
        result: 扫描结果。
        thresholds: 阈值字典。

    Returns:
        CheckResult 实例。
    """
    item = "密集遮挡区"
    images = result.images_df
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    limit = thresholds["dense_box_per_image"]
    hit = images[images["box_count"] > limit]
    if hit.empty:
        return make_check(item, LEVEL_PASS,
                          f"单图框数均不超过 {limit}")
    findings = [
        Finding(item=item, level=LEVEL_WARN,
                detail=f"该图含 {int(row['box_count'])} 个标注",
                file=str(row["img_path"]),
                img_id=int(row["img_id"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]
    return make_check(item, LEVEL_WARN,
                      f"{len(hit)} 张图的标注数超过 {limit}", findings)


def _build_poly_masks(boxes: pd.DataFrame
                      ) -> Dict[str, Optional[pd.Series]]:
    """构造四个分割专属检查项的命中掩码。

    Args:
        boxes: 全部标注框表。

    Returns:
        检查项名称到命中掩码的映射；boxes 为空时全部为 None。
    """
    items = ("多边形顶点数不足", "多边形自交叉",
             "多边形面积为零", "多边形顶点越界")
    if boxes.empty:
        return {item: None for item in items}
    return {
        "多边形顶点数不足": boxes["error_code"] == ERR_POLY_FEW,
        "多边形自交叉": boxes["error_code"] == ERR_POLY_SELF,
        "多边形面积为零": boxes["error_code"] == ERR_POLY_ZERO,
        "多边形顶点越界": ((boxes["shape_type"] == "polygon")
                     & boxes["is_out_of_bound"]),
    }


def _split_valid_boxes(boxes: pd.DataFrame,
                       conf: Dict) -> Dict[str, pd.DataFrame]:
    """从有效框中切出各占比型检查项的命中子表。

    Args:
        boxes: 有效标注框子表（已剔除解析出错的行）。
        conf: 阈值字典。

    Returns:
        检查项名称到命中子表的映射。
    """
    if boxes.empty:
        return {"极小目标": boxes, "异常宽高比": boxes,
                "贴边截断": boxes}
    ratio_limit = conf["wh_ratio_thresh"]
    return {
        "极小目标": boxes[boxes["px_area"] < conf["anno_min_pixel"]],
        "异常宽高比": boxes[(boxes["wh_ratio"] > ratio_limit)
                       | ((boxes["wh_ratio"] > 0)
                          & (boxes["wh_ratio"]
                             < 1.0 / ratio_limit))],
        "贴边截断": boxes[boxes["is_touch_edge"]],
    }


def check_label_geometry(result: ScanResult,
                         thresholds: Optional[Dict] = None
                         ) -> DimensionResult:
    """执行 C 维度（标注几何合理性）的全部检查。

    Args:
        result: 扫描结果。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。

    Returns:
        DimensionResult 实例，固定含 10 个检查项。检测数据集上四个
        分割专属项为「不适用」，不计入评分分母。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)

    boxes = result.boxes_df
    is_segment = result.task_type == "segment"
    valid = boxes[boxes["error_code"] == ""] if not boxes.empty \
        else boxes
    total = len(valid)

    hits = _split_valid_boxes(valid, conf)
    dup, contain = _pairwise_scan(valid, conf["dup_box_iou_thresh"])

    checks = [
        _ratio_check("极小目标", hits["极小目标"], total, warn=0.10),
        _ratio_check("异常宽高比", hits["异常宽高比"], total,
                     warn=0.05),
        _presence_check("同类高 IoU 重复框", dup, LEVEL_WARN),
        _presence_check("同类框完全包含", contain, LEVEL_WARN),
        _ratio_check("贴边截断", hits["贴边截断"], total, warn=0.20),
        _check_dense(result, conf),
    ]
    for item, mask in _build_poly_masks(boxes).items():
        checks.append(_polygon_check(item, boxes, is_segment, mask))

    dim = DimensionResult("C", checks)
    logger.info("C 维度判定完成：得分 %s，严重项 %s",
                dim.score(), dim.fatal_items())
    return dim
