# -*- coding: utf-8 -*-
"""D 维度：分布与划分判定，含 JS 散度实现。

使用方法：
    from core.metrics.distribution import (check_distribution,
                                           js_divergence)
    dim = check_distribution(scan_result)
    value = js_divergence([3, 1], [1, 3])

设计说明：js_divergence 是把四种比对压缩成两套代码的关键——「划分
间一致性」与「两数据集对比」本质都是多组指标的分布差异，共用同一
函数。以 2 为底时值域为 [0, 1]，便于直接卡阈值。

「跨划分图像泄漏」判为严重：同一张图同时出现在 train 与 val，会让
验证指标虚高，是最具误导性的一类数据集缺陷。「跨划分场景泄漏」把同样
的判断从「同一张图」推广到「同一场景」（同一视频的帧、画面相近的
图），分组逻辑在 core/scenes.py，与清洗的按场景重划分共用。
"""
import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config.defaults import DEFAULT_THRESHOLDS
from core.discovery import DatasetSpec
from core.scanner import ScanResult
from core.scenes import SceneGroups, build_scene_groups, leaked_groups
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

_EPS = 1e-12
_MAX_FINDINGS = 500
# COCO 目标尺寸定义：小 < 32²，中 32²~96²，大 > 96²
_SIZE_BINS = (0.0, 32.0 ** 2, 96.0 ** 2, float("inf"))
_AREA_BIN_COUNT = 12       # 尺寸分布做 JS 散度时的对数分箱数
# 场景泄漏的严重占比阈值，沿用「精确重复」项的取值
_SCENE_LEAK_FATAL_RATIO = 0.05


def _kl_divergence(a: np.ndarray, b: np.ndarray) -> float:
    """计算以 2 为底的 KL 散度，跳过零概率项。

    Args:
        a: 概率向量，已归一化。
        b: 参考概率向量，长度与 a 相同。

    Returns:
        KL 散度值。
    """
    mask = a > 0
    return float(np.sum(a[mask] * np.log2(a[mask]
                                          / (b[mask] + _EPS))))


def js_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """计算两个分布的 Jensen-Shannon 散度，以 2 为底。

    对称且有界于 [0, 1]，适合直接卡阈值。

    Args:
        p: 第一个分布的频次或概率序列，非负。
        q: 第二个分布，长度须与 p 相同。

    Returns:
        JS 散度，取值 [0, 1]。任一分布总和为 0 时返回 0。

    Raises:
        ValueError: 两个序列长度不一致。
    """
    left = np.asarray(p, dtype=np.float64)
    right = np.asarray(q, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError(
            f"分布长度不一致：{left.shape} vs {right.shape}")
    left_sum, right_sum = left.sum(), right.sum()
    if left_sum <= 0 or right_sum <= 0:
        return 0.0
    left = left / left_sum
    right = right / right_sum
    mean = 0.5 * (left + right)
    value = 0.5 * _kl_divergence(left, mean) \
        + 0.5 * _kl_divergence(right, mean)
    return float(min(max(value, 0.0), 1.0))


def class_histogram(boxes: pd.DataFrame, nc: int) -> List[float]:
    """统计各类别的标注框频次。

    Args:
        boxes: 标注框表。
        nc: 类别总数。

    Returns:
        长度为 nc 的频次列表。
    """
    hist = [0.0] * max(0, nc)
    if boxes.empty or nc <= 0:
        return hist
    counts = boxes[boxes["cls"] >= 0]["cls"].value_counts()
    for cls_id, count in counts.items():
        index = int(cls_id)
        if 0 <= index < nc:
            hist[index] = float(count)
    return hist


def _area_histogram(boxes: pd.DataFrame) -> List[float]:
    """把标注框面积按对数分箱，用于尺寸分布比较。

    Args:
        boxes: 标注框表。

    Returns:
        长度为 _AREA_BIN_COUNT 的频次列表。
    """
    hist = [0.0] * _AREA_BIN_COUNT
    if boxes.empty:
        return hist
    area = boxes[boxes["px_area"] > 0]["px_area"]
    if area.empty:
        return hist
    log_area = np.log10(area.to_numpy())
    counts, _ = np.histogram(log_area, bins=_AREA_BIN_COUNT,
                             range=(0.0, 6.0))
    return [float(c) for c in counts]


def _max_pairwise_js(groups: Dict[str, List[float]]
                     ) -> Tuple[float, str]:
    """计算各划分两两之间 JS 散度的最大值。

    Args:
        groups: 划分名到分布向量的映射。

    Returns:
        (最大 JS 散度, 对应的划分对描述)。不足两个划分时返回
        (0.0, "")。
    """
    names = sorted(groups)
    worst, pair = 0.0, ""
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            value = js_divergence(groups[names[i]], groups[names[j]])
            if value > worst:
                worst, pair = value, f"{names[i]} vs {names[j]}"
    return worst, pair


def _js_check(item: str, groups: Dict[str, List[float]],
              conf: Dict) -> CheckResult:
    """按两两 JS 散度最大值生成一致性检查项。

    Args:
        item: 检查项名称。
        groups: 划分名到分布向量的映射。
        conf: 阈值字典。

    Returns:
        CheckResult 实例。划分不足两个时为不适用。
    """
    if len(groups) < 2:
        return make_check(item, LEVEL_NA, "划分不足两个，不适用")
    worst, pair = _max_pairwise_js(groups)
    detail = f"最大 JS 散度 {worst:.3f}（{pair}）"
    if worst > conf["js_fatal_thresh"]:
        return make_check(item, LEVEL_FATAL, detail)
    if worst > conf["js_warn_thresh"]:
        return make_check(item, LEVEL_WARN, detail)
    return make_check(item, LEVEL_PASS, detail)


def _check_imbalance(boxes: pd.DataFrame, nc: int,
                     conf: Dict) -> CheckResult:
    """检查类别频次是否严重不平衡。

    Args:
        boxes: 标注框表。
        nc: 类别总数。
        conf: 阈值字典。

    Returns:
        CheckResult 实例。有效类别不足两个时无从比较，判为通过。
    """
    item = "类别不平衡"
    hist = [h for h in class_histogram(boxes, nc) if h > 0]
    if len(hist) < 2:
        return make_check(item, LEVEL_PASS, "有效类别不足两个")
    ratio = max(hist) / min(hist)
    detail = f"最多类/最少类 = {ratio:.1f}"
    level = LEVEL_WARN if ratio > conf["class_imbalance_ratio"] \
        else LEVEL_PASS
    return make_check(item, level, detail)


def _check_missing_class(boxes: pd.DataFrame,
                         spec: DatasetSpec) -> CheckResult:
    """检查是否存在零实例类别。

    Args:
        boxes: 标注框表。
        spec: 数据集描述，提供类别总数与类别名。

    Returns:
        CheckResult 实例。类别总数未知时为不适用。
    """
    item = "类别缺失"
    if spec.nc <= 0:
        return make_check(item, LEVEL_NA, "类别总数未知，不适用")
    hist = class_histogram(boxes, spec.nc)
    missing = [i for i, count in enumerate(hist) if count == 0]
    if not missing:
        return make_check(item, LEVEL_PASS,
                          f"{spec.nc} 个类别均有实例")
    names = [spec.class_names[i] if i < len(spec.class_names)
             else f"class_{i}" for i in missing]
    findings = [Finding(item=item, level=LEVEL_WARN,
                        detail=f"类别 {i}（{n}）无任何标注实例")
                for i, n in zip(missing, names)]
    return make_check(item, LEVEL_WARN,
                      f"{len(missing)}/{spec.nc} 个类别无实例",
                      findings)


def _check_box_per_image(images: pd.DataFrame) -> CheckResult:
    """统计每图目标数分布，仅展示不判级。

    Args:
        images: 图片表。

    Returns:
        级别为 na 的 CheckResult，统计值写在 detail 中。
    """
    item = "每图目标数分布"
    if images.empty:
        return make_check(item, LEVEL_NA, "无图片")
    counts = images["box_count"]
    detail = (f"均值 {counts.mean():.1f}，中位数 "
              f"{counts.median():.0f}，P95 "
              f"{counts.quantile(0.95):.0f}，最大 {counts.max()}")
    return make_check(item, LEVEL_NA, detail)


def _check_size_ratio(boxes: pd.DataFrame) -> CheckResult:
    """统计小/中/大目标占比，仅展示不判级。

    Args:
        boxes: 标注框表。

    Returns:
        级别为 na 的 CheckResult，占比写在 detail 中。
    """
    item = "小中大目标占比"
    if boxes.empty:
        return make_check(item, LEVEL_NA, "无标注框")
    area = boxes[boxes["px_area"] > 0]["px_area"]
    if area.empty:
        return make_check(item, LEVEL_NA, "无有效面积")
    small = int((area < _SIZE_BINS[1]).sum())
    medium = int(((area >= _SIZE_BINS[1])
                  & (area < _SIZE_BINS[2])).sum())
    large = int((area >= _SIZE_BINS[2]).sum())
    total = len(area)
    detail = (f"小 {small / total:.1%}，中 {medium / total:.1%}，"
              f"大 {large / total:.1%}（COCO 定义）")
    return make_check(item, LEVEL_NA, detail)


def _check_leak(images: pd.DataFrame,
                split_count: int) -> CheckResult:
    """检查同一张图是否出现在多个划分中。

    Args:
        images: 图片表。
        split_count: 划分数量。

    Returns:
        CheckResult 实例。命中即为严重，划分不足两个时为不适用。
    """
    item = "跨划分图像泄漏"
    if split_count < 2:
        return make_check(item, LEVEL_NA, "划分不足两个，不适用")
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    valid = images[images["md5"].astype(str) != ""]
    if valid.empty:
        return make_check(item, LEVEL_PASS, "无有效哈希")
    per_md5 = valid.groupby("md5")["split"].nunique()
    leaked = per_md5[per_md5 > 1]
    if leaked.empty:
        return make_check(item, LEVEL_PASS, "各划分之间无重复图像")
    hit = valid[valid["md5"].isin(leaked.index)]
    findings = [
        Finding(item=item, level=LEVEL_FATAL,
                detail=f"md5={str(row['md5'])[:8]} 出现在划分 "
                       f"{row['split']}",
                file=str(row["img_path"]),
                img_id=int(row["img_id"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]
    return make_check(
        item, LEVEL_FATAL,
        f"{len(leaked)} 张图同时出现在多个划分，验证指标会虚高",
        findings)


def _check_scene_leak(images: pd.DataFrame, split_count: int,
                      groups: SceneGroups) -> CheckResult:
    """检查同一场景的图是否分散在多个划分中。

    「跨划分图像泄漏」只认字节完全相同的图；视频抽帧数据里相邻帧
    md5 各不相同，却同样会让验证指标虚高，由本项覆盖。

    Args:
        images: 图片表。
        split_count: 划分数量。
        groups: 场景分组结果，须与清洗重划分用的是同一份逻辑。

    Returns:
        CheckResult 实例。按命中图占比判级，划分不足两个时为不适用。
    """
    item = "跨划分场景泄漏"
    if split_count < 2:
        return make_check(item, LEVEL_NA, "划分不足两个，不适用")
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    note = f"；{groups.skipped}" if groups.skipped else ""
    leaked = leaked_groups(images, groups)
    if not leaked:
        return make_check(item, LEVEL_PASS,
                          f"各场景组均在单一划分内{note}")

    group_col = images["img_id"].map(groups.group_of)
    hit = images[group_col.isin(list(leaked))]
    total = len(images)
    ratio = len(hit) / total
    level = ratio_level(ratio, 0.0, _SCENE_LEAK_FATAL_RATIO,
                        hit_count=len(hit))
    sizes = group_col.value_counts()
    findings = []
    for _, row in hit.head(_MAX_FINDINGS).iterrows():
        gid = groups.group_of[int(row["img_id"])]
        findings.append(Finding(
            item=item, level=level,
            detail=f"场景组 {gid}（{int(sizes[gid])} 张）分布在划分 "
                   f"{'/'.join(leaked[gid])}",
            file=str(row["img_path"]), img_id=int(row["img_id"])))
    detail = (f"{len(leaked)} 个场景组横跨划分，涉及 "
              f"{len(hit)}/{total} 张图（{ratio:.1%}），"
              f"验证指标会虚高{note}")
    return make_check(item, level, detail, findings)


def _split_distributions(boxes: pd.DataFrame, splits: List[str],
                         nc: int) -> Tuple[Dict[str, List[float]],
                                           Dict[str, List[float]]]:
    """按划分切出类别分布与面积分布，供 JS 散度比较。

    Args:
        boxes: 标注框表。
        splits: 划分名列表。
        nc: 类别总数。

    Returns:
        (类别分布映射, 面积分布映射)。划分不足两个或无标注框时
        两者均为空字典，下游据此标为不适用。
    """
    class_groups: Dict[str, List[float]] = {}
    area_groups: Dict[str, List[float]] = {}
    if boxes.empty or len(splits) < 2:
        return class_groups, area_groups
    for split in splits:
        subset = boxes[boxes["split"] == split]
        if subset.empty:
            continue
        class_groups[split] = class_histogram(subset, nc)
        area_groups[split] = _area_histogram(subset)
    return class_groups, area_groups


def check_distribution(result: ScanResult,
                       thresholds: Optional[Dict] = None
                       ) -> DimensionResult:
    """执行 D 维度（分布与划分）的全部检查。

    Args:
        result: 扫描结果。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。

    Returns:
        DimensionResult 实例，固定含 8 个检查项。其中「每图目标数
        分布」与「小中大目标占比」为仅展示项，级别恒为不适用。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)

    images = result.images_df
    boxes = result.boxes_df
    spec = result.spec
    splits = sorted(spec.splits)

    class_groups, area_groups = _split_distributions(
        boxes, splits, spec.nc)

    # 划分不足两个时场景泄漏项不适用，不必白跑一次分组
    groups = (build_scene_groups(
        images, getattr(result, "px_samples", None), conf)
        if len(splits) >= 2 else SceneGroups())

    checks = [
        _check_imbalance(boxes, spec.nc, conf),
        _check_missing_class(boxes, spec),
        _check_box_per_image(images),
        _check_size_ratio(boxes),
        _js_check("划分间类别分布一致性", class_groups, conf),
        _js_check("划分间尺寸分布一致性", area_groups, conf),
        _check_leak(images, len(splits)),
        _check_scene_leak(images, len(splits), groups),
    ]
    dim = DimensionResult("D", checks)
    logger.info("D 维度判定完成：得分 %s，严重项 %s",
                dim.score(), dim.fatal_items())
    return dim
