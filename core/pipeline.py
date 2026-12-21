# -*- coding: utf-8 -*-
"""质检流程编排：CLI 与图形界面共用的维度清单与单数据集全流程。

使用方法：
    from core.pipeline import inspect_one
    result, report = inspect_one(spec, workers=8)
    print(report.total_score)

设计说明：编排逻辑放在逻辑层而非 cli.py，使界面层不必依赖入口模块。
inspect_one 同时返回 ScanResult，因为界面的坏样本预览要靠
images_df / boxes_df 反查图片路径与框坐标，只返回报告就画不出框。
"""
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from core.cache import save_scan
from core.discovery import DatasetSpec
from core.embedder import extract_embeddings
from core.metrics.distribution import check_distribution
from core.metrics.exif_check import check_exif
from core.metrics.image_quality import check_image_quality
from core.metrics.label_geometry import check_label_geometry
from core.metrics.label_validity import check_label_validity
from core.metrics.scene_domain import check_scene_domain
from core.metrics.semantic_consistency import check_semantic_consistency
from core.scanner import ScanResult, scan_dataset
from core.scoring import QualityReport, score_dataset
from core.verdict import DimensionResult

logger = logging.getLogger(__name__)

# 已实现的维度及其判定函数，顺序即输出顺序。E/F 依赖 CLIP 特征
# 提取（core.embedder.extract_embeddings）：未运行该阶段时，
# result.img_emb/box_emb 为 None，两个判定函数会把全部子项标记为
# 「不适用」，不参与评分，而不是报错或误判为通过。
_DIMENSION_CHECKS: Dict[str, Callable[[ScanResult, Optional[Dict]],
                                      DimensionResult]] = {
    "A": lambda result, thresholds: check_image_quality(
        result, thresholds),
    "B": lambda result, thresholds: check_label_validity(result),
    "C": lambda result, thresholds: check_label_geometry(
        result, thresholds),
    "D": lambda result, thresholds: check_distribution(
        result, thresholds),
    "E": lambda result, thresholds: check_semantic_consistency(
        result, thresholds),
    "F": lambda result, thresholds: check_scene_domain(
        result, thresholds),
    "I": lambda result, thresholds: check_exif(result),
}


def run_all_dimensions(result: ScanResult,
                       thresholds: Optional[Dict] = None,
                       enabled: Optional[List[str]] = None
                       ) -> List[DimensionResult]:
    """执行已实现维度中被启用的那些判定。

    Args:
        result: 扫描结果。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。
        enabled: 启用的维度编号列表，None 表示启用全部已实现维度
            （向后兼容默认行为）。未识别的编号（如 E/F）会被
            静默忽略。

    Returns:
        DimensionResult 列表，顺序固定为 A / B / C / D / I。
    """
    keys = (_DIMENSION_CHECKS.keys() if enabled is None
            else [key for key in _DIMENSION_CHECKS if key in enabled])
    return [_DIMENSION_CHECKS[key](result, thresholds)
            for key in keys]


def inspect_one(spec: DatasetSpec, workers: Optional[int] = None,
                cache_dir: Optional[Path] = None,
                on_progress: Optional[Callable[[str], None]] = None,
                enabled: Optional[List[str]] = None,
                embed: bool = False,
                thresholds: Optional[Dict] = None
                ) -> Tuple[ScanResult, QualityReport]:
    """扫描并评分单个数据集。

    Args:
        spec: 数据集描述。
        workers: 扫描并发线程数，None 表示按预留 20% 自动计算。
        cache_dir: 缓存目录，None 表示不落盘。
        on_progress: 阶段进度回调，接收一句中文描述；None 表示不回调。
            由调用方决定怎么呈现——命令行打日志，界面推队列。
        enabled: 启用的维度编号列表，None 表示启用全部已实现维度。
        embed: 是否执行 CLIP 特征提取阶段（E/F 维度的判定依据）。
            默认 False——是否需要这一步由调用方按场景显式声明：
            库/测试默认不跑，保持秒级、不依赖 torch 联网下载；CLI
            经 --embed 显式开启；GUI 在用户勾选了 E 或 F 维度时
            自动开启。为 True 但 torch/open_clip_torch 未安装时，
            记录 WARNING 并跳过，E/F 维度会以「不适用」呈现，不
            中断整个流程。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。

    Returns:
        (扫描结果, 质检报告)。

    Raises:
        ValueError: 数据集不可扫描，或启用维度列表判定后为空。
    """
    if on_progress is not None:
        on_progress(f"正在扫描 {spec.name}")
    result = scan_dataset(spec, workers=workers)
    if cache_dir is not None:
        save_scan(result, cache_dir)

    if embed:
        try:
            result = extract_embeddings(result, on_progress=on_progress)
        except ModuleNotFoundError as exc:
            logger.warning(
                "CLIP 依赖不可用，%s 的 E/F 维度将标记为不适用：%s",
                spec.name, exc)

    if on_progress is not None:
        on_progress(f"正在判定 {spec.name}")
    dimensions = run_all_dimensions(result, thresholds,
                                    enabled=enabled)
    report = score_dataset(spec.name, dimensions)
    logger.info("%s 判定完成：总分 %d", spec.name, report.total_score)
    return result, report
