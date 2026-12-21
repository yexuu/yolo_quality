# -*- coding: utf-8 -*-
"""扫描主控：多线程遍历数据集，组装 images_df 与 boxes_df。

使用方法：
    from core.scanner import scan_dataset
    result = scan_dataset(spec, workers=12,
                          progress_cb=lambda d, t: None)
    print(len(result.images_df), len(result.boxes_df))

设计说明：扫描是全流程唯一的重活，只做一次。产出的两张扁平表是
后续全部判定维度的唯一数据来源，判定层由此得以写成不碰磁盘的纯
函数。单张图失败不中断整次扫描，失败原因记入 scan_error 列。
"""
import logging
from concurrent.futures import as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from config.defaults import PIXEL_SAMPLE_COUNT, SUPPORT_IMG_EXTS
from core.discovery import DatasetSpec, is_external
from core.exif_probe import ExifInfo, probe_exif
from core.imaging import ImageMetrics, compute_image_metrics
from core.labels import (
    RawLine,
    infer_task_type,
    interpret_line,
    parse_label_file,
)
from core.pool import build_executor, calc_workers, configure_cv2_threads

logger = logging.getLogger(__name__)

_MAX_FAILURE_LOG = 10   # 失败清单日志最多展示的文件名个数

IMAGES_COLUMNS: Tuple[str, ...] = (
    "img_id", "dataset", "split", "img_path", "label_path",
    "width", "height", "channels", "file_size", "md5", "phash",
    "gray_mean", "lap_var", "entropy", "is_gray", "is_corrupt",
    "has_label_file", "box_count", "exif_orientation",
    "exif_size_mismatch", "emb_idx", "scan_error",
)

BOXES_COLUMNS: Tuple[str, ...] = (
    "box_id", "img_id", "dataset", "split", "cls",
    "x_c", "y_c", "w", "h", "px_area", "wh_ratio",
    "is_out_of_bound", "is_touch_edge", "shape_type",
    "n_vertices", "poly_area", "poly_self_intersect",
    "line_no", "emb_idx", "error", "error_code",
)

ProgressCb = Callable[[int, int], None]


@dataclass
class ScanResult:
    """一个数据集的完整扫描结果。

    Attributes:
        images_df: 每图一行的指标表。
        boxes_df: 每个标注对象一行的指标表。
        task_type: 数据集级任务类型，"detect"/"segment"/"unknown"。
        spec: 数据集描述，nc 可能已被回填。
        orphan_labels: 有标注但无对应图片的标注文件列表。
        img_emb: 整图 CLIP 特征矩阵，形状 (n, 512)；未提取时为
            None。images_df 的 emb_idx 列是到本矩阵行的索引。
        box_emb: 标注框 CLIP 特征矩阵，形状 (m, 512)；未提取时为
            None。boxes_df 的 emb_idx 列是到本矩阵行的索引。
        px_samples: 像素采样矩阵，形状 (图像数, 采样点数)，
            行号即 img_id，损坏图所在行全 0；旧缓存读回时为
            None。
    """

    images_df: pd.DataFrame
    boxes_df: pd.DataFrame
    task_type: str
    spec: DatasetSpec
    orphan_labels: List[Path] = field(default_factory=list)
    img_emb: Optional[np.ndarray] = None
    box_emb: Optional[np.ndarray] = None
    px_samples: Optional[np.ndarray] = None


@dataclass
class _ImageTask:
    """单张图的扫描中间结果，仅在扫描内部使用。"""

    split: str
    img_path: Path
    label_path: Path
    metrics: object = None
    exif: object = None
    raws: List[RawLine] = field(default_factory=list)
    file_error: str = ""


def collect_pairs(spec: DatasetSpec) -> List[Tuple[str, Path, Path]]:
    """收集全部 (划分, 图片路径, 标注路径) 三元组。

    图片按扩展名递归收集；标注路径按图片相对 images 目录的相对
    路径映射到 labels 目录，后缀换为 .txt。递归映射可兼容 images
    目录下还有下级子目录的数据集。

    图片或其标注经符号链接指向数据集目录之外时：默认照常收集并
    告警；spec.allow_external_links 为 False 时整对跳过。

    Args:
        spec: 数据集描述。

    Returns:
        三元组列表，按划分名与文件名排序。
    """
    pairs: List[Tuple[str, Path, Path]] = []
    root = spec.root.resolve()
    external = 0
    for split in sorted(spec.splits):
        images_dir, labels_dir = spec.splits[split]
        for img_path in sorted(images_dir.rglob("*")):
            if not img_path.is_file():
                continue
            if img_path.suffix.lower() not in SUPPORT_IMG_EXTS:
                continue
            relative = img_path.relative_to(images_dir)
            label_path = (labels_dir / relative).with_suffix(".txt")
            if is_external(img_path, root) or is_external(
                    label_path, root):
                external += 1
                if not spec.allow_external_links:
                    continue
            pairs.append((split, img_path, label_path))
    _log_external(spec, external)
    return pairs


def _log_external(spec: DatasetSpec, count: int) -> None:
    """对指向数据集目录之外的符号链接给出一条汇总告警。

    Args:
        spec: 数据集描述。
        count: 图片或其标注指向目录之外的配对数。
    """
    if count == 0:
        return
    if spec.allow_external_links:
        logger.warning(
            "%s 有 %d 张图或其标注经符号链接指向数据集目录之外，"
            "仍会读取并参与清洗；数据集来源不可信时请加 "
            "--no-external-links", spec.name, count)
    else:
        logger.warning(
            "%s 有 %d 张图或其标注经符号链接指向数据集目录之外，"
            "已按 --no-external-links 跳过", spec.name, count)


def find_orphan_labels(spec: DatasetSpec) -> List[Path]:
    """找出有标注文件但没有对应图片的孤儿标注。

    Args:
        spec: 数据集描述。

    Returns:
        孤儿标注文件路径列表。
    """
    orphans: List[Path] = []
    for split in sorted(spec.splits):
        images_dir, labels_dir = spec.splits[split]
        if not labels_dir.is_dir():
            continue
        for label_path in sorted(labels_dir.rglob("*.txt")):
            relative = label_path.relative_to(labels_dir)
            candidate = images_dir / relative
            # 用 stem 拼接而非 with_suffix：后者替换的是最后一个点
            # 之后的部分，对 a_jpg.rf.<hash>.txt 这类含多点的文件名
            # 会把 hash 段当成扩展名，导致配对图片永远找不到
            found = any(
                candidate.with_name(candidate.stem + ext).is_file()
                for ext in SUPPORT_IMG_EXTS)
            if not found:
                orphans.append(label_path)
    return orphans


def _scan_one(task: _ImageTask) -> _ImageTask:
    """扫描单张图：图像指标 + EXIF + 标注词法解析。

    本函数体是单图处理的边界，兜底捕获落在此处而非上层
    _run_parallel：compute_image_metrics 对能被 cv2.imread 解码但
    格式异常（通道数/位深异常）的图片，其内部 cvtColor/Laplacian/
    calcHist/resize/dct 调用未做防护，会抛出 cv2.error；若不在
    此处拦截，异常会经 future.result() 穿透线程池，中断整次扫描，
    与模块承诺的「单张图失败不中断整次扫描」矛盾。

    Args:
        task: 待填充的扫描任务。

    Returns:
        填充完成的同一个任务对象。任一环节异常时 metrics.is_corrupt
        为 True、scan_error 记录原因，exif 为默认值，raws 为空。
    """
    try:
        task.metrics = compute_image_metrics(task.img_path)
        task.exif = probe_exif(task.img_path)
        task.raws, task.file_error = parse_label_file(task.label_path)
    except (OSError, ValueError, OverflowError, cv2.error) as exc:
        logger.warning("扫描单张图异常 %s：%s", task.img_path, exc)
        task.metrics = ImageMetrics(is_corrupt=True, scan_error=str(exc))
        task.exif = ExifInfo()
    return task


def _build_image_row(index: int, task: _ImageTask, dataset: str,
                     box_count: int) -> Dict[str, object]:
    """把扫描结果组装成 images_df 的一行。

    Args:
        index: 该图的 img_id。
        task: 已扫描的任务对象。
        dataset: 数据集名。
        box_count: 该图有效标注数。

    Returns:
        与 IMAGES_COLUMNS 对应的字典。
    """
    metrics = task.metrics
    exif = task.exif
    error = metrics.scan_error
    if task.file_error:
        error = f"{error}；{task.file_error}" if error else task.file_error
    return {
        "img_id": index,
        "dataset": dataset,
        "split": task.split,
        "img_path": str(task.img_path),
        "label_path": str(task.label_path),
        "width": metrics.width,
        "height": metrics.height,
        "channels": metrics.channels,
        "file_size": metrics.file_size,
        "md5": metrics.md5,
        "phash": metrics.phash,
        "gray_mean": metrics.gray_mean,
        "lap_var": metrics.lap_var,
        "entropy": metrics.entropy,
        "is_gray": metrics.is_gray,
        "is_corrupt": metrics.is_corrupt,
        "has_label_file": task.label_path.is_file(),
        "box_count": box_count,
        "exif_orientation": exif.orientation,
        "exif_size_mismatch": exif.size_mismatch,
        "emb_idx": -1,
        "scan_error": error,
    }


def _build_box_rows(box_id_start: int, img_id: int, task: _ImageTask,
                    dataset: str, task_type: str,
                    edge_px: int) -> List[Dict[str, object]]:
    """把一张图的标注行组装成 boxes_df 的多行。

    Args:
        box_id_start: 本图第一个框的 box_id。
        img_id: 所属图的 img_id。
        task: 已扫描的任务对象。
        dataset: 数据集名。
        task_type: 数据集级任务类型。
        edge_px: 贴边判定像素阈值。

    Returns:
        与 BOXES_COLUMNS 对应的字典列表。图像损坏时返回空列表。
    """
    metrics = task.metrics
    if metrics.is_corrupt or metrics.width <= 0 or metrics.height <= 0:
        return []
    rows: List[Dict[str, object]] = []
    for offset, raw in enumerate(task.raws):
        box = interpret_line(raw, task_type, metrics.width,
                             metrics.height, edge_px)
        rows.append({
            "box_id": box_id_start + offset,
            "img_id": img_id,
            "dataset": dataset,
            "split": task.split,
            "cls": box.cls,
            "x_c": box.x_c, "y_c": box.y_c,
            "w": box.w, "h": box.h,
            "px_area": box.px_area,
            "wh_ratio": box.wh_ratio,
            "is_out_of_bound": box.is_out_of_bound,
            "is_touch_edge": box.is_touch_edge,
            "shape_type": box.shape_type,
            "n_vertices": box.n_vertices,
            "poly_area": box.poly_area,
            "poly_self_intersect": box.poly_self_intersect,
            "line_no": box.line_no,
            "emb_idx": -1,
            "error": box.error,
            "error_code": box.error_code,
        })
    return rows


def _run_parallel(tasks: List[_ImageTask], workers: int,
                  progress_cb: Optional[ProgressCb]) -> None:
    """并发执行全部单图扫描，就地填充结果。

    Args:
        tasks: 待扫描任务列表。
        workers: 并发线程数。
        progress_cb: 进度回调，签名 (已完成数, 总数)。
    """
    total = len(tasks)
    done = 0
    with build_executor(workers) as executor:
        futures = {executor.submit(_scan_one, t): t for t in tasks}
        for future in as_completed(futures):
            try:
                future.result()
            except (OSError, ValueError) as exc:
                task = futures[future]
                logger.warning("扫描失败 %s：%s", task.img_path, exc)
            done += 1
            if progress_cb is not None:
                progress_cb(done, total)


def _log_failed_images(tasks: List[_ImageTask]) -> None:
    """统计并记录扫描失败（损坏）的图片清单。

    评审要求：compute_image_metrics 在文件不存在/解码失败时只写
    scan_error 字段，未记日志，交由扫描主控在此统一汇总记录。

    Args:
        tasks: 全部已扫描任务。
    """
    failed = [t for t in tasks if t.metrics is not None
              and t.metrics.is_corrupt]
    if not failed:
        return
    sample = [str(t.img_path) for t in failed[:_MAX_FAILURE_LOG]]
    logger.warning("扫描失败图片共 %d 张，前 %d 个：%s",
                   len(failed), len(sample), sample)


def _assemble_tables(tasks: List[_ImageTask], dataset: str,
                     task_type: str, edge_px: int
                     ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """把全部已扫描任务组装成 images_df 与 boxes_df。

    Args:
        tasks: 全部已扫描任务，顺序即 img_id 顺序。
        dataset: 数据集名。
        task_type: 数据集级任务类型。
        edge_px: 贴边判定像素阈值。

    Returns:
        (images_df, boxes_df) 二元组，列名与 IMAGES_COLUMNS /
        BOXES_COLUMNS 完全一致。
    """
    image_rows: List[Dict[str, object]] = []
    box_rows: List[Dict[str, object]] = []
    for img_id, task in enumerate(tasks):
        rows = _build_box_rows(len(box_rows), img_id, task,
                               dataset, task_type, edge_px)
        box_rows.extend(rows)
        image_rows.append(
            _build_image_row(img_id, task, dataset, len(rows)))
    images_df = pd.DataFrame(image_rows, columns=list(IMAGES_COLUMNS))
    boxes_df = pd.DataFrame(box_rows, columns=list(BOXES_COLUMNS))
    return images_df, boxes_df


def _stack_px_samples(tasks: List[_ImageTask]) -> np.ndarray:
    """把各图的像素采样堆叠成矩阵，行号即 img_id。

    Args:
        tasks: 全部已扫描任务，顺序即 img_id 顺序。

    Returns:
        形状 (图像数, PIXEL_SAMPLE_COUNT) 的 uint8 矩阵，没有采样
        的图（解码失败）所在行全 0。
    """
    samples = np.zeros((len(tasks), PIXEL_SAMPLE_COUNT), np.uint8)
    for index, task in enumerate(tasks):
        if task.metrics.px_sample is not None:
            samples[index] = task.metrics.px_sample
    return samples


def _backfill_inferred_nc(spec: DatasetSpec,
                          boxes_df: pd.DataFrame) -> None:
    """data.yaml 缺失时按标注推断 nc，就地回填 spec。

    Args:
        spec: 数据集描述，就地修改 nc 与 class_names。
        boxes_df: 已组装的标注表。
    """
    if spec.nc_source != "inferred" or boxes_df.empty:
        return
    valid = boxes_df[boxes_df["cls"] >= 0]["cls"]
    if valid.empty:
        return
    spec.nc = int(valid.max()) + 1
    spec.class_names = [f"class_{i}" for i in range(spec.nc)]
    logger.info("data.yaml 缺失，推断 nc=%d", spec.nc)


def scan_dataset(spec: DatasetSpec, edge_px: int = 2,
                 workers: Optional[int] = None,
                 progress_cb: Optional[ProgressCb] = None
                 ) -> ScanResult:
    """扫描一个数据集，产出 images_df 与 boxes_df。

    Args:
        spec: 数据集描述。
        edge_px: 贴边判定的像素阈值，默认 2。
        workers: 并发线程数，None 表示按预留 20% 自动计算。
        progress_cb: 进度回调，签名 (已完成数, 总数)。

    Returns:
        ScanResult 实例。若 spec.nc_source 为 "inferred"，其中的
        spec.nc 会被回填为标注中出现的最大类别号加一。

    Raises:
        ValueError: 数据集中没有任何图片文件。
    """
    configure_cv2_threads()
    pairs = collect_pairs(spec)
    if not pairs:
        raise ValueError(f"数据集中没有任何图片：{spec.root}")

    if workers is None:
        workers = calc_workers()
    tasks = [_ImageTask(split=s, img_path=i, label_path=l)
             for s, i, l in pairs]
    logger.info("开始扫描 %s：%d 张图，并发 %d",
                spec.name, len(tasks), workers)
    _run_parallel(tasks, workers, progress_cb)
    _log_failed_images(tasks)

    all_raws: List[RawLine] = []
    for task in tasks:
        all_raws.extend(task.raws)
    task_type = infer_task_type(all_raws)
    logger.info("数据集 %s 任务类型判定为 %s", spec.name, task_type)

    images_df, boxes_df = _assemble_tables(tasks, spec.name,
                                           task_type, edge_px)
    _backfill_inferred_nc(spec, boxes_df)

    return ScanResult(
        images_df=images_df,
        boxes_df=boxes_df,
        task_type=task_type,
        spec=spec,
        orphan_labels=find_orphan_labels(spec),
        px_samples=_stack_px_samples(tasks),
    )
