# -*- coding: utf-8 -*-
"""扫描结果的 pickle 落盘与读取。

使用方法：
    from core.cache import save_scan, load_scan
    path = save_scan(result, Path(".cache"))
    result = load_scan(path)

设计说明：选 pickle 而非 parquet 是为避免引入 pyarrow（约 40MB），
百万行以内 pickle 的性能与体积均足够。缓存的价值在于：批量检测完
N 个数据集后调整阈值、修改权重、重新排名，全部免于重扫。
"""
import logging
import os
import pickle
from pathlib import Path

from core.scanner import ScanResult

logger = logging.getLogger(__name__)

_PICKLE_PROTOCOL = 4      # 兼容 Python 3.4+，避免高版本协议不通用


def save_scan(result: ScanResult, cache_dir: Path) -> Path:
    """把扫描结果保存为 pickle 文件。

    Args:
        result: 扫描结果。
        cache_dir: 缓存目录，不存在时自动创建。

    Returns:
        写入的 pickle 文件路径。

    Raises:
        OSError: 目录创建或文件写入失败。
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = cache_dir / f"{result.spec.name}.pkl"
    payload = {
        "images_df": result.images_df,
        "boxes_df": result.boxes_df,
        "task_type": result.task_type,
        "spec": result.spec,
        "orphan_labels": result.orphan_labels,
        "px_samples": result.px_samples,
    }
    with open(path, "wb") as handle:
        pickle.dump(payload, handle, protocol=_PICKLE_PROTOCOL)
    logger.info("扫描结果已缓存：%s（%d 图 / %d 框）", path,
                len(result.images_df), len(result.boxes_df))
    return path


def load_scan(pickle_path: Path) -> ScanResult:
    """从 pickle 文件读回扫描结果。

    Args:
        pickle_path: 缓存文件路径。

    Returns:
        ScanResult 实例。

    Raises:
        FileNotFoundError: 缓存文件不存在。
        ValueError: 文件内容不是合法的缓存结构。
    """
    if not pickle_path.is_file():
        raise FileNotFoundError(f"缓存文件不存在：{pickle_path}")
    try:
        # 安全说明：此缓存文件由本工具自身的 save_scan 写入，属本机
        # 可信数据（工具目录下的本地中间产物），非外部/网络来源的不
        # 可信输入，此处按工程设计有意使用 pickle（见模块 docstring）。
        with open(pickle_path, "rb") as handle:
            payload = pickle.load(handle)
    except (OSError, pickle.UnpicklingError, EOFError) as exc:
        raise ValueError(f"读取缓存失败：{pickle_path}（{exc}）") from exc
    if not isinstance(payload, dict) or "images_df" not in payload:
        raise ValueError(f"缓存结构不合法：{pickle_path}")
    return ScanResult(
        images_df=payload["images_df"],
        boxes_df=payload["boxes_df"],
        task_type=payload["task_type"],
        spec=payload["spec"],
        orphan_labels=payload.get("orphan_labels", []),
        px_samples=payload.get("px_samples"),
    )
