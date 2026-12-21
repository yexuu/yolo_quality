# -*- coding: utf-8 -*-
"""线程池构建与 20% 性能预留。

使用方法：
    from core.pool import build_executor, calc_workers
    from core.pool import configure_cv2_threads
    configure_cv2_threads()          # 必须在扫描前调用一次
    workers = calc_workers(0.2)
    with build_executor(workers) as executor:
        ...

注意：configure_cv2_threads 必须在启动线程池之前调用。OpenCV 默认
会自行开满核数的内部线程，若不关闭，外层 0.8N 个线程乘以内层 N 个
线程将产生 0.8N² 的并发，20% 的性能预留立即失效，系统会严重卡顿。
"""
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import cv2

logger = logging.getLogger(__name__)


def calc_workers(reserve_ratio: float = 0.2,
                 cpu_count: Optional[int] = None) -> int:
    """按预留比例计算工作线程数。

    Args:
        reserve_ratio: 预留给系统的 CPU 比例，取值范围 [0, 1)。
            默认 0.2 表示预留 20%。
        cpu_count: CPU 核数，None 表示自动检测。仅测试时显式传入。

    Returns:
        工作线程数，至少为 1。

    Raises:
        ValueError: reserve_ratio 不在 [0, 1) 范围内。
    """
    if not 0.0 <= reserve_ratio < 1.0:
        raise ValueError(
            f"预留比例必须在 [0, 1) 范围内，当前为 {reserve_ratio}")
    total = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    workers = int(math.floor(total * (1.0 - reserve_ratio)))
    return max(1, workers)


def configure_cv2_threads() -> None:
    """关闭 OpenCV 内部多线程，避免与外层线程池叠乘。

    必须在启动扫描线程池之前调用一次。
    """
    try:
        cv2.setNumThreads(1)
        logger.info("已将 OpenCV 内部线程数设为 1")
    except cv2.error as exc:
        logger.warning("设置 OpenCV 线程数失败：%s", exc)


def build_executor(workers: int) -> ThreadPoolExecutor:
    """构建扫描用线程池。

    选用线程池而非进程池：扫描耗时集中在 cv2.imread / Laplacian /
    dct，这些在 C++ 层释放 GIL，线程池对其为真并行；进程池则需跨
    进程序列化图像数据，开销显著更大。

    Args:
        workers: 并发线程数，须大于等于 1。

    Returns:
        已配置的线程池实例。

    Raises:
        ValueError: workers 小于 1。
    """
    if workers < 1:
        raise ValueError(f"线程数必须大于等于 1，当前为 {workers}")
    logger.info("创建扫描线程池，并发数 %d", workers)
    return ThreadPoolExecutor(max_workers=workers,
                              thread_name_prefix="scan")
