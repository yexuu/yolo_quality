# -*- coding: utf-8 -*-
"""线程池与性能预留测试。

运行命令：
    python -m pytest tests/test_pool.py -v
"""
import pytest

from core.pool import build_executor, calc_workers


def test_calc_workers_reserves_20_percent() -> None:
    """16 核预留 20% → 12 个工作线程。"""
    assert calc_workers(0.2, cpu_count=16) == 12


def test_calc_workers_rounds_down() -> None:
    """向下取整：10 核 × 0.8 = 8。"""
    assert calc_workers(0.2, cpu_count=10) == 8


def test_calc_workers_single_core_returns_one() -> None:
    """单核机器至少保留 1 个线程，不得为 0。"""
    assert calc_workers(0.2, cpu_count=1) == 1


def test_calc_workers_high_reserve_still_one() -> None:
    """预留比例极高时仍至少 1 个线程。"""
    assert calc_workers(0.9, cpu_count=2) == 1


def test_calc_workers_zero_reserve() -> None:
    """预留为 0 时用满全部核数。"""
    assert calc_workers(0.0, cpu_count=8) == 8


def test_calc_workers_invalid_ratio_raises() -> None:
    """预留比例超出 [0, 1) 时报错。"""
    with pytest.raises(ValueError):
        calc_workers(1.0, cpu_count=8)
    with pytest.raises(ValueError):
        calc_workers(-0.1, cpu_count=8)


def test_build_executor_workers() -> None:
    """构建的线程池并发数与传入值一致。"""
    executor = build_executor(4)
    try:
        assert executor._max_workers == 4
    finally:
        executor.shutdown(wait=True)


def test_build_executor_invalid_raises() -> None:
    """线程数小于 1 时报错。"""
    with pytest.raises(ValueError):
        build_executor(0)
