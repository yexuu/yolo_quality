# -*- coding: utf-8 -*-
"""app.py 里与控件无关的纯逻辑测试：日志转事件的 handler。

App 本身不实例化——构造需要一个真实的 Flet Page（背后要有真实
Session），本环境没有可用的图形/连接环境，同 tkinter 版的既有边界
（tkinter 版同样没有 tests/test_app.py）。

运行方式：
    python3 -m pytest tests/test_app.py -v
"""
import logging
import queue

from ui.app import _QueueLogHandler
from ui.worker import EV_LOG


def test_emit_puts_timestamped_log_event() -> None:
    """日志记录转成带时间戳的 EV_LOG 四元组，推进队列。"""
    out: "queue.Queue" = queue.Queue()
    handler = _QueueLogHandler(out)
    record = logging.LogRecord("test", logging.INFO, __file__, 1,
                               "hello", None, None)
    handler.emit(record)
    kind, stamp, level, text = out.get_nowait()
    assert kind == EV_LOG
    assert level == "INFO"
    assert text == "hello"
    assert len(stamp) == 8  # HH:MM:SS


def test_main_window_builds_four_tabs(qapp) -> None:
    """主窗口装配四个标签页（含④特征空间），且轮询定时器已启动。"""
    from ui.app import MainWindow

    window = MainWindow()
    assert window._tabs.count() == 4
    assert window._poll_timer.isActive() is True


def test_report_event_loads_review_store(qapp, tmp_path) -> None:
    """收到报告事件后，结果页拿到该数据集的复核存储。"""
    from core.discovery import discover_datasets
    from core.pipeline import inspect_one
    from tests.test_worker import _build
    from ui import worker
    from ui.app import MainWindow

    specs, _ = discover_datasets(_build(tmp_path))
    result, report = inspect_one(specs[0], workers=2)
    window = MainWindow()
    window._handle((worker.EV_REPORT, "ds", report, result))
    store = window._result_tab.store("ds")
    assert store is not None
    assert store.path == tmp_path / "ds" / "quality_review.csv" \
        or store.path.parent == result.spec.root
