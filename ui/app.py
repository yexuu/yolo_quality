# -*- coding: utf-8 -*-
"""主窗口：三页容器、队列轮询、进度条与日志弹窗（PySide6 版）。

使用方法：
    from PySide6 import QtWidgets
    from ui.app import MainWindow
    app = QtWidgets.QApplication([])
    window = MainWindow()
    window.show()
    app.exec()

设计说明：耗时动作全在后台线程，进度经 queue.Queue 单向回传，主线
程用 QTimer 每 100ms 轮询一次。工作线程绝不触碰任何控件——
worker.py 只管往队列里放事件。

取消的粒度是数据集：scan_dataset 内部不支持中途停止，所以按钮写的
是「停止（当前数据集跑完后）」，不假装能立即停。

日志改弹窗表格展示：只有扫描阶段有 EV_PROGRESS，清洗预览/执行阶段
没有具体进度数据，底部进度条据此在两种模式间切换——有进度数据时
确定模式显示真实进度，没有时不确定模式（range 0,0）滚动。
"""
import logging
import queue
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from core.review import ReviewStore
from core.scenes import compile_source_regex
from ui import worker
from ui.clean_tab import CleanTab
from ui.config_tab import ConfigTab
from ui.plots_tab import PlotsTab
from ui.result_tab import ResultTab

logger = logging.getLogger(__name__)

_POLL_INTERVAL_MS = 100
_LOG_MAX_ROWS = 500
_TASK_SCAN = "scan"


class _QueueLogHandler(logging.Handler):
    """把日志记录推进事件队列，由主线程显示。

    直接在 handler 里改控件会让后台线程碰到 Qt 控件（非线程安全），
    因此只推队列。
    """

    def __init__(self, out: "queue.Queue") -> None:
        """构造 handler。

        Args:
            out: 事件队列。
        """
        super().__init__()
        self._out = out

    def emit(self, record: logging.LogRecord) -> None:
        """把一条日志推进队列。

        时间戳取 record.created（日志产生的时刻），不是主线程收到
        事件的时刻——队列积压时两者会错开。

        Args:
            record: 日志记录。
        """
        stamp = logging.Formatter().formatTime(record, "%H:%M:%S")
        self._out.put((worker.EV_LOG, stamp, record.levelname,
                      record.getMessage()))


class MainWindow(QtWidgets.QWidget):
    """主窗口。"""

    def __init__(self) -> None:
        """构造主窗口并装配三个标签页。"""
        super().__init__()
        self.setWindowTitle("YOLO 数据集质量检测工具")
        self.resize(1180, 800)

        self._queue: "queue.Queue" = queue.Queue()
        self._cancel = threading.Event()
        self._log_rows: List[Tuple[str, str, str]] = []
        self._task_kind: Optional[str] = None
        self._task_had_error = False
        self._scan_total = 0
        self._scan_done = 0
        # 本次质检用的阈值覆盖。清洗预览与清洗后的复检沿用同一份，
        # 否则质检、清洗、复检三处对「同一场景」的判定会不一致。
        self._thresholds: Optional[Dict] = None

        self._config_tab = ConfigTab(on_start=self._start_scan)
        self._result_tab = ResultTab()
        self._clean_tab = CleanTab(on_preview=self._start_plan,
                                   on_apply=self._start_clean)
        self._plots_tab = PlotsTab()

        self._tabs = QtWidgets.QTabWidget()
        self._tabs.addTab(self._config_tab.content, "① 扫描配置")
        self._tabs.addTab(self._result_tab.content, "② 质检结果")
        self._tabs.addTab(self._clean_tab.content, "③ 清洗")
        self._tabs.addTab(self._plots_tab.content, "④ 特征空间")

        self._status_text = QtWidgets.QLabel("就绪")
        self._status_text.setFixedWidth(280)
        self._progress = QtWidgets.QProgressBar()
        self._progress.setRange(0, 100)
        self._stop_btn = QtWidgets.QPushButton("停止（当前数据集跑完后）")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_stop_click)
        self._log_btn = QtWidgets.QPushButton("查看日志")
        self._log_btn.clicked.connect(self._on_log_click)

        bottom = QtWidgets.QHBoxLayout()
        bottom.addWidget(self._status_text)
        bottom.addWidget(self._progress, 1)
        bottom.addWidget(self._log_btn)
        bottom.addWidget(self._stop_btn)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._tabs)
        layout.addLayout(bottom)

        self._log_handler = _QueueLogHandler(self._queue)
        logging.getLogger().addHandler(self._log_handler)
        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.timeout.connect(self._poll)
        self._poll_timer.start(_POLL_INTERVAL_MS)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """窗口关闭时移除日志 handler，避免残留在根 logger 上。

        每次实例化 MainWindow 都会挂一个 handler 到根 logger；不在
        关闭时摘除的话，旧窗口的 handler 会一直收日志、往一个再没
        人轮询的队列里塞事件（多次创建窗口的测试场景尤其明显）。

        Args:
            event: 关闭事件。
        """
        logging.getLogger().removeHandler(self._log_handler)
        super().closeEvent(event)

    # ===== 启动后台任务 =====

    def _on_stop_click(self) -> None:
        """「停止」点击处理器。"""
        self._cancel.set()

    def _start_scan(self) -> None:
        """启动扫描任务。"""
        specs = self._config_tab.selected_specs()
        if not specs:
            self._show_message("提示", "请先勾选要检测的数据集")
            return
        enabled = self._config_tab.enabled_dims()
        if not enabled:
            self._show_message("提示", "请至少勾选一个检测维度")
            return
        regex = self._config_tab.scene_regex()
        try:
            compile_source_regex(regex)
        except ValueError as exc:
            self._show_message("提示", str(exc))
            return
        self._thresholds = ({"scene_source_regex": regex}
                            if regex else None)
        self._result_tab.clear()
        self._cancel.clear()
        self._task_kind = _TASK_SCAN
        self._task_had_error = False
        self._scan_total = len(specs)
        self._scan_done = 0
        self._set_busy(True)
        embed = bool(set(enabled) & {"E", "F"})
        worker.start(worker.run_scan, specs,
                    self._config_tab.workers(),
                    self._config_tab.cache_dir(), enabled, embed,
                    self._queue, self._cancel, self._thresholds)

    def _start_plan(self) -> None:
        """启动清洗计划预览。"""
        result = self._clean_tab.scan_result()
        if result is None:
            self._show_message("提示", "请先完成一次质检")
            return
        rules = self._clean_tab.enabled_rules()
        if not rules:
            self._show_message("提示", "请至少勾选一条清洗规则")
            return
        store = self._result_tab.store(
            self._clean_tab.dataset_name() or "")
        overrides = (store.to_overrides(result)
                     if store is not None else None)
        self._task_kind = None
        self._task_had_error = False
        self._set_busy(True)
        worker.start(worker.run_plan, result,
                    self._clean_tab.out_dir(), rules, overrides,
                    self._queue, self._thresholds)

    def _start_clean(self) -> None:
        """启动清洗落盘。"""
        plan = self._clean_tab.plan()
        before = self._clean_tab.before_report()
        if plan is None or before is None:
            self._show_message("提示", "请先预览清洗计划")
            return
        self._task_kind = None
        self._task_had_error = False
        self._set_busy(True)
        worker.start(worker.run_clean, plan, before,
                    self._clean_tab.use_copy(),
                    self._config_tab.workers(), self._queue,
                    self._thresholds)

    def _set_busy(self, busy: bool) -> None:
        """统一切换忙碌状态，并联动进度条模式。

        任务刚启动时还没有具体进度数据（清洗预览/执行全程都没有，
        扫描要等第一个 EV_PROGRESS），先用不确定模式
        （setRange(0, 0)）；扫描阶段收到 EV_PROGRESS 后 _handle
        会把它切回确定模式。

        Args:
            busy: True 表示有后台任务在跑。
        """
        self._config_tab.set_busy(busy)
        self._clean_tab.set_busy(busy)
        self._stop_btn.setEnabled(busy)
        if busy:
            self._progress.setRange(0, 0)
        else:
            self._progress.setRange(0, 100)
            self._progress.setValue(0)
            self._status_text.setText("就绪")

    # ===== 队列轮询 =====

    def _poll(self) -> None:
        """每 100ms 由 QTimer 触发一次，取空事件队列并刷新界面。"""
        try:
            while True:
                self._handle(self._queue.get_nowait())
        except queue.Empty:
            pass

    def _handle(self, event: tuple) -> None:
        """分发单个事件。

        Args:
            event: 事件元组，首元素为类型。
        """
        kind = event[0]
        if kind == worker.EV_PROGRESS:
            _, name, idx, total = event
            self._status_text.setText(f"正在处理 {name}（{idx}/{total}）")
            self._progress.setRange(0, 100)
            self._progress.setValue(int(idx / total * 100))
        elif kind == worker.EV_REPORT:
            _, name, report, result = event
            self._scan_done += 1
            self._result_tab.add_report(name, report, result)
            self._result_tab.set_store(
                name, ReviewStore.load(Path(result.spec.root)))
            self._clean_tab.set_dataset(name, result, report)
            self._plots_tab.update_report(result)
        elif kind == worker.EV_PLAN:
            _, plan, summary, by_rule = event
            self._clean_tab.show_plan(plan, summary, by_rule)
        elif kind == worker.EV_CLEAN_DONE:
            _, stats, after = event
            self._clean_tab.show_done(stats, after)
        elif kind == worker.EV_LOG:
            _, stamp, level, text = event
            self._record_log(stamp, level, text)
        elif kind == worker.EV_ERROR:
            self._task_had_error = True
            self._show_message(f"{event[1]}失败", event[2])
        elif kind == worker.EV_FINISHED:
            self._on_finished()

    def _on_finished(self) -> None:
        """任务收尾：恢复忙碌态，并给扫描任务一个明确的完成提示。

        扫描的起点在页①、结果却展示在页②，用户如果留在页①，仅凭
        状态栏文字从「就绪」变回「就绪」根本看不出跑没跑完——因此
        扫描任务额外弹一个确认框，其余任务（清洗预览/执行）本身
        已经在页③留下了看得见的产物（计划表格、前后分数对比），
        不需要再弹。
        """
        was_scan = self._task_kind == _TASK_SCAN
        had_error = self._task_had_error
        self._task_kind = None
        self._set_busy(False)
        if not was_scan:
            return
        if had_error:
            text = f"扫描中断：完成 {self._scan_done}/{self._scan_total} 个数据集"
            title = "扫描中断"
        elif self._cancel.is_set():
            text = f"已取消：完成 {self._scan_done}/{self._scan_total} 个数据集"
            title = "扫描已取消"
        else:
            text = (f"检测完成：共 {self._scan_done}/{self._scan_total} "
                   f"个数据集，请查看「② 质检结果」")
            title = "扫描完成"
        self._status_text.setText(text)
        self._show_message(title, text)

    # ===== 日志弹窗与提示 =====

    def _record_log(self, stamp: str, level: str, text: str) -> None:
        """记录一条日志，超限裁最旧的。

        Args:
            stamp: 时间字符串。
            level: 日志级别。
            text: 日志正文。
        """
        self._log_rows.append((stamp, level, text))
        if len(self._log_rows) > _LOG_MAX_ROWS:
            del self._log_rows[:-_LOG_MAX_ROWS]

    def _show_message(self, title: str, text: str) -> None:
        """弹一个只有「确定」按钮的提示框。

        Args:
            title: 标题。
            text: 正文。
        """
        QtWidgets.QMessageBox.information(self, title, text)

    def _on_log_click(self) -> None:
        """打开日志表格弹窗，内容按当前 _log_rows 重建。"""
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("运行日志")
        dialog.resize(600, 360)
        table = QtWidgets.QTableWidget(len(self._log_rows), 3)
        table.setHorizontalHeaderLabels(["时间", "级别", "内容"])
        table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers)
        table.horizontalHeader().setStretchLastSection(True)
        for row, (stamp, level, text) in enumerate(self._log_rows):
            for col, value in enumerate((stamp, level, text)):
                table.setItem(
                    row, col, QtWidgets.QTableWidgetItem(value))
        close_btn = QtWidgets.QPushButton("关闭")
        close_btn.clicked.connect(dialog.accept)
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.addWidget(table)
        layout.addWidget(close_btn)
        dialog.exec()
