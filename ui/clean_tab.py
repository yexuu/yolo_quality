# -*- coding: utf-8 -*-
"""页③ 清洗：规则开关、计划预览、执行与前后分数对比（PySide6 版）。

使用方法：
    from ui.clean_tab import CleanTab
    tab = CleanTab(on_preview=cb1, on_apply=cb2)
    tab.set_dataset("ds", scan_result, report)

设计说明：先预览再确认，而不是一步到底。build_plan 是纯数据运算、
不碰磁盘，几乎瞬时；规则开关配错时能在花几分钟拷盘之前发现。
规则勾选一变，已有预览立刻作废、「执行清洗」重新禁用——否则会出现
「预览的是 A 方案、执行的是 B 方案」。
"""
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional

from PySide6 import QtWidgets

from core.cleaning.apply import clean_logs_dir
from core.cleaning.plan import CleanPlan
from core.cleaning.rules import CLEAN_RULES
from core.scanner import ScanResult
from core.scoring import QualityReport
from ui.config_tab import CHIP_STYLE

logger = logging.getLogger(__name__)


def default_rule_states() -> Dict[str, bool]:
    """按规则表给出每条规则的默认勾选状态。

    从 CLEAN_RULES 动态取，界面不写死规则清单——写死会让新增规则
    时漏改界面。

    Returns:
        rule_id 到是否默认启用的映射。
    """
    return {rule.rule_id: rule.default_on for rule in CLEAN_RULES}


def format_summary(summary: Dict[str, int]) -> str:
    """把清洗计划的规模统计整理成一句话。

    Args:
        summary: 含 file_total / skipped / rewritten /
            lines_dropped 的统计字典。

    Returns:
        供界面显示的中文描述。
    """
    return (f"共 {summary['file_total']} 个文件："
           f"不拷贝 {summary['skipped']} 个，"
           f"重写标注 {summary['rewritten']} 个，"
           f"涉及标注行 {summary['lines_dropped']} 行")


class CleanTab:
    """清洗页。"""

    def __init__(self, on_preview: Callable[[], None],
                on_apply: Callable[[], None]) -> None:
        """构造清洗页。

        Args:
            on_preview: 点「预览清洗计划」时的回调。
            on_apply: 点「执行清洗」时的回调。
        """
        self._on_preview = on_preview
        self._on_apply = on_apply
        self._name: Optional[str] = None
        self._result: Optional[ScanResult] = None
        self._report: Optional[QualityReport] = None
        self._plan: Optional[CleanPlan] = None

        states = default_rule_states()
        self._rule_chips: Dict[str, QtWidgets.QPushButton] = {}
        for rule in CLEAN_RULES:
            chip = QtWidgets.QPushButton(
                f"{rule.rule_id}（{rule.name} {rule.level}）")
            chip.setCheckable(True)
            chip.setChecked(states[rule.rule_id])
            chip.setStyleSheet(CHIP_STYLE)
            chip.toggled.connect(self._on_rule_toggle)
            self._rule_chips[rule.rule_id] = chip

        self._out_field = QtWidgets.QLineEdit()
        self._copy_checkbox = QtWidgets.QCheckBox(
            "强制真实拷贝（不用硬链接）")
        self._preview_btn = QtWidgets.QPushButton("预览清洗计划")
        self._preview_btn.setEnabled(False)
        self._preview_btn.clicked.connect(self._on_preview_click)
        self._apply_btn = QtWidgets.QPushButton("执行清洗")
        self._apply_btn.setEnabled(False)
        self._apply_btn.clicked.connect(self._on_apply_click)

        self._summary_text = QtWidgets.QLabel("尚未生成清洗计划")
        self._plan_table = QtWidgets.QTableWidget(0, 2)
        self._plan_table.setHorizontalHeaderLabels(["规则", "命中动作数"])
        self._plan_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers)
        self._plan_table.horizontalHeader().setStretchLastSection(True)
        self._done_text = QtWidgets.QLabel("")

        self.content = self._build()

    def _build(self) -> QtWidgets.QWidget:
        """搭建本页控件树：规则、输出设置、计划预览三张卡片。

        Returns:
            装进 QTabWidget 的根控件（带滚动条）。
        """
        rules_group = QtWidgets.QGroupBox("清洗规则")
        rules_layout = QtWidgets.QGridLayout(rules_group)
        columns = 3
        for index, chip in enumerate(self._rule_chips.values()):
            rules_layout.addWidget(chip, index // columns,
                                   index % columns)

        output_group = QtWidgets.QGroupBox("输出设置")
        output_layout = QtWidgets.QVBoxLayout(output_group)
        out_row = QtWidgets.QHBoxLayout()
        browse_btn = QtWidgets.QPushButton("浏览")
        browse_btn.clicked.connect(self._on_pick_out_click)
        out_row.addWidget(QtWidgets.QLabel("输出目录："))
        out_row.addWidget(self._out_field, 1)
        out_row.addWidget(browse_btn)
        out_row.addWidget(self._copy_checkbox)
        output_layout.addLayout(out_row)
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addWidget(self._preview_btn)
        btn_row.addWidget(self._apply_btn)
        btn_row.addStretch(1)
        output_layout.addLayout(btn_row)

        plan_group = QtWidgets.QGroupBox("清洗计划预览")
        plan_layout = QtWidgets.QVBoxLayout(plan_group)
        plan_layout.addWidget(self._summary_text)
        plan_layout.addWidget(self._plan_table)
        plan_layout.addWidget(self._done_text)

        root = QtWidgets.QWidget()
        root_layout = QtWidgets.QVBoxLayout(root)
        for group in (rules_group, output_group, plan_group):
            root_layout.addWidget(group)
        root_layout.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(root)
        return scroll

    def _on_rule_toggle(self, _checked: bool) -> None:
        """规则勾选变化的事件处理器。

        Args:
            _checked: 新的勾选状态，未使用（用 enabled_rules 统一取）。
        """
        self._invalidate_plan()

    def _invalidate_plan(self) -> None:
        """规则变化后作废已有预览，避免预览与执行不是同一方案。"""
        self._plan = None
        self._apply_btn.setEnabled(False)
        self._summary_text.setText("规则已改动，请重新预览")
        self._plan_table.setRowCount(0)

    def set_dataset(self, name: str, result: ScanResult,
                    report: QualityReport) -> None:
        """绑定当前要清洗的数据集。

        Args:
            name: 数据集名。
            result: 扫描结果。
            report: 清洗前的质检报告。
        """
        self._name = name
        self._result = result
        self._report = report
        self._plan = None
        root = Path(result.spec.root)
        self._out_field.setText(
            str(root.parent / f"{root.name}_cleaned"))
        self._preview_btn.setEnabled(True)
        self._apply_btn.setEnabled(False)
        self._summary_text.setText(f"当前数据集：{name}")
        self._done_text.setText("")

    def dataset_name(self) -> Optional[str]:
        """当前已设置的数据集名。

        Returns:
            数据集名；尚未设置时为 None。
        """
        return self._name

    def scan_result(self) -> Optional[ScanResult]:
        """取当前绑定的扫描结果。

        Returns:
            ScanResult；尚未绑定时为 None。
        """
        return self._result

    def before_report(self) -> Optional[QualityReport]:
        """取清洗前的质检报告。

        Returns:
            QualityReport；尚未绑定时为 None。
        """
        return self._report

    def plan(self) -> Optional[CleanPlan]:
        """取已生成的清洗计划。

        Returns:
            CleanPlan；尚未预览时为 None。
        """
        return self._plan

    def enabled_rules(self) -> List[str]:
        """取当前勾选的规则 id。

        Returns:
            rule_id 列表，顺序与 CLEAN_RULES 一致。
        """
        return [rule.rule_id for rule in CLEAN_RULES
               if self._rule_chips[rule.rule_id].isChecked()]

    def out_dir(self) -> Path:
        """取输出目录。

        Returns:
            输出根目录路径。
        """
        return Path(self._out_field.text().strip())

    def use_copy(self) -> bool:
        """是否强制真实拷贝。

        Returns:
            True 表示不使用硬链接。
        """
        return self._copy_checkbox.isChecked()

    def show_plan(self, plan: CleanPlan, summary: Dict[str, int],
                 by_rule: Dict[str, int]) -> None:
        """显示清洗计划预览，并解锁「执行清洗」。

        Args:
            plan: 清洗计划。
            summary: 规模统计。
            by_rule: 按规则的命中计数。
        """
        self._plan = plan
        self._summary_text.setText(format_summary(summary))
        ordered = sorted(by_rule.items())
        self._plan_table.setRowCount(len(ordered))
        for row, (rule_id, count) in enumerate(ordered):
            self._plan_table.setItem(
                row, 0, QtWidgets.QTableWidgetItem(rule_id))
            self._plan_table.setItem(
                row, 1, QtWidgets.QTableWidgetItem(str(count)))
        self._apply_btn.setEnabled(True)

    def show_done(self, stats: object,
                 after: QualityReport) -> None:
        """显示清洗完成后的前后分数对比。

        Args:
            stats: CleanStats 实例。
            after: 复检后的质检报告。
        """
        before = self._report
        before_score = before.total_score if before else 0
        fuse = "已解除" if not after.fused else "仍处于熔断"
        self._done_text.setText(
            f"清洗完成：总分 {before_score} → "
            f"{after.total_score}，熔断{fuse}；"
            f"报告见 {clean_logs_dir(self.out_dir())}")
        self._apply_btn.setEnabled(False)
        logger.info("清洗完成，图片保留 %d，标注重写 %d",
                   getattr(stats, "images_kept", 0),
                   getattr(stats, "labels_rewritten", 0))

    def set_busy(self, busy: bool) -> None:
        """任务进行中禁用两个按钮，结束后按状态恢复。

        Args:
            busy: True 表示任务进行中。
        """
        if busy:
            self._preview_btn.setEnabled(False)
            self._apply_btn.setEnabled(False)
            return
        if self._result is not None:
            self._preview_btn.setEnabled(True)
        if self._plan is not None:
            self._apply_btn.setEnabled(True)

    def _on_pick_out_click(self) -> None:
        """弹目录选择框设置输出目录（依赖真实用户交互，不做单测）。"""
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self.content, "选择输出目录的父目录")
        if path:
            self._out_field.setText(path)

    def _on_preview_click(self) -> None:
        """「预览清洗计划」点击处理器：转发给外部回调。"""
        self._on_preview()

    def _on_apply_click(self) -> None:
        """「执行清洗」点击处理器：转发给外部回调。"""
        self._on_apply()
