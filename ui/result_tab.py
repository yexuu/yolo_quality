# -*- coding: utf-8 -*-
"""页② 质检结果：仪表盘、问题清单与坏样本画框预览（PySide6 版）。

使用方法：
    from ui.result_tab import ResultTab
    tab = ResultTab()
    tab.add_report("ds", report, scan_result)

设计说明：加权分与总分同时显示——熔断只改总分，不抹掉加权分。维度
指标用彩色进度条展示，分数越低越偏红、越高越偏绿。

双击问题行渲染该图时画上同图的全部框（命中的红、其余绿），
render_boxes 返回的是 PIL Image，编码成 PNG 字节后用
QPixmap.loadFromData 加载，不需要手动转 base64。

图质四项（模糊/过暗/过曝/低信息量）双击时额外做分块定位：命中块
覆半透明红，预览下方给出判定依据。最后一列「人工判定：不是问题」
可勾选，勾选即写入数据集根目录的 quality_review.csv，页③ 清洗时
据此豁免。填表期间屏蔽 itemChanged 信号，避免回填触发保存。
"""
import io
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import pandas as pd
from PIL import Image
from PySide6 import QtCore, QtGui, QtWidgets

from config.defaults import DEFAULT_THRESHOLDS
from core.localize import (
    LOCALIZABLE_ITEMS,
    THRESH_KEY_BY_ITEM,
    VALUE_COL_BY_ITEM,
    explain,
    localize,
)
from core.review import ReviewStore, make_key
from core.scanner import ScanResult
from core.scoring import QualityReport
from ui.preview import render_boxes, render_overlay

logger = logging.getLogger(__name__)

ALL = "全部"

_LEVEL_MARK = {"fatal": "严重", "warn": "告警",
              "pass": "通过", "na": "不适用"}

_CANVAS_W = 420
_CANVAS_H = 420
_DIM_FILTER_VALUES = [ALL, "A", "B", "C", "D", "I"]
_LEVEL_FILTER_VALUES = [ALL, "fatal", "warn", "pass", "na"]
_COL_DISMISS = 6
_GREY = QtGui.QColor("#9e9e9e")


def collect_finding_rows(report: QualityReport, result: ScanResult,
                         store: Optional[ReviewStore] = None
                         ) -> List[Dict[str, str]]:
    """把报告里的全部 finding 摊平成问题清单的行。

    「文件」列的取值：finding.file 非空则直接用，否则按 img_id 从
    images_df 反查 img_path——框级问题拿不到路径列，只有 img_id。
    img_id 为 -1 表示该问题不指向具体图片，此时文件列留空。

    Args:
        report: 质检报告。
        result: 扫描结果，用于按 img_id 反查图片路径与取数据集根。
        store: 复核存储，None 表示尚未加载（dismissed 全为 "0"）。

    Returns:
        行字典列表，键为 level / dim / item / file / line_no /
        detail / img_id / dismissed（"1" 表示人工已判定不是问题）。
    """
    images = result.images_df
    path_by_id: Dict[int, str] = {}
    if not images.empty:
        path_by_id = {int(i): str(p) for i, p
                     in zip(images["img_id"], images["img_path"])}

    rows: List[Dict[str, str]] = []
    for dim in report.dimensions:
        for check in dim.checks:
            for finding in check.findings:
                path = finding.file or path_by_id.get(
                    int(finding.img_id), "")
                dismissed = "0"
                if store is not None:
                    key = make_key(Path(result.spec.root), path,
                                   finding.item, finding.line_no)
                    dismissed = "1" if store.is_dismissed(key) else "0"
                rows.append({
                    "level": finding.level,
                    "dim": dim.dimension,
                    "item": finding.item,
                    "file": path,
                    "line_no": str(finding.line_no),
                    "detail": finding.detail,
                    "img_id": str(finding.img_id),
                    "dismissed": dismissed,
                })
    return rows


def filter_rows(rows: List[Dict[str, str]], dim: str,
                level: str) -> List[Dict[str, str]]:
    """按维度与级别筛选问题清单行，两个条件取交集。

    Args:
        rows: 全部行。
        dim: 维度编号，ALL 表示不限。
        level: 级别，ALL 表示不限。

    Returns:
        筛选后的行列表。
    """
    return [r for r in rows
           if (dim == ALL or r["dim"] == dim)
           and (level == ALL or r["level"] == level)]


def _score_color(value: Optional[float]) -> str:
    """按分数选进度条颜色：越低越红，越高越绿。

    Args:
        value: 0~1 区间的维度分数，None 表示 NA。

    Returns:
        十六进制颜色字符串。
    """
    if value is None:
        return "#9e9e9e"
    if value >= 0.8:
        return "#4caf50"
    if value >= 0.5:
        return "#ffb300"
    return "#e53935"


class ResultTab:
    """质检结果页。"""

    def __init__(self) -> None:
        """构造结果页。"""
        self._reports: Dict[str, Tuple[QualityReport,
                                       ScanResult]] = {}
        self._stores: Dict[str, ReviewStore] = {}
        self._rows: List[Dict[str, str]] = []
        self._filtered_rows: List[Dict[str, str]] = []

        self._ds_dropdown = QtWidgets.QComboBox()
        self._ds_dropdown.currentTextChanged.connect(
            self._on_ds_change)
        self._score_text = QtWidgets.QLabel("尚未检测")
        self._score_text.setStyleSheet(
            "font-size: 20px; font-weight: bold;")
        self._fuse_text = QtWidgets.QLabel("")
        self._fuse_text.setStyleSheet(
            "background-color: #ef5350; color: white; padding: 6px;"
            " border-radius: 8px;")
        self._fuse_text.setVisible(False)
        self._dims_row = QtWidgets.QWidget()
        self._dims_row.setLayout(QtWidgets.QHBoxLayout())

        self._dim_filter = QtWidgets.QComboBox()
        self._dim_filter.addItems(_DIM_FILTER_VALUES)
        self._dim_filter.currentTextChanged.connect(
            self._on_filter_change)
        self._level_filter = QtWidgets.QComboBox()
        self._level_filter.addItems(_LEVEL_FILTER_VALUES)
        self._level_filter.currentTextChanged.connect(
            self._on_filter_change)

        self._table = QtWidgets.QTableWidget(0, 7)
        self._table.setHorizontalHeaderLabels(
            ["级别", "维度", "检查项", "文件", "行", "详情",
             "人工判定"])
        self._table.horizontalHeaderItem(_COL_DISMISS).setToolTip(
            "勾选表示：程序判定有问题，人工判定不是问题。"
            "勾选后写入数据集目录 quality_review.csv，页③ 清洗时豁免。")
        self._table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows)
        self._table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.cellDoubleClicked.connect(
            self._on_table_double_clicked)
        self._table.itemChanged.connect(self._on_item_changed)

        self._preview_image = QtWidgets.QLabel()
        self._preview_image.setFixedSize(_CANVAS_W, _CANVAS_H)
        self._preview_image.setAlignment(QtCore.Qt.AlignCenter)
        self._preview_image.setStyleSheet(
            "border: 1px solid #e0e0e0;")
        self._preview_hint = QtWidgets.QLabel(
            "双击左侧问题行查看画框预览")
        self._explain_label = QtWidgets.QLabel("")
        self._explain_label.setWordWrap(True)
        self._explain_label.setFixedWidth(_CANVAS_W)

        self.content = self._build()

    def _build(self) -> QtWidgets.QWidget:
        """搭建本页控件树：总览、问题清单、画框预览三张卡片。

        Returns:
            装进 QTabWidget 的根控件。
        """
        overview = QtWidgets.QGroupBox("数据集总览")
        overview_layout = QtWidgets.QVBoxLayout(overview)
        top_row = QtWidgets.QHBoxLayout()
        top_row.addWidget(self._ds_dropdown)
        top_row.addWidget(self._score_text)
        top_row.addWidget(self._fuse_text)
        top_row.addStretch(1)
        overview_layout.addLayout(top_row)
        overview_layout.addWidget(self._dims_row)

        findings = QtWidgets.QGroupBox("问题清单")
        findings_layout = QtWidgets.QVBoxLayout(findings)
        filter_row = QtWidgets.QHBoxLayout()
        filter_row.addWidget(QtWidgets.QLabel("维度："))
        filter_row.addWidget(self._dim_filter)
        filter_row.addWidget(QtWidgets.QLabel("级别："))
        filter_row.addWidget(self._level_filter)
        filter_row.addStretch(1)
        findings_layout.addLayout(filter_row)
        findings_layout.addWidget(self._table)

        preview = QtWidgets.QGroupBox("画框预览")
        preview_layout = QtWidgets.QVBoxLayout(preview)
        preview_layout.addWidget(self._preview_image)
        preview_layout.addWidget(self._preview_hint)
        preview_layout.addWidget(self._explain_label)

        bottom_row = QtWidgets.QHBoxLayout()
        bottom_row.addWidget(findings, 1)
        bottom_row.addWidget(preview)

        root = QtWidgets.QWidget()
        root_layout = QtWidgets.QVBoxLayout(root)
        root_layout.addWidget(overview)
        root_layout.addLayout(bottom_row)
        return root

    def clear(self) -> None:
        """清空全部已加载的报告，用于重新检测。"""
        self._reports.clear()
        self._stores.clear()
        self._rows = []
        self._ds_dropdown.blockSignals(True)
        self._ds_dropdown.clear()
        self._ds_dropdown.blockSignals(False)
        self._score_text.setText("尚未检测")
        self._fuse_text.setVisible(False)
        self._clear_dims_row()
        self._refresh_table()

    def add_report(self, name: str, report: QualityReport,
                   result: ScanResult) -> None:
        """加入一个数据集的结果，按总分降序排列下拉。

        Args:
            name: 数据集名。
            report: 质检报告。
            result: 扫描结果。
        """
        self._reports[name] = (report, result)
        ordered = sorted(
            self._reports,
            key=lambda k: self._reports[k][0].total_score,
            reverse=True)
        current = self._ds_dropdown.currentText()
        self._ds_dropdown.blockSignals(True)
        self._ds_dropdown.clear()
        self._ds_dropdown.addItems(ordered)
        target = current if current in ordered else ordered[0]
        self._ds_dropdown.setCurrentText(target)
        self._ds_dropdown.blockSignals(False)
        self._show_current()

    def set_store(self, name: str, store: ReviewStore) -> None:
        """注入某数据集的复核存储并刷新勾选状态。

        Args:
            name: 数据集名。
            store: 复核存储。
        """
        self._stores[name] = store
        if self._ds_dropdown.currentText() == name:
            self._show_current()

    def store(self, name: str) -> Optional[ReviewStore]:
        """取某数据集的复核存储。

        Args:
            name: 数据集名。

        Returns:
            存储实例；未注入时为 None。
        """
        return self._stores.get(name)

    def _on_ds_change(self, _text: str) -> None:
        """数据集下拉变化的事件处理器。

        Args:
            _text: 新选中的数据集名，未使用（用 currentText 统一取）。
        """
        self._show_current()

    def _on_filter_change(self, _text: str) -> None:
        """维度/级别筛选变化的事件处理器。

        Args:
            _text: 新选中的筛选值，未使用。
        """
        self._refresh_table()

    def _show_current(self) -> None:
        """刷新当前选中数据集的仪表盘与问题清单。"""
        name = self._ds_dropdown.currentText()
        if name not in self._reports:
            return
        report, result = self._reports[name]
        self._score_text.setText(
            f"总分 {report.total_score}"
            f"（加权分 {report.weighted_score:.1f}）")
        if report.fused:
            self._fuse_text.setText(
                f"已熔断：{'；'.join(report.fuse_reasons)}")
            self._fuse_text.setVisible(True)
        else:
            self._fuse_text.setVisible(False)

        self._rebuild_dims_row(report)
        self._rows = collect_finding_rows(report, result,
                                          self._stores.get(name))
        self._refresh_table()

    def _clear_dims_row(self) -> None:
        """清空维度指标行的全部子控件。"""
        layout = self._dims_row.layout()
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _rebuild_dims_row(self, report: QualityReport) -> None:
        """按当前报告重建维度指标行（分数着色进度条）。

        Args:
            report: 质检报告。
        """
        self._clear_dims_row()
        layout = self._dims_row.layout()
        for dim in report.dimensions:
            value = dim.score()
            shown = "NA" if value is None else f"{value * 100:.0f}"
            column = QtWidgets.QWidget()
            column_layout = QtWidgets.QVBoxLayout(column)
            column_layout.addWidget(
                QtWidgets.QLabel(f"{dim.dimension} {shown}"))
            if value is None:
                na_label = QtWidgets.QLabel("NA")
                na_label.setFixedWidth(100)
                na_label.setAlignment(QtCore.Qt.AlignCenter)
                na_label.setStyleSheet("color: #9e9e9e;")
                column_layout.addWidget(na_label)
            else:
                bar = QtWidgets.QProgressBar()
                bar.setFixedWidth(100)
                bar.setRange(0, 100)
                bar.setValue(int(value * 100))
                bar.setStyleSheet(
                    "QProgressBar::chunk { background-color: %s; }"
                    % _score_color(value))
                column_layout.addWidget(bar)
            layout.addWidget(column)

    def _refresh_table(self) -> None:
        """按当前筛选条件重填问题清单。"""
        self._filtered_rows = filter_rows(
            self._rows, self._dim_filter.currentText() or ALL,
            self._level_filter.currentText() or ALL)
        self._table.blockSignals(True)
        self._table.setRowCount(len(self._filtered_rows))
        for row_idx, row in enumerate(self._filtered_rows):
            values = (_LEVEL_MARK.get(row["level"], row["level"]),
                     row["dim"], row["item"], row["file"],
                     row["line_no"], row["detail"])
            for col_idx, text in enumerate(values):
                self._table.setItem(
                    row_idx, col_idx, QtWidgets.QTableWidgetItem(text))
            flag = QtWidgets.QTableWidgetItem("")
            flag.setFlags(QtCore.Qt.ItemIsUserCheckable
                          | QtCore.Qt.ItemIsEnabled
                          | QtCore.Qt.ItemIsSelectable)
            dismissed = row["dismissed"] == "1"
            flag.setCheckState(QtCore.Qt.Checked if dismissed
                               else QtCore.Qt.Unchecked)
            self._table.setItem(row_idx, _COL_DISMISS, flag)
            self._paint_row(row_idx, dismissed)
        self._table.blockSignals(False)

    def _paint_row(self, row_idx: int, dismissed: bool) -> None:
        """已否决行前景置灰，恢复时还原默认色。

        Args:
            row_idx: 表格行号。
            dismissed: 是否已否决。
        """
        for col in range(_COL_DISMISS):
            cell = self._table.item(row_idx, col)
            if cell is None:
                continue
            if dismissed:
                cell.setForeground(_GREY)
            else:
                cell.setData(QtCore.Qt.ForegroundRole, None)

    def _on_item_changed(self, item: QtWidgets.QTableWidgetItem
                         ) -> None:
        """人工判定列勾选变化：更新存储、落盘、置灰行。

        Args:
            item: 变化的单元格。
        """
        if item.column() != _COL_DISMISS:
            return
        row = self._filtered_rows[item.row()]
        name = self._ds_dropdown.currentText()
        store = self._stores.get(name)
        if store is None:
            return
        _report, result = self._reports[name]
        checked = item.checkState() == QtCore.Qt.Checked
        key = make_key(Path(result.spec.root), row["file"],
                       row["item"], int(row["line_no"]))
        store.set_dismissed(key, checked)
        try:
            store.save()
        except OSError as exc:
            logger.error("保存复核文件失败：%s", exc)
            QtWidgets.QMessageBox.warning(
                self.content, "保存失败",
                f"复核记录无法写入 {store.path}：{exc}\n"
                "本次勾选仅当前会话有效。")
        row["dismissed"] = "1" if checked else "0"
        self._paint_row(item.row(), checked)

    def _on_table_double_clicked(self, row: int, _column: int) -> None:
        """问题清单行双击处理器：渲染该行对应的画框预览。

        Args:
            row: 双击的行号。
            _column: 双击的列号，未使用。
        """
        self._render(self._filtered_rows[row])

    def _render(self, row: Dict[str, str]) -> None:
        """渲染一行对应的图片（纯状态变更，可独立测试）。

        Args:
            row: 问题清单行。
        """
        img_id = int(row["img_id"])
        if img_id < 0:
            # 哨兵是 -1 不是 0：img_id 从 0 开始编号，0 是第一张图
            self._preview_image.clear()
            self._preview_hint.setText("该问题不针对具体图片")
            self._explain_label.setText("")
            return

        _report, result = self._reports[self._ds_dropdown.currentText()]
        images = result.images_df
        match = images[images["img_id"] == img_id]
        if match.empty:
            self._preview_image.clear()
            self._preview_hint.setText("找不到对应图片记录")
            self._explain_label.setText("")
            return
        img_path = Path(str(match.iloc[0]["img_path"]))
        boxes = result.boxes_df
        subset = (boxes[boxes["img_id"] == img_id]
                 if not boxes.empty else boxes)
        try:
            image = render_boxes(
                img_path, subset, int(row["line_no"]),
                _CANVAS_W, _CANVAS_H,
                label_path=Path(str(match.iloc[0]["label_path"])))
        except OSError as exc:
            logger.warning("预览失败 %s：%s", img_path, exc)
            self._preview_image.clear()
            self._preview_hint.setText(
                f"无法打开图片：{img_path.name}")
            self._explain_label.setText("")
            return

        self._explain_label.setText(row.get("detail", ""))
        if row.get("item") in LOCALIZABLE_ITEMS:
            image = self._overlay_and_explain(image, img_path, row,
                                              match.iloc[0])

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        pixmap = QtGui.QPixmap()
        pixmap.loadFromData(buf.getvalue(), "PNG")
        self._preview_image.setPixmap(pixmap)
        self._preview_hint.setText(img_path.name)

    def _overlay_and_explain(self, image: Image.Image, img_path: Path,
                             row: Dict[str, str], record: pd.Series
                             ) -> Image.Image:
        """对图质四项叠加分块覆盖并生成判定说明。

        Args:
            image: 已画框的预览图。
            img_path: 原图路径。
            row: 问题清单行。
            record: images_df 对应行。

        Returns:
            叠加后的图；灰度图读取失败时原样返回并在说明里注明。
        """
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            self._explain_label.setText("无法读取图片，无法定位问题区域")
            return image
        item = row["item"]
        thresh = DEFAULT_THRESHOLDS[THRESH_KEY_BY_ITEM[item]]
        value = float(record[VALUE_COL_BY_ITEM[item]])
        loc = localize(gray, item, thresh)
        self._explain_label.setText(explain(item, value, thresh, loc))
        return render_overlay(image, loc.mask)
