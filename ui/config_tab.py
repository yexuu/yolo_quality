# -*- coding: utf-8 -*-
"""页① 扫描配置：选目录、确认识别结果、设置算力（PySide6 版）。

使用方法：
    from ui.config_tab import ConfigTab
    tab = ConfigTab(on_start=start_callback)
    some_layout.addWidget(tab.content)

设计说明：选目录后立即调用 discover_datasets——它只看目录名与是否
含图片文件，是毫秒级操作，放后台反而让交互变迟钝。无法识别的目录
列入「已跳过」并注明原因，不静默丢弃。

QFileDialog.getExistingDirectory 是同步阻塞调用，选完立即拿到路径
字符串，不需要像 Flet 版 FilePicker 那样挂 overlay、等协程。

数据集表格用 MultiSelection 选择模式：单击即可切换某一行的选中态
，不需要按住 Ctrl，对应之前 tkinter/Flet 版"点一下就是勾选"的
交互习惯。
"""
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from config.defaults import DIMENSION_INFO, DIMENSION_ORDER
from core.discovery import DatasetSpec, discover_datasets
from core.pool import calc_workers

logger = logging.getLogger(__name__)

_SKIPPED_COLOR = QtGui.QColor("#9e9e9e")


CHIP_STYLE = """
QPushButton {
    border: 1px solid #bdbdbd;
    border-radius: 12px;
    padding: 4px 12px;
    background-color: #f5f5f5;
}
QPushButton:checked {
    background-color: #1976d2;
    color: white;
    border-color: #1976d2;
}
QPushButton:disabled {
    background-color: #eeeeee;
    color: #9e9e9e;
    border-color: #e0e0e0;
}
"""


def _torch_available() -> bool:
    """探测 torch 是否已安装，不安装时算力区退化展示为 CPU。"""
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True


def format_spec_row(spec: DatasetSpec) -> Tuple[str, str, str]:
    """把一个数据集描述整理成表格一行的三列文案。

    Args:
        spec: 数据集描述。

    Returns:
        (数据集名, 布局, 划分列表)。划分按名称排序，保证每次
        显示顺序一致。
    """
    return (spec.name, spec.layout, ", ".join(sorted(spec.splits)))


def implemented_dims() -> List[str]:
    """已实现、可勾选的维度编号，顺序固定为 DIMENSION_ORDER。

    Returns:
        维度编号列表，用作默认全选状态。
    """
    return [dim for dim in DIMENSION_ORDER
            if DIMENSION_INFO[dim]["implemented"]]


def format_dim_label(dim: str) -> str:
    """维度勾选框文案：编号 + 名称，未实现时追加提示。

    Args:
        dim: 维度编号，须存在于 DIMENSION_INFO 中。

    Returns:
        界面展示文案。
    """
    info = DIMENSION_INFO[dim]
    label = f"{dim}（{info['name']}）"
    if not info["implemented"]:
        label += "· 待实现"
    return label


class ConfigTab:
    """扫描配置页。"""

    def __init__(self, on_start: Callable[[], None]) -> None:
        """构造配置页。

        Args:
            on_start: 点「开始检测」时的回调。
        """
        self._on_start = on_start
        self._specs: List[DatasetSpec] = []
        self._row_specs: List[Optional[DatasetSpec]] = []

        self._dir_field = QtWidgets.QLineEdit()
        self._dir_field.setReadOnly(True)
        self._hint = QtWidgets.QLabel("请选择数据集目录")

        self._dim_chips: Dict[str, QtWidgets.QPushButton] = {}
        implemented = set(implemented_dims())
        for dim in DIMENSION_ORDER:
            chip = QtWidgets.QPushButton(format_dim_label(dim))
            chip.setCheckable(True)
            chip.setChecked(dim in implemented)
            chip.setEnabled(dim in implemented)
            chip.setStyleSheet(CHIP_STYLE)
            chip.toggled.connect(self._on_dim_toggle)
            self._dim_chips[dim] = chip
        self._dim_hint = QtWidgets.QLabel("")
        self._dim_hint.setStyleSheet("color: #e53935;")

        self._table = QtWidgets.QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["数据集", "布局", "划分"])
        self._table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows)
        self._table.setSelectionMode(
            QtWidgets.QAbstractItemView.MultiSelection)
        self._table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers)
        self._table.horizontalHeader().setStretchLastSection(True)

        self._workers_field = QtWidgets.QLineEdit(str(calc_workers()))
        self._workers_field.setValidator(QtGui.QIntValidator(1, 64))
        self._workers_field.setFixedWidth(100)
        self._cache_field = QtWidgets.QLineEdit()
        self._scene_regex_field = QtWidgets.QLineEdit()
        self._scene_regex_field.setPlaceholderText(
            "留空使用内置规则：_frame数字 / _秒数s")

        from core.embedder import detect_device
        from config.defaults import DEFAULT_THRESHOLDS

        device = detect_device() if _torch_available() else "cpu"
        sample_cap = DEFAULT_THRESHOLDS["clip_sample_per_class"]
        self._device_label = QtWidgets.QLabel(
            self._format_device_text(device, sample_cap))

        self._start_btn = QtWidgets.QPushButton("开始检测")
        self._start_btn.setEnabled(False)
        self._start_btn.clicked.connect(self._on_start_click)

        self.content = self._build()

    def _build(self) -> QtWidgets.QWidget:
        """搭建本页控件树：目录、维度、数据集、场景分组、算力五张卡片。

        Returns:
            装进 QTabWidget 的根控件（带滚动条）。
        """
        dir_group = QtWidgets.QGroupBox("数据集目录")
        dir_layout = QtWidgets.QVBoxLayout(dir_group)
        dir_row = QtWidgets.QHBoxLayout()
        browse_btn = QtWidgets.QPushButton("浏览")
        browse_btn.clicked.connect(self._on_pick_dir_click)
        dir_row.addWidget(self._dir_field, 1)
        dir_row.addWidget(browse_btn)
        dir_layout.addLayout(dir_row)
        dir_layout.addWidget(self._hint)

        dims_group = QtWidgets.QGroupBox("检测维度")
        dims_layout = QtWidgets.QVBoxLayout(dims_group)
        for dim in DIMENSION_ORDER:
            row = QtWidgets.QHBoxLayout()
            row.addWidget(self._dim_chips[dim])
            desc = QtWidgets.QLabel(DIMENSION_INFO[dim]["desc"])
            desc.setStyleSheet("color: #9e9e9e;")
            row.addWidget(desc, 1)
            dims_layout.addLayout(row)
        dims_layout.addWidget(self._dim_hint)

        table_group = QtWidgets.QGroupBox("识别到的数据集")
        table_layout = QtWidgets.QVBoxLayout(table_group)
        table_layout.addWidget(self._table)

        resource_group = QtWidgets.QGroupBox("算力与缓存")
        resource_layout = QtWidgets.QHBoxLayout(resource_group)
        cache_browse_btn = QtWidgets.QPushButton("浏览")
        cache_browse_btn.clicked.connect(self._on_pick_cache_click)
        resource_layout.addWidget(QtWidgets.QLabel("线程数"))
        resource_layout.addWidget(self._workers_field)
        resource_layout.addWidget(QtWidgets.QLabel("缓存目录(可选)"))
        resource_layout.addWidget(self._cache_field, 1)
        resource_layout.addWidget(cache_browse_btn)
        resource_layout.addWidget(self._device_label)
        resource_layout.addWidget(self._start_btn)

        scene_group = QtWidgets.QGroupBox("场景分组")
        scene_layout = QtWidgets.QHBoxLayout(scene_group)
        scene_layout.addWidget(QtWidgets.QLabel("视频来源正则(可选)"))
        scene_layout.addWidget(self._scene_regex_field, 1)

        root = QtWidgets.QWidget()
        root_layout = QtWidgets.QVBoxLayout(root)
        for group in (dir_group, dims_group, table_group,
                      scene_group, resource_group):
            root_layout.addWidget(group)
        root_layout.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(root)
        return scroll

    def _apply_dir(self, target: Path) -> None:
        """识别目标目录下的数据集并填表（纯状态变更，可独立测试）。

        Args:
            target: 用户选择的目录。
        """
        self._dir_field.setText(str(target))
        try:
            specs, skipped = discover_datasets(target)
        except ValueError as exc:
            self._hint.setText(f"目录不可用：{exc}")
            self._specs = []
            self._table.setRowCount(0)
            self._row_specs = []
            self._update_start_state()
            return

        self._specs = list(specs)
        row_specs: List[Optional[DatasetSpec]] = []
        self._table.setRowCount(len(specs) + len(skipped))
        row = 0
        for spec in specs:
            for col, text in enumerate(format_spec_row(spec)):
                self._table.setItem(
                    row, col, QtWidgets.QTableWidgetItem(text))
            self._table.selectRow(row)
            row_specs.append(spec)
            row += 1
        for path in skipped:
            texts = (f"(已跳过) {path.name}", "", "无法识别布局")
            for col, text in enumerate(texts):
                item = QtWidgets.QTableWidgetItem(text)
                item.setForeground(_SKIPPED_COLOR)
                item.setFlags(
                    item.flags() & ~QtCore.Qt.ItemIsSelectable)
                self._table.setItem(row, col, item)
            row_specs.append(None)
            row += 1
        self._row_specs = row_specs
        self._hint.setText(f"发现 {len(specs)} 个数据集" if specs
                           else "未发现可识别的数据集")
        self._update_start_state()
        logger.info("识别到 %d 个数据集，跳过 %d 个目录",
                    len(specs), len(skipped))

    def _on_dim_toggle(self, _checked: bool) -> None:
        """维度勾选变化的事件处理器。

        Args:
            _checked: 新的勾选状态，未使用（用 enabled_dims 统一取）。
        """
        self._update_start_state()

    def _update_start_state(self) -> None:
        """按「有数据集 + 有勾选维度」重新计算「开始检测」可用性。"""
        has_specs = bool(self._specs)
        has_dims = bool(self.enabled_dims())
        self._dim_hint.setText("请至少勾选一个检测维度"
                               if has_specs and not has_dims else "")
        self._start_btn.setEnabled(has_specs and has_dims)

    def selected_specs(self) -> List[DatasetSpec]:
        """取当前选中的数据集。

        Returns:
            DatasetSpec 列表；未选中任何有效行时为空列表。
        """
        selected_rows = {index.row() for index
                         in self._table.selectionModel().selectedRows()}
        return [spec for row, spec in enumerate(self._row_specs)
               if spec is not None and row in selected_rows]

    def enabled_dims(self) -> List[str]:
        """取当前勾选的检测维度编号。

        Returns:
            维度编号列表，顺序固定为 DIMENSION_ORDER。
        """
        return [dim for dim in DIMENSION_ORDER
               if self._dim_chips[dim].isChecked()]

    def workers(self) -> Optional[int]:
        """取用户设置的线程数，并裁剪到 [1, 64] 区间。

        Returns:
            线程数；取值非法时返回 None 表示交给底层自动计算。
        """
        try:
            value = int(self._workers_field.text())
        except ValueError:
            return None
        return max(1, min(64, value)) if value > 0 else None

    @staticmethod
    def _format_device_text(device: str, sample_cap: int) -> str:
        """格式化算力区的设备展示文案。

        Args:
            device: "cuda" 或 "cpu"。
            sample_cap: 无 GPU 时 E 维度每类采样上限。

        Returns:
            界面展示文案。
        """
        if device == "cuda":
            return "特征提取设备：CUDA ✓ 已检测到 GPU"
        return (f"特征提取设备：CPU（无 GPU，E 维度将按每类 "
               f"≤{sample_cap} 框采样）")

    def device_label_text(self) -> str:
        """取当前算力区展示的设备文案，供测试断言。

        Returns:
            设备展示文案。
        """
        return self._device_label.text()

    def cache_dir(self) -> Optional[Path]:
        """取缓存目录。

        Returns:
            缓存目录路径；未填写时返回 None。
        """
        text = self._cache_field.text().strip()
        return Path(text) if text else None

    def scene_regex(self) -> str:
        """取识别视频帧号后缀的自定义正则。

        Returns:
            去掉首尾空白的正则；留空返回空串，表示使用内置规则。
        """
        return self._scene_regex_field.text().strip()

    def set_busy(self, busy: bool) -> None:
        """任务运行期间禁用「开始检测」，结束后按条件恢复。

        Args:
            busy: True 表示任务进行中。
        """
        if busy:
            self._start_btn.setEnabled(False)
            return
        self._update_start_state()

    def _on_pick_dir_click(self) -> None:
        """弹目录选择框并做数据集识别（依赖真实用户交互，不做单测）。"""
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self.content, "选择数据集或其父目录")
        if not path:
            return
        self._apply_dir(Path(path))

    def _on_pick_cache_click(self) -> None:
        """弹目录选择框设置缓存目录（依赖真实用户交互，不做单测）。"""
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self.content, "选择缓存目录")
        if path:
            self._cache_field.setText(path)

    def _on_start_click(self) -> None:
        """「开始检测」点击处理器：转发给外部回调。"""
        self._on_start()
