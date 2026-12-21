# GUI 迁移到 PySide6 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 `ui/` 下的 Flet 展示层原地改写成 PySide6，页面结构与
"仪表盘风格"信息密度保持不变，`ui/worker.py`、`ui/preview.py`、
`core/*` 的 diff 为空。

**Architecture:** 沿用现有三层结构（`main.py` 入口 → `ui/` 展示层 →
`core/` 逻辑层）。后台线程仍用 `threading.Thread` + `queue.Queue`
回传事件，主线程改用 `QTimer` 每 100ms 轮询取代之前 Flet 的 asyncio
协程轮询。三个 Tab 类（`ConfigTab` / `ResultTab` / `CleanTab`）不再
需要接收 `page` 参数——Qt 控件的属性更新会自动触发重绘，不需要像
Flet 那样显式调用 `page.update()` 推送。

**Tech Stack:** Python 3.9+、PySide6 6.7.3、pytest（`QT_QPA_PLATFORM=
offscreen` 无头测试）。

**Spec:** `docs/superpowers/specs/2026-08-28-gui-pyside6-design.md`

## Global Constraints

- `requirements.txt` 里 `flet==0.86.5` 替换为 `PySide6==6.7.3`
  （精确锁版本）。
- 所有测试与校验命令通过项目根目录下的 `.venv`（已在 `.gitignore`
  中）执行，不污染系统 Python。
- `tests/conftest.py` 必须在**导入 PySide6 之前**设置
  `os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")`，否则
  平台插件已按默认值初始化，再设置无效。
- `ui/worker.py`、`ui/preview.py`、`core/*` 全部模块保持 diff 为空
  ，本计划任何任务都不得修改它们。
- `ui/` 只允许 import `core/` 与 `config/`，不得 import `cli.py`。
- 主窗口类名固定为 `MainWindow`（不是 `App`），继承
  `QtWidgets.QWidget`。
- `ConfigTab` / `ResultTab` / `CleanTab` 的构造函数都不再接收
  `page` 参数。
- 熔断/可见性一类的控件测试断言用 `isHidden()`，不用
  `isVisible()`——`isVisible()` 要求整条父级链都已 `show()`，无头
  单测里顶层窗口从未显示会恒为 `False`；`isHidden()` 只反映控件
  自身被显式 `setVisible()` 过的状态，不受未显示父级影响。

---

### Task 1: 虚拟环境与依赖切换

**Files:**
- Modify: `requirements.txt`
- Create: `.venv/`（本地虚拟环境，已在 `.gitignore` 中，不提交）

**Interfaces:**
- Produces: 可用的 `.venv/bin/python`（已装 PySide6 6.7.3 及项目
  全部依赖），后续所有任务的测试命令都基于它执行。

- [ ] **Step 1: 创建项目虚拟环境**

Run: `python3 -m venv .venv`

- [ ] **Step 2: 修改 requirements.txt，替换 GUI 依赖**

把文件里的这一行：

```
flet==0.86.5
```

替换为：

```
PySide6==6.7.3
```

其余行（opencv-python、numpy、pandas、Pillow、PyYAML、pytest）保持
不变。

- [ ] **Step 3: 在虚拟环境里安装全部依赖**

Run: `.venv/bin/pip install -r requirements.txt`
Expected: 安装成功，无报错（PySide6 6.7.3 支持当前 Python 3.9+
环境）。

- [ ] **Step 4: 验证 PySide6 可无头运行**

Run:
```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -c "
from PySide6 import QtWidgets
app = QtWidgets.QApplication([])
w = QtWidgets.QLabel('ok')
w.resize(50, 20)
print('grab isNull =', w.grab().isNull())
"
```
Expected: 输出 `grab isNull = False`，无异常。

- [ ] **Step 5: Commit**

```bash
git add requirements.txt
git commit -m "build: 依赖从 flet 切换到 PySide6"
```

---

### Task 2: 无头 Qt 测试基础设施

**Files:**
- Create: `tests/conftest.py`
- Create: `tests/test_qt_env.py`

**Interfaces:**
- Consumes: Task 1 产出的 `.venv`（已装 PySide6）。
- Produces: `qapp` pytest fixture（session 级，返回
  `QtWidgets.QApplication` 实例），后续 Task 3/4/5/6 的控件测试都
  依赖它。

- [ ] **Step 1: 写测试文件（此时 conftest.py 还不存在，会失败）**

创建 `tests/test_qt_env.py`：

```python
# -*- coding: utf-8 -*-
"""无头 Qt 测试环境自检：qapp fixture 能正常创建控件与截图。

运行方式：
    python3 -m pytest tests/test_qt_env.py -v
"""
from PySide6 import QtWidgets


def test_qapp_fixture_builds_widget(
        qapp: QtWidgets.QApplication) -> None:
    """qapp fixture 提供的 QApplication 能正常构造控件并截图。"""
    label = QtWidgets.QLabel("hello")
    label.resize(100, 50)
    pixmap = label.grab()
    assert pixmap.isNull() is False
```

- [ ] **Step 2: 运行测试，确认因缺 fixture 而失败**

Run: `.venv/bin/python -m pytest tests/test_qt_env.py -v`
Expected: FAIL，报错信息含 `fixture 'qapp' not found`。

- [ ] **Step 3: 创建 conftest.py 提供 qapp fixture**

创建 `tests/conftest.py`：

```python
# -*- coding: utf-8 -*-
"""pytest 共享 fixture：PySide6 无头测试环境。

本项目 GUI 用 PySide6 实现，构造任意控件前必须先有一个存活的
QApplication 实例（Qt 要求进程内最多一个）。设置
QT_QPA_PLATFORM=offscreen 后可以在没有真实 DISPLAY 的机器上正常
创建、操作控件，不需要 Xvfb。

环境变量必须在导入 PySide6 之前设置，否则平台插件已经按默认值
初始化，再设置无效。
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtWidgets


@pytest.fixture(scope="session")
def qapp() -> QtWidgets.QApplication:
    """提供进程内唯一的 QApplication 实例。

    Returns:
        QApplication 单例；若已存在则直接复用，不重复创建（Qt 不
        允许同进程内存在两个实例）。
    """
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `.venv/bin/python -m pytest tests/test_qt_env.py -v`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add tests/conftest.py tests/test_qt_env.py
git commit -m "test: 新增无头 Qt 测试环境（QT_QPA_PLATFORM=offscreen）"
```

---

### Task 3: 页① ConfigTab 重写

**Files:**
- Modify: `ui/config_tab.py`
- Modify: `tests/test_config_tab.py`

**Interfaces:**
- Consumes: `qapp` fixture（Task 2）；`DIMENSION_INFO` /
  `DIMENSION_ORDER`（`config/defaults.py`，不变）；
  `discover_datasets` / `DatasetSpec`（`core/discovery.py`，不变）；
  `calc_workers`（`core/pool.py`，不变）。
- Produces:
  - 模块级常量 `CHIP_STYLE: str`（chip 风格按钮的 QSS，供 Task 5
    的 `CleanTab` 复用）。
  - 纯函数 `format_spec_row(spec) -> Tuple[str, str, str]`、
    `implemented_dims() -> List[str]`、
    `format_dim_label(dim: str) -> str`（签名与之前一致）。
  - `ConfigTab(on_start: Callable[[], None])`：
    - `.content: QtWidgets.QWidget`
    - `.selected_specs() -> List[DatasetSpec]`
    - `.enabled_dims() -> List[str]`
    - `.workers() -> Optional[int]`
    - `.cache_dir() -> Optional[Path]`
    - `.set_busy(busy: bool) -> None`

- [ ] **Step 1: 改写测试文件**

把 `tests/test_config_tab.py` 整个替换为：

```python
# -*- coding: utf-8 -*-
"""页① 的测试：纯函数 + ConfigTab 控件树（PySide6 版）。

PySide6 控件需要一个存活的 QApplication 才能构造，qapp fixture
（tests/conftest.py）用 QT_QPA_PLATFORM=offscreen 提供无头环境；
依赖真实用户交互的目录选择回调（_on_pick_dir_click 等）不做单测，
因为弹原生对话框无法在测试里驱动，原因同 tkinter/Flet 版。

运行方式：
    python3 -m pytest tests/test_config_tab.py -v
"""
from pathlib import Path

import cv2
import numpy as np

from config.defaults import DIMENSION_INFO, DIMENSION_ORDER
from core.discovery import discover_datasets
from ui.config_tab import ConfigTab, format_dim_label, \
    format_spec_row, implemented_dims


def _build(root: Path) -> Path:
    """构造一个含 train/val 两个划分的数据集。

    Args:
        root: 父目录。

    Returns:
        数据集根目录。
    """
    target = root / "ds"
    rng = np.random.RandomState(0)
    for split in ("train", "val"):
        img_dir = target / split / "images"
        lbl_dir = target / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(img_dir / "0.jpg"),
            rng.randint(0, 255, (60, 60, 3)).astype(np.uint8))
        (lbl_dir / "0.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (target / "data.yaml").write_text(
        "nc: 1\nnames: ['a']\n", encoding="utf-8")
    return target


def test_row_shows_name_layout_and_splits(tmp_path: Path) -> None:
    """行文案含数据集名、布局与划分列表。"""
    spec = discover_datasets(_build(tmp_path))[0][0]
    name, layout, splits = format_spec_row(spec)
    assert name == "ds"
    assert layout in ("flat", "split_inner", "split_outer")
    assert "train" in splits and "val" in splits


def test_splits_are_sorted(tmp_path: Path) -> None:
    """划分按名称排序，保证每次显示顺序一致。"""
    spec = discover_datasets(_build(tmp_path))[0][0]
    _, _, splits = format_spec_row(spec)
    assert splits == ", ".join(sorted(spec.splits))


def test_implemented_dims_excludes_e_and_f() -> None:
    """默认全选列表只含已实现维度，顺序固定。"""
    dims = implemented_dims()
    assert dims == ["A", "B", "C", "D", "I"]
    assert "E" not in dims and "F" not in dims


def test_implemented_dims_matches_dimension_info() -> None:
    """默认全选列表与 DIMENSION_INFO 的 implemented 标记一致。"""
    expected = [d for d in DIMENSION_ORDER
                if DIMENSION_INFO[d]["implemented"]]
    assert implemented_dims() == expected


def test_format_dim_label_marks_unimplemented() -> None:
    """未实现维度的文案带「待实现」提示，已实现的不带。"""
    assert "待实现" in format_dim_label("E")
    assert "待实现" not in format_dim_label("A")
    assert format_dim_label("A").startswith("A（")


def test_dim_chips_default_to_implemented_state(qapp) -> None:
    """已实现维度默认勾选，未实现的置灰不可勾。"""
    tab = ConfigTab(on_start=lambda: None)
    assert tab._dim_chips["A"].isChecked() is True
    assert tab._dim_chips["E"].isChecked() is False
    assert tab._dim_chips["E"].isEnabled() is False


def test_apply_dir_populates_table_and_enables_start(
        tmp_path: Path, qapp) -> None:
    """识别到数据集后填表，且维度非空时解锁开始按钮。"""
    _build(tmp_path)
    tab = ConfigTab(on_start=lambda: None)
    tab._apply_dir(tmp_path)
    assert tab._table.rowCount() == 1
    assert tab._start_btn.isEnabled() is True


def test_apply_dir_with_no_dims_keeps_start_disabled(
        tmp_path: Path, qapp) -> None:
    """取消勾选全部维度后，即使有数据集也不能开始。"""
    _build(tmp_path)
    tab = ConfigTab(on_start=lambda: None)
    tab._apply_dir(tmp_path)
    for chip in tab._dim_chips.values():
        chip.setChecked(False)
    tab._update_start_state()
    assert tab._start_btn.isEnabled() is False
    assert tab._dim_hint.text() == "请至少勾选一个检测维度"


def test_enabled_dims_reflects_chip_selection(qapp) -> None:
    """enabled_dims 只返回勾选中的维度，顺序固定。"""
    tab = ConfigTab(on_start=lambda: None)
    tab._dim_chips["A"].setChecked(False)
    assert tab.enabled_dims() == ["B", "C", "D", "I"]


def test_selected_specs_only_returns_selected_rows(
        tmp_path: Path, qapp) -> None:
    """取消勾选表格行后，selected_specs 不再返回它。"""
    _build(tmp_path)
    tab = ConfigTab(on_start=lambda: None)
    tab._apply_dir(tmp_path)
    tab._table.clearSelection()
    assert tab.selected_specs() == []


def test_workers_returns_none_on_invalid_value(qapp) -> None:
    """线程数栏位非数字时返回 None，交给底层自动计算。"""
    tab = ConfigTab(on_start=lambda: None)
    tab._workers_field.setText("abc")
    assert tab.workers() is None


def test_cache_dir_none_when_blank(qapp) -> None:
    """缓存目录留空返回 None。"""
    tab = ConfigTab(on_start=lambda: None)
    assert tab.cache_dir() is None
```

- [ ] **Step 2: 运行测试，确认因 ui/config_tab.py 还是 Flet 实现而失败**

Run: `.venv/bin/python -m pytest tests/test_config_tab.py -v`
Expected: FAIL（`ModuleNotFoundError: No module named 'flet'` 或
`ConfigTab.__init__() got an unexpected keyword argument 'page'`
之类的错误，取决于失败发生的阶段）。

- [ ] **Step 3: 改写 ui/config_tab.py**

把 `ui/config_tab.py` 整个替换为：

```python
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
        for dim in DIMENSION_ORDER:
            chip = QtWidgets.QPushButton(format_dim_label(dim))
            chip.setCheckable(True)
            chip.setChecked(DIMENSION_INFO[dim]["implemented"])
            chip.setEnabled(DIMENSION_INFO[dim]["implemented"])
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
        self._start_btn = QtWidgets.QPushButton("开始检测")
        self._start_btn.setEnabled(False)
        self._start_btn.clicked.connect(self._on_start_click)

        self.content = self._build()

    def _build(self) -> QtWidgets.QWidget:
        """搭建本页控件树：目录、维度、数据集列表、算力四张卡片。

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
        resource_layout.addWidget(self._start_btn)

        root = QtWidgets.QWidget()
        root_layout = QtWidgets.QVBoxLayout(root)
        for group in (dir_group, dims_group, table_group,
                      resource_group):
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
        """取用户设置的线程数。

        Returns:
            线程数；取值非法时返回 None 表示交给底层自动计算。
        """
        try:
            value = int(self._workers_field.text())
        except ValueError:
            return None
        return value if value > 0 else None

    def cache_dir(self) -> Optional[Path]:
        """取缓存目录。

        Returns:
            缓存目录路径；未填写时返回 None。
        """
        text = self._cache_field.text().strip()
        return Path(text) if text else None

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
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `.venv/bin/python -m pytest tests/test_config_tab.py -v`
Expected: 全部 PASS。

- [ ] **Step 5: Commit**

```bash
git add ui/config_tab.py tests/test_config_tab.py
git commit -m "feat: 页①扫描配置改写为 PySide6 控件"
```

---

### Task 4: 页② ResultTab 重写

**Files:**
- Modify: `ui/result_tab.py`
- Modify: `tests/test_result_tab.py`

**Interfaces:**
- Consumes: `qapp` fixture（Task 2）；`render_boxes`
  （`ui/preview.py`，不变）；`ScanResult` / `QualityReport`
  （`core/scanner.py` / `core/scoring.py`，不变）。
- Produces:
  - 纯函数 `collect_finding_rows(report, result) ->
    List[Dict[str, str]]`、`filter_rows(rows, dim, level) ->
    List[Dict[str, str]]`（签名不变）。
  - `ResultTab()`（无参数）：
    - `.content: QtWidgets.QWidget`
    - `.clear() -> None`
    - `.add_report(name: str, report: QualityReport, result:
      ScanResult) -> None`

- [ ] **Step 1: 改写测试文件**

把 `tests/test_result_tab.py` 整个替换为：

```python
# -*- coding: utf-8 -*-
"""页② 的控件树测试：ResultTab 在收到报告后的状态变化（PySide6 版）。

PySide6 控件需要一个存活的 QApplication 才能构造，qapp fixture
（tests/conftest.py）用 QT_QPA_PLATFORM=offscreen 提供无头环境。
问题清单的收集/筛选纯函数测试见 tests/test_result_rows.py，不重复。

熔断标签的可见性用 isHidden() 而非 isVisible() 断言：isVisible()
要求整条父级链都已 show()，无头单测里顶层窗口从未显示会恒为
False；isHidden() 只反映控件自身被显式 setVisible() 过的状态，不受
未显示父级的影响，因此才是这里该测的语义。

运行方式：
    python3 -m pytest tests/test_result_tab.py -v
"""
import pandas as pd

from core.scoring import QualityReport
from core.verdict import LEVEL_FATAL, CheckResult, DimensionResult, \
    Finding
from ui.result_tab import ResultTab


class _Result:
    """最小 ScanResult 替身，只提供 images_df / boxes_df。"""

    def __init__(self, images: pd.DataFrame) -> None:
        self.images_df = images
        self.boxes_df = pd.DataFrame()


def _report(fused: bool = False) -> QualityReport:
    """构造一份含一条 finding 的报告。

    Args:
        fused: 是否触发熔断。

    Returns:
        QualityReport 实例。
    """
    dims = [DimensionResult("B", [CheckResult(
        "坐标越界", LEVEL_FATAL, "1 处",
        [Finding(item="坐标越界", level=LEVEL_FATAL,
                detail="x=1.3", line_no=2, img_id=0)])])]
    reasons = ["坐标越界"] if fused else []
    return QualityReport("ds", dims, 40.0, 40, fused,
                         "fail" if fused else "pass", reasons)


def _images() -> pd.DataFrame:
    """构造一行 images_df。

    Returns:
        images_df。
    """
    return pd.DataFrame([{"img_id": 0, "img_path": "/abs/a.jpg"}])


def test_add_report_populates_dropdown_and_score(qapp) -> None:
    """加入报告后，数据集下拉与总分文案立即刷新。"""
    tab = ResultTab()
    tab.add_report("ds", _report(), _Result(_images()))
    assert tab._ds_dropdown.currentText() == "ds"
    assert "40" in tab._score_text.text()
    assert tab._table.rowCount() == 1


def test_add_report_shows_fuse_badge_when_fused(qapp) -> None:
    """熔断时红色标签可见，未熔断时隐藏。"""
    tab = ResultTab()
    tab.add_report("ds", _report(fused=True), _Result(_images()))
    assert tab._fuse_text.isHidden() is False
    assert "坐标越界" in tab._fuse_text.text()


def test_add_report_without_fuse_hides_badge(qapp) -> None:
    """未熔断时红色标签不可见。"""
    tab = ResultTab()
    tab.add_report("ds", _report(fused=False), _Result(_images()))
    assert tab._fuse_text.isHidden() is True


def test_clear_resets_dropdown_and_table(qapp) -> None:
    """clear 后下拉与表格都清空。"""
    tab = ResultTab()
    tab.add_report("ds", _report(), _Result(_images()))
    tab.clear()
    assert tab._ds_dropdown.count() == 0
    assert tab._table.rowCount() == 0


def test_render_marks_unlocatable_finding(qapp) -> None:
    """img_id 为负的问题不针对具体图片，预览提示对应文案。"""
    tab = ResultTab()
    tab.add_report("ds", _report(), _Result(_images()))
    tab._render({"img_id": "-1", "line_no": "0"})
    assert tab._preview_hint.text() == "该问题不针对具体图片"
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `.venv/bin/python -m pytest tests/test_result_tab.py -v`
Expected: FAIL（`ui/result_tab.py` 仍是 Flet 实现，导入或构造阶段
报错）。

- [ ] **Step 3: 改写 ui/result_tab.py**

把 `ui/result_tab.py` 整个替换为：

```python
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
"""
import io
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets

from core.scanner import ScanResult
from core.scoring import QualityReport
from ui.preview import render_boxes

logger = logging.getLogger(__name__)

ALL = "全部"

_LEVEL_MARK = {"fatal": "严重", "warn": "告警",
              "pass": "通过", "na": "不适用"}

_CANVAS_W = 420
_CANVAS_H = 420
_DIM_FILTER_VALUES = [ALL, "A", "B", "C", "D", "I"]
_LEVEL_FILTER_VALUES = [ALL, "fatal", "warn", "pass", "na"]


def collect_finding_rows(report: QualityReport, result: ScanResult
                         ) -> List[Dict[str, str]]:
    """把报告里的全部 finding 摊平成问题清单的行。

    「文件」列的取值：finding.file 非空则直接用，否则按 img_id 从
    images_df 反查 img_path——框级问题拿不到路径列，只有 img_id。
    img_id 为 -1 表示该问题不指向具体图片，此时文件列留空。

    Args:
        report: 质检报告。
        result: 扫描结果，用于按 img_id 反查图片路径。

    Returns:
        行字典列表，键为 level / dim / item / file / line_no /
        detail / img_id。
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
                rows.append({
                    "level": finding.level,
                    "dim": dim.dimension,
                    "item": finding.item,
                    "file": path,
                    "line_no": str(finding.line_no),
                    "detail": finding.detail,
                    "img_id": str(finding.img_id),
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
        self._rows: List[Dict[str, str]] = []
        self._filtered_rows: List[Dict[str, str]] = []

        self._ds_dropdown = QtWidgets.QComboBox()
        self._ds_dropdown.currentTextChanged.connect(
            self._on_ds_change)
        self._score_text = QtWidgets.QLabel("尚未检测")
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

        self._table = QtWidgets.QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(
            ["级别", "维度", "检查项", "文件", "行", "详情"])
        self._table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows)
        self._table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.cellDoubleClicked.connect(
            self._on_table_double_clicked)

        self._preview_image = QtWidgets.QLabel()
        self._preview_image.setFixedSize(_CANVAS_W, _CANVAS_H)
        self._preview_image.setAlignment(QtCore.Qt.AlignCenter)
        self._preview_image.setStyleSheet(
            "border: 1px solid #e0e0e0;")
        self._preview_hint = QtWidgets.QLabel(
            "双击左侧问题行查看画框预览")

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
        filter_row.addWidget(self._dim_filter)
        filter_row.addWidget(self._level_filter)
        filter_row.addStretch(1)
        findings_layout.addLayout(filter_row)
        findings_layout.addWidget(self._table)

        preview = QtWidgets.QGroupBox("画框预览")
        preview_layout = QtWidgets.QVBoxLayout(preview)
        preview_layout.addWidget(self._preview_image)
        preview_layout.addWidget(self._preview_hint)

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
        self._rows = collect_finding_rows(report, result)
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
            bar = QtWidgets.QProgressBar()
            bar.setFixedWidth(100)
            bar.setRange(0, 100)
            bar.setValue(0 if value is None else int(value * 100))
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
        self._table.setRowCount(len(self._filtered_rows))
        for row_idx, row in enumerate(self._filtered_rows):
            values = (_LEVEL_MARK.get(row["level"], row["level"]),
                     row["dim"], row["item"], row["file"],
                     row["line_no"], row["detail"])
            for col_idx, text in enumerate(values):
                self._table.setItem(
                    row_idx, col_idx, QtWidgets.QTableWidgetItem(text))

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
            return

        _report, result = self._reports[self._ds_dropdown.currentText()]
        images = result.images_df
        match = images[images["img_id"] == img_id]
        if match.empty:
            self._preview_hint.setText("找不到对应图片记录")
            return
        img_path = Path(str(match.iloc[0]["img_path"]))
        boxes = result.boxes_df
        subset = (boxes[boxes["img_id"] == img_id]
                 if not boxes.empty else boxes)
        try:
            image = render_boxes(img_path, subset,
                                 int(row["line_no"]),
                                 _CANVAS_W, _CANVAS_H)
        except OSError as exc:
            logger.warning("预览失败 %s：%s", img_path, exc)
            self._preview_image.clear()
            self._preview_hint.setText(
                f"无法打开图片：{img_path.name}")
            return

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        pixmap = QtGui.QPixmap()
        pixmap.loadFromData(buf.getvalue(), "PNG")
        self._preview_image.setPixmap(pixmap)
        self._preview_hint.setText(img_path.name)
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `.venv/bin/python -m pytest tests/test_result_tab.py -v`
Expected: 全部 PASS。

- [ ] **Step 5: Commit**

```bash
git add ui/result_tab.py tests/test_result_tab.py
git commit -m "feat: 页②质检结果改写为 PySide6 控件"
```

---

### Task 5: 页③ CleanTab 重写

**Files:**
- Modify: `ui/clean_tab.py`
- Modify: `tests/test_clean_tab.py`

**Interfaces:**
- Consumes: `qapp` fixture（Task 2）；`CHIP_STYLE`（Task 3 产出的
  `ui/config_tab.py` 模块级常量）；`CLEAN_RULES`
  （`core/cleaning/rules.py`，不变）；`CleanPlan`
  （`core/cleaning/plan.py`，不变）。
- Produces:
  - 纯函数 `default_rule_states() -> Dict[str, bool]`、
    `format_summary(summary: Dict[str, int]) -> str`（签名不变）。
  - `CleanTab(on_preview: Callable[[], None], on_apply:
    Callable[[], None])`：
    - `.content: QtWidgets.QWidget`
    - `.set_dataset(name: str, result: ScanResult, report:
      QualityReport) -> None`
    - `.scan_result() -> Optional[ScanResult]`
    - `.before_report() -> Optional[QualityReport]`
    - `.plan() -> Optional[CleanPlan]`
    - `.enabled_rules() -> List[str]`
    - `.out_dir() -> Path`
    - `.use_copy() -> bool`
    - `.show_plan(plan, summary, by_rule) -> None`
    - `.show_done(stats, after) -> None`
    - `.set_busy(busy: bool) -> None`

- [ ] **Step 1: 改写测试文件**

把 `tests/test_clean_tab.py` 整个替换为：

```python
# -*- coding: utf-8 -*-
"""页③ 的测试：纯函数 + CleanTab 控件树（PySide6 版）。

PySide6 控件需要一个存活的 QApplication 才能构造，qapp fixture
（tests/conftest.py）用 QT_QPA_PLATFORM=offscreen 提供无头环境；
依赖真实用户交互的输出目录选择回调不做单测（原因同
test_config_tab.py）。

运行方式：
    python3 -m pytest tests/test_clean_tab.py -v
"""
from pathlib import Path

from core.cleaning.rules import CLEAN_RULES
from ui.clean_tab import CleanTab, default_rule_states, format_summary


def test_states_cover_every_rule() -> None:
    """每条规则都有默认状态，界面不写死规则清单。"""
    states = default_rule_states()
    assert set(states) == {r.rule_id for r in CLEAN_RULES}


def test_states_follow_rule_defaults() -> None:
    """默认勾选状态取自规则表的 default_on。"""
    states = default_rule_states()
    for rule in CLEAN_RULES:
        assert states[rule.rule_id] == rule.default_on


def test_summary_mentions_every_number() -> None:
    """统计文案含全部四个数字。"""
    text = format_summary({"file_total": 50, "skipped": 3,
                           "rewritten": 7, "lines_dropped": 12})
    for value in ("50", "3", "7", "12"):
        assert value in text


def test_rule_chips_default_from_rules_table(qapp) -> None:
    """规则 Chip 默认勾选状态取自 CLEAN_RULES.default_on。"""
    tab = CleanTab(on_preview=lambda: None, on_apply=lambda: None)
    states = default_rule_states()
    for rule_id, chip in tab._rule_chips.items():
        assert chip.isChecked() == states[rule_id]


def test_selecting_rule_invalidates_existing_plan(qapp) -> None:
    """规则一变，已有预览立刻作废、执行按钮重新禁用。"""
    tab = CleanTab(on_preview=lambda: None, on_apply=lambda: None)
    tab._plan = object()
    tab._apply_btn.setEnabled(True)
    tab._invalidate_plan()
    assert tab._plan is None
    assert tab._apply_btn.isEnabled() is False


def test_enabled_rules_reflects_chip_selection(qapp) -> None:
    """enabled_rules 只返回勾选中的规则。"""
    tab = CleanTab(on_preview=lambda: None, on_apply=lambda: None)
    first_rule = CLEAN_RULES[0].rule_id
    tab._rule_chips[first_rule].setChecked(False)
    assert first_rule not in tab.enabled_rules()


def test_out_dir_strips_whitespace(qapp) -> None:
    """输出目录去除首尾空白。"""
    tab = CleanTab(on_preview=lambda: None, on_apply=lambda: None)
    tab._out_field.setText("  /tmp/out  ")
    assert tab.out_dir() == Path("/tmp/out")
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `.venv/bin/python -m pytest tests/test_clean_tab.py -v`
Expected: FAIL（`ui/clean_tab.py` 仍是 Flet 实现）。

- [ ] **Step 3: 改写 ui/clean_tab.py**

把 `ui/clean_tab.py` 整个替换为：

```python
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
            f"报告见 {self.out_dir()}")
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
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `.venv/bin/python -m pytest tests/test_clean_tab.py -v`
Expected: 全部 PASS。

- [ ] **Step 5: Commit**

```bash
git add ui/clean_tab.py tests/test_clean_tab.py
git commit -m "feat: 页③清洗改写为 PySide6 控件"
```

---

### Task 6: 主窗口 MainWindow 与入口重写

**Files:**
- Modify: `ui/app.py`
- Modify: `main.py`
- Modify: `tests/test_app.py`

**Interfaces:**
- Consumes: `ConfigTab`（Task 3）、`ResultTab`（Task 4）、
  `CleanTab`（Task 5）；`ui/worker.py` 的 `EV_*` 常量、`start`、
  `run_scan`/`run_plan`/`run_clean`（不变）。
- Produces: `MainWindow`（`QtWidgets.QWidget` 子类，无参构造）；
  `main.py: main() -> int`。

- [ ] **Step 1: 追加测试到 tests/test_app.py**

在 `tests/test_app.py` 文件末尾追加（保留文件开头已有的
`test_emit_puts_timestamped_log_event`，不要删除）：

```python


def test_main_window_builds_three_tabs(qapp) -> None:
    """主窗口装配三个标签页，且轮询定时器已启动。"""
    from ui.app import MainWindow

    window = MainWindow()
    assert window._tabs.count() == 3
    assert window._poll_timer.isActive() is True
```

- [ ] **Step 2: 运行测试，确认新测试失败**

Run: `.venv/bin/python -m pytest tests/test_app.py -v`
Expected: `test_emit_puts_timestamped_log_event` PASS（`ui/app.py`
里的 `_QueueLogHandler` 还没改动），
`test_main_window_builds_three_tabs` FAIL（`ui/app.py` 仍是 Flet
实现，没有 `MainWindow` 类）。

- [ ] **Step 3: 改写 ui/app.py**

把 `ui/app.py` 整个替换为：

```python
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
from typing import List, Optional, Tuple

from PySide6 import QtCore, QtWidgets

from ui import worker
from ui.clean_tab import CleanTab
from ui.config_tab import ConfigTab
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
        self._scan_total = 0
        self._scan_done = 0

        self._config_tab = ConfigTab(on_start=self._start_scan)
        self._result_tab = ResultTab()
        self._clean_tab = CleanTab(on_preview=self._start_plan,
                                   on_apply=self._start_clean)

        self._tabs = QtWidgets.QTabWidget()
        self._tabs.addTab(self._config_tab.content, "① 扫描配置")
        self._tabs.addTab(self._result_tab.content, "② 质检结果")
        self._tabs.addTab(self._clean_tab.content, "③ 清洗")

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

        logging.getLogger().addHandler(_QueueLogHandler(self._queue))
        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.timeout.connect(self._poll)
        self._poll_timer.start(_POLL_INTERVAL_MS)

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
        self._result_tab.clear()
        self._cancel.clear()
        self._task_kind = _TASK_SCAN
        self._scan_total = len(specs)
        self._scan_done = 0
        self._set_busy(True)
        worker.start(worker.run_scan, specs,
                    self._config_tab.workers(),
                    self._config_tab.cache_dir(), enabled,
                    self._queue, self._cancel)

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
        self._task_kind = None
        self._set_busy(True)
        worker.start(worker.run_plan, result,
                    self._clean_tab.out_dir(), rules, self._queue)

    def _start_clean(self) -> None:
        """启动清洗落盘。"""
        plan = self._clean_tab.plan()
        before = self._clean_tab.before_report()
        if plan is None or before is None:
            self._show_message("提示", "请先预览清洗计划")
            return
        self._task_kind = None
        self._set_busy(True)
        worker.start(worker.run_clean, plan, before,
                    self._clean_tab.use_copy(),
                    self._config_tab.workers(), self._queue)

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
            self._clean_tab.set_dataset(name, result, report)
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
        self._task_kind = None
        self._set_busy(False)
        if not was_scan:
            return
        if self._cancel.is_set():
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
```

- [ ] **Step 4: 改写 main.py**

把 `main.py` 整个替换为：

```python
# -*- coding: utf-8 -*-
"""YOLO 数据集质量检测工具 · 图形界面入口。

使用方法：
    python3 main.py

命令行用法见 cli.py。图形界面覆盖「选目录 → 看质检结论 → 定位坏样本
→ 清洗 → 看前后分数」全链路。

依赖：PySide6（见 requirements.txt），缺失时提示
    pip install -r requirements.txt
"""
import logging
import sys


def main() -> int:
    """启动图形界面。

    Returns:
        退出码：0 正常退出，2 缺少 PySide6 依赖。
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        from PySide6 import QtWidgets
        from ui.app import MainWindow
    except ImportError as exc:
        logging.error("无法加载图形界面：%s；请先执行 "
                      "pip install -r requirements.txt", exc)
        return 2
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: 运行测试，确认通过**

Run: `.venv/bin/python -m pytest tests/test_app.py -v`
Expected: 全部 PASS（含原有的
`test_emit_puts_timestamped_log_event` 与新增的
`test_main_window_builds_three_tabs`）。

- [ ] **Step 6: Commit**

```bash
git add ui/app.py main.py tests/test_app.py
git commit -m "feat: 主窗口与入口改写为 PySide6"
```

---

### Task 7: 全量校验与视觉核查

**Files:**
- 不新增/修改源文件，只运行校验命令与生成临时截图（截图存
  scratchpad，不提交仓库）。

**Interfaces:**
- Consumes: Task 1~6 的全部产出。

- [ ] **Step 1: 运行全量测试套件**

Run: `.venv/bin/python -m pytest -v`
Expected: 全部 PASS，无 ERROR。

- [ ] **Step 2: 安装并运行 pyflakes**

Run:
```bash
.venv/bin/pip install --quiet pyflakes
.venv/bin/python -m pyflakes ui/ main.py tests/ config/ core/
```
Expected: 零输出（零 findings）。若有遗留未使用的 import（例如
`ui/app.py` 里不再需要的类型），按报错逐条清理。

- [ ] **Step 3: 无头截图视觉核查**

Run（`SCRATCH` 替换为实际的 scratchpad 目录路径）：
```bash
SCRATCH=/tmp/scratch
QT_QPA_PLATFORM=offscreen .venv/bin/python -c "
from PySide6 import QtWidgets
from ui.app import MainWindow

app = QtWidgets.QApplication([])
window = MainWindow()
window.show()
app.processEvents()
for idx, page in enumerate(('page1', 'page2', 'page3')):
    window._tabs.setCurrentIndex(idx)
    app.processEvents()
    window.grab().save(f'$SCRATCH/pyside6_{page}.png')
print('screenshots saved')
"
```
Expected: 输出 `screenshots saved`，`$SCRATCH` 下生成
`pyside6_page1.png`、`pyside6_page2.png`、`pyside6_page3.png` 三个
非空文件。

- [ ] **Step 4: 查看截图，核对是否符合设计文档描述**

用 Read 工具查看上一步生成的三张 PNG，核对：
- 页①：数据集目录卡、检测维度 chip 网格、数据集表格、算力卡是否
  都在，chip 未实现维度（E/F）是否置灰。
- 页②：总览行（下拉+总分文字）、维度进度条行、左右分栏（问题清单
  表+画框预览区）是否都在。
- 页③：清洗规则 chip 网格、输出设置行（含预览/执行按钮）、清洗
  计划预览卡是否都在。

若布局与设计文档第四节描述不符，回到对应 Task 修正后重新执行本
Task。

- [ ] **Step 5: 确认历史 Flet 相关文件不再被引用**

Run: `grep -rn "import flet\|from flet" ui/ main.py tests/`
Expected: 无输出（`ui/` 与 `main.py`、`tests/` 都不再引用 flet）。

本任务不产生新的可提交文件，无需 commit；若 Step 2 因清理未用
import 而修改了 Task 3~6 已提交的文件，把改动追加提交：

```bash
git add -u
git commit -m "chore: 清理 pyflakes 发现的未用引用"
```
（若 `git status` 无改动则跳过本次提交。）
