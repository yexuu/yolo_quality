# tkinter → Flet GUI 迁移 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 `ui/` 下的 tkinter 展示层整体替换成 Flet 0.86.5，三页重新设计为仪表盘风格，`worker.py`/`preview.py`/`core/*` 不变。

**Architecture:** 三个 Tab 类（`ConfigTab` / `ResultTab` / `CleanTab`）各自持有自己的 Flet 控件树并暴露与现在同名的公开方法；`App` 类装配三页 + 底部状态栏，用 `page.run_task` 起一个 asyncio 协程轮询 `worker.py` 的 `queue.Queue`，事件分发逻辑与现在的 tkinter 版一一对应。每个类的交互方法都拆成「纯状态变更（可脱离 Page 直接调用、可测）」+「事件处理器包装（调纯方法后调 `page.update()`、不测）」两层。

**Tech Stack:** Python 3.12（项目要求 3.9+）、Flet 0.86.5（`pip install flet==0.86.5` 已验证可装）、pandas / PIL（`preview.py` 用，不变）。

**Spec:** `docs/superpowers/specs/2026-08-27-gui-flet-design.md`

## Global Constraints

- Flet 版本精确锁定 `flet==0.86.5`（spec 第四节）；本计划里的全部 Flet API 调用已在该版本上逐一实测验证（见下方"已验证的 API 速查"），不是凭记忆编造。
- 运行形态为桌面原生窗口：`ft.run(App, view=ft.AppView.FLET_APP)`；用户仍以 `python3 main.py` 启动，不做 `flet build` 打包（spec 第一节 1.2）。
- `ui/worker.py`、`ui/preview.py`、`core/*` 不改动（spec 第一节 1.2）。
- `ui/` 只允许导入 `core/` 与 `config/`，不得导入 `cli.py`（spec 延续既有分层约束）。
- Python 3.9+ 语法、所有函数带 type hints 与 Google 风格 docstring、禁止裸 except、日志用 `logging` 不用 `print`（CLAUDE.md 强制规范）。
- 单行不超过 80 字符，4 空格缩进，snake_case / PascalCase 命名（CLAUDE.md PEP8 要求）。

## 已验证的 API 速查（本计划代码的依据，非假设）

在 `/tmp/flet_probe_venv`（`pip install flet==0.86.5`）里逐一构造过下列控件树并成功运行，包括用 `ft.run(main, export_asgi_app=True)` 构造出一个真实 ASGI app（无需 `DISPLAY`）：

- 入口：`ft.app` 已废弃，用 `ft.run(main_or_class, view=ft.AppView.FLET_APP)`；`main` 可以是普通类（`ft.run(App, ...)` 等价于 `App(page)`）。
- 按钮：`ElevatedButton` 已废弃，用 `ft.Button(content=ft.Text(...), on_click=...)`（无 `text=` 参数）。
- 页容器：`ft.Tabs(length=N, content=ft.Column([ft.TabBar(tabs=[ft.Tab(label=...)]), ft.TabBarView(controls=[...])]))`。
- `ft.Image(src=...)` 的 `src` 直接接受 `bytes`（PNG 二进制），**不需要**手动 base64 编码。
- `ft.FilePicker.get_directory_path(dialog_title=...)` 是 `async` 方法，直接 `await` 拿路径，不是旧版的 `on_result` 回调；调用前 `FilePicker` 必须先 `page.overlay.append(picker)`。
- `ft.Chip(selected=..., on_select=handler)`：框架在调用 `on_select` **之前**已经把 `selected` 翻转好，handler 里直接读 `e.control.selected` 即为新状态。
- `ft.DataRow(cells=[...], selected=bool, on_select_change=handler)`：必须传 `on_select_change`（哪怕是空函数）该行才可选中；同理框架先翻转 `selected` 再回调。
- `ft.GestureDetector(content=..., on_double_tap=handler)` 可包一个 `DataCell` 的内容来做"双击某行"。
- 控件在**没有挂到实际运行的 Page**时可以正常构造、正常读写属性；但调用任何控件（含 `page`）的 `.update()` 会抛 `RuntimeError: Control must be added to the page first`。`ft.Page()` 本身无法脱离真实 Session 直接构造（`__init__` 首个必填参数是 `sess: InitVar[Session]`）——这决定了本计划的测试边界：能测"控件树建对了没有、属性对不对"，不能测"整页真的能跑起来"。
- 对话框：`page.show_dialog(ft.AlertDialog(...))` / `page.pop_dialog()`，不是旧版的 `page.open()/close()`。
- 进度条：`ft.ProgressBar(value=0.5)` 是确定模式，`value=None` 是不确定模式（滚动动画）。
- `page.run_task(coro_fn)` 把一个协程函数排进当前 Page 的事件循环，用来做轮询。
- `page.window.width` / `page.window.height` 设置窗口尺寸；`page.title` 设置标题；`page.add(*controls)` 添加根控件；`page.overlay`（属性，list-like）挂 `FilePicker` 等不可见服务控件。
- 颜色：`ft.Colors.RED` / `GREEN` / `AMBER` / `GREY_400` / `RED_400` 等命名颜色可用。
- `ft.TextField(keyboard_type=ft.KeyboardType.NUMBER)`、`ft.Dropdown(options=[ft.dropdown.Option(...)], value=...)`、`ft.Card(content=...)`、`ft.Container(padding=8, bgcolor=..., border_radius=...)`（`padding` 传 `int` 即四边等距）均按预期工作。

## 现状说明（本计划的起点）

工作区里 `config/defaults.py`（新增 `DIMENSION_INFO`/`DIMENSION_ORDER`）、`core/pipeline.py`（`run_all_dimensions`/`inspect_one` 新增 `enabled` 参数）、`ui/worker.py`（`run_scan` 透传 `enabled`、`EV_LOG` 加时间戳）目前是**未提交的改动**（上一轮会话遗留，372 项测试全过）。这些改动与 UI 框架无关，Flet 版直接复用，不重新实现。Task 2 会顺带提交 `config/defaults.py`，Task 5 会顺带提交 `core/pipeline.py` 与 `ui/worker.py`——因为这两个任务本来就要触碰依赖它们的文件，不是额外动作。

## File Structure

- Modify: `requirements.txt` — 加 `flet==0.86.5`
- Modify: `ui/config_tab.py` — 页①，改写为 `ConfigTab` 类（Flet 版）
- Modify: `ui/result_tab.py` — 页②，改写为 `ResultTab` 类（Flet 版）
- Modify: `ui/clean_tab.py` — 页③，改写为 `CleanTab` 类（Flet 版）
- Modify: `ui/app.py` — 主窗口装配，改写为 `App` 类（Flet 版）
- Modify: `main.py` — 入口改为 `ft.run(App, ...)`
- Modify: `tests/test_config_tab.py` — 保留现有纯函数测试，新增 `ConfigTab` 控件树测试
- Modify: `tests/test_clean_tab.py` — 保留现有纯函数测试，新增 `CleanTab` 控件树测试
- Create: `tests/test_result_tab.py` — `ResultTab` 控件树测试（`tests/test_result_rows.py` 的纯函数测试不变，不合并）
- Create: `tests/test_app.py` — `_QueueLogHandler` 测试（`App` 本身因需要真实 Page/Session 不可脱离图形环境测试，同 tkinter 版的既有边界）
- 不改动：`ui/worker.py`（仅随 Task 5 提交现有改动）、`ui/preview.py`、`core/*`

---

### Task 1: 安装 Flet 依赖

**Files:**
- Modify: `requirements.txt`

**Interfaces:**
- Produces: `flet` 包在项目虚拟环境里可 `import`，版本 `0.86.5`，供 Task 2~5 使用。

依赖变更没有代码逻辑可测，用安装校验代替 TDD 的红绿循环。

- [ ] **Step 1: 加依赖声明**

在 `requirements.txt` 末尾加一行：

```
flet==0.86.5
```

- [ ] **Step 2: 安装并校验版本**

Run: `pip install -r requirements.txt`
Run: `python3 -c "import flet; assert flet.__version__ == '0.86.5', flet.__version__; print('flet OK')"`
Expected: 打印 `flet OK`，无报错。

- [ ] **Step 3: Commit**

```bash
git add requirements.txt
git commit -m "chore: 新增 flet 依赖，用于替换 tkinter GUI"
```

---

### Task 2: 页① `ConfigTab` 改写为 Flet

**Files:**
- Modify: `ui/config_tab.py`
- Modify: `config/defaults.py`（提交现有未提交改动，Task 依赖其 `DIMENSION_INFO`/`DIMENSION_ORDER`）
- Modify: `tests/test_config_tab.py`
- Modify: `tests/test_defaults.py`（提交现有未提交改动）

**Interfaces:**
- Consumes: `config.defaults.DIMENSION_INFO: Dict[str, Dict[str, Any]]`、`DIMENSION_ORDER: Tuple[str, ...]`（已存在，未提交）；`core.discovery.discover_datasets(target: Path) -> Tuple[List[DatasetSpec], List[Path]]`；`core.pool.calc_workers() -> int`。
- Produces（供 Task 5 `App` 使用）：
  - `ConfigTab(page: Optional[ft.Page], on_start: Callable[[], None])`
  - `tab.content: ft.Control`（装进 `TabBarView`）
  - `tab.selected_specs() -> List[DatasetSpec]`
  - `tab.enabled_dims() -> List[str]`
  - `tab.workers() -> Optional[int]`
  - `tab.cache_dir() -> Optional[Path]`
  - `tab.set_busy(busy: bool) -> None`

- [ ] **Step 1: 写控件树测试**

`tests/test_config_tab.py` 顶部现有的纯函数测试（`format_spec_row` / `implemented_dims` / `format_dim_label`）与 `_build` 数据集构造 helper 保留不动，只更新文件顶部 docstring 并追加以下内容：

```python
"""页① 的测试：纯函数 + ConfigTab 控件树。

Flet 控件树不需要 X display 就能构造和读属性，因此这里除了原有的
纯函数测试外，也直接实例化 ConfigTab（page=None）断言控件状态；
只有依赖真实 Page 的异步选目录回调（_on_pick_dir_click 等）不测，
因为构造真实 ft.Page 需要一个真实 Session，本环境没有可用的图形/
连接环境。

运行方式：
    python3 -m pytest tests/test_config_tab.py -v
"""
```

在文件末尾追加（保留原有 import，新增下列 import 与测试函数）：

```python
from ui.config_tab import ConfigTab


def test_dim_chips_default_to_implemented_state() -> None:
    """已实现维度默认勾选，未实现的置灰不可勾。"""
    tab = ConfigTab(page=None, on_start=lambda: None)
    assert tab._dim_chips["A"].selected is True
    assert tab._dim_chips["E"].selected is False
    assert tab._dim_chips["E"].disabled is True


def test_apply_dir_populates_table_and_enables_start(
        tmp_path: Path) -> None:
    """识别到数据集后填表，且维度非空时解锁开始按钮。"""
    _build(tmp_path)
    tab = ConfigTab(page=None, on_start=lambda: None)
    tab._apply_dir(tmp_path)
    assert len(tab._table.rows) == 1
    assert tab._start_btn.disabled is False


def test_apply_dir_with_no_dims_keeps_start_disabled(
        tmp_path: Path) -> None:
    """取消勾选全部维度后，即使有数据集也不能开始。"""
    _build(tmp_path)
    tab = ConfigTab(page=None, on_start=lambda: None)
    tab._apply_dir(tmp_path)
    for chip in tab._dim_chips.values():
        chip.selected = False
    tab._update_start_state()
    assert tab._start_btn.disabled is True
    assert tab._dim_hint.value == "请至少勾选一个检测维度"


def test_enabled_dims_reflects_chip_selection() -> None:
    """enabled_dims 只返回勾选中的维度，顺序固定。"""
    tab = ConfigTab(page=None, on_start=lambda: None)
    tab._dim_chips["A"].selected = False
    assert tab.enabled_dims() == ["B", "C", "D", "I"]


def test_selected_specs_only_returns_selected_rows(
        tmp_path: Path) -> None:
    """取消勾选表格行后，selected_specs 不再返回它。"""
    _build(tmp_path)
    tab = ConfigTab(page=None, on_start=lambda: None)
    tab._apply_dir(tmp_path)
    tab._table.rows[0].selected = False
    assert tab.selected_specs() == []


def test_workers_returns_none_on_invalid_value() -> None:
    """线程数栏位非数字时返回 None，交给底层自动计算。"""
    tab = ConfigTab(page=None, on_start=lambda: None)
    tab._workers_field.value = "abc"
    assert tab.workers() is None


def test_cache_dir_none_when_blank() -> None:
    """缓存目录留空返回 None。"""
    tab = ConfigTab(page=None, on_start=lambda: None)
    assert tab.cache_dir() is None
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python3 -m pytest tests/test_config_tab.py -v`
Expected: `ImportError: cannot import name 'ConfigTab'`（`ui/config_tab.py` 还是 tkinter 版）。

- [ ] **Step 3: 改写 `ui/config_tab.py`**

```python
# -*- coding: utf-8 -*-
"""页① 扫描配置：选目录、确认识别结果、设置算力（Flet 版）。

使用方法：
    from ui.config_tab import ConfigTab
    tab = ConfigTab(page, on_start=start_callback)

设计说明：选目录后立即在主线程调 discover_datasets——它只看目录名
与是否含图片文件，是毫秒级操作，放后台反而让交互变迟钝。无法识别
的目录列入「已跳过」并注明原因，不静默丢弃。

FilePicker.get_directory_path 是协程方法，必须先把 FilePicker 挂
到 page.overlay 上才能拿到 self.page；因此把「弹目录框」（不可脱离
真实 Page 测试）与「用选中路径刷新控件」（_apply_dir，纯状态变更，
可测）拆开，事件处理器只做等待与转发。
"""
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import flet as ft

from config.defaults import DIMENSION_INFO, DIMENSION_ORDER
from core.discovery import DatasetSpec, discover_datasets
from core.pool import calc_workers

logger = logging.getLogger(__name__)

_SKIPPED_COLOR = ft.Colors.GREY_400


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

    def __init__(self, page: Optional[ft.Page],
                 on_start: Callable[[], None]) -> None:
        """构造配置页。

        Args:
            page: 所属 Page，用于挂 FilePicker 与推送更新；测试里
                传 None，此时不会挂 FilePicker，异步选目录不可用。
            on_start: 点「开始检测」时的回调。
        """
        self._page = page
        self._on_start = on_start
        self._specs: List[DatasetSpec] = []
        self._row_specs: List[Optional[DatasetSpec]] = []

        self._dir_field = ft.TextField(label="数据集目录",
                                       read_only=True, expand=True)
        self._dir_picker = ft.FilePicker()
        self._hint = ft.Text("请选择数据集目录")

        self._dim_chips: Dict[str, ft.Chip] = {
            dim: ft.Chip(
                label=ft.Text(format_dim_label(dim)),
                selected=DIMENSION_INFO[dim]["implemented"],
                disabled=not DIMENSION_INFO[dim]["implemented"],
                on_select=self._on_dim_select)
            for dim in DIMENSION_ORDER
        }
        self._dim_hint = ft.Text("", color=ft.Colors.RED_400)

        self._table = ft.DataTable(columns=[
            ft.DataColumn(label=ft.Text("数据集")),
            ft.DataColumn(label=ft.Text("布局")),
            ft.DataColumn(label=ft.Text("划分")),
        ], rows=[])

        self._workers_field = ft.TextField(
            label="线程数", value=str(calc_workers()),
            keyboard_type=ft.KeyboardType.NUMBER, width=100)
        self._cache_field = ft.TextField(label="缓存目录(可选)",
                                         expand=True)
        self._cache_picker = ft.FilePicker()
        self._start_btn = ft.Button(content=ft.Text("开始检测"),
                                    on_click=self._on_start_click,
                                    disabled=True)

        if self._page is not None:
            self._page.overlay.extend(
                [self._dir_picker, self._cache_picker])

        self.content = self._build()

    def _build(self) -> ft.Control:
        """搭建本页控件树：目录、维度、数据集列表、算力四张卡片。

        Returns:
            装进 TabBarView 的根控件。
        """
        dims_rows = [
            ft.Row([self._dim_chips[dim],
                   ft.Text(DIMENSION_INFO[dim]["desc"],
                          color=ft.Colors.GREY_400, expand=True)])
            for dim in DIMENSION_ORDER
        ]
        return ft.Column([
            ft.Card(content=ft.Container(padding=10, content=ft.Column([
                ft.Text("数据集目录", weight=ft.FontWeight.BOLD),
                ft.Row([self._dir_field,
                       ft.Button(content=ft.Text("浏览"),
                                on_click=self._on_pick_dir_click)]),
                self._hint,
            ]))),
            ft.Card(content=ft.Container(padding=10, content=ft.Column(
                [ft.Text("检测维度", weight=ft.FontWeight.BOLD)]
                + dims_rows + [self._dim_hint]))),
            ft.Card(content=ft.Container(padding=10, content=ft.Column([
                ft.Text("识别到的数据集", weight=ft.FontWeight.BOLD),
                self._table,
            ]))),
            ft.Card(content=ft.Container(padding=10, content=ft.Row([
                self._workers_field, self._cache_field,
                ft.Button(content=ft.Text("浏览"),
                         on_click=self._on_pick_cache_click),
                self._start_btn,
            ]))),
        ], scroll=ft.ScrollMode.AUTO, expand=True)

    def _apply_dir(self, target: Path) -> None:
        """识别目标目录下的数据集并填表（纯状态变更，不依赖 Page）。

        Args:
            target: 用户选择的目录。
        """
        self._dir_field.value = str(target)
        try:
            specs, skipped = discover_datasets(target)
        except ValueError as exc:
            self._hint.value = f"目录不可用：{exc}"
            self._specs = []
            self._table.rows = []
            self._row_specs = []
            self._update_start_state()
            return

        self._specs = list(specs)
        rows: List[ft.DataRow] = []
        row_specs: List[Optional[DatasetSpec]] = []
        for spec in specs:
            name, layout, splits = format_spec_row(spec)
            rows.append(ft.DataRow(
                cells=[ft.DataCell(ft.Text(name)),
                      ft.DataCell(ft.Text(layout)),
                      ft.DataCell(ft.Text(splits))],
                selected=True, on_select_change=lambda e: None))
            row_specs.append(spec)
        for path in skipped:
            rows.append(ft.DataRow(cells=[
                ft.DataCell(ft.Text(f"(已跳过) {path.name}",
                                    color=_SKIPPED_COLOR)),
                ft.DataCell(ft.Text("", color=_SKIPPED_COLOR)),
                ft.DataCell(ft.Text("无法识别布局",
                                    color=_SKIPPED_COLOR)),
            ]))
            row_specs.append(None)
        self._table.rows = rows
        self._row_specs = row_specs
        self._hint.value = (f"发现 {len(specs)} 个数据集" if specs
                            else "未发现可识别的数据集")
        self._update_start_state()
        logger.info("识别到 %d 个数据集，跳过 %d 个目录",
                    len(specs), len(skipped))

    def _on_dim_select(self, _event: ft.ControlEvent) -> None:
        """维度勾选变化的事件处理器：更新状态并推送到客户端。

        Args:
            _event: Flet 事件对象，未使用（新状态已在 e.control 里）。
        """
        self._update_start_state()
        if self._page is not None:
            self._page.update()

    def _update_start_state(self) -> None:
        """按「有数据集 + 有勾选维度」重新计算「开始检测」可用性。"""
        has_specs = bool(self._specs)
        has_dims = bool(self.enabled_dims())
        self._dim_hint.value = ("请至少勾选一个检测维度"
                                if has_specs and not has_dims else "")
        self._start_btn.disabled = not (has_specs and has_dims)

    def selected_specs(self) -> List[DatasetSpec]:
        """取当前选中的数据集。

        Returns:
            DatasetSpec 列表；未选中任何有效行时为空列表。
        """
        return [spec for row, spec
               in zip(self._table.rows, self._row_specs)
               if spec is not None and row.selected]

    def enabled_dims(self) -> List[str]:
        """取当前勾选的检测维度编号。

        Returns:
            维度编号列表，顺序固定为 DIMENSION_ORDER。
        """
        return [dim for dim in DIMENSION_ORDER
               if self._dim_chips[dim].selected]

    def workers(self) -> Optional[int]:
        """取用户设置的线程数。

        Returns:
            线程数；取值非法时返回 None 表示交给底层自动计算。
        """
        try:
            value = int(self._workers_field.value)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def cache_dir(self) -> Optional[Path]:
        """取缓存目录。

        Returns:
            缓存目录路径；未填写时返回 None。
        """
        text = (self._cache_field.value or "").strip()
        return Path(text) if text else None

    def set_busy(self, busy: bool) -> None:
        """任务运行期间禁用「开始检测」，结束后按条件恢复。

        Args:
            busy: True 表示任务进行中。
        """
        if busy:
            self._start_btn.disabled = True
            return
        self._update_start_state()

    async def _on_pick_dir_click(self, _event: ft.ControlEvent
                                 ) -> None:
        """弹目录选择框并做数据集识别（依赖真实 Page，不做单测）。

        Args:
            _event: Flet 事件对象，未使用。
        """
        path = await self._dir_picker.get_directory_path(
            dialog_title="选择数据集或其父目录")
        if not path:
            return
        self._apply_dir(Path(path))
        if self._page is not None:
            self._page.update()

    async def _on_pick_cache_click(self, _event: ft.ControlEvent
                                   ) -> None:
        """弹目录选择框设置缓存目录（依赖真实 Page，不做单测）。

        Args:
            _event: Flet 事件对象，未使用。
        """
        path = await self._cache_picker.get_directory_path(
            dialog_title="选择缓存目录")
        if path:
            self._cache_field.value = path
            if self._page is not None:
                self._page.update()

    def _on_start_click(self, _event: ft.ControlEvent) -> None:
        """「开始检测」点击处理器：转发给外部回调。

        Args:
            _event: Flet 事件对象，未使用。
        """
        self._on_start()
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python3 -m pytest tests/test_config_tab.py -v`
Expected: 全部 PASS。

- [ ] **Step 5: Commit**

```bash
git add ui/config_tab.py config/defaults.py tests/test_config_tab.py \
    tests/test_defaults.py
git commit -m "feat: 页①扫描配置迁移到 Flet"
```

---

### Task 3: 页② `ResultTab` 改写为 Flet

**Files:**
- Modify: `ui/result_tab.py`
- Create: `tests/test_result_tab.py`

**Interfaces:**
- Consumes: `core.scanner.ScanResult`（`.images_df` / `.boxes_df`）、`core.scoring.QualityReport`（`.dimensions` / `.total_score` / `.weighted_score` / `.fused` / `.fuse_reasons`）、`core.verdict.DimensionResult.score() -> Optional[float]`、`ui.preview.render_boxes(img_path, boxes, hit_line_no, canvas_w, canvas_h) -> PIL.Image.Image`（不变）。
- Produces（供 Task 5 `App` 使用）：
  - `ResultTab(page: Optional[ft.Page])`
  - `tab.content: ft.Control`
  - `tab.clear() -> None`
  - `tab.add_report(name: str, report: QualityReport, result: ScanResult) -> None`
- 纯函数 `collect_finding_rows` / `filter_rows` / 常量 `ALL` 保持原名不变，`tests/test_result_rows.py` 不用改。

- [ ] **Step 1: 写控件树测试**

Create `tests/test_result_tab.py`：

```python
# -*- coding: utf-8 -*-
"""页② 的控件树测试：ResultTab 在收到报告后的状态变化。

Flet 控件树不需要 X display 就能构造和读属性；依赖真实 Page 的
双击预览事件处理器包装不做单测（原因同 test_config_tab.py）。
问题清单的收集/筛选纯函数测试见 tests/test_result_rows.py，不重复。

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


def test_add_report_populates_dropdown_and_score() -> None:
    """加入报告后，数据集下拉与总分文案立即刷新。"""
    tab = ResultTab(page=None)
    tab.add_report("ds", _report(), _Result(_images()))
    assert tab._ds_dropdown.value == "ds"
    assert "40" in tab._score_text.value
    assert len(tab._table.rows) == 1


def test_add_report_shows_fuse_badge_when_fused() -> None:
    """熔断时红色标签可见，未熔断时隐藏。"""
    tab = ResultTab(page=None)
    tab.add_report("ds", _report(fused=True), _Result(_images()))
    assert tab._fuse_text.visible is True
    assert "坐标越界" in tab._fuse_text.content.value


def test_add_report_without_fuse_hides_badge() -> None:
    """未熔断时红色标签不可见。"""
    tab = ResultTab(page=None)
    tab.add_report("ds", _report(fused=False), _Result(_images()))
    assert tab._fuse_text.visible is False


def test_clear_resets_dropdown_and_table() -> None:
    """clear 后下拉与表格都清空。"""
    tab = ResultTab(page=None)
    tab.add_report("ds", _report(), _Result(_images()))
    tab.clear()
    assert tab._ds_dropdown.options == []
    assert tab._table.rows == []


def test_render_marks_unlocatable_finding() -> None:
    """img_id 为负的问题不针对具体图片，预览提示对应文案。"""
    tab = ResultTab(page=None)
    tab.add_report("ds", _report(), _Result(_images()))
    tab._render({"img_id": "-1", "line_no": "0"})
    assert tab._preview_hint.value == "该问题不针对具体图片"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python3 -m pytest tests/test_result_tab.py -v`
Expected: `ImportError`（`ResultTab` 还是 tkinter 版）。

- [ ] **Step 3: 改写 `ui/result_tab.py`**

```python
# -*- coding: utf-8 -*-
"""页② 质检结果：仪表盘、问题清单与坏样本画框预览（Flet 版）。

使用方法：
    from ui.result_tab import ResultTab
    tab = ResultTab(page)
    tab.add_report("ds", report, scan_result)

设计说明：加权分与总分同时显示——熔断只改总分，不抹掉加权分。
维度指标用彩色进度条展示，分数越低越偏红、越高越偏绿。

双击问题行渲染该图时画上同图的全部框（命中的红、其余绿），render_boxes
返回的是 PIL Image，编码成 PNG 字节后直接喂给 ft.Image——Flet 的
Image.src 支持原始 bytes，不需要手动 base64。
"""
import io
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import flet as ft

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
        Flet 颜色常量。
    """
    if value is None:
        return ft.Colors.GREY_400
    if value >= 0.8:
        return ft.Colors.GREEN
    if value >= 0.5:
        return ft.Colors.AMBER
    return ft.Colors.RED


class ResultTab:
    """质检结果页。"""

    def __init__(self, page: Optional[ft.Page]) -> None:
        """构造结果页。

        Args:
            page: 所属 Page，用于推送更新；测试里传 None。
        """
        self._page = page
        self._reports: Dict[str, Tuple[QualityReport,
                                       ScanResult]] = {}
        self._rows: List[Dict[str, str]] = []
        self._filtered_rows: List[Dict[str, str]] = []

        self._ds_dropdown = ft.Dropdown(options=[],
                                        on_change=self._on_ds_change)
        self._score_text = ft.Text("尚未检测")
        self._fuse_text = ft.Container(
            content=ft.Text("", color=ft.Colors.WHITE, size=12),
            bgcolor=ft.Colors.RED_400, padding=6, border_radius=8,
            visible=False)
        self._dims_row = ft.Row(controls=[], wrap=True)

        self._dim_filter = ft.Dropdown(
            options=[ft.dropdown.Option(v)
                    for v in _DIM_FILTER_VALUES],
            value=ALL, on_change=self._on_filter_change)
        self._level_filter = ft.Dropdown(
            options=[ft.dropdown.Option(v)
                    for v in _LEVEL_FILTER_VALUES],
            value=ALL, on_change=self._on_filter_change)
        self._table = ft.DataTable(columns=[
            ft.DataColumn(label=ft.Text("级别")),
            ft.DataColumn(label=ft.Text("维度")),
            ft.DataColumn(label=ft.Text("检查项")),
            ft.DataColumn(label=ft.Text("文件")),
            ft.DataColumn(label=ft.Text("行")),
            ft.DataColumn(label=ft.Text("详情")),
        ], rows=[])

        self._preview_image = ft.Image(
            src=b"", width=_CANVAS_W, height=_CANVAS_H,
            fit=ft.BoxFit.CONTAIN)
        self._preview_hint = ft.Text("双击左侧问题行查看画框预览")

        self.content = self._build()

    def _build(self) -> ft.Control:
        """搭建本页控件树：总览、问题清单、画框预览三张卡片。

        Returns:
            装进 TabBarView 的根控件。
        """
        overview = ft.Card(content=ft.Container(
            padding=10, content=ft.Column([
                ft.Text("数据集总览", weight=ft.FontWeight.BOLD),
                ft.Row([self._ds_dropdown, self._score_text,
                       self._fuse_text]),
                self._dims_row,
            ])))
        findings = ft.Card(content=ft.Container(
            padding=10, expand=True, content=ft.Column([
                ft.Text("问题清单", weight=ft.FontWeight.BOLD),
                ft.Row([self._dim_filter, self._level_filter]),
                ft.Column([self._table], scroll=ft.ScrollMode.AUTO,
                         height=400),
            ])))
        preview = ft.Card(content=ft.Container(
            padding=10, content=ft.Column([
                ft.Text("画框预览", weight=ft.FontWeight.BOLD),
                self._preview_image, self._preview_hint,
            ])))
        return ft.Column([
            overview, ft.Row([findings, preview], expand=True),
        ], scroll=ft.ScrollMode.AUTO, expand=True)

    def clear(self) -> None:
        """清空全部已加载的报告，用于重新检测。"""
        self._reports.clear()
        self._rows = []
        self._ds_dropdown.options = []
        self._ds_dropdown.value = None
        self._score_text.value = "尚未检测"
        self._fuse_text.visible = False
        self._dims_row.controls = []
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
        self._ds_dropdown.options = [ft.dropdown.Option(n)
                                     for n in ordered]
        if not self._ds_dropdown.value:
            self._ds_dropdown.value = ordered[0]
        self._show_current()

    def _on_ds_change(self, _event: ft.ControlEvent) -> None:
        """数据集下拉变化的事件处理器。

        Args:
            _event: Flet 事件对象，未使用。
        """
        self._show_current()
        if self._page is not None:
            self._page.update()

    def _on_filter_change(self, _event: ft.ControlEvent) -> None:
        """维度/级别筛选变化的事件处理器。

        Args:
            _event: Flet 事件对象，未使用。
        """
        self._refresh_table()
        if self._page is not None:
            self._page.update()

    def _show_current(self) -> None:
        """刷新当前选中数据集的仪表盘与问题清单。"""
        name = self._ds_dropdown.value
        if name not in self._reports:
            return
        report, result = self._reports[name]
        self._score_text.value = (
            f"总分 {report.total_score}"
            f"（加权分 {report.weighted_score:.1f}）")
        if report.fused:
            self._fuse_text.content.value = (
                f"已熔断：{'；'.join(report.fuse_reasons)}")
            self._fuse_text.visible = True
        else:
            self._fuse_text.visible = False

        bars = []
        for dim in report.dimensions:
            value = dim.score()
            shown = "NA" if value is None else f"{value * 100:.0f}"
            bars.append(ft.Column([
                ft.Text(f"{dim.dimension} {shown}"),
                ft.ProgressBar(value=value, width=100,
                              color=_score_color(value)),
            ]))
        self._dims_row.controls = bars

        self._rows = collect_finding_rows(report, result)
        self._refresh_table()

    def _refresh_table(self) -> None:
        """按当前筛选条件重填问题清单。"""
        self._filtered_rows = filter_rows(
            self._rows, self._dim_filter.value or ALL,
            self._level_filter.value or ALL)
        rows = []
        for row in self._filtered_rows:
            rows.append(ft.DataRow(cells=[
                ft.DataCell(ft.GestureDetector(
                    content=ft.Text(_LEVEL_MARK.get(
                        row["level"], row["level"])),
                    on_double_tap=self._make_activate(row))),
                ft.DataCell(ft.Text(row["dim"])),
                ft.DataCell(ft.Text(row["item"])),
                ft.DataCell(ft.Text(row["file"])),
                ft.DataCell(ft.Text(row["line_no"])),
                ft.DataCell(ft.Text(row["detail"])),
            ]))
        self._table.rows = rows

    def _make_activate(self, row: Dict[str, str]
                       ) -> Callable[[ft.ControlEvent], None]:
        """构造某一行的双击处理器（闭包捕获该行数据）。

        Args:
            row: 问题清单行。

        Returns:
            双击事件处理器。
        """
        def _handler(_event: ft.ControlEvent) -> None:
            self._render(row)
            if self._page is not None:
                self._page.update()
        return _handler

    def _render(self, row: Dict[str, str]) -> None:
        """渲染一行对应的图片（纯状态变更，不依赖 Page）。

        Args:
            row: 问题清单行。
        """
        img_id = int(row["img_id"])
        if img_id < 0:
            # 哨兵是 -1 不是 0：img_id 从 0 开始编号，0 是第一张图
            self._preview_image.src = b""
            self._preview_hint.value = "该问题不针对具体图片"
            return

        _report, result = self._reports[self._ds_dropdown.value]
        images = result.images_df
        match = images[images["img_id"] == img_id]
        if match.empty:
            self._preview_hint.value = "找不到对应图片记录"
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
            self._preview_image.src = b""
            self._preview_hint.value = (
                f"无法打开图片：{img_path.name}")
            return

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        self._preview_image.src = buf.getvalue()
        self._preview_hint.value = img_path.name
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python3 -m pytest tests/test_result_tab.py tests/test_result_rows.py -v`
Expected: 全部 PASS。

- [ ] **Step 5: Commit**

```bash
git add ui/result_tab.py tests/test_result_tab.py
git commit -m "feat: 页②质检结果迁移到 Flet"
```

---

### Task 4: 页③ `CleanTab` 改写为 Flet

**Files:**
- Modify: `ui/clean_tab.py`
- Modify: `tests/test_clean_tab.py`

**Interfaces:**
- Consumes: `core.cleaning.rules.CLEAN_RULES`（`.rule_id` / `.name` / `.level` / `.default_on`）、`core.cleaning.plan.CleanPlan`。
- Produces（供 Task 5 `App` 使用）：
  - `CleanTab(page: Optional[ft.Page], on_preview: Callable[[], None], on_apply: Callable[[], None])`
  - `tab.content: ft.Control`
  - `tab.set_dataset(name: str, result: ScanResult, report: QualityReport) -> None`
  - `tab.scan_result() -> Optional[ScanResult]`
  - `tab.before_report() -> Optional[QualityReport]`
  - `tab.plan() -> Optional[CleanPlan]`
  - `tab.enabled_rules() -> List[str]`
  - `tab.out_dir() -> Path`
  - `tab.use_copy() -> bool`
  - `tab.show_plan(plan, summary: Dict[str, int], by_rule: Dict[str, int]) -> None`
  - `tab.show_done(stats, after: QualityReport) -> None`
  - `tab.set_busy(busy: bool) -> None`
- 纯函数 `default_rule_states` / `format_summary` 保持原名不变。

- [ ] **Step 1: 写控件树测试**

`tests/test_clean_tab.py` 顶部现有纯函数测试保留，更新 docstring 并追加：

```python
"""页③ 的测试：纯函数 + CleanTab 控件树。

Flet 控件树不需要 X display 就能构造和读属性；依赖真实 Page 的
输出目录选择回调不做单测（原因同 test_config_tab.py）。

运行方式：
    python3 -m pytest tests/test_clean_tab.py -v
"""
```

追加到文件末尾：

```python
from ui.clean_tab import CleanTab


def test_rule_chips_default_from_rules_table() -> None:
    """规则 Chip 默认勾选状态取自 CLEAN_RULES.default_on。"""
    tab = CleanTab(page=None, on_preview=lambda: None,
                   on_apply=lambda: None)
    states = default_rule_states()
    for rule_id, chip in tab._rule_chips.items():
        assert chip.selected == states[rule_id]


def test_selecting_rule_invalidates_existing_plan() -> None:
    """规则一变，已有预览立刻作废、执行按钮重新禁用。"""
    tab = CleanTab(page=None, on_preview=lambda: None,
                   on_apply=lambda: None)
    tab._plan = object()
    tab._apply_btn.disabled = False
    tab._invalidate_plan()
    assert tab._plan is None
    assert tab._apply_btn.disabled is True


def test_enabled_rules_reflects_chip_selection() -> None:
    """enabled_rules 只返回勾选中的规则。"""
    tab = CleanTab(page=None, on_preview=lambda: None,
                   on_apply=lambda: None)
    first_rule = CLEAN_RULES[0].rule_id
    tab._rule_chips[first_rule].selected = False
    assert first_rule not in tab.enabled_rules()


def test_out_dir_strips_whitespace() -> None:
    """输出目录去除首尾空白。"""
    tab = CleanTab(page=None, on_preview=lambda: None,
                   on_apply=lambda: None)
    tab._out_field.value = "  /tmp/out  "
    assert tab.out_dir() == Path("/tmp/out")
```

在文件顶部现有 import 段追加：

```python
from pathlib import Path
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python3 -m pytest tests/test_clean_tab.py -v`
Expected: `ImportError`（`CleanTab` 还是 tkinter 版）。

- [ ] **Step 3: 改写 `ui/clean_tab.py`**

```python
# -*- coding: utf-8 -*-
"""页③ 清洗：规则开关、计划预览、执行与前后分数对比（Flet 版）。

使用方法：
    from ui.clean_tab import CleanTab
    tab = CleanTab(page, on_preview=cb1, on_apply=cb2)
    tab.set_dataset("ds", scan_result, report)

设计说明：先预览再确认，而不是一步到底。build_plan 是纯数据运算、
不碰磁盘，几乎瞬时；规则开关配错时能在花几分钟拷盘之前发现。
规则勾选一变，已有预览立刻作废、「执行清洗」重新禁用——否则会出现
「预览的是 A 方案、执行的是 B 方案」。
"""
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional

import flet as ft

from core.cleaning.plan import CleanPlan
from core.cleaning.rules import CLEAN_RULES
from core.scanner import ScanResult
from core.scoring import QualityReport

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

    def __init__(self, page: Optional[ft.Page],
                on_preview: Callable[[], None],
                on_apply: Callable[[], None]) -> None:
        """构造清洗页。

        Args:
            page: 所属 Page，用于挂 FilePicker 与推送更新；测试里
                传 None。
            on_preview: 点「预览清洗计划」时的回调。
            on_apply: 点「执行清洗」时的回调。
        """
        self._page = page
        self._on_preview = on_preview
        self._on_apply = on_apply
        self._result: Optional[ScanResult] = None
        self._report: Optional[QualityReport] = None
        self._plan: Optional[CleanPlan] = None

        states = default_rule_states()
        self._rule_chips: Dict[str, ft.Chip] = {
            rule.rule_id: ft.Chip(
                label=ft.Text(
                    f"{rule.rule_id}（{rule.name} {rule.level}）"),
                selected=states[rule.rule_id],
                on_select=self._on_rule_select)
            for rule in CLEAN_RULES
        }

        self._out_field = ft.TextField(label="输出目录", expand=True)
        self._out_picker = ft.FilePicker()
        self._copy_checkbox = ft.Checkbox(
            label="强制真实拷贝（不用硬链接）", value=False)
        self._preview_btn = ft.Button(
            content=ft.Text("预览清洗计划"),
            on_click=self._on_preview_click, disabled=True)
        self._apply_btn = ft.Button(
            content=ft.Text("执行清洗"),
            on_click=self._on_apply_click, disabled=True)

        self._summary_text = ft.Text("尚未生成清洗计划")
        self._plan_table = ft.DataTable(columns=[
            ft.DataColumn(label=ft.Text("规则")),
            ft.DataColumn(label=ft.Text("命中动作数")),
        ], rows=[])
        self._done_text = ft.Text("")

        if self._page is not None:
            self._page.overlay.append(self._out_picker)

        self.content = self._build()

    def _build(self) -> ft.Control:
        """搭建本页控件树：规则、输出设置、计划预览三张卡片。

        Returns:
            装进 TabBarView 的根控件。
        """
        rules_grid = ft.Row(controls=list(self._rule_chips.values()),
                            wrap=True)
        return ft.Column([
            ft.Card(content=ft.Container(padding=10, content=ft.Column(
                [ft.Text("清洗规则", weight=ft.FontWeight.BOLD),
                rules_grid]))),
            ft.Card(content=ft.Container(padding=10, content=ft.Column([
                ft.Text("输出设置", weight=ft.FontWeight.BOLD),
                ft.Row([self._out_field,
                       ft.Button(content=ft.Text("浏览"),
                                on_click=self._on_pick_out_click),
                       self._copy_checkbox]),
                ft.Row([self._preview_btn, self._apply_btn]),
            ]))),
            ft.Card(content=ft.Container(padding=10, content=ft.Column([
                ft.Text("清洗计划预览", weight=ft.FontWeight.BOLD),
                self._summary_text, self._plan_table,
                self._done_text,
            ]))),
        ], scroll=ft.ScrollMode.AUTO, expand=True)

    def _on_rule_select(self, _event: ft.ControlEvent) -> None:
        """规则勾选变化的事件处理器。

        Args:
            _event: Flet 事件对象，未使用。
        """
        self._invalidate_plan()
        if self._page is not None:
            self._page.update()

    def _invalidate_plan(self) -> None:
        """规则变化后作废已有预览，避免预览与执行不是同一方案。"""
        self._plan = None
        self._apply_btn.disabled = True
        self._summary_text.value = "规则已改动，请重新预览"
        self._plan_table.rows = []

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
        self._out_field.value = str(
            root.parent / f"{root.name}_cleaned")
        self._preview_btn.disabled = False
        self._apply_btn.disabled = True
        self._summary_text.value = f"当前数据集：{name}"
        self._done_text.value = ""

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
               if self._rule_chips[rule.rule_id].selected]

    def out_dir(self) -> Path:
        """取输出目录。

        Returns:
            输出根目录路径。
        """
        return Path((self._out_field.value or "").strip())

    def use_copy(self) -> bool:
        """是否强制真实拷贝。

        Returns:
            True 表示不使用硬链接。
        """
        return bool(self._copy_checkbox.value)

    def show_plan(self, plan: CleanPlan, summary: Dict[str, int],
                 by_rule: Dict[str, int]) -> None:
        """显示清洗计划预览，并解锁「执行清洗」。

        Args:
            plan: 清洗计划。
            summary: 规模统计。
            by_rule: 按规则的命中计数。
        """
        self._plan = plan
        self._summary_text.value = format_summary(summary)
        self._plan_table.rows = [
            ft.DataRow(cells=[ft.DataCell(ft.Text(rule_id)),
                             ft.DataCell(ft.Text(str(count)))])
            for rule_id, count in sorted(by_rule.items())
        ]
        self._apply_btn.disabled = False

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
        self._done_text.value = (
            f"清洗完成：总分 {before_score} → "
            f"{after.total_score}，熔断{fuse}；"
            f"报告见 {self.out_dir()}")
        self._apply_btn.disabled = True
        logger.info("清洗完成，图片保留 %d，标注重写 %d",
                   getattr(stats, "images_kept", 0),
                   getattr(stats, "labels_rewritten", 0))

    def set_busy(self, busy: bool) -> None:
        """任务进行中禁用两个按钮，结束后按状态恢复。

        Args:
            busy: True 表示任务进行中。
        """
        if busy:
            self._preview_btn.disabled = True
            self._apply_btn.disabled = True
            return
        if self._result is not None:
            self._preview_btn.disabled = False
        if self._plan is not None:
            self._apply_btn.disabled = False

    async def _on_pick_out_click(self, _event: ft.ControlEvent
                                 ) -> None:
        """弹目录选择框设置输出目录（依赖真实 Page，不做单测）。

        Args:
            _event: Flet 事件对象，未使用。
        """
        path = await self._out_picker.get_directory_path(
            dialog_title="选择输出目录的父目录")
        if path:
            self._out_field.value = path
            if self._page is not None:
                self._page.update()

    def _on_preview_click(self, _event: ft.ControlEvent) -> None:
        """「预览清洗计划」点击处理器：转发给外部回调。

        Args:
            _event: Flet 事件对象，未使用。
        """
        self._on_preview()

    def _on_apply_click(self, _event: ft.ControlEvent) -> None:
        """「执行清洗」点击处理器：转发给外部回调。

        Args:
            _event: Flet 事件对象，未使用。
        """
        self._on_apply()
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python3 -m pytest tests/test_clean_tab.py -v`
Expected: 全部 PASS。

- [ ] **Step 5: Commit**

```bash
git add ui/clean_tab.py tests/test_clean_tab.py
git commit -m "feat: 页③清洗迁移到 Flet"
```

---

### Task 5: `App` 组装 + 入口改造

**Files:**
- Modify: `ui/app.py`
- Modify: `ui/worker.py`（提交现有未提交改动：`enabled` 透传、`EV_LOG` 时间戳）
- Modify: `core/pipeline.py`（提交现有未提交改动：`enabled` 参数）
- Modify: `main.py`
- Create: `tests/test_app.py`
- Modify: `tests/test_worker.py`（提交现有未提交改动）
- Modify: `tests/test_pipeline.py`（提交现有未提交改动）

**Interfaces:**
- Consumes: Task 2/3/4 产出的 `ConfigTab` / `ResultTab` / `CleanTab`；`ui.worker` 全部 `EV_*` 常量与 `run_scan` / `run_plan` / `run_clean` / `start`（已存在，未提交，本任务一并提交）。
- Produces: `App(page: ft.Page)`；`main.py` 的 `main() -> int` 调 `ft.run(App, view=ft.AppView.FLET_APP)`。

`App.__init__` 需要一个真实 `ft.Page`（背后要有 Session），本环境无法脱离图形/连接环境构造，因此本任务不写"实例化 App 断言控件"的测试，只测 `_QueueLogHandler`——这是 `App` 里唯一与 Page 无关的纯逻辑，也是本环境第一次能在没有 tkinter 的情况下 `import ui.app` 并测到东西。

- [ ] **Step 1: 写 `_QueueLogHandler` 测试**

Create `tests/test_app.py`：

```python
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python3 -m pytest tests/test_app.py -v`
Expected: `ImportError`（`ui/app.py` 顶部还 `import tkinter`，或
`_QueueLogHandler` 尚未按新签名定义）。

- [ ] **Step 3: 改写 `ui/app.py`**

```python
# -*- coding: utf-8 -*-
"""主窗口：三页容器、队列轮询、进度条与日志弹窗（Flet 版）。

使用方法：
    import flet as ft
    from ui.app import App
    ft.run(App, view=ft.AppView.FLET_APP)

设计说明：耗时动作全在后台线程，进度经 queue.Queue 单向回传，主线
程用 page.run_task 起一个 asyncio 协程每 100ms 轮询一次。工作线程
绝不触碰任何控件——worker.py 只管往队列里放事件。

取消的粒度是数据集：scan_dataset 内部不支持中途停止，所以按钮写的
是「停止（当前数据集跑完后）」，不假装能立即停。

日志改弹窗表格展示：只有扫描阶段有 EV_PROGRESS，清洗预览/执行阶段
没有具体进度数据，底部进度条据此在两种模式间切换——有进度数据时
value=idx/total 显示真实进度，没有时 value=None 走不确定模式滚动。
"""
import asyncio
import logging
import queue
import threading
from typing import List, Optional, Tuple

import flet as ft

from ui import worker
from ui.clean_tab import CleanTab
from ui.config_tab import ConfigTab
from ui.result_tab import ResultTab

logger = logging.getLogger(__name__)

_POLL_INTERVAL_S = 0.1
_LOG_MAX_ROWS = 500
_TASK_SCAN = "scan"


class _QueueLogHandler(logging.Handler):
    """把日志记录推进事件队列，由主线程显示。

    直接在 handler 里改控件会让后台线程碰到 Flet 控件，因此只推
    队列。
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


class App:
    """主窗口。"""

    def __init__(self, page: ft.Page) -> None:
        """构造主窗口并装配三个标签页。

        Args:
            page: Flet 运行时创建的页面。
        """
        self._page = page
        page.title = "YOLO 数据集质量检测工具"
        page.window.width = 1180
        page.window.height = 800

        self._queue: "queue.Queue" = queue.Queue()
        self._cancel = threading.Event()
        self._log_rows: List[Tuple[str, str, str]] = []
        self._task_kind: Optional[str] = None
        self._scan_total = 0
        self._scan_done = 0

        self._config_tab = ConfigTab(page, on_start=self._start_scan)
        self._result_tab = ResultTab(page)
        self._clean_tab = CleanTab(page, on_preview=self._start_plan,
                                   on_apply=self._start_clean)

        tabs = ft.Tabs(length=3, expand=True, content=ft.Column([
            ft.TabBar(tabs=[ft.Tab(label="① 扫描配置"),
                           ft.Tab(label="② 质检结果"),
                           ft.Tab(label="③ 清洗")]),
            ft.TabBarView(expand=True, controls=[
                self._config_tab.content, self._result_tab.content,
                self._clean_tab.content]),
        ], expand=True))

        self._status_text = ft.Text("就绪", width=280)
        self._progress = ft.ProgressBar(value=0, expand=True)
        self._stop_btn = ft.Button(
            content=ft.Text("停止（当前数据集跑完后）"),
            on_click=self._on_stop_click, disabled=True)
        self._log_btn = ft.Button(content=ft.Text("查看日志"),
                                  on_click=self._on_log_click)
        bottom = ft.Row([self._status_text, self._progress,
                        self._log_btn, self._stop_btn])

        page.add(ft.Column([tabs, bottom], expand=True))

        logging.getLogger().addHandler(_QueueLogHandler(self._queue))
        page.run_task(self._poll)

    # ===== 启动后台任务 =====

    def _on_stop_click(self, _event: ft.ControlEvent) -> None:
        """「停止」点击处理器。

        Args:
            _event: Flet 事件对象，未使用。
        """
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
        self._page.update()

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
        self._page.update()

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
        self._page.update()

    def _set_busy(self, busy: bool) -> None:
        """统一切换忙碌状态，并联动进度条模式。

        任务刚启动时还没有具体进度数据（清洗预览/执行全程都没有，
        扫描要等第一个 EV_PROGRESS），先用不确定模式（value=None）；
        扫描阶段收到 EV_PROGRESS 后 _handle 会把它切回确定模式。

        Args:
            busy: True 表示有后台任务在跑。
        """
        self._config_tab.set_busy(busy)
        self._clean_tab.set_busy(busy)
        self._stop_btn.disabled = not busy
        self._progress.value = None if busy else 0
        if not busy:
            self._status_text.value = "就绪"

    # ===== 队列轮询 =====

    async def _poll(self) -> None:
        """每 100ms 取空事件队列并刷新界面，然后安排下一轮。"""
        while True:
            changed = False
            try:
                while True:
                    self._handle(self._queue.get_nowait())
                    changed = True
            except queue.Empty:
                pass
            if changed:
                self._page.update()
            await asyncio.sleep(_POLL_INTERVAL_S)

    def _handle(self, event: tuple) -> None:
        """分发单个事件。

        Args:
            event: 事件元组，首元素为类型。
        """
        kind = event[0]
        if kind == worker.EV_PROGRESS:
            _, name, idx, total = event
            self._status_text.value = f"正在处理 {name}（{idx}/{total}）"
            self._progress.value = idx / total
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
        self._status_text.value = text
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
        dlg = ft.AlertDialog(
            title=ft.Text(title), content=ft.Text(text),
            actions=[ft.Button(
                content=ft.Text("确定"),
                on_click=lambda e: self._page.pop_dialog())])
        self._page.show_dialog(dlg)

    def _on_log_click(self, _event: ft.ControlEvent) -> None:
        """打开日志表格弹窗，内容按当前 _log_rows 重建。

        Args:
            _event: Flet 事件对象，未使用。
        """
        rows = [ft.DataRow(cells=[
            ft.DataCell(ft.Text(stamp)), ft.DataCell(ft.Text(level)),
            ft.DataCell(ft.Text(text))])
               for stamp, level, text in self._log_rows]
        table = ft.DataTable(columns=[
            ft.DataColumn(label=ft.Text("时间")),
            ft.DataColumn(label=ft.Text("级别")),
            ft.DataColumn(label=ft.Text("内容")),
        ], rows=rows)
        dlg = ft.AlertDialog(
            title=ft.Text("运行日志"),
            content=ft.Column([table], scroll=ft.ScrollMode.AUTO,
                              width=600, height=360),
            actions=[ft.Button(
                content=ft.Text("关闭"),
                on_click=lambda e: self._page.pop_dialog())])
        self._page.show_dialog(dlg)
```

- [ ] **Step 4: 改写 `main.py`**

```python
# -*- coding: utf-8 -*-
"""YOLO 数据集质量检测工具 · 图形界面入口。

使用方法：
    python3 main.py

命令行用法见 cli.py。图形界面覆盖「选目录 → 看质检结论 → 定位坏样本
→ 清洗 → 看前后分数」全链路。

依赖：flet（见 requirements.txt），缺失时提示
    pip install -r requirements.txt
"""
import logging
import sys


def main() -> int:
    """启动图形界面。

    Returns:
        退出码：0 正常退出，2 缺少 flet 依赖。
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        import flet as ft
        from ui.app import App
    except ImportError as exc:
        logging.error("无法加载图形界面：%s；请先执行 "
                      "pip install -r requirements.txt", exc)
        return 2
    ft.run(App, view=ft.AppView.FLET_APP)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: 运行测试确认通过**

Run: `python3 -m pytest tests/test_app.py tests/test_worker.py tests/test_pipeline.py -v`
Expected: 全部 PASS。
Run: `python3 -m py_compile main.py ui/app.py`
Expected: 无输出、退出码 0（`App.__init__` 依赖真实 Page，无法用
`pytest` 实例化验证，用 `py_compile` 做语法/导入层面的兜底）。

- [ ] **Step 6: Commit**

```bash
git add ui/app.py ui/worker.py core/pipeline.py main.py \
    tests/test_app.py tests/test_worker.py tests/test_pipeline.py
git commit -m "feat: 主窗口组装迁移到 Flet，GUI 入口改用 ft.run"
```

---

### Task 6: 全量验证与已知限制记录

**Files:**
- Modify: `docs/superpowers/specs/2026-08-27-gui-flet-design.md`（状态改为"已实施"）

**Interfaces:**
- 无新增代码接口，本任务是验收与收尾。

- [ ] **Step 1: 全量测试**

Run: `python3 -m pytest -q`
Expected: 全部 PASS（含 Task 1~5 新增的全部测试）。

- [ ] **Step 2: 静态检查**

Run: `python3 -m pyflakes core ui config tests main.py cli.py`
Expected: 零 findings（若 `tests/test_verdict.py` 报
`CheckResult imported but unused`，那是本计划开始前就存在的
既有问题，不在本计划范围内，不用修）。

- [ ] **Step 3: 确认分层约束**

Run: `grep -rn "^import tkinter\|^from tkinter" ui/`
Expected: 无匹配——`ui/` 不再依赖 tkinter。
Run: `grep -rn "import cli" ui/`
Expected: 无匹配——`ui/` 仍不依赖 `cli.py`。

- [ ] **Step 4: 更新 spec 状态**

把 `docs/superpowers/specs/2026-08-27-gui-flet-design.md` 第 2 行
`状态：已评审，待转实施计划` 改为 `状态：已实施，人工验收待用户在
有图形界面的机器上执行`。

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/specs/2026-08-27-gui-flet-design.md
git commit -m "docs: 标记 GUI Flet 迁移已实施，待人工验收"
```

---

## 收尾：人工验收（不在本计划的自动化范围内）

本环境 `DISPLAY` 未设置，无法启动 Flet 桌面原生窗口（同 tkinter 版
的既有限制）。全部任务完成、全量测试通过后，需要用户在有图形界面
的机器上：

1. `pip install -r requirements.txt`
2. `python3 main.py`
3. 走一遍「选目录→识别数据集→勾选维度→开始检测→看总分/维度进度条/
   问题清单→双击画框预览→勾选清洗规则→预览计划→执行清洗→看前后
   分数对比→查看日志弹窗」完整链路，确认视觉效果与鼠标交互（含
   FilePicker 弹窗、DataTable 多选/双击、Chip 勾选）符合预期。
