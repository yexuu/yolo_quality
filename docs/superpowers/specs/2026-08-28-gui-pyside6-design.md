# YOLO 数据集质检工具 · GUI 迁移到 PySide6 设计

日期：2026-08-28
状态：设计中
前置：`2026-08-27-gui-flet-design.md`（上一轮 Flet 迁移规格，本轮替换其
展示层实现，逻辑分层约束延续）

---

## 一、背景与决策

工作区里存在一份未提交的 Flet 迁移完整改动（`ui/`、`main.py`、
`config/defaults.py`、`core/pipeline.py`、相关测试），HEAD 提交仍是
更早的 tkinter 版。用户明确要求：保留该未提交改动在工作区、不提交
也不用 git 恢复，直接在当前文件基础上原地改写成 PySide6 实现。

选择 PySide6 而非继续 Flet 的直接原因是用户要求换框架；架构设计上
额外确认到一个实质收益：本沙箱环境用
`QT_QPA_PLATFORM=offscreen` 可以正常构造 PySide6 控件并用
`widget.grab()` 截图，弥补了前两轮 GUI 迁移里"视觉与交互只能留给
用户在有图形界面的机器上验收"的结构性缺口。

## 二、目标与范围

把 `ui/` 下的 Flet 展示层整体替换成 PySide6，页面结构与信息密度
保留 Flet 版设计的"仪表盘风格"，不改变展示层与逻辑层（`core/`）
之间的契约。

### 2.1 本轮范围

- `ui/app.py` `ui/config_tab.py` `ui/result_tab.py` `ui/clean_tab.py`：
  控件层重写为 PySide6 控件，仪表盘风格布局延续。
- `main.py`：入口从 `ft.run(App, view=ft.AppView.FLET_APP)` 改为
  `QApplication` + `MainWindow().show()` + `app.exec()`。
- `requirements.txt`：`flet==0.86.5` 替换为 `PySide6==6.7.3`
  （精确锁定版本，已在本机沙箱验证可安装可用）。
- `tests/`：随 UI 改写同步更新（`test_app.py` `test_config_tab.py`
  `test_result_tab.py` `test_clean_tab.py` `test_worker.py`），新增
  `tests/conftest.py` 统一设置 `QT_QPA_PLATFORM=offscreen` 与
  session 级 `QApplication` fixture。

### 2.2 不变的部分（明确排除改动）

- **`ui/worker.py`**：后台线程 + `queue.Queue` 事件契约完全不碰
  具体 UI 框架，事件类型（`EV_PROGRESS/EV_REPORT/EV_PLAN/
  EV_CLEAN_DONE/EV_LOG/EV_ERROR/EV_FINISHED`）与字段结构原样保留。
- **`ui/preview.py`**：画框渲染是纯函数（`PIL.Image` in/out），与
  UI 框架无关，原样保留。
- **`core/` 全部模块**：不受本轮影响。
- **分层约束延续**：`ui/` 只允许导入 `core/` 与 `config/`，不得导入
  `cli.py`。
- **不做的事**：不引入 `QThread`/Signal-Slot 重构 worker.py（讨论
  过，选定维持 `threading.Thread` + `queue.Queue`，UI 侧用
  `QTimer` 轮询，风险最低、改动最小）；不做响应式/自适应窗口缩放
  设计（未被要求）；不用 `pyinstaller`/`nuitka` 打包（用户继续
  `python3 main.py` 启动）。
- `docs/superpowers/specs/2026-08-27-gui-flet-design.md` 保留不动，
  作为历史记录。

---

## 三、总体架构

```
main.py                     GUI 入口，QApplication + MainWindow
    │
    ├─ ui/                  展示层：只管控件与事件，不含业务判断
    │   ├─ app.py           主窗口 + 三页容器 + QTimer 轮询
    │   ├─ config_tab.py    页①
    │   ├─ result_tab.py    页②
    │   ├─ preview.py       坏样本画框渲染（不变）
    │   ├─ clean_tab.py     页③
    │   └─ worker.py        后台线程 + 事件契约（不变）
    │
    └─ core/                逻辑层（不变）
```

### 3.1 线程桥接

`worker.py` 的后台线程通过 `queue.Queue` 单向回传事件，UI 侧负责
轮询、更新控件。PySide6 版用 `QTimer` 定时轮询，与之前 tkinter 的
`after(100)` 思路一致：

```python
class MainWindow(QtWidgets.QWidget):
    def __init__(self) -> None:
        ...
        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.timeout.connect(self._poll)
        self._poll_timer.start(_POLL_INTERVAL_MS)

    def _poll(self) -> None:
        """取空事件队列并刷新界面，QTimer 每 100ms 触发一次。"""
        try:
            while True:
                self._handle(self._queue.get_nowait())
        except queue.Empty:
            pass
```

`_handle` 的分发逻辑（七种事件类型对应的处理）与现在的 `app.py`
逐条对应，只是把控件更新语句从 Flet API 换成 Qt API，事件本身的
字段不变。

### 3.2 控件迁移映射

| Flet | PySide6 | 说明 |
|---|---|---|
| `ft.Tabs`/`TabBarView` | `QTabWidget` | 三页容器 |
| `ft.Card` | `QGroupBox` | 分区卡片，标题即 GroupBox title |
| `ft.TextField` | `QLineEdit` | 路径/数值输入；只读用 `setReadOnly(True)` |
| `ft.FilePicker.get_directory_path()`（协程） | `QFileDialog.getExistingDirectory()`（同步阻塞） | 不再需要 overlay 挂载与 await，选完立即拿到路径字符串 |
| `ft.Chip`（selected/disabled） | `QPushButton(checkable=True)` + QSS | `setChecked`/`isChecked` 对应选中态；`setEnabled(False)` 对应禁用态；未实现维度追加"· 待实现"文案，QSS 里禁用态用灰色 |
| `ft.DataTable` + `GestureDetector` | `QTableWidget` | 双击用 `cellDoubleClicked` 信号；多选用 `setSelectionMode`；跳过行用 `QTableWidgetItem.setForeground` 置灰且禁用选中（`setFlags` 去掉 `Qt.ItemIsSelectable`） |
| `ft.Dropdown` | `QComboBox` | `currentTextChanged` 信号对应 `on_select` |
| `ft.Image(src=bytes)` | `QLabel` + `QPixmap` | `pixmap = QPixmap(); pixmap.loadFromData(png_bytes, "PNG")`，`label.setPixmap(pixmap)` |
| `ft.ProgressBar`（value=None/确定值） | `QProgressBar` | 不确定模式 `setRange(0, 0)`；确定模式 `setRange(0, 100)` + `setValue(int(idx/total*100))` |
| `ft.AlertDialog`（提示） | `QMessageBox.information`/`.warning` | |
| `ft.AlertDialog`（日志表格） | 自定义 `QDialog` 内嵌 `QTableWidget`，外套 `QScrollArea` 或表格自带滚动 | |
| `page.run_task`+asyncio 轮询 | `QTimer` | 见 3.1 |

颜色映射（`_score_color` 等）不再返回 `ft.Colors.*` 常量，改为
返回十六进制颜色字符串（如 `"#4caf50"`），通过
`widget.setStyleSheet(f"background-color: {color}")` 或
`QProgressBar` 的 `QSS chunk` 选择器应用。

---

## 四、页面设计（仪表盘风格延续）

### 4.1 页① 扫描配置

四个纵向排列的 `QGroupBox`，分组与 Flet 版一致：

1. **数据集目录**：只读 `QLineEdit` 展示所选路径 + 「浏览」按钮
   （`QFileDialog.getExistingDirectory` 同步调用，返回后立即调
   `discover_datasets` 填表）+ 识别结果提示 `QLabel`。
2. **检测维度**：每行一个维度，chip 风格 `QPushButton`（选中=启用，
   未实现的维度 `setEnabled(False)` 并追加"· 待实现"）+ 右侧灰色
   说明文字常驻 `QLabel`。
3. **识别到的数据集**：`QTableWidget`（数据集/布局/划分三列）+
   多选 + 跳过项灰显不可选，交互与之前版本一致。
4. **算力与缓存**：线程数 `QLineEdit`（数字校验用
   `QIntValidator`，越界夹到 `[1, 64]`）+ 缓存目录 `QLineEdit`+浏览
   + 「开始检测」按钮右对齐。

### 4.2 页② 质检结果

- **总览卡**：数据集选择 `QComboBox` + 大号总分数字 `QLabel`
  （放大字号）+ 加权分 + 熔断状态用红底白字 `QLabel`（`fused=True`
  时 `setVisible(True)`，含熔断原因）。
- **维度指标行**：每个维度一条彩色 `QProgressBar`（分数越低越偏红
  、越高越偏绿，复用现有 `dim.score()` 的 0~1 值映射颜色与进度）+
  数值；NA 维度展示为灰色"NA"文字（`QLabel`）而非进度条。
- **左右分栏**（`QSplitter` 或 `QHBoxLayout`）：左「问题清单」卡片
  （维度/级别 `QComboBox` 筛选 + `QTableWidget`，双击行触发预览）；
  右「画框预览」卡片（`QLabel` 420×420 显示 `QPixmap`，未选中行时
  显示提示文字）。

### 4.3 页③ 清洗

- **清洗规则**卡：chip 风格 `QPushButton` 网格，勾选风格与页①维度
  一致；一变就作废已有预览（`_invalidate_plan` 逻辑不变）。
- **输出设置**卡：输出目录 `QLineEdit`+浏览、强制拷贝
  `QCheckBox`、「预览清洗计划」「执行清洗」两个按钮（状态联动
  不变）。
- **清洗计划预览**卡：统计文字 `QLabel` + `QTableWidget`（规则/
  命中数）。
- 执行完成后在同一张卡追加对比行："清洗完成：总分 X→Y，熔断
  已解除/仍处于熔断；报告见 {路径}"。

### 4.4 底部状态栏

状态文字 `QLabel` + `QProgressBar` + 停止按钮（"停止（当前数据集
跑完后）"，文案不变，取消粒度仍是数据集级）+「查看日志」按钮，放在
主窗口底部的常驻 `QHBoxLayout`，跨三页可见（不用 `QMainWindow` 的
`QStatusBar`，保持与之前版本一致的自定义行布局，主窗口用普通
`QWidget` 顶层容器即可，不需要菜单栏/工具栏等 `QMainWindow` 特性）。

---

## 五、依赖与入口变更

- `requirements.txt`：`flet==0.86.5` 替换为 `PySide6==6.7.3`
  （精确锁版本，理由与之前锁定 flet 版本一致：避免后续大版本升级
  在无提示情况下引入 breaking change；该版本已在本机沙箱环境验证
  可安装、可无头运行）。
- `main.py`：
  - 入口函数从 `ft.run(App, view=ft.AppView.FLET_APP)` 改为：
    ```python
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
    ```
  - 原来"缺 flet → 提示 `pip install flet`"的 `ImportError` 分支，
    对称地改为"缺 PySide6 → 提示 `pip install -r requirements.txt`"。
- `ui/__init__.py`、`ui/preview.py`、`ui/worker.py`：不改动。

---

## 六、测试与验收策略

### 6.1 自动化测试

PySide6 控件需要一个存活的 `QApplication` 实例才能构造（与
tkinter 的 `tk.Tk()` 类似），但不像 tkinter 那样在无 `DISPLAY` 时
直接抛 `TclError`——设置环境变量 `QT_QPA_PLATFORM=offscreen` 后可以
在没有真实图形环境的机器上正常创建、操作控件，本沙箱已验证可行。

- `tests/conftest.py` 新增：
  - 在模块顶层（导入 PySide6 之前）设置
    `os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")`。
  - 一个 session 级 `qapp` fixture，返回全局唯一
    `QtWidgets.QApplication` 实例（Qt 要求进程内最多一个）。
- 现有覆盖纯函数的测试（`format_spec_row` `filter_rows`
  `format_summary` `collect_finding_rows` `implemented_dims`
  `_score_color` 等）原样保留，这些函数不涉及具体控件。
- 新增测试直接构造 tab 对象、断言控件属性（如
  `QPushButton.isChecked()`、`QTableWidget.rowCount()`、按钮
  `isEnabled()` 状态）与信号槽是否正确连接，需要 `qapp` fixture
  但不需要真实显示环境。
- `worker.py` 相关测试（`run_scan` / `run_plan` / `run_clean`）不变。

### 6.2 视觉验收（比前两轮增强）

无头环境下用 `widget.grab()` 对已装配好的页面截图存成 PNG，作为
实现完成后的一次真实视觉核查手段（不是自动化断言，是人工/模型看
图确认布局是否符合设计），弥补之前"只能等用户在有图形界面的机器
上跑一遍人工验收清单"的结构性缺口。真实鼠标交互（双击、拖拽）仍
建议用户在有图形界面的机器上过一遍作为最终确认，但已不再是唯一
验证手段。

---

## 七、验收标准

- 三页功能行为与之前 Flet 版一致（同一份 `worker.py` 事件契约
  驱动）：选目录→识别数据集→勾选维度→开始检测→看总分/维度分/问题
  清单→双击画框预览→勾选清洗规则→预览计划→执行清洗→看前后分数
  对比。
- 全量测试通过，`pyflakes` 零 findings。
- `ui/` 不再 import `flet`；`ui/worker.py`、`ui/preview.py`、
  `core/*` diff 为空。
- 无头环境下截图核查页面布局符合本设计文档描述。
- 人工鼠标交互验收清单（视觉与真实交互）留给用户在有图形界面的
  机器上执行，作为补充确认，非唯一验证手段。
