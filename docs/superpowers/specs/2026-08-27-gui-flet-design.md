# YOLO 数据集质检工具 · GUI 迁移到 Flet 设计

日期：2026-08-27
状态：已实施，人工验收待用户在有图形界面的机器上执行
前置：`2026-08-23-gui-design.md`（现有 tkinter GUI 规格，本轮替换其
展示层实现，逻辑分层约束延续）

---

## 一、目标与范围

把 `ui/` 下的 tkinter 展示层整体替换成 Flet，并借这次换框架重新设计
三页布局为仪表盘风格。不改变展示层与逻辑层（`core/`）之间的契约。

### 1.1 本轮范围

- `ui/app.py` `ui/config_tab.py` `ui/result_tab.py` `ui/clean_tab.py`：
  控件层重写为 Flet 控件，仪表盘风格布局。
- `main.py`：入口从 `App().mainloop()` 改为 `ft.app(...)`。
- `requirements.txt`：新增 `flet==0.86.5`（锁定精确版本）。

### 1.2 不变的部分（明确排除改动）

- **`ui/worker.py`**：后台线程 + `queue.Queue` 事件契约完全不碰
  tkinter，事件类型（`EV_PROGRESS/EV_REPORT/EV_PLAN/EV_CLEAN_DONE/
  EV_LOG/EV_ERROR/EV_FINISHED`）与字段结构原样保留。
- **`ui/preview.py`**：画框渲染是纯函数（`PIL.Image` in/out），与
  UI 框架无关，原样保留。
- **`core/` 全部模块**：不受本轮影响。
- **分层约束延续**：`ui/` 只允许导入 `core/` 与 `config/`，不得导入
  `cli.py`。
- **不做的事**：不引入响应式/自适应窗口缩放设计（未被要求）；不用
  `flet build` 打包成独立可执行文件（用户已选择继续
  `python3 main.py` 启动）；不新增 Web 浏览器运行模式（已选定桌面
  原生窗口 `ft.AppView.FLET_APP`）。

---

## 二、总体架构

```
main.py                     GUI 入口，ft.app(target=..., view=FLET_APP)
    │
    ├─ ui/                  展示层：只管控件与事件，不含业务判断
    │   ├─ app.py           主窗口 + 三页容器 + 队列轮询（asyncio）
    │   ├─ config_tab.py    页①
    │   ├─ result_tab.py    页②
    │   ├─ preview.py       坏样本画框渲染（不变）
    │   ├─ clean_tab.py     页③
    │   └─ worker.py        后台线程 + 事件契约（不变）
    │
    └─ core/                逻辑层（不变）
```

### 2.1 线程桥接

`worker.py` 的后台线程通过 `queue.Queue` 单向回传事件，UI 侧负责
轮询、更新控件。tkinter 版用 `self.after(100, self._poll)`；Flet
版改用协程轮询，挂在 `page.run_task` 上：

```python
async def _poll(self) -> None:
    """每 100ms 取空事件队列并刷新界面，然后安排下一轮。"""
    while True:
        try:
            while True:
                self._handle(self._queue.get_nowait())
        except queue.Empty:
            pass
        await asyncio.sleep(_POLL_INTERVAL_S)
```

`_handle` 的分发逻辑（七种事件类型对应的处理）与现在的 `app.py`
逐条对应，只是把控件更新语句从 tkinter API 换成 Flet API，事件本身
的字段不变。

### 2.2 控件迁移映射

| tkinter | Flet | 说明 |
|---|---|---|
| `ttk.Notebook` | `ft.Tabs` | 三页容器 |
| `ttk.LabelFrame` | `ft.Card` + 标题 `ft.Text` | 仪表盘分区 |
| `ttk.Entry` + `StringVar` | `ft.TextField` | 路径/数值输入 |
| `filedialog.askdirectory` | `ft.FilePicker`（挂 `page.overlay`）`.get_directory_path()` | 桌面原生目录选择框 |
| `ttk.Checkbutton`（维度/规则勾选） | `ft.Chip`（`selected` 态表示启用） | 页①维度、页③规则统一用 Chip |
| `ttk.Treeview`（多选+双击+灰色 tag） | `ft.DataTable` + `ft.GestureDetector` 包裹行 | 双击用 `on_double_tap`；选中态自行维护一个 `Set[int]` 并驱动行背景色；跳过项/灰显用文字颜色区分 |
| `ttk.Spinbox`（线程数） | `ft.TextField`（数字校验，越界夹到 [1, 64]） | |
| `ttk.Combobox(readonly)` | `ft.Dropdown` | 数据集/维度/级别筛选 |
| `tk.Canvas` + `ImageTk.PhotoImage` | `ft.Image(src_base64=...)` | `render_boxes` 出的 `PIL.Image` 编码 PNG→base64 |
| `ttk.Progressbar`（determinate/indeterminate） | `ft.ProgressBar`（`value=None` 为不确定模式，`value=idx/total` 为确定模式） | |
| `tk.Toplevel` 日志表格 | `ft.AlertDialog`（内嵌可滚动 `ft.DataTable`） | 保持弹窗，不改成侧边面板 |
| `messagebox.showinfo/showerror` | `ft.AlertDialog` | 扫描完成提示、清洗失败提示 |

---

## 三、页面设计（仪表盘风格）

### 3.1 页① 扫描配置

四张纵向排列的卡片，分组与现在一致：

1. **数据集目录**：只读 `TextField` 展示所选路径 + 「浏览」按钮
   （`FilePicker.get_directory_path`，回调里立即调
   `discover_datasets` 填表，与现在一样在主线程做——这是毫秒级操作）
   + 识别结果提示文字。
2. **检测维度**：每行一个维度，`Chip`（选中=启用，未实现的维度
   `disabled=True` 并追加"待实现"角标）+ 右侧灰色说明文字常驻显示
   （不用 hover/tooltip）。
3. **识别到的数据集**：`DataTable`（数据集/布局/划分三列）+ 多选 +
   跳过项灰显，交互与现在的 Treeview 完全一致。
4. **算力与缓存**：线程数 `TextField` + 缓存目录 `TextField`+浏览 +
   「开始检测」主色按钮右对齐。

### 3.2 页② 质检结果

- **总览卡**：数据集选择 `Dropdown` + 大号总分数字 + 加权分 + 熔断
  状态用红色 `Badge`（`fused=True` 时展示，含熔断原因）。
- **维度指标行**：每个维度一条彩色 `ProgressBar`（分数越低越偏红、
  越高越偏绿，用现有 `dim.score()` 的 0~1 值直接映射颜色与进度）+
  数值；NA 维度展示为灰色"NA"文字而非进度条。这是相对现在纯文本
  拼接串（`A:80 B:65 ...`）信息量提升最直接的一处。
- **左右分栏**：左「问题清单」卡片（维度/级别 `Dropdown` 筛选 +
  `DataTable`，双击行触发预览）；右「画框预览」卡片（`ft.Image`
  420×420，未选中行时显示提示文字）。

### 3.3 页③ 清洗

- **清洗规则**卡：`Chip` 网格，勾选风格与页①维度一致；一变就作废
  已有预览（`_invalidate_plan` 逻辑不变）。
- **输出设置**卡：输出目录 `TextField`+浏览、强制拷贝 `Checkbox`、
  「预览清洗计划」「执行清洗」两个按钮（状态联动不变）。
- **清洗计划预览**卡：统计文字 + `DataTable`（规则/命中数）。
- 执行完成后在同一张卡追加对比行："清洗完成：总分 X→Y，熔断
  已解除/仍处于熔断；报告见 {路径}"。

### 3.4 底部状态栏

状态文字 + `ProgressBar` + 停止按钮（"停止（当前数据集跑完后）"，
文案不变，取消粒度仍是数据集级）+「查看日志」按钮，跨三页常驻。

---

## 四、依赖与入口变更

- `requirements.txt` 新增一行 `flet==0.86.5`（精确锁版本，避免后续
  大版本升级在无提示的情况下引入 breaking change）。
- `main.py`：
  - 入口函数从 `App().mainloop()` 改为
    `ft.app(target=build_app, view=ft.AppView.FLET_APP)`。
  - 原来"缺 tkinter → 提示 `sudo apt install python3-tk`"的
    `ImportError` 分支，对称地改为"缺 flet → 提示
    `pip install flet`"。
- `ui/__init__.py`、`ui/preview.py`、`ui/worker.py`：不改动。

---

## 五、测试与验收策略

### 5.1 自动化测试

Flet 控件树是纯 Python 对象，构造与取值不需要真实显示环境（不像
`tk.Tk()` 在无 `DISPLAY` 时直接抛 `TclError`）。测试策略：

- 现有覆盖纯函数的测试（`format_spec_row` `filter_rows`
  `format_summary` `collect_finding_rows` `implemented_dims` 等）
  原样保留，这些函数不涉及具体控件。
- 新增测试直接构造 tab 对象、断言控件属性（如 `Chip.selected`、
  `DataTable.rows` 长度、按钮 `disabled` 状态）与回调是否正确装配，
  不需要 mock 显示环境。
- `worker.py` 相关测试（`run_scan` / `run_plan` / `run_clean`）不变。

### 5.2 已知限制（延续上一轮 GUI 验收记录的结论）

本环境 `DISPLAY` 未设置、无 Xvfb，Flet 桌面原生窗口
（`ft.AppView.FLET_APP`）同样需要图形环境才能真正弹出窗口验证视觉
效果与鼠标交互（双击、拖拽选择等）。自动化测试能把"控件树构造对不
对、回调装没装对"的覆盖面从 tkinter 时代的"只能测纯函数"提升到
"能测控件属性"，但**最终视觉效果和真实交互**仍需用户在有图形界面
的机器上跑一遍人工验收清单，这一限制结构性存在、去不掉。

---

## 六、验收标准

- 三页功能行为与现有 tkinter 版一致（同一份 `worker.py` 事件契约
  驱动）：选目录→识别数据集→勾选维度→开始检测→看总分/维度分/问题
  清单→双击画框预览→勾选清洗规则→预览计划→执行清洗→看前后分数
  对比。
- 全量测试通过，`pyflakes` 零 findings。
- `ui/` 不再 import `tkinter`；`ui/worker.py`、`ui/preview.py`、
  `core/*` diff 为空。
- 人工验收清单（视觉与交互）留给用户在有图形界面的机器上执行，
  同上一轮 GUI 任务的处理方式。
