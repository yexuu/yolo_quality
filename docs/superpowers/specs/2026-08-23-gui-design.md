# YOLO 数据集质检工具 · 图形界面设计

日期：2026-08-23
状态：已评审，待转实施计划
前置：`2026-08-07-yolo-quality-design.md`（第九节 GUI 规格）、
`2026-08-16-dataset-cleaning-design.md`（清洗引擎）

---

## 一、目标与范围

给已完成的核心引擎与清洗引擎配一个图形界面，让不用命令行的人也能
完成「选目录 → 看质检结论 → 定位坏样本 → 清洗 → 看清洗前后分数」
这条完整链路。

### 1.1 本轮范围

三个标签页：

| 页 | 内容 | 依赖的既有能力 |
|---|---|---|
| ① 扫描配置 | 目录选择、数据集识别结果、线程数、缓存目录 | `core/discovery.py`、`core/pool.py` |
| ② 质检结果 | 仪表盘、问题清单、坏样本画框预览 | `core/scanner.py`、`core/metrics/*`、`core/scoring.py` |
| ③ 清洗 | 规则开关、清洗计划预览、执行、前后分数对比 | `core/cleaning/*` |

### 1.2 明确不在本轮范围

- **E（标注语义一致性）/ F（场景与域适配性）/ G（YOLO 交叉验证）维度**：
  底层未实现（属计划 3），界面上不出现，不做置灰占位。理由：空壳按钮
  比没有按钮更糟——用户点了没反应会怀疑工具坏了。
- **分布图表页 / 对比页**（`2026-08-07` spec 第九节的页③页④）：
  `compare.py` 未实现，matplotlib 不在现有依赖内。
- **维度开关**：A/B/C/D/I 全是表驱动的廉价判定，没有 E/F 那种「无 GPU
  时耗时十倍」的性能逃生阀需求。加开关需改 `run_all_dimensions` 签名，
  属未被要求的灵活性。
- **阈值配置界面**：本轮一律用 `DEFAULT_THRESHOLDS`。

---

## 二、总体架构

分三层，与既有 spec 的分层一致：

```
main.py                     GUI 入口
    │
    ├─ ui/                  展示层：只管控件与事件，不含业务判断
    │   ├─ app.py           主窗口 + 三页容器 + 队列轮询
    │   ├─ config_tab.py    页①
    │   ├─ result_tab.py    页②
    │   ├─ preview.py       坏样本画框渲染
    │   ├─ clean_tab.py     页③
    │   └─ worker.py        后台线程 + 事件契约
    │
    └─ core/                逻辑层（已存在，本轮新增 pipeline.py）
        ├─ pipeline.py      编排层：维度清单 + 单数据集全流程
        ├─ discovery / scanner / pool / cache
        ├─ metrics/ (A B C D I)
        ├─ scoring / verdict
        └─ cleaning/ (rules / plan / apply)
```

**分层约束**：`ui/` 只允许导入 `core/` 与 `config/`，**不得导入 `cli.py`**。
`cli.py` 是入口，不是逻辑层；让展示层依赖入口层会在 `cli.py` 增加
argparse 副作用时牵连 GUI。

### 2.1 新增 `core/pipeline.py`

把编排逻辑从 `cli.py` 提到逻辑层，CLI 与 GUI 共用同一份，避免维度
清单出现两份（加维度时必漏一处，正是「同源」要防的）。

```python
def run_all_dimensions(result: ScanResult,
                       thresholds: Optional[Dict] = None
                       ) -> List[DimensionResult]:
    """执行 A/B/C/D/I 五个维度判定。"""
    # 从 cli.py 原样搬入，签名与行为不变


def inspect_one(spec: DatasetSpec, workers: Optional[int] = None,
                cache_dir: Optional[Path] = None,
                on_progress: Optional[Callable[[str], None]] = None
                ) -> Tuple[ScanResult, QualityReport]:
    """扫描并评分单个数据集，返回扫描结果与质检报告。

    同时返回 ScanResult 而非只返回报告：页②的坏样本预览要靠
    images_df / boxes_df 反查图片路径与框坐标。
    """
```

`inspect_one` 返回 `ScanResult` 是关键设计点——`cli.py` 的
`inspect_target` 只返回报告，GUI 拿不到两张表就画不出框。

**对既有代码的改动**：`cli.py`、`dump_findings.py`、`tests/test_cli.py`
各改一行 import。`cli.py` 保留 `from core.pipeline import run_all_dimensions`
的再导出，使 `from cli import run_all_dimensions` 继续可用，现有 322 项
测试不需要改断言。

---

## 三、判定层字段补齐（前置改动）

### 3.1 问题

`core/verdict.py` 的 `Finding` docstring 写明「用于界面问题清单与定位」，
但实际填充不完整：

- `core/metrics/label_geometry.py:112` 把 `file` 填成 `str(row["dataset"])`
  ——那是**数据集名**，不是文件路径，属字段误用
- 同文件另外 4 处 `Finding(...)`（145/150/234/263 行）只填 `line_no`，
  `file` 留空。其余四个 metrics 模块的 `file` 填的都是真实路径
  （`img_path` / `label_path` / 孤儿标注路径），没有问题
- **没有任何地方带 `img_id`** ——这是画框预览做不了的根本原因

后果：光凭 `line_no` 无法定位到是哪张图，页②的画框预览做不了。

### 3.2 改动

`Finding` 增加一个字段：

```python
@dataclass
class Finding:
    item: str
    level: str
    detail: str = ""
    file: str = ""        # 相关文件路径，无则为空串
    line_no: int = 0      # 标注文件中的行号，无则为 0
    img_id: int = -1      # 所属图片的 img_id，无则为 -1
```

**哨兵为什么是 -1 而不是 0**：`img_id` 由 `core/scanner.py:323` 的
`enumerate(tasks)` 生成，**从 0 开始**，0 是合法的第一张图。若拿 0 当
「没有」，第一张图的全部问题都会被界面判成「不指向具体图片」而无法
预览。`line_no` 从 1 开始，所以它用 0 当哨兵是安全的——两者不一致
是有原因的，改动时不要「顺手统一」。

用 `img_id` 而非图片路径作为定位键：`images_df` 以 `img_id` 为主键，
路径字符串比对既慢又容易被相对/绝对路径差异坑到。`file` 字段保留，
改为填真实文件路径（供清单展示与人工核对），`img_id` 供程序定位。

五个 `metrics` 模块构造 `Finding` 的每一处补填 `img_id`（`boxes_df` 与
`images_df` 都有该列），并**删掉** `label_geometry.py:112` 的
`file=str(row["dataset"])` ——该处拿不到路径列（`boxes_df` 无 `img_path`），
与其填错不如留空，由界面按 `img_id` 反查。

数据集级的 finding（检查项「类别缺失」与「有标注无图片」）本就不指向
某张图，`img_id` 保持 -1。

界面「文件」列的取值规则：`Finding.file` 非空则直接用，否则按
`img_id` 从 `images_df` 反查 `img_path`。

**验收**：新增测试断言「每个维度产出的 findings 中，凡是能定位到具体
图片的，`img_id` 必须非负」。不做这条断言，补填漏一处就静默失效。

---

## 四、线程模型

照 `2026-08-07` spec §8.5 执行，不做改动：

- 点「开始检测」后主线程创建 `threading.Thread` 跑 `ui/worker.py`
- 进度经 `queue.Queue` **单向**回传（worker → 主线程）
- 主线程 `root.after(100, poll)` 取空队列并刷新控件
- **工作线程绝不触碰任何 tkinter 控件**（tkinter 非线程安全）

### 4.1 事件契约

worker 只往队列放这几种元组，`ui/app.py` 按首元素分发：

| 事件 | 载荷 | 消费者 |
|---|---|---|
| `("progress", 数据集名, 序号, 总数)` | 进度 | 状态栏与进度条 |
| `("report", 数据集名, QualityReport, ScanResult)` | 单数据集结果 | 页② |
| `("plan", CleanPlan, 统计 dict, 按规则计数 dict)` | 清洗计划预览 | 页③ |
| `("clean_done", CleanStats, QualityReport)` | 清洗完成与复检结果 | 页③ |
| `("log", 级别, 文本)` | 日志行 | 底部日志区 |
| `("error", 阶段名, 错误文本)` | 失败 | 弹窗 + 恢复可操作状态 |
| `("finished",)` | 本次任务结束 | 解锁按钮 |

`ScanResult` 随事件跨线程传给主线程后，**worker 不再持有也不再修改
它**，主线程只读使用。两边同时改一个 DataFrame 会产生无法复现的竞态。

### 4.2 取消

worker 在**每个数据集开始前**检查 `threading.Event`。`scan_dataset`
内部不支持中途停止，因此中断粒度是数据集，不是单张图。

按钮文案写「停止（当前数据集跑完后）」——不假装能立即停。假装立即
停会让用户以为工具卡死而强杀进程。

---

## 五、页① 扫描配置

```
数据集目录: [________________________________] [浏览]
识别结果: 发现 3 个数据集
 ┌───────────────────────────────────────────────────┐
 │ ☑ d-fire               split_outer  train, test   │
 │ ☑ Fire_and_Smoke.v7i   split_outer  train,val,test│
 │ ☐ (已跳过) tmp_backup   无法识别布局                │
 └───────────────────────────────────────────────────┘
线程数: [12] (共 16 核，预留 20%)
缓存目录(可选): [________________] [浏览]
                                        [ 开始检测 ]
```

- 选目录后**立即**在主线程调 `discover_datasets`（毫秒级，不需要后台）
  并填表
- `skipped` 列表以灰色行列出并注明原因，**不静默丢弃**
- 布局列显示 `DatasetSpec.layout` 的实际取值（`flat` / `split_inner` /
  `split_outer`）
- 线程数默认取 `core.pool.calc_workers()` 的返回值，可手工改
- 未勾选任何数据集时「开始检测」禁用

---

## 六、页② 质检结果

```
数据集: [d-fire ▾]      总分 59 ⛔ (加权 78.4，因 B「坐标越界」熔断)
A:88🟢   B:20⛔   C:76🟡   D:84🟢   I:100🟢
┌─ 问题清单 ──────────────────────┐ ┌─ 坏样本预览 ────┐
│ 筛选: [维度 ▾] [级别 ▾]         │ │                 │
│ 级别 维度 检查项    文件  行 详情│ │   图像 + 画框    │
│ ⛔   B  坐标越界   a.jpg  2  x1.3│ │                 │
│ 🟡   C  极小目标   b.jpg  7  12px│ │  双击左侧行渲染  │
└─────────────────────────────────┘ └─────────────────┘
```

### 6.1 数据集切换

顶部下拉即批量模式切换器，按总分降序排列。原 spec 把「批量总分排名
表」放在对比页，本轮不做对比页，故合并到这里的下拉。

### 6.2 问题清单

- 数据源：`QualityReport.dimensions[].checks[].findings[]`
- 列：级别 / 维度 / 检查项 / 文件 / 行号 / 详情
- 筛选：维度下拉、级别下拉，两者取交集
- 用 `ttk.Treeview`，列可点击排序

**加权分与总分同时显示**（承自 `2026-08-07` spec §7）：熔断只改总分，
不抹掉加权分。只显示封顶值会丢失「这个数据集除该项外整体健康度如何」
的信息，而这正是决定「修一下还是弃用」的依据。

### 6.3 坏样本画框预览

双击问题行 →

1. 取该行 `Finding.img_id`
2. 从 `ScanResult.images_df` 按 `img_id` 取 `img_path`
3. 从 `ScanResult.boxes_df` 按 `img_id` 取该图全部框
4. 渲染整图，**`line_no` 命中的框画红色、同图其余框画绿色**

画全部框而非只画问题框：只画问题框看不出「它与周围正常标注的差别」，
而这正是人工判断「这标注到底错没错」的依据。

两条绘制规则，都是验收时发现不写就白做的：

1. **塌陷的框要撑到最小可见宽度**，不能跳过。越界框夹到画布内后宽度
   变成 0，零宽高框本就没有面积——两者都是最该被看见的问题，跳过
   会让用户双击「坐标越界」时看到一张没有任何标记的图。撑开后位置
   不再精确，但方向仍然正确：贴在哪条边就说明框往哪个方向跑出去了。
2. **命中框最后画**，保证在最上层。同类重复框的两个框坐标几乎相同，
   按行号顺序绘制会让后画的绿框把红框整个盖掉，而重复框恰恰是最需要
   看到重叠的场景。

`img_id` 为负（无法定位到图片的 finding，如数据集级的分布类问题）时
预览区显示「该问题不针对具体图片」，不弹错误。

### 6.4 `ui/preview.py` 的可测边界

坐标换算抽成纯函数，与 tkinter 无关：

```python
def norm_box_to_pixels(x_c: float, y_c: float, w: float, h: float,
                       img_w: int, img_h: int, scale: float
                       ) -> Tuple[int, int, int, int]:
    """把归一化中心点格式框换算为缩放后画布上的像素矩形。

    Returns:
        (左, 上, 右, 下) 像素坐标。
    """
```

渲染链：Pillow 打开 → 等比缩放到画布 → `norm_box_to_pixels` 换算 →
`ImageDraw.rectangle` 画框 → `ImageTk.PhotoImage` 贴到 `Canvas`。

---

## 七、页③ 清洗

```
规则:  ☑coord_oob  ☑class_oob  ☑bad_format  ☑zero_wh  ☑poly_broken
       ☑dup_box    ☑orphan_label  ☑encoding  ☑exact_dup  ☑split_leak
       ☐near_dup   ☐unlabeled_image  ☐tiny_box
输出目录: [<数据集>_cleaned__________] [浏览]
                                 ☐ 强制真实拷贝（不使用硬链接）
              [ 预览清洗计划 ]   [ 执行清洗 ]（预览之后才可点）

预览结果：将删图 320 张 / 重写标注 1204 个 / 删标注行 3891 行
 ┌ 按规则 ───────────────────────────┐
 │ coord_oob      改写 812 行  删 44 行│
 │ exact_dup      删图 276 张          │
 │ orphan_label   删标注 12 个         │
 └───────────────────────────────────┘

执行后：总分 59 → 86，熔断已解除
        报告：<输出目录>/_clean_report.csv
        明细：<输出目录>/_clean_actions.csv
```

### 7.1 规则开关

勾选框由 `core/cleaning/rules.py` 的 `CLEAN_RULES` **动态生成**，默认
勾选状态取每条规则的 `default_on`。界面不写死规则清单——写死会让新增
规则时漏改界面。

每个勾选框旁显示该规则的中文名与破坏性等级（L1/L2/L3），文案取自
`CLEAN_RULES`。

### 7.2 两步执行

**先预览再确认**，而不是一步到底：

1. 「预览清洗计划」→ 后台线程调 `build_plan`（纯数据、不碰磁盘，
   几乎瞬时）→ 统计各 `kind` 与各 `rule_id` 的计数 → 填预览区
2. 「执行清洗」→ 后台线程调 `apply_plan` → `write_actions_csv` →
   复检产物（先对输出目录跑 `discover_datasets` 取得新的 `DatasetSpec`，
   再调 `inspect_one`）→ `write_report_csv` → 填结果区

复检必须真扫一遍产物目录，**分数不估算**——「提高了多少分」若靠推算
就无法验证。产物无法被识别为数据集时（例如全部图片都被删光），跳过
写汇总报告并在日志区明示，不写一份带假分数的报告。

理由：规则开关配错时能在花几分钟拷盘之前发现。预览不碰磁盘，代价
只有一次点击。

规则勾选变化后，已有的预览结果作废、「执行清洗」重新禁用——否则会
出现「预览的是 A 方案、执行的是 B 方案」。

### 7.3 输出目录

默认 `<数据集根目录>_cleaned`。目录已存在时 `apply_plan` 抛
`FileExistsError`，界面弹窗提示改目录，**绝不覆盖**（覆盖会让上一次的
审计记录消失）。

---

## 八、错误处理

| 情形 | 行为 |
|---|---|
| 目标目录不存在/不可读 | 页①即时提示，不进入扫描 |
| 未发现任何数据集 | 页①识别结果区显示「未发现可识别的数据集」，列出已跳过目录与原因 |
| 单个数据集扫描抛 `ValueError` | 记入日志区，跳过该数据集，**继续扫其余的** |
| 清洗输出目录已存在 | 弹窗提示改目录，界面回到可操作状态 |
| 清洗写盘失败（`OSError`） | 弹窗显示原因；`apply_plan` 已自行清理 `.partial`，界面无需善后 |
| 图片无法打开（预览） | 预览区显示「无法打开图片：<路径>」，不弹窗、不中断 |

worker 捕获 `ValueError` / `OSError` / `FileExistsError` 转为 `error`
事件。**捕获后必须发 `("finished",)`**，否则按钮永久禁用、界面变成
半死状态。

全程 `logging`，不使用 `print`。日志经自定义 `logging.Handler` 推入
同一个队列，显示在底部日志区。

---

## 九、测试策略

明确说清哪些测、哪些不测：

| 对象 | 方式 |
|---|---|
| `core/pipeline.py` | 常规 pytest，无 GUI 依赖 |
| `Finding.img_id` 补齐 | 断言各维度 findings 的 `img_id` 非负（能定位到图片者） |
| `ui/preview.py` 的 `norm_box_to_pixels` | 纯函数单测：给定图尺寸+归一化框+缩放比 → 期望像素矩形 |
| `ui/worker.py` 的事件序列 | 用假 `queue.Queue` 与替身 `spec` 测事件顺序与错误分支，**不起 Tk** |
| `ui/*_tab.py` 的控件布局 | **不写自动化测试**，用手工验收清单 |

不给控件布局写自动化测试的理由：tkinter 控件测试需要 X display，本
环境与 CI 都不具备。这里不假装覆盖到了。

### 9.1 手工验收清单

1. `python3 main.py` 启动，窗口正常显示三页
2. 选一个真实数据集目录，识别结果表出现正确的数据集名与布局
3. 点「开始检测」，进度条推进、界面不卡死（能拖动窗口）
4. 页②显示总分与五个维度分数，问题清单有内容
5. 双击一条带 `img_id` 的问题行，右侧出现图像并有红/绿框
6. 页③勾选规则、点「预览清洗计划」，统计数字出现
7. 点「执行清洗」，完成后显示前后分数，输出目录下有两份 CSV
8. 对同一输出目录再点一次「执行清洗」，弹窗提示目录已存在且不覆盖

---

## 十、依赖与运行

不新增第三方依赖：

- `tkinter`：Python 标准库（本机已验证 TkVersion 8.6）。Linux 下若缺失：
  `sudo apt install python3-tk`
- `Pillow`：已在 `requirements.txt`（`>=10.0.0`），`ImageTk` 已验证可用

运行：

```bash
python3 main.py
```

---

## 十一、已知限制

1. **取消粒度是数据集**，不是单张图。`scan_dataset` 内部不支持中途停止。
2. **E/F/G 维度与图表、对比页不在本轮**，界面上不出现。
3. **控件布局无自动化测试**，回归靠手工验收清单。开发环境无显示也无
   Xvfb，该清单的 12 条**未在开发环境执行过**，需在有图形界面的机器
   上跑一遍。除控件外的完整链路（识别 → 扫描 → 判定 → 问题清单 →
   画框渲染 → 计划预览 → 清洗 → 复检 → 目录冲突）已用无头脚本验证。
4. **`img_id` 为 -1 的 finding 无法预览**（数据集级的分布类问题本就
   不指向某一张图），预览区会明示而非报错。
5. **阈值不可在界面调整**，本轮固定用 `DEFAULT_THRESHOLDS`。
