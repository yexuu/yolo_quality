# YOLO 数据集质检工具 · 问题定位与人工复核设计

日期：2026-09-14
状态：已实施（2026-09-14）
前置：`2026-08-28-gui-pyside6-design.md`（界面分层约束延续）、
`2026-08-16-dataset-cleaning-design.md`（清洗计划契约延续）

---

## 一、背景与目标

页② 质检结果目前只能对框级问题画红框；图像级问题（模糊、过暗、
过曝、低信息量）只有一个整图数值，看不出"哪里模糊"，也没有解释
"为什么判定为模糊"。程序判定与人工经验不符时无处记录，误判的图在
页③ 清洗时也无法豁免。

本轮目标：

1. 图像级问题在预览上圈出局部位置，并给出判定依据说明。
2. 问题清单增加"人工判定：不是问题"勾选，结果持久化到数据集
   目录，重新检测后自动还原。
3. 人工否决的问题在页③ 清洗时不再被删除或改写。

用户已确认的取舍：

- 人工否决**影响清洗**，不影响总分与维度得分。
- 位置圈注用**分块热力图**，模糊/过暗/过曝/低信息量四项都做。
- 复核结果存**数据集根目录**下的 `quality_review.csv`。
- 新增四条默认关闭的整图删除规则，使图质四项的人工否决对清洗
  真正生效。
- 图质四项无论整体级别如何，**总是列出**命中的图片。

## 二、范围

### 2.1 新增与改动

- `core/review.py`：复核存储，CSV 读写与键匹配。
- `core/localize.py`：分块指标计算、命中掩码与判定说明文本。
- `core/cleaning/rules.py`：四条新规则 + 检查项到规则的映射表。
- `core/cleaning/plan.py`：四条整图删除规则实现 + `CleanOverrides`
  过滤。
- `core/metrics/image_quality.py`：四项总是附带 findings。
- `ui/preview.py`：半透明块状覆盖渲染。
- `ui/result_tab.py`：人工判定列、判定说明标签、已否决行置灰。
- `ui/app.py` / `ui/worker.py`：每个数据集一个复核存储，清洗预览
  时把过滤键传给 `build_plan`。
- 测试：新增 `tests/test_review.py` `tests/test_localize.py`；增补
  `test_clean_rules.py` `test_clean_plan_file.py`
  `test_clean_plan_line.py` `test_image_quality.py`
  `test_preview.py` `test_result_rows.py` `test_result_tab.py`
  `test_worker.py`。

### 2.2 不做

- 不改 `core/scoring.py`，总分与维度得分不随人工判定变动。
- 不做"确认是问题"的正向勾选，不做复核进度统计。
- CLI 不加新参数，复核文件本身即导出物。
- 不改动分布类（D）、语义类（E/F）、EXIF（I）检查项的清洗行为，
  它们没有清洗规则，人工否决仅记录。

---

## 三、数据契约

### 3.1 复核文件 `quality_review.csv`

位置：数据集根目录（`ScanResult.spec.root`）。编码 utf-8-sig，便于
Excel 直接打开。列：

| 列 | 含义 | 示例 |
|---|---|---|
| `file` | 相对数据集根目录的路径，正斜杠分隔 | `images/train/a.jpg` |
| `item` | 检查项名称，与 `Finding.item` 一致 | `模糊` |
| `line_no` | 标注行号，图像级问题为 0 | `0` |
| `verdict` | 固定为 `not_issue` | `not_issue` |
| `reviewed_at` | ISO 8601 本地时间 | `2026-09-14T10:30:00` |

键为 `(file, item, line_no)`。用相对路径而非绝对路径，换机器或
移动目录后仍能对上。取消勾选即删除该行。

写入策略：先写同目录临时文件再 `os.replace` 原子替换；每次勾选变更
立即保存（文件很小，不做延迟合并）。读取时遇到缺列或损坏行记
WARNING 并跳过，不中断加载。

### 3.2 `core/review.py` 接口

```python
@dataclass(frozen=True)
class ReviewKey:
    file: str      # 相对路径
    item: str
    line_no: int

class ReviewStore:
    def __init__(self, root: Path) -> None
    @classmethod
    def load(cls, root: Path) -> "ReviewStore"   # 文件不存在 → 空
    def is_dismissed(self, key: ReviewKey) -> bool
    def set_dismissed(self, key: ReviewKey, dismissed: bool) -> None
    def save(self) -> None                       # 原子写
    def to_overrides(self, result: ScanResult) -> CleanOverrides

def make_key(root: Path, file: str, item: str, line_no: int
             ) -> ReviewKey   # 绝对路径 → 相对路径
```

### 3.3 `CleanOverrides`（`core/cleaning/plan.py`）

```python
@dataclass
class CleanOverrides:
    files: Set[Tuple[int, str]]             # (img_id, rule_id)
    lines: Set[Tuple[int, int, str]]        # (img_id, line_no, rule_id)
    label_paths: Set[Path]                  # 孤儿标注 / 编码异常按路径
```

`ReviewStore.to_overrides` 用 `ITEM_TO_RULE` 把检查项映射到规则，
再用 `images_df` 把相对路径映射到 `img_id`。没有映射的检查项忽略。

### 3.4 检查项到规则映射 `ITEM_TO_RULE`（`rules.py`）

| 检查项 | rule_id |
|---|---|
| txt 格式错误 | bad_format |
| 类别号越界 | class_oob |
| 归一化坐标越界 | coord_oob |
| 零面积或负宽高框 | zero_wh |
| 同类高 IoU 重复框、同类框完全包含 | dup_box |
| 极小目标 | tiny_box |
| 有标注无图片 | orphan_label |
| 未标注图 | unlabeled_image |
| 文件编码异常 | encoding |
| 精确重复 | exact_dup |
| 近似重复 | near_dup |
| 跨划分图像泄漏 | split_leak |
| 模糊 | blur |
| 过暗 | dark |
| 过曝 | overexposed |
| 低信息量 | low_entropy |

多边形破损（poly_broken）对应的检查项名称在实施时按
`_POLY_BROKEN_CODES` 的使用处核对后补入。映射表测试保证每条规则
至少被一个检查项引用（poly_broken 若无对应检查项，测试中显式列为
例外并注明原因）。

---

## 四、清洗层

### 4.1 新规则

`CLEAN_RULES` 追加，均 `default_on=False`、`LEVEL_L3`：

| rule_id | name | 判定 |
|---|---|---|
| blur | 模糊 | `lap_var < blur_lap_var_thresh` |
| dark | 过暗 | `gray_mean < dark_mean_thresh` |
| overexposed | 过曝 | `gray_mean > bright_mean_thresh` |
| low_entropy | 低信息量 | `entropy < low_entropy_thresh` |

阈值来自 `DEFAULT_THRESHOLDS`，与检测口径一致。只作用于
`is_corrupt == False` 的行。`_FILE_RULE_ORDER` 在现有四项之后追加
这四项，归因优先级最低。页③ 规则开关从 `CLEAN_RULES` 动态生成，
无需改界面代码。

### 4.2 过滤位置

- `collect_file_drops(result, enabled, thresholds, overrides)`：各规则
  产出命中集后，剔除 `(img_id, rule_id) ∈ overrides.files` 的
  img_id；`orphan_labels` 剔除 `overrides.label_paths` 中的路径。
- `_collect_line_actions(...)`：合并前剔除
  `(img_id, action.line_no, action.rule_id) ∈ overrides.lines` 的
  动作。
- `build_plan(result, dst_root, enabled, thresholds, overrides=None)`：
  编码异常改写剔除 `overrides.label_paths` 中的标注文件。
- `overrides=None` 等价于空集合，现有调用方与测试不受影响。

---

## 五、位置圈注 `core/localize.py`

### 5.1 分块指标

```python
@dataclass
class Localization:
    mask: np.ndarray        # (rows, cols) bool，True 为命中块
    hit_ratio: float        # 命中块占比
    grid: Tuple[int, int]   # (rows, cols)

def localize(gray: np.ndarray, item: str, thresh: float,
             max_grid: int = 8, min_tile: int = 16) -> Localization
def explain(item: str, value: float, thresh: float,
            loc: Localization) -> str
```

网格：`rows = min(max_grid, h // min_tile)`，列同理，至少 1。每块
指标与整图口径完全一致：

| item | 块指标 | 命中条件 |
|---|---|---|
| 模糊 | `cv2.Laplacian(tile, CV_64F).var()` | `< thresh` |
| 过暗 | `tile.mean()` | `< thresh` |
| 过曝 | `tile.mean()` | `> thresh` |
| 低信息量 | `compute_entropy(tile)` | `< thresh` |

其余检查项 `localize` 抛 `ValueError`，调用方只对四项调用。

### 5.2 判定说明

`explain` 返回一句中文，模板：

- 模糊：`拉普拉斯方差 8.3 < 阈值 15.0，判定为模糊（值越小越模糊）。
  红色为局部方差低于阈值的块，占 62%。平坦区域（天空、墙面）方差
  天然偏低，请结合有纹理的物体区域判断。`
- 过暗：`灰度均值 31.2 < 阈值 40，判定为过暗。红色为局部均值低于
  阈值的块，占 80%。`
- 过曝：`灰度均值 224.0 > 阈值 215，判定为过曝。红色为局部均值高于
  阈值的块，占 75%。`
- 低信息量：`直方图熵 3.1 < 阈值 4.0，判定为低信息量（值越小
  画面越单调）。红色为局部熵低于阈值的块，占 90%。`

整图数值来自 `images_df` 对应列，不重新计算。

### 5.3 渲染 `ui/preview.py`

新增 `render_overlay(image, loc) -> Image.Image`：按掩码在缩放后的
图上叠加半透明红色（RGBA 255,0,0,90）矩形块。`render_boxes` 保持
签名不变；结果页先 `render_overlay` 再画框，框线在覆盖之上。

---

## 六、结果页 `ui/result_tab.py`

- `collect_finding_rows(report, result, store)` 增加 `dismissed`
  字段（`"1"`/`"0"`），由 `store.is_dismissed` 决定；`store` 为
  `None` 时全为 `"0"`。
- 表格第 7 列"人工判定"：`QTableWidgetItem` 设
  `ItemIsUserCheckable`，勾选表示"不是问题"。`itemChanged` 处理器
  更新 `store` 并 `save()`，同时把该行其余列前景色置灰或还原。
  `_refresh_table` 填表期间 `blockSignals(True)`，避免回填触发保存。
- 预览下方新增 `_explain_label`（自动换行）。双击行时：img_id 有效
  且 item 属四项 → 读灰度图、`localize`、`render_overlay`、
  `explain`；其他 item → 标签显示原 `detail`。
- `set_store(name, store)` 由 `App` 在 `EV_REPORT` 时调用。

## 七、装配 `ui/app.py` / `ui/worker.py`

- `App._stores: Dict[str, ReviewStore]`。`EV_REPORT` 时
  `ReviewStore.load(result.spec.root)`，注入结果页。
- `_start_plan` 取当前数据集的 store，`store.to_overrides(result)`
  传给 `worker.run_plan(result, dst, enabled, overrides, out)`，
  再传 `build_plan`。
- 复核文件读取失败只记 WARNING，界面以空存储继续。

---

## 八、测试

| 文件 | 覆盖 |
|---|---|
| `test_review.py` | 空目录加载为空；set/save/load 往返；取消勾选后行消失；损坏行跳过；相对路径键；`to_overrides` 正确映射到 files/lines/label_paths，无映射项被忽略 |
| `test_localize.py` | 左半清晰右半高斯模糊的合成图，模糊掩码只在右半；左半正常右半压暗，过暗掩码只在右半；小图网格缩减到至少 1；非四项抛 ValueError；`explain` 含数值与占比 |
| `test_clean_rules.py` | 四条新规则存在且默认关闭；`ITEM_TO_RULE` 覆盖全部规则 |
| `test_clean_plan_file.py` | 四条规则各自产出正确 img_id 集；overrides 剔除后对应图不再 skip |
| `test_clean_plan_line.py` | overrides 剔除后对应行动作消失 |
| `test_image_quality.py` | 四项在通过级别时仍带 findings |
| `test_preview.py` | `render_overlay` 命中块像素偏红、非命中块不变 |
| `test_result_rows.py` | `dismissed` 字段随 store 变化 |
| `test_result_tab.py` | 勾选后 store 记录并落盘；重新填表时勾选状态还原 |
| `test_worker.py` | `run_plan` 透传 overrides |

---

## 九、风险与已知局限

- 分块模糊判定对平坦区域有固有误报，说明文字已提示；不引入更复杂
  的频域方法（未被要求）。
- 单个检查项 500 条 finding 上限不变，超出部分不可复核；如需全量
  复核再议。
- 复核文件写在数据集目录，若数据集目录只读，保存失败记 ERROR 并
  弹窗提示，勾选状态仅当次有效。
