# YOLO 数据集清洗功能 —— 设计文档

| 项 | 值 |
|---|---|
| 日期 | 2026-08-16 |
| 项目路径 | `/path/to/yolo_quality` |
| 状态 | 设计已确认，待编写实施计划 |
| Python | 3.9+ |
| 依赖新增 | 清洗部分无（仅标准库 `os` / `shutil` / `csv` 与已有 pandas）<br>交叉比对需**可选依赖** `ultralytics`，不启用时不 import |
| 前置文档 | `2026-08-07-yolo-quality-design.md` |

---

## 一、需求与已确认决策

### 1.1 原始需求

> 添加新功能，根据工具处理结果将数据集进行清洗提高数据集评分，功能可以手动选择是否启用。

追加需求：

> spec 中 7.1 的 json 文件可以不用直接用 csv 文件，清洗过程中自动加载多个模型文件
> 如 yolo11、yolo8 等模型文件进行目标框交叉比对提升数据集中标注的准确性。

第三轮澄清：

> cross_check.csv 文件是由质量检测工具生成的，清洗是根据生成 cross_check.csv
> 进行清洗，改变标注文件的内容。8.1 中对齐，如果没有对应的类型提示下之后忽略即可，
> 主要是对齐的标注信息会自动改动。

### 1.2 已确认的决策清单

| 决策点 | 结论 |
|---|---|
| 写入方式 | **输出到新目录**，原数据集一个字节都不动 |
| 开关粒度 | **总开关 `--clean` + 逐项 `--clean-on` / `--clean-off` 覆盖** |
| 坏框策略 | **按损伤程度分流**：裁剪后 IoU ≥ 0.7 则裁剪，否则删行 |
| 架构方案 | **ScanResult 驱动**（消费 `images_df` / `boxes_df` 两张表） |
| EXIF 烘焙 | **不提供自动清洗**，只报告（见 2.1） |
| 删空的标注文件 | **保留图片**，该图降级为负样本，不删图 |
| `split_leak` / `exact_dup` | **默认启用**，尽管它们删图 |
| 前后评分对比 | **强制复检**，跑真实扫描评分，不提供跳过开关，绝不估算 |
| 落盘方式 | **图片硬链接 + `--clean-copy` 逃生口**，标注永远写真实新文件 |
| 输出目录已存在 | **报错退出，不覆盖**，不提供 `--clean-force` |
| `--clean-list-rules` | **提供**，供用户查询可用规则 id |
| 报告格式 | **两份报告全用 CSV**，不产出 JSON |
| 模型交叉比对 | 质检阶段产出 `_cross_check.csv`，**清洗阶段消费它改写标注**（见第八章） |
| 执行顺序 | 交叉比对在**清洗之前**，对原数据集跑，行号直接对应待清洗文件 |
| 自动改动范围 | 疑似漏标 → **补框**；疑似错标 → **删框**；类别存疑 → **仅记录不改** |
| 自动执行门槛 | **全票 + 置信度双门槛**：`votes == N/N` 且全部 `conf > 0.85` |
| 模型权重来源 | 用户指定 `.pt`，支持同域自训权重与 COCO 官方权重 + 类别映射表 |
| 类别映射默认行为 | 不传 `--class-map` 时**按类别名精确匹配自动映射**，未匹配类置 null |
| 类别对不齐时 | **WARNING 提示后忽略该类**，不报错退出；只有对齐的类别会被自动改动 |
| 交叉比对开关 | **独立开关 `--cross-model`，默认关**；传了则 `cross_check` 规则默认生效 |
| 分割数据集 | **`cross_check` 不适用**，仅 `task_type == "detect"` 时生效（见 4.2 约束 5） |
| 交叉比对是否参与评分 | **不参与**，沿用原设计「G 维度权重 0」 |

### 1.3 功能价值定位

现有检查项共 **35 项**（A 9 / B 7 / C 10 / D 7 / I 2），能被清洗改善的集中在
**B（标注合法性）、C（标注几何）、D（跨划分泄漏）、A（重复图）**。

**A 维度的图像层问题（过暗、过曝、模糊、低信息量、分辨率异常）与 D 维度的分布类问题
（类别不平衡、类别缺失、目标数分布、小中大目标占比）清洗均无法改善** ——
前者属图像本身质量，后者属数据采集阶段的问题。

因此「提高评分」的实际机制是 **解除熔断**：11 条默认启用的规则中有 8 条直接对准熔断项。
总分从封顶 59 摆脱出来，通常跃升到加权分附近。这一点必须在文档与报告中如实表达，
避免用户误以为清洗能修复分布失衡。

第 14 条规则 `cross_check`（模型交叉比对驱动的补框 / 删框）**不对准任何熔断项**，
它改善的是标注准确性而非分数，其对分数的影响是间接且方向不定的（见 4.2.1）。

---

## 二、三个「不能按直觉做」的判定

设计过程中核实代码后推翻的三个直觉方案，记录在此以免后续被「优化」回去。

### 2.1 EXIF 烘焙旋转：不提供自动清洗

`解码尺寸随 EXIF 变化` 是 FATAL 熔断项。直觉方案是「把旋转烘焙进像素、清除 EXIF 标记」。

**该方案不可行**：工具无从知道标注当初是按哪种读法标的。

| 标注基准 | 烘焙后结果 |
|---|---|
| 按「应用 EXIF 后的尺寸」标注 | 框对得上 ✅ |
| 按「忽略 EXIF 的原始尺寸」标注 | **每个框都错位** ❌ |

两种情况在数据里完全无法区分。自动选错会把「能被查出来的错」变成「查不出来的错」——
正是 `2026-08-07-yolo-quality-design.md:441` 判定该项值得熔断的原因。

**结论**：只报告，给人工修复指引，不自动清洗。

### 2.2 `encoding` 规则是 ScanResult 驱动方案的唯一例外

`core/labels.py:129` 中，非 UTF-8 文件解码失败时直接 `return [], "非 UTF-8 编码"` ——
**该文件的所有行在 `boxes_df` 里根本不存在**。

因此这条规则无法从表驱动，必须回读原文件、尝试 GBK / Latin-1 解码后重写。
在 `rules.py` 中以 `needs_reread=True` 标记，**当前仅此一条**。

### 2.3 `未标注图` 默认必须关闭

`core/metrics/label_validity.py:171` 的注释原文：「负样本是合理设计」。
纯背景图是有意为之的训练素材，删掉是在破坏数据集。
仅在用户显式 `--clean-on unlabeled_image` 时生效。

---

## 三、架构与数据流

### 3.1 方案选型

| 方案 | 结论 | 理由 |
|---|---|---|
| **A. ScanResult 驱动** | ✅ **采用** | 零重复 IO；不受 `Finding.detail` 是人类可读字符串的限制；与判定层同源，不会「清洗完再检还是报同一个错」 |
| B. Finding 驱动 | ❌ | 需给 `Finding` 加结构化字段，把判定层的输出契约变成清洗层的输入契约，两模块从此绑死 |
| C. 独立重扫 | ❌ | 重复整套 IO 与解析逻辑；阈值一旦漂移会出现「质检说有问题、清洗说没问题」 |

选择方案 A 的事实依据：`boxes_df` 已带齐 `img_id / split / cls / x_c / y_c / w / h /
is_out_of_bound / line_no / error_code`，`images_df` 已带齐 `img_path / label_path /
md5 / phash / has_label_file / box_count / is_corrupt / exif_orientation`。
清洗不需要重新解析任何文件。

### 3.2 数据流

```
                    ┌─────────────────────────────────────┐
  scan_dataset ────>│ ScanResult (images_df, boxes_df)    │
                    └──────────┬──────────────────┬───────┘
                               │                  │
                     ┌─────────▼─────────┐  ┌─────▼──────────────────┐
                     │ run_all_dimensions│  │ core/model_check.py    │
                     │  → 清洗前评分     │  │  仅当传入 --cross-model │
                     └───────────────────┘  │  N 个模型批量推理       │
                                            │  与 GT 做 IoU 匹配      │
                                            │  → _cross_check.csv    │
                                            └─────┬──────────────────┘
                                                  │ 存疑清单
                                            ┌─────▼──────────────┐
                                            │ core/cleaning/     │
                                            │  rules.py 注册表    │
                                            │  plan.py  判定+成单 │
                                            │   ← 13 条规则       │
                                            │   ← cross_check.csv │
                                            │  apply.py 落盘执行  │
                                            └─────┬──────────────┘
                                                  │ 写 <TARGET>_cleaned/
                                         ┌────────▼─────────┐
                                         │ 复扫 + 复评分     │
                                         │  → 清洗后评分     │
                                         └──────────────────┘
```

**交叉比对排在清洗之前**：清洗要消费它的结论去改标注，因此它必须先出结果；
且它对原数据集跑，清单里的行号直接对应待清洗的原文件，`plan.py` 拿来即用（理由见 8.5）。

不传 `--cross-model` 时整条分支不存在，连 `ultralytics` 都不 import，
清洗退化为纯规则的 13 条。

### 3.3 模块划分

全功能新增 5 个文件，**现有文件只改 `cli.py`**（新增参数与调用）。

**清洗子系统**（本章及第四～七章）

| 文件 | 职责 | 有无副作用 |
|---|---|---|
| `core/cleaning/rules.py` | 规则注册表：id、中文名、默认开关、破坏性等级、是否需回读 | 无 |
| `core/cleaning/plan.py` | 纯函数：`ScanResult + 启用规则 → CleanPlan` | 无（`encoding` 规则除外） |
| `core/cleaning/apply.py` | `CleanPlan → 新目录 + 两份报告` | **清洗侧唯一有副作用的模块** |

**交叉比对子系统**（第八章，详见 8.6）

| 文件 | 职责 | 有无副作用 |
|---|---|---|
| `core/model_check.py` | 加载模型 → 批量推理 → 与 GT 做 IoU 匹配 → 产出 `_cross_check.csv` | 只读数据集，仅写清单 |
| `config/class_map.py` | 类别映射表的加载与校验 | 无 |

拆分要点：`plan.py` 是纯函数，可用构造的 DataFrame 完整单测，不需要磁盘上摆真实数据集；
`apply.py` 是唯一改写数据集的地方，风险集中在一个文件里。

**两个子系统单向依赖**：`model_check.py` 不知道清洗的存在，只管产出清单；
`plan.py` 把 `_cross_check.csv` 当作第 14 条规则的输入源，与另外 13 条规则并列处理。

这个方向的依赖有两个好处：

1. `model_check.py` 可独立跑（不传 `--clean` 时只产清单），也可独立测
2. `plan.py` 消费的是一份**CSV 文件**而非模型对象，因此第 14 条规则的单测
   只需构造一个几行的 CSV，不需要 `ultralytics`、不需要权重、不需要 GPU

「清洗提高了多少分」不是估算出来的，是把新目录重新跑一遍完整质检得出的真实分数 ——
这样「提高评分」这个承诺才可验证。

---

## 四、规则注册表

破坏性分级：**L1** 改标注行内容 · **L2** 删标注行 · **L3** 整个文件不拷贝

⛔ 标记表示该检查项是熔断项。

| 规则 id | 对应检查项 | 动作 | 破坏性 | 默认 |
|---|---|---|:---:|:---:|
| `coord_oob` | 归一化坐标越界 ⛔ | 裁剪后 IoU ≥ 0.7 则裁剪，否则删行 | L1/L2 | **开** |
| `class_oob` | 类别号越界 ⛔ | 删行（仅 `nc_source == "data.yaml"` 时生效） | L2 | **开** |
| `bad_format` | txt 格式错误 ⛔ | 删行（`ERR_LEX` / `ERR_TOKEN` / `ERR_POLY_ODD`） | L2 | **开** |
| `zero_wh` | 零面积或负宽高框 ⛔ | 删行（`ERR_ZERO_WH`，宽或高 ≤ 0） | L2 | **开** |
| `poly_broken` | 多边形顶点数不足 ⛔<br>多边形自交叉 ⛔<br>多边形面积为零 ⛔ | 删行（`ERR_POLY_FEW` / `ERR_POLY_SELF` / `ERR_POLY_ZERO`）<br>仅分割数据集生效 | L2 | **开** |
| `orphan_label` | 有标注无图片 ⛔ | 该标注文件不拷贝 | L3 | **开** |
| `encoding` | 文件编码异常 | 回读原文件转码，重写为 UTF-8 无 BOM | L1 | **开** |
| `dup_box` | 同类高 IoU 重复框<br>同类框完全包含 | 同图同类 IoU > `dup_box_iou_thresh` 只保留一个 | L2 | **开** |
| `exact_dup` | 精确重复 ⛔ | md5 相同只保留一张 | L3 | **开** |
| `split_leak` | 跨划分图像泄漏 ⛔ | 只删 val/test 侧，train 侧保留 | L3 | **开** |
| `cross_check` | （模型交叉比对，非质检项） | 补框 / 删框，输入为 `_cross_check.csv`<br>仅 `--cross-model` 传入且为检测数据集时生效 | L1/L2 | **开** |
| `near_dup` | 近似重复 | pHash 汉明距离内只留一张 | L3 | 关 |
| `unlabeled_image` | 未标注图 | 图与标注一并不拷贝 | L3 | 关 |
| `tiny_box` | 极小目标 | 删行（`px_area < anno_min_pixel`） | L2 | 关 |

`cross_check` 是唯一不对应任何质检检查项的规则 —— 它的输入是第八章产出的存疑清单，
而非 `ScanResult` 的两张表。也是唯一会**新增**标注行的规则（见 4.6）。

### 4.1 默认关闭的三条为何关闭

共同点：**「问题」可能是使用者的有意设计，工具无权替他判断**。

- `near_dup`：近似重复可能是有意采集的连续帧
- `unlabeled_image`：负样本（见 2.3）
- `tiny_box`：`anno_min_pixel = 50` 是主观阈值，小目标检测数据集里那些框是正经标注

### 4.2 规则的跟随约束

以下约束保证清洗判定与质检判定不漂移：

1. `near_dup` 必须跟随 `near_dup_max_images` 上限。图像数超限时质检整项跳过
   （`core/metrics/image_quality.py:124`），清洗也必须跳过，否则两者结论不一致。
2. `class_oob` 仅在 `nc_source == "data.yaml"` 时生效。无权威类别数时质检判 NA
   （`core/metrics/label_validity.py:107`），此时按推断的 nc 删框会误删合法标注。
3. `dup_box` 复用 `DEFAULT_THRESHOLDS["dup_box_iou_thresh"]`，`tiny_box` 复用
   `anno_min_pixel`，不引入清洗专属阈值。
4. `poly_broken` 仅在分割数据集生效。检测数据集上这三个检查项判 NA
   （`core/metrics/label_geometry.py:227`），清洗也必须跳过。
5. **`cross_check` 仅在 `task_type == "detect"` 时生效**，分割数据集跳过并记 WARNING。
   理由见 4.6 —— 这不是遗漏，是标注格式决定的硬约束。
6. `cross_check` 仅在传入 `--cross-model` 且 `_cross_check.csv` 存在时生效。
   未传模型时该规则自动不适用，不报错。

### 4.2.1 各规则命中项的级别分布

11 条默认启用的规则中，**8 条对准 FATAL 熔断项**，2 条对准 WARN 项，1 条不对应质检项：

| 目标级别 | 规则 |
|---|---|
| FATAL ⛔ | `coord_oob` `class_oob` `bad_format` `zero_wh` `poly_broken` `orphan_label` `exact_dup` `split_leak` |
| WARN | `encoding` `dup_box` |
| 无对应质检项 | `cross_check` |

这解释了为何清洗对总分的提升主要来自解除熔断，而非加权分的小幅改善。

**`cross_check` 对分数的影响是间接且不确定的**：补上漏标的框会改变类别分布与目标数分布
（影响 D 维度），删掉框同理。它不针对任何熔断项，因此**不会直接解除熔断**。
把它算进「提高评分」的贡献里是误导 —— 它的价值在标注准确性，不在分数。

### 4.3 冲突仲裁

**冲突 1：`exact_dup` × `split_leak`**

一张图在 train 和 val 各有一份，两条规则都想删。

> **定序：`split_leak` 优先**。它明确指定删 val/test 侧，语义更强；
> `exact_dup` 的「随便留一张」可能恰好留下 val 那份，泄漏没解除。

**冲突 2：删行删空了整个标注文件**

一张图的框被 `coord_oob` / `class_oob` 全删光。

> **结果是空标注文件，保留图片**，该图降级为负样本，不删图。
> 理由：删图会连带改变 D 维度的划分比例与类别分布，副作用超出规则本身的意图；
> 而空标注在 YOLO 中是合法的。
> 该情况在报告中以 `emptied_labels` 单列计数，因为它会推高新目录的「未标注图」占比 ——
> 用户看到复检报告里这项告警时，需要知道是清洗造成的，不是数据本来就烂。

**冲突 3：`cross_check` 删框 × 其他规则改同一行**

一个框既被 `coord_oob` 判定要裁剪，又被 `cross_check` 判定疑似错标要删。

> **定序：删除优先于修复**。删了就不必再裁剪，反之先裁剪再删是白做功。
> 该行在 `_clean_actions.csv` 中只记一条 `drop`，`rule_id` 记 `cross_check`。

反之若 `coord_oob` 已判定要删该行，`cross_check` 也说删 —— 结果相同，记一条即可，不重复计数。

### 4.4 执行顺序

固定为：**转码 → 行级修复 → 行级删除 → 行级新增 → 文件级删除**。

- 转码在最前，因为后续所有行级操作都假设文件已是合法 UTF-8
- **行级新增必须排在行级删除之后** —— 先增后删会让所有基于原行号的删除操作错位
- 行级动作必须在文件级删除之前算完，否则会对一个即将被删的文件白做修复；
  文件最终被删时，其上的行级动作一并作废，不写入 `_clean_actions.csv`

### 4.5 `cross_check` 规则的自动执行条件

只有**同时**满足以下全部条件的存疑行才会被自动执行：

| 条件 | 取值 |
|---|---|
| 存疑类型 | `疑似漏标`（补框）或 `疑似错标`（删框）。**`类别存疑` 永不自动执行** |
| 投票 | `votes == N/N`，即全部成功加载的模型一致指出 |
| 置信度 | 全部模型的 `conf > cross_auto_conf`（默认 0.85） |
| 类别对齐 | 该类别在映射表中有非 null 的对应项 |
| 任务类型 | `task_type == "detect"` |

不满足任一条件的行**仍会写进 `_cross_check.csv`**，只是 `auto_applied` 记 `false`，
供人工复核。清单是全量的，自动执行的只是其中一个子集。

**`类别存疑` 不自动改的理由**：框的位置是人工画的，比模型更可信；
而类别号一改，这个框就从一个类的正样本变成另一个类的正样本，
若模型判错则同时制造了两个类的错误标注 —— 一次改动污染两个类。

**单模型时的额外警告**：只传一个 `--cross-model` 时 `votes` 恒为 `1/1`，全票门槛形同虚设，
等于完全信任该模型。此时输出 WARNING 建议至少传入两个模型，但不阻止执行。

### 4.6 为何分割数据集不做 `cross_check`

检测模型输出的是 bbox（5 字段：`cls cx cy w h`），分割数据集的标注行是多边形
（`cls x1 y1 x2 y2 ... xn yn`，字段数随顶点数变化）。

往分割标注文件里追加一行 5 字段的 bbox，会破坏文件的格式一致性：

- `core/labels.py` 的 `infer_task_type` 按 token 数推断任务类型，混入 bbox 行后该文件的
  任务类型判定紊乱
- 训练框架解析该文件时会把 bbox 行当成顶点数不足的畸形多边形

因此 `cross_check` 在 `task_type != "detect"` 时整条跳过并记 WARNING。
这与 `poly_broken` 仅分割生效正好互补，两条规则覆盖的任务类型不重叠。

### 4.7 规则的代码形态

```python
@dataclass(frozen=True)
class CleanRule:
    """一条清洗规则的静态定义。

    Attributes:
        rule_id: CLI 使用的英文 id，如 "coord_oob"。
        name: 中文名，与质检检查项名称对齐。
        default_on: 是否默认启用。
        level: 破坏性等级，"L1" / "L2" / "L3"。
        needs_reread: 是否需要回读原文件，当前仅 encoding 为 True。
    """

    rule_id: str
    name: str
    default_on: bool
    level: str
    needs_reread: bool = False
```

规则表是模块级常量 `CLEAN_RULES: Tuple[CleanRule, ...]`。
`--clean-on` / `--clean-off` 只校验 id 是否在表内，写错立刻报错并列出全部可用 id，
不静默忽略。

---

## 五、数据结构

```python
@dataclass(frozen=True)
class LineAction:
    """标注文件中某一行的动作。

    Attributes:
        line_no: 原文件中的行号，从 1 开始；kind == "add" 时为 0，
            表示追加到文件末尾。
        rule_id: 触发该动作的规则 id。
        kind: "modify"（改写本行）/ "drop"（删除本行）/
            "add"（追加新行，仅 cross_check 规则产生）。
        old_text: 原始行内容，kind == "add" 时为空串。
        new_text: 新行内容，kind == "drop" 时为空串。
    """

    line_no: int
    rule_id: str
    kind: str
    old_text: str = ""
    new_text: str = ""


@dataclass
class FileAction:
    """单个文件的动作。

    Attributes:
        src: 源文件绝对路径。
        rel_path: 相对数据集根的路径，决定输出位置。
        kind: "link"（硬链接原样搬运）/ "rewrite"（写新内容）/
            "skip"（不拷贝）。
        rule_ids: 触发该动作的规则 id 列表，kind == "link" 时为空。
        line_actions: 行级动作列表，仅 kind == "rewrite" 时非空。
    """

    src: Path
    rel_path: Path
    kind: str
    rule_ids: List[str] = field(default_factory=list)
    line_actions: List[LineAction] = field(default_factory=list)


@dataclass
class CleanPlan:
    """一次清洗的完整动作清单，纯数据，不碰磁盘。

    Attributes:
        dataset_name: 数据集显示名。
        src_root: 源数据集根目录。
        dst_root: 输出根目录。
        enabled_rules: 本次启用的规则 id 列表。
        file_actions: 覆盖全部图片、标注与辅助文件的动作列表。
    """

    dataset_name: str
    src_root: Path
    dst_root: Path
    enabled_rules: List[str]
    file_actions: List[FileAction] = field(default_factory=list)
```

### 5.1 由 plan 保证的不变量

**删图必删其标注。**

否则 `unlabeled_image` / `exact_dup` / `split_leak` / `near_dup` 删掉图后会留下孤儿标注 ——
正是 `orphan_label` 刚清掉的东西。

该不变量写成断言测试：**apply 之后对新目录复扫，`orphan_labels` 必须为空**。

反向不成立：删标注文件不删图（图变成未标注图，属合法状态）。

---

## 六、落盘

### 6.1 三类文件的处理方式

| 文件类型 | 方式 | 理由 |
|---|---|---|
| 图片 | `os.link()` 硬链接 | 图片从不被修改，要么原样要么不拷 |
| 标注 | 永远写真实新文件 | 可能被改写，绝不能链接 |
| 其他（`data.yaml` / README / `extra_dirs`） | `shutil.copy2()` 真实拷贝 | 见 6.2 |

### 6.2 `data.yaml` 不拷贝会毁掉整个功能

`DatasetSpec.nc_source` 取值 `"data.yaml"` 或 `"inferred"`，而 `_check_class_range`
在 `nc_source != "data.yaml"` 时**直接返回 NA**（`core/metrics/label_validity.py:107`）。

于是：新目录若没拷 `data.yaml` → 复检时 `类别号越界` 变成「不适用」→ 不计入评分分母 →
**分数虚高，且是白捡的**。功能核心承诺「提高了 X 分」当场变成谎报。

**规则：凡不是图片、不是标注的文件，一律原样拷贝。**
包括 `core/discovery.py:187` 的 `_YAML_NAMES = ("data.yaml", "dataset.yaml", "data.yml")`、
README，以及 `extra_dirs` 下的全部内容。清洗器只碰它认识的两类文件，其余照搬。

### 6.3 硬链接的真实代价

新旧目录的图片是同一份 inode。清洗器自己绝不会通过链接改动原文件（图片只读），
但**用户之后拿新目录做别的处理（原地压缩、resize），原目录会跟着变**。

- `os.link()` 抛 `OSError` 时（跨盘、跨文件系统、Windows 跨卷）自动回退 `shutil.copy2()`，
  记 WARNING，不中断
- `--clean-copy` 强制全量真实拷贝，彻底不用硬链接

### 6.4 原子性

先写到 `<dst_root>.partial/`，全部成功后 `os.replace()` 改名为 `<dst_root>`。

中途失败删除 `.partial` 目录并报错退出。
**半成品数据集比没有更危险** —— 用户可能拿它去训练而不自知。

---

## 七、报告

明细数量可能极大（5 万张图的数据集，动作数轻松几十万条），塞进单个文件会撑爆内存也无法阅读。
按项目已有 `dump_findings.py` 导出 CSV 的惯例拆成两个文件。

**两份报告全部用 CSV，工具不产出 JSON。**

### 7.1 `_clean_report.csv` —— 恒定小体积

汇总数据本身是嵌套的（`summary.images.total`、`by_rule.coord_oob.modified`）。
扁平成 CSV 采用 **`section,key,value` 三列长表**，而非宽表 ——
`by_rule` 的键随启用规则数变化，宽表会导致列数不固定，下游读取困难。

字段结构（下列取值均为合成示例）：

```
section,key,value
meta,tool_version,1.0.0
meta,dataset,demo_dataset
meta,src_root,/data/demo_dataset
meta,dst_root,/data/demo_dataset_cleaned
meta,cleaned_at,2026-08-16T10:15:30
rules,enabled,coord_oob|class_oob|bad_format|zero_wh|poly_broken|orphan_label|encoding|dup_box|exact_dup|split_leak
rules,disabled,near_dup|unlabeled_image|tiny_box
summary,images_total,5000
summary,images_kept,4890
summary,images_removed,110
summary,labels_total,5000
summary,labels_rewritten,320
summary,labels_removed,12
summary,boxes_total,41230
summary,boxes_modified,180
summary,boxes_dropped,70
summary,emptied_labels,3
by_rule,coord_oob.modified,180
by_rule,coord_oob.dropped,45
by_rule,coord_oob.files,210
by_rule,split_leak.removed_images,96
score,before_total,59
score,before_weighted,78.4
score,before_fused,true
score,before_fuse_reasons,归一化坐标越界|有标注无图片
score,after_total,86
score,after_weighted,86.2
score,after_fused,false
score,after_fuse_reasons,
```

两条格式约定：

- `cleaned_at` 采用 **ISO 8601 `YYYY-MM-DDTHH:MM:SS`**，本地时区，不带微秒
- **列表值以 `|` 分隔**，不用逗号 —— 逗号会与 CSV 分隔符打架，逼出引号转义

### 7.2 `_clean_actions.csv` —— 流式逐行写，无行数上限

表头固定 6 列：

```
rule_id,kind,rel_path,line_no,old_text,new_text
coord_oob,modify,train/labels/img_003.txt,7,"0 1.02 0.5 0.06 0.2","0 0.985 0.5 0.03 0.2"
coord_oob,drop,train/labels/img_051.txt,2,"1 1.80 0.5 0.30 0.4",
cross_check,add,train/labels/img_112.txt,0,,"0 0.45 0.30 0.12 0.18"
cross_check,drop,train/labels/img_205.txt,3,"1 0.22 0.61 0.08 0.09",
split_leak,skip,valid/images/img_772.jpg,0,,
```

`kind` 值域为 `modify` / `drop` / `add` / `skip`：

| kind | line_no | old_text | new_text |
|---|---|---|---|
| `modify` | 原行号 | 原内容 | 新内容 |
| `drop` | 原行号 | 原内容 | 空 |
| `add` | **0**（追加到末尾） | 空 | 新增行内容 |
| `skip` | 0（文件级动作） | 空 | 空 |

`add` 仅由 `cross_check` 规则产生，是清洗器唯一会**创造**标注数据的动作 ——
因此它在这份审计文件里必须能被一眼筛出（`kind == "add"`），
以便人工回溯"工具到底往我的数据里加了什么"。

### 7.3 复检必须是真扫描

清洗完对 `dst_root` 跑一遍完整的 `discover → scan → score`，拿真实分数。

**代价：扫描是全流程唯一的重活（`core/scanner.py:11`），复检等于把它再跑一遍，
端到端耗时约翻倍。**

不提供跳过复检的开关。理由：这个功能的全部意义就是「提高评分」，分数没验证过就只是个承诺。
少一个参数，也少一种用户拿到假结论的路径。

### 7.4 清洗可能让某些项变差 —— 如实呈现

删掉图后，D 维度的划分比例、类别分布都会变，可能冒出新的告警。
报告如实呈现前后双方，不做「只报喜」的过滤。

总分绝大多数情况会升（熔断解除），但个别维度降是可能的，这正是用户需要看到的信息。

---

## 八、G 维度模型交叉验证

### 8.0 定位：质检产清单，清洗消费清单改标注

职责切成两段，中间以一份 CSV 文件解耦：

```
质检阶段  core/model_check.py  →  _cross_check.csv   （全量存疑清单）
                                        │
清洗阶段  core/cleaning/plan.py ←───────┘
          第 14 条规则 cross_check      →  补框 / 删框，改写标注文件
```

`_cross_check.csv` 是**全量**清单，包含全部存疑行；其中满足 4.5 全部条件的子集
被自动执行，其余标 `auto_applied = false` 供人工复核。

**这一版推翻了原设计文档 `:807`「仅作线索而非判据」的约定** ——
现在模型结论会直接改写标注。该决策由用户明确指定，代价与安全阀如下。

**代价**：一个 mAP 0.85 的模型意味着约 15% 的判断不可靠。模型的错误会被写进标注，
且写进去之后无法从数据本身分辨哪些是人标的、哪些是模型加的。

**四道安全阀**（缺一不可，全部由 4.5 强制）：

| 安全阀 | 作用 |
|---|---|
| 全票 + `conf > 0.85` 双门槛 | 单个模型的误判无法生效，且低置信度预测被挡在外面 |
| 类别对不齐即忽略 | COCO 权重跑烟火数据集时全部类别对不上，**标注一个字都不会被改** |
| `类别存疑` 永不自动执行 | 改类别号会同时污染两个类，代价最高，一律留给人工 |
| `_clean_actions.csv` 全量审计 | 每一条增删都可回溯，`kind == "add"` 可一眼筛出模型加的框 |

第二道安全阀是结构性的：它不靠报错拦截，而是「对不齐就不动」自然形成。
拿 COCO 权重跑自定义类别数据集这个最危险的误用场景，**后果是什么都不发生**，而非破坏数据。

### 8.1 前提：类别空间必须对齐

`yolo11n.pt` / `yolov8n.pt` 官方权重是 **COCO 80 类**。若数据集类别是 `fire` / `smoke`，
COCO 里没有这两类，交叉比对会退化成：

| GT 标注 | COCO 模型输出 | 比对结论 |
|---|---|---|
| fire 框 | 无检出（模型不认识火） | **疑似错标** ❌ |
| smoke 框 | 无检出 | **疑似错标** ❌ |

整个数据集的标注被全判为错。**交叉比对只在模型类别空间与数据集类别空间对齐时才有意义。**

因此权重来源支持两类，并以类别映射表打通：

- **同域自训权重**（推荐）：在该数据集或同类别同域数据上训练过的 `.pt`
- **COCO 官方权重**：仅当数据集类别落在 COCO 80 类内时有意义

### 8.2 类别映射表

`class_map.yaml`，由 `--class-map` 传入：

```yaml
# 左：数据集 data.yaml 中的类别名
# 右：模型输出的类别名；null 表示该类不参与比对
person: person
vehicle: car
fire: null
smoke: null
```

未映射（null）类别的标注框**不参与交叉比对，原样保留**，不会被记入存疑清单。

**默认行为：不传 `--class-map` 时按类别名精确匹配自动映射。**
数据集的 `fire` 自动对模型的 `fire`；匹配不上的类别自动置 null 并记 WARNING 列出。
用户自训的同域模型因此不需要写映射表 —— 那是最常见的情况。

**启动校验，全部在推理开始前完成**，避免白等几小时：

| 校验 | 失败行为 |
|---|---|
| 映射表左侧类别名都在 `data.yaml` 的 `names` 内 | 报错退出（码 5），列出未知类别名 |
| 映射表右侧非 null 类别名都在模型 `model.names` 内 | 报错退出（码 5），列出模型实际类别 |
| 至少存在一条有效映射 | **WARNING 后跳过整个交叉比对**，不报错退出 |

前两条报错是因为**配置写错了**，用户需要修正。第三条不报错，因为它不是配置错误 ——
数据集类别与模型类别天然不重叠是完全可能的情况（如用 COCO 权重跑烟火数据集）。
此时的正确行为是：

```
[WARNING] 数据集类别 ['fire', 'smoke'] 与模型类别无任何交集，
          已跳过交叉比对。标注文件不会被改动。
[WARNING] 若需比对，请改用在该数据集上训练过的权重。
```

其余 13 条清洗规则照常执行，退出码 0。**只有对齐上的类别，其标注才会被自动改动。**

### 8.3 判据：沿用原设计 `:445`

| 存疑类型 | 判据 |
|---|---|
| 疑似漏标 | 模型置信度 > 0.7 的预测，GT 中无 IoU > 0.3 的框 |
| 疑似错标 | GT 框在模型输出中完全无检出 |
| 类别存疑 | IoU > 0.5 但类别不同 |

四个阈值全部进 `DEFAULT_THRESHOLDS` 并加 `CONFIG_RULES` 校验规则，
与项目现有阈值管理方式一致，不硬编码：

| 参数名 | 默认值 | 用途 | 取值范围 |
|---|---|---|---|
| `cross_miss_conf` | 0.7 | 疑似漏标的预测置信度下限 | 0.1 ～ 0.99 |
| `cross_match_iou` | 0.3 | 判定「已被 GT 覆盖」的 IoU 下限 | 0.05 ～ 0.95 |
| `cross_cls_iou` | 0.5 | 判定「同一目标但类别不同」的 IoU 下限 | 0.1 ～ 0.99 |
| `cross_auto_conf` | **0.85** | **自动执行所需的置信度下限**（见 4.5） | 0.5 ～ 0.999 |

`cross_auto_conf` 必须 ≥ `cross_miss_conf`，否则「进清单」比「自动执行」还严格，
逻辑上说不通。这一条写进 `CONFIG_RULES` 之外的交叉校验，配置非法时启动即报错。

区间设计的含义：`conf ∈ (0.7, 0.85]` 的预测**进清单但不执行** —— 这个区间就是留给人工的。

### 8.4 多模型投票与清单格式

N 个模型各自跑完，同一处存疑被几个模型指出就记 `votes = k/N`（N 为**成功加载并跑完**的模型数）。
自动执行门槛见 4.5：`votes == N/N` 且全部 `conf > 0.85`。

`_cross_check.csv` 表头固定 9 列（取值均为合成示例）：

```
kind,rel_path,line_no,cls,conf,votes,models,bbox,auto_applied
疑似漏标,train/labels/img_a.txt,0,fire,0.91,3/3,yolo11s|yolov8m|yolov8l,0.45 0.30 0.12 0.18,true
疑似漏标,train/labels/img_d.txt,0,fire,0.78,3/3,yolo11s|yolov8m|yolov8l,0.61 0.22 0.09 0.11,false
疑似错标,train/labels/img_b.txt,4,smoke,0.02,3/3,yolo11s|yolov8m|yolov8l,,true
类别存疑,train/labels/img_c.txt,7,fire,0.88,2/3,yolo11s|yolov8m,,false
```

| 列 | 含义 |
|---|---|
| `kind` | `疑似漏标` / `疑似错标` / `类别存疑` |
| `rel_path` | 标注文件相对数据集根的路径 |
| `line_no` | 对「疑似漏标」记 0（GT 中本就没有这一行）；其余为原文件行号 |
| `cls` | 数据集类别名（已经映射表换算回数据集侧，非模型侧名称） |
| `conf` | 「疑似漏标」为预测框置信度；「疑似错标」为该 GT 位置上模型的最高响应值（接近 0 表示模型完全无反应） |
| `votes` | `k/N` 形式 |
| `models` | 指出该处的模型名，`\|` 分隔 |
| `bbox` | **仅「疑似漏标」非空**，归一化 `cx cy w h`，即将补进标注的框 |
| `auto_applied` | `true` / `false`，该行是否满足 4.5 全部条件并被自动执行 |

第二行是个典型对照：`votes` 同为 `3/3` 但 `conf = 0.78` 未过 0.85 门槛，
因此 `auto_applied = false` —— 进清单供人工看，但工具不动它。

**清单按 `auto_applied` 升序、`votes` 降序、`conf` 降序排列。**
`auto_applied = false` 的排在前面，因为**需要人看的才是重点**；
已自动执行的行留在后面，作为审计记录。

### 8.5 执行顺序：对原数据集跑，排在清洗之前

完整流程：

```
scan → score(before) → cross_check(原数据集) → clean(13 条规则 + cross_check.csv)
     → rescan → score(after)
```

理由：

1. **清洗要消费它的结论**，因此它必须先出结果 —— 这是顺序上的硬依赖
2. **清单里的行号直接对应待清洗的原文件**，`plan.py` 拿来即用，无需任何行号换算
3. 它对原数据集跑，因此清单也可脱离清洗单独使用（不传 `--clean` 时只产清单）

代价：那些即将被 `coord_oob` / `zero_wh` 删掉的坏框也会被送进模型比对，属浪费。
但这个浪费是可接受的 —— 坏框在全部标注中占比极低，而反过来（先清洗再比对）
会让清单行号与原文件对不上，`plan.py` 就没法用了。

输出位置：

| 场景 | 清单路径 |
|---|---|
| 只跑交叉比对（无 `--clean`） | `<TARGET>_cross_check.csv` |
| 同时 `--clean` | `<dst_root>/_cross_check.csv`，与另两份报告同目录 |

两种场景下清单内容一致（都是对原数据集的比对结果），只是落盘位置不同。
`--clean` 时随另两份报告一起放进输出目录，便于整体归档。

### 8.6 模块与依赖

新增两个文件。`core/model_check.py` 的文件名与职责在
`2026-08-07-yolo-quality-design.md:710` 已规划，此处实装。

| 文件 | 职责 |
|---|---|
| `core/model_check.py` | 加载模型 → 批量推理 → 与 GT 做 IoU 匹配 → 产出存疑清单 |
| `config/class_map.py` | 类别映射表的加载与三道校验 |

`ultralytics` 是**可选依赖**（`2026-08-07-yolo-quality-design.md:670` 已如此约定）：

- 不传 `--cross-model` 时**不 import**，工具在未装 ultralytics 的环境里照常跑清洗与质检
- 传了但未装 → 报错退出（码 5），给出 `pip install ultralytics`

### 8.7 不参与评分

原设计 `:468`「G 维度权重 0，不参与」保持不变。

理由：让一个受模型精度左右的指标去改总分，会破坏「≥ 60 分 ⟺ 无致命错误」
这条熔断规则的确定语义 —— 分数会变成「模型认可度」而不再是「有无致命错误」。

存疑清单单独产出，**不进 `QualityReport`**。

**但 `cross_check` 的改动会间接影响清洗后分数**：补框改变了类别分布与每图目标数分布，
删框同理，这些都会被复检的 D 维度重新统计到。这个影响是真实的、方向不定的，
报告如实呈现前后双方（见 7.4），不做修饰。

### 8.8 启动前给出耗时预估

推理是数量级最重的一环，必须让用户在开跑之前就能判断要不要等：

```
[INFO] 交叉比对：3 个模型 × 4890 张图 = 14670 次推理
[INFO] 推理设备：cuda（自动选择）
[WARNING] 预计耗时 8～25 分钟，远超前面全部环节之和
```

CPU 设备下该 WARNING 更重 —— 万张级图片在 CPU 上是小时到天级，
用户有机会当场中断改用 GPU 机器。预估基于图片数 × 模型数，给区间不给精确值。

### 8.9 失败容错

| 情况 | 行为 |
|---|---|
| 传了 `--cross-model` 但未装 `ultralytics` | 报错退出（码 5），给出安装命令 |
| 权重文件不存在 / 加载失败 | 报错退出（码 5），**在推理开始前** |
| 类别映射三道校验任一失败 | 报错退出（码 5），同样在推理前 |
| 单张图推理失败 | WARNING 跳过，不中断 —— 与 `core/scanner.py` 单图失败不中断整次扫描一致 |
| GPU OOM | 批大小降到 1 重试一次，仍失败则报错退出（码 5） |
| 多个模型中某一个跑失败 | ERROR 记录，用其余模型继续，`votes` 分母相应减少并在清单中体现 |

批大小按设备自动定（cuda 16 / cpu 4），**不提供 `--cross-batch` 参数** —— 用户不需要关心这个。

---

## 九、CLI 接口

```
python cli.py TARGET [现有参数...]
               [--clean]
               [--clean-on  ID[,ID...]]
               [--clean-off ID[,ID...]]
               [--clean-out DIR]
               [--clean-copy]
               [--clean-list-rules]
               [--cross-model PATH]          # 可重复
               [--class-map PATH]
               [--cross-device auto|cpu|cuda]
```

**清洗相关参数**

| 参数 | 说明 |
|---|---|
| `--clean` | 总开关。**不写时，全部代码路径与现在完全一致**，一个字节都不写 |
| `--clean-on` | 额外启用默认关闭的规则，逗号分隔 |
| `--clean-off` | 关闭默认启用的规则，逗号分隔 |
| `--clean-out` | 输出根目录，默认 `<TARGET>_cleaned` |
| `--clean-copy` | 强制真实拷贝，不用硬链接 |
| `--clean-list-rules` | 打印全部规则（id / 中文名 / 默认状态 / 破坏性）后直接退出，不扫描 |

`--clean-list-rules` 单列一个参数的理由：用户在下 `--clean-on` 之前需要知道有哪些 id 可写，
否则只能翻源码。

**交叉比对相关参数**（详见第八章）

| 参数 | 说明 |
|---|---|
| `--cross-model` | 权重 `.pt` 路径，**可重复传入**多个。传了即启用交叉比对，不传则完全不走该路径 |
| `--class-map` | 类别映射表 yaml，默认按类别名精确匹配自动映射 |
| `--cross-device` | `auto`（默认）/ `cpu` / `cuda`。auto 时有 CUDA 用 CUDA，否则 CPU |

只加 3 个参数。刻意砍掉的两个：

- **`--cross-batch`**：批大小按设备自动定（cuda 16 / cpu 4），OOM 时降到 1 重试一次。
  用户不需要关心这个
- **`--cross-out`**：输出路径由 8.5 的规则确定，多一个参数只会制造「清单跑哪去了」的困惑

`--clean` 与 `--cross-model` **完全解耦**，四种组合都合法：

```bash
python cli.py D                                    # 只质检
python cli.py D --clean                            # 质检 + 清洗
python cli.py D --cross-model best.pt              # 质检 + 交叉比对
python cli.py D --clean --cross-model best.pt      # 全都要
```

### 9.1 输出目录布局

```
单数据集：  TARGET = .../fire_v2
           输出   = .../fire_v2_cleaned/

批量模式：  TARGET = .../smoke_datasets/
           输出   = .../smoke_datasets_cleaned/
                       ├── fire_v2/
                       └── smoke_v3/
```

两种模式统一为 `<TARGET>_cleaned`，输出始终是 TARGET 的**兄弟**而非子目录 ——
否则批量模式下会边扫边写进自己正在遍历的目录。

**已知行为**：单数据集模式下 `fire_v2_cleaned` 落在原父目录里，之后若对该父目录跑批量质检，
`fire_v2_cleaned` 会被当成独立数据集一起检测。多数时候这正是期望的（对比清洗前后），
不想要则用 `--clean-out` 指到别处。

**不让 `discover_datasets` 自动跳过 `_cleaned` 后缀** —— 那是给现有模块塞魔法字符串，
代价大于收益。

### 9.2 错误处理

| 情况 | 行为 |
|---|---|
| 输出目录已存在 | **报错退出（码 4），绝不覆盖**，提示用户改名或删除 |
| 写盘中途失败（空间不足、权限） | 删除 `.partial` 目录，报错退出，**不留半成品** |
| `os.link()` 失败 | WARNING 后自动回退 `shutil.copy2()`，不中断 |
| 规则 id 不存在 | 立即报错，列出全部合法 id |
| 同一 id 同时出现在 `--clean-on` 与 `--clean-off` | 报错。矛盾指令不猜 |
| 写了 `--clean-on` 却没写 `--clean` | 报错。否则用户会以为清洗了，实际没有 |
| 批量模式下某个数据集清洗失败 | 记 ERROR，跳过它继续下一个，与现有 `inspect_target` 的容错一致 |

「输出目录已存在就报错」是刻意的：重跑很常见，静默覆盖上一次结果意味着
**上一次的 `_clean_actions.csv` 审计记录消失**。让用户显式删除比给个 `--clean-force` 更安全，
也少一个参数。

### 9.3 退出码

沿用现有约定并新增两个：

| 码 | 含义 |
|---|---|
| 0 | 成功 |
| 2 | 目标目录不可用 |
| 3 | 未发现数据集 |
| **4** | **清洗失败**（输出目录已存在、写盘失败、参数矛盾） |
| **5** | **交叉比对失败**（未装 ultralytics、权重加载失败、类别映射校验失败、OOM） |

4 与 5 分开而不合并的理由：脚本化调用时，「清洗失败」通常要中止后续流程，
而「交叉比对失败」时清洗产物已经生成且可用，只是少了存疑清单 —— 两者的处置完全不同。

---

## 十、测试策略与成功标准

| # | 目标 | 验证方式 |
|---|---|---|
| 1 | 每条规则各自正确 | `plan.py` 是纯函数，构造 DataFrame 逐规则单测。13 条 ScanResult 驱动的规则 ≥ 13 个测试；第 14 条 `cross_check` 另见 10.3 |
| 2 | `coord_oob` 的 IoU 分流正确 | 构造 IoU 恰好跨 0.7 两侧的框，断言一个走裁剪、一个走删行 |
| 3 | **清洗真能解除熔断** | 端到端：构造含越界框的数据集，断言 `before.fused == True`、`after.fused == False`、`after.total > before.total` |
| 4 | **不产生孤儿标注**（5.1 的不变量） | apply 后对新目录复扫，断言 `orphan_labels == []` |
| 5 | **幂等** | 对已清洗的输出再跑一次清洗，断言 `CleanPlan.file_actions` 中无任何 `rewrite` / `skip` |
| 6 | **原目录零改动** | 清洗前后对源目录做全文件 md5 快照，断言完全一致 |
| 7 | 冲突仲裁生效 | 构造 train / val 各一份的重复图，断言删的是 val 侧 |
| 8 | `data.yaml` 被拷贝 | 断言新目录 `nc_source == "data.yaml"`，否则分数不可比 |
| 9 | 不写 `--clean` 时行为不变 | 现有全部测试原样通过，无需修改 |
| 10 | `--clean-on` 未配 `--clean` 时报错 | 断言退出码 4 |
| 11 | 输出目录已存在时不覆盖 | 预先建好目录，断言退出码 4 且目录内容未变 |

### 10.1 两个最有价值的清洗断言

**第 5 条（幂等）**：清洗后的数据集再清洗若仍有动作，只有两种可能 ——
某条规则没真正修复问题，或两条规则在互相拆台。这一个断言能兜住一大类 bug。

**第 6 条（原目录零改动）**：这是对核心承诺的直接验证，不靠代码审查相信，靠测试证明。

### 10.2 交叉比对的测试策略

模型推理无法在单测里真跑（要权重文件、要几分钟）。因此 `core/model_check.py`
按副作用切三层：

| 函数 | 性质 | 测试方式 |
|---|---|---|
| `_load_models()` | 有 IO | 集成测试，可跳过 |
| `_match_predictions()` | 纯函数 | 完整单测 |
| `_build_suspect_rows()` | 纯函数 | 完整单测 |

纯函数层用构造的预测结果与 GT 直接测，不需要模型。

| # | 目标 | 验证方式 |
|---|---|---|
| 12 | IoU 匹配正确 | 构造已知 IoU 的框对，断言匹配结果 |
| 13 | 疑似漏标判定 | conf > 0.7 且无 IoU > 0.3 的 GT → 命中；conf 0.69 → 不命中 |
| 14 | 疑似错标判定 | GT 框位置模型无任何响应 → 命中 |
| 15 | 类别存疑判定 | IoU > 0.5 但类别不同 → 命中 |
| 16 | votes 聚合 | 3 模型中 2 个指出同一处 → `votes == "2/3"` |
| 17 | 清单排序 | 断言按 `votes` 降序、`conf` 降序 |
| 18 | 映射表三道校验 | 各构造一个非法映射表，断言报错且退出码 5 |
| 19 | 自动映射 | 不传 `--class-map`，同名类自动配对，未匹配类记 WARNING 并置 null |
| 20 | 全 null 映射提前失败 | 断言在推理开始前就报错退出，不浪费推理时间 |
| 21 | **可选依赖真的可选** | 不传 `--cross-model` 时断言 `sys.modules` 中无 `ultralytics` |
| 22 | 单图推理失败不中断 | 注入会抛异常的 fake predictor，断言其余图正常产出 |
| 23 | 某个模型失败后降级 | 3 个模型中 1 个推理失败，断言 `votes` 分母变 2 |
| 24 | 清单为全量 | 未达自动门槛的行仍写进清单，`auto_applied == false` |

### 10.3 `cross_check` 规则的测试（第 14 条清洗规则）

**这些测试不需要 `ultralytics`、不需要权重、不需要 GPU** —— `plan.py` 消费的是一份 CSV，
测试只需构造几行 CSV 即可（见 3.3）。

| # | 目标 | 验证方式 |
|---|---|---|
| 25 | **全票门槛生效** | `votes == 2/3` 的行不产生任何 `LineAction` |
| 26 | **置信度门槛生效** | `votes == 3/3` 但 `conf == 0.78` 的行不产生 `LineAction` |
| 27 | 疑似漏标 → 补框 | 达标行产生 `kind == "add"`、`line_no == 0` 的 `LineAction`，`new_text` 为 bbox 行 |
| 28 | 疑似错标 → 删行 | 达标行产生 `kind == "drop"` 且 `line_no` 为原行号 |
| 29 | **类别存疑永不执行** | `类别存疑` 行即使 `3/3` 且 `conf 0.99` 也不产生 `LineAction` |
| 30 | **分割数据集整条跳过** | `task_type == "segment"` 时不产生任何 `LineAction`，且记 WARNING |
| 31 | **类别对不齐即不动** | 映射表全 null 时不产生任何 `LineAction`，退出码 0，其余 13 条规则照常 |
| 32 | 执行顺序：新增在删除之后 | 同一文件既删行又补行，断言删除按原行号正确命中，补行落在末尾 |
| 33 | 冲突 3 定序 | 同一行既被 `coord_oob` 判修复又被 `cross_check` 判删，断言只记一条 `drop` |
| 34 | 补框落在被删文件上作废 | 该图被 `split_leak` 删除时，其上的 `add` 动作不写进 `_clean_actions.csv` |
| 35 | 未传 `--cross-model` 时规则不适用 | 断言 `cross_check` 不产生动作且不报错 |
| 36 | `--clean-off cross_check` 生效 | 清单照常产出，但标注文件不被该规则改动 |

### 10.4 最值得钉死的四条

**第 21 条（可选依赖真的可选）**：「ultralytics 是可选依赖」很容易在实现时被一个顶层
`import` 悄悄破坏，导致没装 ultralytics 的用户连纯清洗都跑不了。

**第 29 条（类别存疑永不执行）**：这是 4.5 里代价最高的一条约束 ——
改类别号会同时污染两个类。必须有测试挡住「顺手也自动改了吧」的实现冲动。

**第 30 + 31 条（分割跳过、对不齐不动）**：这两条是 8.0 四道安全阀里的结构性防线。
第 31 条尤其重要：它验证的正是「拿 COCO 权重跑烟火数据集」这个最危险的误用场景下，
**后果是什么都不发生**。

**第 6 条（原目录零改动）**：清洗改动量变大后，这条比之前更重要 ——
所有增删改都只发生在输出目录。

---

## 十一、运行步骤与预计执行时间

### 11.1 环境准备

```bash
cd /path/to/yolo_quality
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 仅在使用 --cross-model 时需要
pip install ultralytics
```

### 11.2 查看可用规则

```bash
python cli.py --clean-list-rules
```

### 11.3 默认规则集清洗

```bash
python cli.py /path/to/dataset --clean
```

### 11.4 调整规则

```bash
# 额外开启「删除未标注图」
python cli.py /path/to/dataset --clean --clean-on unlabeled_image

# 关掉去重，并指定输出目录
python cli.py /path/to/dataset --clean --clean-off exact_dup \
    --clean-out /data/fire_v2_clean
```

### 11.5 模型交叉比对

```bash
# 单模型，类别名自动匹配
python cli.py /path/to/dataset --cross-model runs/fire_v1/best.pt

# 多模型交叉，清洗后再比对
python cli.py /path/to/dataset --clean \
    --cross-model runs/fire_v1/best.pt \
    --cross-model runs/fire_v2/best.pt \
    --cross-model runs/fire_v3/best.pt

# COCO 官方权重 + 类别映射表，强制 CPU
python cli.py /path/to/dataset --cross-model yolo11n.pt \
    --class-map class_map.yaml --cross-device cpu
```

### 11.6 ⏱ 预计执行时间

相比现有的纯质检：

```
├─ 清洗本身：以标注文件重写为主，几乎不耗时（硬链接不复制像素）
├─ 复检扫描：与首次扫描同量级，端到端约翻倍
├─ --clean-copy 时：额外增加一次全量图片拷贝，取决于磁盘吞吐与数据集体积
└─ 万张级数据集：清洗 + 复检的增量大致等于再跑一次质检
```

交叉比对是数量级最重的一环，单列：

```
├─ 增量 = 模型数 × 图片数 × 单次推理耗时
├─ GPU（5 万张图 × 3 模型 = 15 万次推理）：约 30 分钟 ～ 2 小时
├─ CPU：万张级即为小时到天级，不建议
└─ 工具在开跑前会日志输出推理总次数、设备与耗时区间，可据此中断
```

---

## 十二、注意事项

1. **硬链接使新旧目录图片共享 inode**。若后续要对清洗结果做原地图像处理（压缩、resize），
   务必先用 `--clean-copy` 生成真实副本，否则原数据集会被连带修改。
2. **清洗改善不了图像层与分布类问题**。过暗、过曝、模糊、低信息量、分辨率异常属图像本身质量；
   类别不平衡、类别缺失、目标数分布、小中大目标占比属采集阶段问题。清洗后这些项的分数不会变。
3. **检测数据集上 `poly_broken` 不生效**。三个多边形检查项在非分割数据集判「不适用」，
   清洗跟随跳过，这是刻意的一致性，不是遗漏。
4. **`emptied_labels` 会推高新目录的「未标注图」占比**。看到复检报告里该项告警时，
   先对照 `_clean_report.csv` 的 `summary,emptied_labels` 计数确认是否为清洗所致。
5. **EXIF 尺寸不一致需人工修复**，工具不自动处理，原因见 2.1。
6. **输出目录不会被覆盖**。重跑前需手动删除或改用 `--clean-out`。
7. **`cross_check` 会真实改写标注**。这是全部 14 条规则中唯一会**新增**标注数据的规则。
   不想让模型碰标注就加 `--clean-off cross_check` —— 清单照常产出，但一行都不改。
8. **务必传入至少两个 `--cross-model`**。只传一个时 `votes` 恒为 `1/1`，全票门槛形同虚设，
   等于完全信任该模型。工具会 WARNING 但不阻止。
9. **权重必须与数据集同域**。COCO 预训练权重对 `fire` / `smoke` 无检出能力；
   好在类别对不齐时工具会 WARNING 后跳过，**标注不会被改动**（见 8.2）——
   但这也意味着你会白等一场推理却什么都没发生，开跑前先确认类别对得上。
10. **`votes 3/3` 也可能三个模型一起错**。同架构同数据训出的模型误差高度相关，
    全票不等于正确。`_clean_actions.csv` 里 `kind == "add"` 的行值得抽样人工复核。
11. **交叉比对本身不改变分数，但它的改动会**。G 维度权重为 0（见 8.7），
    但补框删框会改变类别分布与目标数分布，复检时 D 维度会重新统计到，方向不定。
12. **分割数据集上 `cross_check` 不生效**。检测模型的 bbox 无法写进多边形标注文件（见 4.6）。

---

## 十三、不做的事

明确排除在本功能范围之外，避免后续范围蔓延：

- 不做 GUI 集成（属计划 2）
- 不做 EXIF 烘焙（见 2.1）
- 不做图像层面的修复（去模糊、亮度校正、超分）—— 那是数据增强，不是质检清洗
- 不做类别合并 / 重映射 —— 属语义决策，需要人工判断
- 不做 train / val / test 重新划分 —— 会改变数据集的实验语义
- 不提供 `--clean-force` 覆盖输出目录
- 不提供跳过复检的开关
- **不自动改类别号** —— `类别存疑` 永远只进清单，理由见 4.5
- **不对分割数据集做 `cross_check`** —— 格式硬约束，理由见 4.6
- 不做模型权重的自动下载 —— 权重路径由用户显式提供
- 不让 G 维度参与评分 —— 沿用原设计「权重 0」（见 8.7）
- 不提供 `--cross-batch` / `--cross-out` 参数（见第九章）
- 不提供「只看清单不改标注」的独立开关 —— `--clean-off cross_check` 已覆盖该需求
