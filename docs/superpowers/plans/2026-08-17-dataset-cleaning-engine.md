# YOLO 数据集清洗引擎 实施计划（计划 A，共 A/B 两份）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在现有质检引擎之上增加数据集清洗能力——消费扫描产出的两张表，按 13 条规则生成动作清单，落盘到新目录（原数据集零改动），复检后给出真实的清洗前后分数对比。

**Architecture:** 三层拆分。`rules.py` 是纯常量注册表；`plan.py` 是纯函数，`ScanResult + 启用规则 → CleanPlan`（不碰磁盘，`encoding` 规则除外）；`apply.py` 是唯一有副作用的模块，`CleanPlan → 新目录 + 两份 CSV 报告`。图片用硬链接搬运，标注永远写真实新文件，先写 `.partial` 全部成功后再 `os.replace()` 改名。

**Tech Stack:** Python 3.9+、pandas、pytest（无新增第三方依赖）

**Spec:** `docs/superpowers/specs/2026-08-16-dataset-cleaning-design.md`

**后续计划:** 计划 B（模型交叉验证 + 第 14 条规则 `cross_check`）依赖本计划的 `LineAction` / `CleanPlan` / `apply`，须在本计划完成后编写。

## Global Constraints

以下为项目级约束，**每个任务的要求都隐含包含本节**：

- Python 3.9+，兼容 Linux / macOS / Windows
- 严格遵循 PEP8：缩进 4 空格，**单行不超过 80 字符**
- 变量/函数 `snake_case`，类名 `PascalCase`
- **所有函数必须有 type hints**，必要时使用 `typing`（List / Dict / Optional / Tuple / Set）
- **每个函数必须有 Google 风格 docstring**，说明参数、返回值、异常
- **单个函数不超过 50 行**，职责单一
- **禁止裸 `except`**，必须显式捕获具体异常类型（`OSError` / `IOError` / `ValueError` / `UnicodeDecodeError`）
- **禁止 `print`**，一律使用 `logging`，覆盖 INFO / WARNING / ERROR
- 所有注释与文档使用**中文**，代码标识符使用英文
- 文件操作：`os.makedirs(..., exist_ok=True)`，读写显式指定 `encoding='utf-8'`
- 每个模块入口处添加使用方法注释
- **不新增任何第三方依赖**
- **原数据集一个字节都不能改**——全部写操作只发生在输出目录
- 破坏性分级固定值：`L1` 改标注行内容、`L2` 删标注行、`L3` 整个文件不拷贝
- `coord_oob` 分流阈值固定值：裁剪后 IoU **≥ 0.7** 裁剪，`< 0.7` 删行
- 退出码：`0` 成功、`2` 目标目录不可用、`3` 未发现数据集、**`4` 清洗失败**

## 文件结构

本计划创建/修改的文件及其单一职责：

| 文件 | 职责 |
|---|---|
| `core/cleaning/__init__.py` | 包标识，空文件 |
| `core/cleaning/rules.py` | 规则注册表（13 条常量）+ `--clean-on/--clean-off` 解析 + 规则表格式化 |
| `core/cleaning/plan.py` | 数据结构（`LineAction`/`FileAction`/`CleanPlan`）+ 全部规则判定 + 计划组装。纯函数 |
| `core/cleaning/apply.py` | 落盘执行：硬链接/拷贝/重写、`.partial` 原子改名、两份 CSV 报告 |
| `cli.py`（修改） | 新增 6 个清洗参数、清洗调用、复检、前后分数对比输出 |
| `config/defaults.py`（修改） | 新增 `CLEAN_REPORT_NAME` / `CLEAN_ACTIONS_NAME` / `PARTIAL_SUFFIX` 常量 |
| `tests/test_clean_rules.py` | 规则注册表与开关解析测试 |
| `tests/test_clean_plan_line.py` | 行级规则测试（`coord_oob` 及其余删行规则） |
| `tests/test_clean_plan_file.py` | 文件级规则、冲突仲裁测试 |
| `tests/test_clean_encoding.py` | `encoding` 规则（唯一回读原文件）测试 |
| `tests/test_clean_assemble.py` | 计划组装、执行顺序、辅助文件拷贝、不变量测试 |
| `tests/test_clean_apply.py` | 落盘、硬链接回退、`.partial` 原子性测试 |
| `tests/test_clean_report.py` | 两份 CSV 报告格式测试 |
| `tests/test_clean_e2e.py` | 端到端：解除熔断、幂等、原目录零改动 |

## 规则清单（本计划实现全部 13 条）

| # | rule_id | 动作 | 破坏性 | 默认 | 实现于 |
|---|---|---|:---:|:---:|---|
| 1 | `coord_oob` | 裁剪后 IoU ≥ 0.7 裁剪，否则删行 | L1/L2 | 开 | Task 2 |
| 2 | `class_oob` | 删行（`cls >= nc` 或类别号为负） | L2 | 开 | Task 3 |
| 3 | `bad_format` | 删行（`lex`/`token`/`poly_odd`） | L2 | 开 | Task 3 |
| 4 | `zero_wh` | 删行（`zero_wh`） | L2 | 开 | Task 3 |
| 5 | `poly_broken` | 删行（`poly_few`/`poly_zero`/`poly_self`） | L2 | 开 | Task 3 |
| 6 | `dup_box` | 同图同类 IoU > 阈值只留一个 | L2 | 开 | Task 3 |
| 7 | `tiny_box` | 删行（`px_area < anno_min_pixel`） | L2 | 关 | Task 3 |
| 8 | `orphan_label` | 孤儿标注文件不拷贝 | L3 | 开 | Task 4 |
| 9 | `exact_dup` | md5 相同只留一张 | L3 | 开 | Task 4 |
| 10 | `split_leak` | 只删 val/test 侧 | L3 | 开 | Task 4 |
| 11 | `near_dup` | pHash 汉明距离内只留一张 | L3 | 关 | Task 4 |
| 12 | `unlabeled_image` | 图与标注一并不拷贝 | L3 | 关 | Task 4 |
| 13 | `encoding` | 回读转码，重写为 UTF-8 无 BOM | L1 | 开 | Task 5 |

---

## Task 1: 规则注册表与开关解析

**Files:**
- Create: `core/cleaning/__init__.py`
- Create: `core/cleaning/rules.py`
- Test: `tests/test_clean_rules.py`

**Interfaces:**
- Consumes: 无（本任务不依赖其他任务）
- Produces:
  - `CleanRule` 冻结数据类，字段 `rule_id: str` / `name: str` / `default_on: bool` / `level: str` / `needs_reread: bool`
  - `CLEAN_RULES: Tuple[CleanRule, ...]` —— 13 条规则常量
  - `RULE_BY_ID: Dict[str, CleanRule]`
  - `resolve_enabled_rules(on: Optional[List[str]], off: Optional[List[str]]) -> List[str]`
  - `format_rules_table() -> str`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_clean_rules.py`：

```python
# -*- coding: utf-8 -*-
"""清洗规则注册表与开关解析测试。"""
import pytest

from core.cleaning.rules import (
    CLEAN_RULES,
    RULE_BY_ID,
    format_rules_table,
    resolve_enabled_rules,
)


def test_rule_count():
    """规则表固定 13 条。"""
    assert len(CLEAN_RULES) == 13


def test_default_on_off_split():
    """10 条默认启用，3 条默认关闭。"""
    on = [r for r in CLEAN_RULES if r.default_on]
    off = [r for r in CLEAN_RULES if not r.default_on]
    assert len(on) == 10
    assert len(off) == 3
    assert {r.rule_id for r in off} == {
        "near_dup", "unlabeled_image", "tiny_box"}


def test_rule_ids_unique():
    """rule_id 不重复，且索引字典与元组等长。"""
    ids = [r.rule_id for r in CLEAN_RULES]
    assert len(ids) == len(set(ids))
    assert len(RULE_BY_ID) == len(CLEAN_RULES)


def test_only_encoding_needs_reread():
    """needs_reread 当前仅 encoding 一条为 True。"""
    hit = [r.rule_id for r in CLEAN_RULES if r.needs_reread]
    assert hit == ["encoding"]


def test_levels_are_valid():
    """破坏性等级只能取 L1 / L2 / L3 / L1/L2。"""
    valid = {"L1", "L2", "L3", "L1/L2"}
    for rule in CLEAN_RULES:
        assert rule.level in valid, rule.rule_id


def test_resolve_default():
    """不传开关时返回全部默认启用的规则。"""
    got = resolve_enabled_rules(None, None)
    assert len(got) == 10
    assert "near_dup" not in got


def test_resolve_turn_on():
    """clean-on 追加默认关闭的规则。"""
    got = resolve_enabled_rules(["unlabeled_image"], None)
    assert len(got) == 11
    assert "unlabeled_image" in got


def test_resolve_turn_off():
    """clean-off 关闭默认启用的规则。"""
    got = resolve_enabled_rules(None, ["exact_dup"])
    assert len(got) == 9
    assert "exact_dup" not in got


def test_resolve_result_is_sorted_by_registry_order():
    """返回顺序与注册表顺序一致，保证结果可重现。"""
    got = resolve_enabled_rules(["tiny_box"], None)
    order = [r.rule_id for r in CLEAN_RULES]
    assert got == [rid for rid in order if rid in set(got)]


def test_resolve_unknown_id_raises():
    """未知 rule_id 报错并列出全部合法 id。"""
    with pytest.raises(ValueError) as exc:
        resolve_enabled_rules(["no_such_rule"], None)
    msg = str(exc.value)
    assert "no_such_rule" in msg
    assert "coord_oob" in msg


def test_resolve_conflict_raises():
    """同一 id 同时出现在 on 与 off 时报错，不猜测意图。"""
    with pytest.raises(ValueError) as exc:
        resolve_enabled_rules(["tiny_box"], ["tiny_box"])
    assert "tiny_box" in str(exc.value)


def test_format_rules_table_lists_all():
    """规则表格式化输出含全部 13 条与默认状态标记。"""
    text = format_rules_table()
    for rule in CLEAN_RULES:
        assert rule.rule_id in text
        assert rule.name in text
    assert "开" in text and "关" in text
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_clean_rules.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'core.cleaning'`

- [ ] **Step 3: 创建包标识文件**

创建 `core/cleaning/__init__.py`，内容为空文件（0 字节）。

- [ ] **Step 4: 实现规则注册表**

创建 `core/cleaning/rules.py`：

```python
# -*- coding: utf-8 -*-
"""清洗规则注册表与命令行开关解析。

使用方法：
    from core.cleaning.rules import resolve_enabled_rules
    enabled = resolve_enabled_rules(on=["tiny_box"], off=["exact_dup"])

设计说明：规则表是纯常量，不含任何判定逻辑。判定在 plan.py 中按
rule_id 分发。这样 `--clean-list-rules` 不需要加载 pandas 与扫描
结果，也让「有哪些规则」与「规则怎么做」两件事互不牵连。
"""
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

LEVEL_L1 = "L1"          # 改标注行内容
LEVEL_L2 = "L2"          # 删标注行
LEVEL_L3 = "L3"          # 整个文件不拷贝
LEVEL_L1_L2 = "L1/L2"    # 视损伤程度二选一


@dataclass(frozen=True)
class CleanRule:
    """一条清洗规则的静态定义。

    Attributes:
        rule_id: CLI 使用的英文 id，如 "coord_oob"。
        name: 中文名，与质检检查项名称对齐。
        default_on: 是否默认启用。
        level: 破坏性等级，取 LEVEL_* 之一。
        needs_reread: 是否需要回读原文件。非 UTF-8 文件的行不会
            出现在 boxes_df 中，这类规则无法从表驱动。
    """

    rule_id: str
    name: str
    default_on: bool
    level: str
    needs_reread: bool = False


CLEAN_RULES: Tuple[CleanRule, ...] = (
    CleanRule("coord_oob", "归一化坐标越界", True, LEVEL_L1_L2),
    CleanRule("class_oob", "类别号越界", True, LEVEL_L2),
    CleanRule("bad_format", "txt 格式错误", True, LEVEL_L2),
    CleanRule("zero_wh", "零面积或负宽高框", True, LEVEL_L2),
    CleanRule("poly_broken", "多边形破损", True, LEVEL_L2),
    CleanRule("dup_box", "同类重复框与包含框", True, LEVEL_L2),
    CleanRule("orphan_label", "有标注无图片", True, LEVEL_L3),
    CleanRule("encoding", "文件编码异常", True, LEVEL_L1,
              needs_reread=True),
    CleanRule("exact_dup", "精确重复", True, LEVEL_L3),
    CleanRule("split_leak", "跨划分图像泄漏", True, LEVEL_L3),
    CleanRule("near_dup", "近似重复", False, LEVEL_L3),
    CleanRule("unlabeled_image", "未标注图", False, LEVEL_L3),
    CleanRule("tiny_box", "极小目标", False, LEVEL_L2),
)

RULE_BY_ID: Dict[str, CleanRule] = {r.rule_id: r for r in CLEAN_RULES}

_ALL_IDS: Tuple[str, ...] = tuple(r.rule_id for r in CLEAN_RULES)


def _check_known(ids: List[str]) -> None:
    """校验 rule_id 全部存在于注册表中。

    Args:
        ids: 待校验的 rule_id 列表。

    Raises:
        ValueError: 存在未知 rule_id，错误信息列出全部合法 id。
    """
    unknown = [i for i in ids if i not in RULE_BY_ID]
    if unknown:
        raise ValueError(
            f"未知的清洗规则 {unknown}；"
            f"可用规则为 {list(_ALL_IDS)}")


def resolve_enabled_rules(on: Optional[List[str]],
                          off: Optional[List[str]]) -> List[str]:
    """按开关覆盖计算最终启用的规则集合。

    返回顺序与注册表顺序一致，使得同一组参数每次得到相同结果，
    清洗动作因此可重现。

    Args:
        on: 额外启用的规则 id 列表，None 表示无。
        off: 关闭的规则 id 列表，None 表示无。

    Returns:
        启用的 rule_id 列表，按注册表顺序排列。

    Raises:
        ValueError: 存在未知 rule_id，或同一 id 同时出现在 on 与
            off 中。
    """
    on_ids = list(on or [])
    off_ids = list(off or [])
    _check_known(on_ids + off_ids)

    both = sorted(set(on_ids) & set(off_ids))
    if both:
        raise ValueError(
            f"规则 {both} 同时出现在 --clean-on 与 --clean-off 中，"
            f"指令矛盾，请只保留一处")

    enabled = {r.rule_id for r in CLEAN_RULES if r.default_on}
    enabled |= set(on_ids)
    enabled -= set(off_ids)
    return [rid for rid in _ALL_IDS if rid in enabled]


def format_rules_table() -> str:
    """把规则注册表格式化为可直接打印的文本表。

    Returns:
        多行字符串，含表头与 13 行规则明细。
    """
    header = f"{'规则 id':<18}{'默认':<6}{'破坏性':<8}中文名"
    lines = [header, "-" * 60]
    for rule in CLEAN_RULES:
        mark = "开" if rule.default_on else "关"
        lines.append(
            f"{rule.rule_id:<18}{mark:<6}{rule.level:<8}{rule.name}")
    return "\n".join(lines)
```

- [ ] **Step 5: 运行测试确认通过**

Run: `python -m pytest tests/test_clean_rules.py -v`
Expected: PASS，12 passed

- [ ] **Step 6: 提交**

```bash
git add core/cleaning/__init__.py core/cleaning/rules.py \
        tests/test_clean_rules.py
git commit -m "feat: 清洗规则注册表与开关解析"
```

---

## Task 2: 清洗数据结构与 `coord_oob` 分流

**Files:**
- Create: `core/cleaning/plan.py`
- Test: `tests/test_clean_plan_line.py`

**Interfaces:**
- Consumes: 无（本任务只建立数据结构，规则分发在 Task 6）
- Produces:
  - `LineAction` 冻结数据类：`line_no: int` / `rule_id: str` / `kind: str` / `old_text: str = ""` / `new_text: str = ""`
  - `FileAction` 数据类：`src: Path` / `rel_path: Path` / `kind: str` / `rule_ids: List[str]` / `line_actions: List[LineAction]`
  - `CleanPlan` 数据类：`dataset_name: str` / `src_root: Path` / `dst_root: Path` / `enabled_rules: List[str]` / `file_actions: List[FileAction]`
  - `KIND_MODIFY = "modify"` / `KIND_DROP = "drop"` / `KIND_LINK = "link"` / `KIND_REWRITE = "rewrite"` / `KIND_SKIP = "skip"`
  - `SPLIT_PRIORITY: Dict[str, int]` / `_SPLIT_FALLBACK: int`（Task 4 消费）
  - `_FORMAT_ERROR_CODES` / `_POLY_BROKEN_CODES` 错误码分组常量（Task 6 消费）
  - `BoxAction = Tuple[int, LineAction]` 类型别名（`img_id`, 动作）
  - `clip_box(x_c, y_c, w, h) -> Optional[Tuple[float, float, float, float]]`
  - `clip_iou(x_c, y_c, w, h) -> float`
  - `format_bbox_line(cls: int, x_c: float, y_c: float, w: float, h: float) -> str`
  - `rule_coord_oob(boxes: pd.DataFrame) -> List[BoxAction]`

**关于 `old_text`：** `plan.py` 是纯函数、不读文件，因此它产出的 `LineAction.old_text` 一律为空串。原始行内容由 `apply.py` 在读取标注文件时按 `line_no` 回填，仅用于写审计文件 `_clean_actions.csv`。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_clean_plan_line.py`：

```python
# -*- coding: utf-8 -*-
"""行级清洗规则测试：坐标越界分流。"""
import pandas as pd
import pytest

from core.cleaning.plan import (
    KIND_DROP,
    KIND_MODIFY,
    clip_box,
    clip_iou,
    format_bbox_line,
    rule_coord_oob,
)

_BOX_COLS = ["box_id", "img_id", "cls", "x_c", "y_c", "w", "h",
             "px_area", "is_out_of_bound", "line_no",
             "error_code", "shape_type"]


def _boxes(rows):
    """构造最小可用的 boxes_df。

    Args:
        rows: 字典列表，每个字典对应一个标注框。

    Returns:
        含清洗所需列的 DataFrame，缺失字段填默认值。
    """
    if not rows:
        return pd.DataFrame(columns=_BOX_COLS)
    filled = []
    for row in rows:
        item = {"box_id": 0, "img_id": 0, "cls": 0, "x_c": 0.0,
                "y_c": 0.0, "w": 0.0, "h": 0.0, "px_area": 0.0,
                "is_out_of_bound": False, "line_no": 1,
                "error_code": "", "shape_type": "bbox"}
        item.update(row)
        filled.append(item)
    return pd.DataFrame(filled)[_BOX_COLS]


def test_clip_box_trims_to_unit_square():
    """贴边溢出的框被裁剪回 [0, 1]。"""
    got = clip_box(0.98, 0.5, 0.06, 0.2)
    assert got is not None
    new_xc, new_yc, new_w, new_h = got
    assert new_w == pytest.approx(0.05)
    assert new_xc == pytest.approx(0.975)
    assert new_yc == pytest.approx(0.5)
    assert new_h == pytest.approx(0.2)


def test_clip_box_returns_none_when_fully_outside():
    """整个框在图外时无法裁剪，返回 None。"""
    assert clip_box(1.80, 0.5, 0.30, 0.4) is None


def test_clip_iou_slight_overflow_above_threshold():
    """溢出很少时裁剪后 IoU 高，应走裁剪分支。"""
    assert clip_iou(0.98, 0.5, 0.06, 0.2) == pytest.approx(
        0.05 / 0.06)


def test_clip_iou_fully_outside_is_zero():
    """整框在外时 IoU 为 0。"""
    assert clip_iou(1.80, 0.5, 0.30, 0.4) == 0.0


def test_format_bbox_line_six_decimals():
    """标注行按 6 位小数格式化，类别号为整数。"""
    got = format_bbox_line(2, 0.975, 0.5, 0.05, 0.2)
    assert got == "2 0.975000 0.500000 0.050000 0.200000"


def test_coord_oob_slight_overflow_is_modified():
    """裁剪后 IoU >= 0.7 的框被裁剪保留。"""
    boxes = _boxes([{
        "box_id": 1, "img_id": 10, "cls": 0,
        "x_c": 0.98, "y_c": 0.5, "w": 0.06, "h": 0.2,
        "is_out_of_bound": True, "line_no": 7,
    }])
    actions = rule_coord_oob(boxes)
    assert len(actions) == 1
    img_id, act = actions[0]
    assert img_id == 10
    assert act.kind == KIND_MODIFY
    assert act.line_no == 7
    assert act.rule_id == "coord_oob"
    assert act.new_text.startswith("0 0.975000")


def test_coord_oob_severe_overflow_is_dropped():
    """裁剪后 IoU < 0.7 的框被删行，绝不裁剪成错框。"""
    boxes = _boxes([{
        "box_id": 1, "img_id": 10, "cls": 1,
        "x_c": 1.80, "y_c": 0.5, "w": 0.30, "h": 0.4,
        "is_out_of_bound": True, "line_no": 2,
    }])
    actions = rule_coord_oob(boxes)
    assert len(actions) == 1
    _, act = actions[0]
    assert act.kind == KIND_DROP
    assert act.new_text == ""


def test_coord_oob_threshold_boundary_keeps_box():
    """IoU 恰好等于 0.7 时按「>= 0.7 裁剪」保留该框。"""
    # w=0.10，右侧溢出 0.03，裁剪后宽 0.07，IoU = 0.7
    boxes = _boxes([{
        "box_id": 1, "img_id": 10, "cls": 0,
        "x_c": 0.98, "y_c": 0.5, "w": 0.10, "h": 0.2,
        "is_out_of_bound": True, "line_no": 1,
    }])
    actions = rule_coord_oob(boxes)
    _, act = actions[0]
    assert act.kind == KIND_MODIFY


def test_coord_oob_ignores_in_bound_boxes():
    """未越界的框不产生任何动作。"""
    boxes = _boxes([{
        "box_id": 1, "img_id": 10, "cls": 0,
        "x_c": 0.5, "y_c": 0.5, "w": 0.2, "h": 0.2,
        "is_out_of_bound": False, "line_no": 1,
    }])
    assert rule_coord_oob(boxes) == []


def test_coord_oob_skips_polygon_rows():
    """多边形行不做 bbox 裁剪，交由 poly_broken 处理。"""
    boxes = _boxes([{
        "box_id": 1, "img_id": 10, "cls": 0,
        "x_c": 1.2, "y_c": 0.5, "w": 0.2, "h": 0.2,
        "is_out_of_bound": True, "line_no": 1,
        "shape_type": "poly",
    }])
    assert rule_coord_oob(boxes) == []


def test_coord_oob_empty_frame():
    """空表不报错，返回空列表。"""
    assert rule_coord_oob(_boxes([])) == []
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_clean_plan_line.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'core.cleaning.plan'`

- [ ] **Step 3: 实现数据结构与 `coord_oob`**

创建 `core/cleaning/plan.py`：

```python
# -*- coding: utf-8 -*-
"""清洗计划生成：纯函数，消费扫描结果产出动作清单。

使用方法：
    from core.cleaning.plan import build_plan
    plan = build_plan(result, dst_root, enabled_rules, thresholds)
    print(len(plan.file_actions))

设计说明：本模块不碰磁盘（rule_encoding 除外，见其 docstring），
因此每条规则都能用构造的 DataFrame 完整单测，不需要在磁盘上摆真
实数据集。LineAction.old_text 一律留空，由 apply.py 读原文件时回填，
仅用于写审计文件。
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

import pandas as pd

from core.labels import (
    ERR_POLY_FEW,
    ERR_POLY_ODD,
    ERR_POLY_SELF,
    ERR_POLY_ZERO,
    ERR_LEX,
    ERR_TOKEN,
    ERR_ZERO_WH,
)

logger = logging.getLogger(__name__)

# 错误码分组。引用 core/labels.py 的常量而非字符串字面量——
# 常量值一旦改动，字面量会让清洗静默失效（不报错、也不再命中）。
_FORMAT_ERROR_CODES = (ERR_LEX, ERR_TOKEN, ERR_POLY_ODD)
_POLY_BROKEN_CODES = (ERR_POLY_FEW, ERR_POLY_SELF, ERR_POLY_ZERO)

# ===== 行级动作类型 =====
KIND_MODIFY = "modify"    # 改写本行
KIND_DROP = "drop"        # 删除本行

# ===== 文件级动作类型 =====
KIND_LINK = "link"        # 硬链接原样搬运
KIND_REWRITE = "rewrite"  # 写入新内容
KIND_SKIP = "skip"        # 不拷贝

# 裁剪后与原框的 IoU 不低于此值则裁剪保留，否则删行。
# 低于该值说明框已严重错位，裁剪出来的框位置是错的，
# 留下它比删掉更有害——等于亲手制造一个错误标注。
COORD_CLIP_MIN_IOU = 0.7

# 标注行浮点数保留位数。YOLO 生态通用 6 位，足以表达 4K 图像上
# 的亚像素精度，同时避免科学计数法混进标注文件。
_COORD_PRECISION = 6

# 跨划分泄漏时保留哪一侧：数值小者保留。
# 保 train 删 val/test，因为泄漏的危害是验证指标虚高，
# 删掉验证侧的重复图即可解除，而删训练侧会白白损失训练数据。
SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}
_SPLIT_FALLBACK = 99


@dataclass(frozen=True)
class LineAction:
    """标注文件中某一行的动作。

    Attributes:
        line_no: 原文件中的行号，从 1 开始。
        rule_id: 触发该动作的规则 id。
        kind: KIND_MODIFY 或 KIND_DROP。
        old_text: 原始行内容。plan 阶段留空，由 apply 阶段回填。
        new_text: 新行内容，kind 为 KIND_DROP 时为空串。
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
        kind: KIND_LINK / KIND_REWRITE / KIND_SKIP 之一。
        rule_ids: 触发该动作的规则 id 列表，KIND_LINK 时为空。
        line_actions: 行级动作列表，仅 KIND_REWRITE 时非空。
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
    enabled_rules: List[str] = field(default_factory=list)
    file_actions: List[FileAction] = field(default_factory=list)


BoxAction = Tuple[int, LineAction]


def clip_box(x_c: float, y_c: float, w: float, h: float
             ) -> Optional[Tuple[float, float, float, float]]:
    """把归一化框裁剪到 [0, 1] 区间。

    Args:
        x_c: 中心点 x，归一化。
        y_c: 中心点 y，归一化。
        w: 框宽，归一化。
        h: 框高，归一化。

    Returns:
        裁剪后的 (x_c, y_c, w, h)；框与 [0, 1] 无交集时返回 None。
    """
    x_1, y_1 = x_c - w / 2.0, y_c - h / 2.0
    x_2, y_2 = x_c + w / 2.0, y_c + h / 2.0
    c_x1, c_y1 = max(0.0, x_1), max(0.0, y_1)
    c_x2, c_y2 = min(1.0, x_2), min(1.0, y_2)
    if c_x2 <= c_x1 or c_y2 <= c_y1:
        return None
    new_w, new_h = c_x2 - c_x1, c_y2 - c_y1
    return (c_x1 + new_w / 2.0, c_y1 + new_h / 2.0, new_w, new_h)


def clip_iou(x_c: float, y_c: float, w: float, h: float) -> float:
    """计算裁剪后的框与原框的 IoU。

    裁剪框必定是原框的子集，因此交集即裁剪框面积，并集即原框面积，
    无需一般化的 IoU 公式。

    Args:
        x_c: 中心点 x，归一化。
        y_c: 中心点 y，归一化。
        w: 框宽，归一化。
        h: 框高，归一化。

    Returns:
        [0, 1] 区间的 IoU；原框面积非正时返回 0.0。
    """
    origin = w * h
    if origin <= 0:
        return 0.0
    clipped = clip_box(x_c, y_c, w, h)
    if clipped is None:
        return 0.0
    return (clipped[2] * clipped[3]) / origin


def format_bbox_line(cls: int, x_c: float, y_c: float,
                     w: float, h: float) -> str:
    """把检测框格式化为一行 YOLO 标注文本。

    Args:
        cls: 类别号。
        x_c: 中心点 x，归一化。
        y_c: 中心点 y，归一化。
        w: 框宽，归一化。
        h: 框高，归一化。

    Returns:
        形如 "0 0.975000 0.500000 0.050000 0.200000" 的字符串。
    """
    nums = " ".join(f"{v:.{_COORD_PRECISION}f}"
                    for v in (x_c, y_c, w, h))
    return f"{int(cls)} {nums}"


def rule_coord_oob(boxes: pd.DataFrame) -> List[BoxAction]:
    """坐标越界规则：按损伤程度分流为裁剪或删行。

    裁剪后 IoU >= COORD_CLIP_MIN_IOU 说明只是贴边溢出，裁剪保留；
    低于该值说明框已严重错位，裁剪出来的位置是错的，删行处理。
    多边形行不参与，由 poly_broken 规则覆盖。

    Args:
        boxes: boxes_df，需含 is_out_of_bound / shape_type /
            cls / x_c / y_c / w / h / img_id / line_no 列。

    Returns:
        (img_id, LineAction) 列表，按 img_id 与 line_no 升序。
    """
    if boxes.empty:
        return []
    hit = boxes[boxes["is_out_of_bound"].astype(bool)
                & (boxes["shape_type"].astype(str) == "bbox")]
    actions: List[BoxAction] = []
    for _, row in hit.iterrows():
        x_c, y_c = float(row["x_c"]), float(row["y_c"])
        w, h = float(row["w"]), float(row["h"])
        line_no = int(row["line_no"])
        if clip_iou(x_c, y_c, w, h) >= COORD_CLIP_MIN_IOU:
            new_box = clip_box(x_c, y_c, w, h)
            action = LineAction(
                line_no=line_no, rule_id="coord_oob",
                kind=KIND_MODIFY,
                new_text=format_bbox_line(int(row["cls"]),
                                          *new_box))
        else:
            action = LineAction(line_no=line_no,
                                rule_id="coord_oob",
                                kind=KIND_DROP)
        actions.append((int(row["img_id"]), action))
    actions.sort(key=lambda pair: (pair[0], pair[1].line_no))
    return actions
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_clean_plan_line.py -v`
Expected: PASS，11 passed

- [ ] **Step 5: 提交**

```bash
git add core/cleaning/plan.py tests/test_clean_plan_line.py
git commit -m "feat: 清洗数据结构与坐标越界分流规则"
```

---

## Task 3: 其余行级删除规则

**Files:**
- Modify: `core/cleaning/plan.py`（追加函数）
- Test: `tests/test_clean_plan_line.py`（追加测试）

**Interfaces:**
- Consumes: Task 2 的 `LineAction` / `KIND_DROP` / `BoxAction`
- Produces:
  - `rule_by_error_code(boxes: pd.DataFrame, rule_id: str, codes: Tuple[str, ...]) -> List[BoxAction]`
  - `rule_class_oob(boxes: pd.DataFrame, nc: int, nc_source: str) -> List[BoxAction]`
  - `rule_tiny_box(boxes: pd.DataFrame, min_pixel: int) -> List[BoxAction]`
  - `rule_dup_box(boxes: pd.DataFrame, iou_thresh: float) -> List[BoxAction]`
  - `bbox_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float`

- [ ] **Step 1: 追加失败测试**

在 `tests/test_clean_plan_line.py` 的 import 区追加：

```python
from core.cleaning.plan import (
    bbox_iou,
    rule_by_error_code,
    rule_class_oob,
    rule_dup_box,
    rule_tiny_box,
)
from core.labels import (
    ERR_LEX,
    ERR_NEG_CLS,
    ERR_POLY_FEW,
    ERR_POLY_ODD,
    ERR_POLY_SELF,
    ERR_POLY_ZERO,
    ERR_TOKEN,
    ERR_ZERO_WH,
)

_FORMAT_CODES = (ERR_LEX, ERR_TOKEN, ERR_POLY_ODD)
_POLY_CODES = (ERR_POLY_FEW, ERR_POLY_SELF, ERR_POLY_ZERO)
```

在文件末尾追加：

```python
def test_by_error_code_drops_matching_rows():
    """命中错误码的行被删除，未命中的不动。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 5, "line_no": 1,
         "error_code": ERR_LEX},
        {"box_id": 2, "img_id": 5, "line_no": 2,
         "error_code": ""},
        {"box_id": 3, "img_id": 6, "line_no": 4,
         "error_code": ERR_TOKEN},
    ])
    actions = rule_by_error_code(boxes, "bad_format",
                                 _FORMAT_CODES)
    assert [(i, a.line_no) for i, a in actions] == [(5, 1), (6, 4)]
    assert all(a.kind == KIND_DROP for _, a in actions)
    assert all(a.rule_id == "bad_format" for _, a in actions)


def test_zero_wh_uses_its_own_rule_id():
    """零宽高走同一通用函数但 rule_id 独立，便于审计归因。"""
    boxes = _boxes([{"box_id": 1, "img_id": 5, "line_no": 3,
                     "error_code": ERR_ZERO_WH}])
    actions = rule_by_error_code(boxes, "zero_wh", (ERR_ZERO_WH,))
    assert actions[0][1].rule_id == "zero_wh"


def test_poly_broken_covers_three_codes():
    """多边形破损覆盖顶点不足、面积为零、自交叉三种错误码。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 1, "line_no": 1,
         "error_code": ERR_POLY_FEW},
        {"box_id": 2, "img_id": 1, "line_no": 2,
         "error_code": ERR_POLY_SELF},
        {"box_id": 3, "img_id": 1, "line_no": 3,
         "error_code": ERR_POLY_ZERO},
    ])
    actions = rule_by_error_code(boxes, "poly_broken", _POLY_CODES)
    assert len(actions) == 3


def test_class_oob_drops_over_range():
    """类别号 >= nc 的行被删除。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 2, "cls": 5, "line_no": 1},
        {"box_id": 2, "img_id": 2, "cls": 1, "line_no": 2},
    ])
    actions = rule_class_oob(boxes, nc=3, nc_source="data.yaml")
    assert [(i, a.line_no) for i, a in actions] == [(2, 1)]


def test_class_oob_drops_negative_class():
    """类别号为负同样删除。"""
    boxes = _boxes([{"box_id": 1, "img_id": 2, "cls": -1,
                     "line_no": 1, "error_code": ERR_NEG_CLS}])
    actions = rule_class_oob(boxes, nc=3, nc_source="data.yaml")
    assert len(actions) == 1


def test_class_oob_skipped_without_authoritative_nc():
    """无权威 nc 时整条规则跳过，避免按推断值误删合法框。"""
    boxes = _boxes([{"box_id": 1, "img_id": 2, "cls": 5,
                     "line_no": 1}])
    assert rule_class_oob(boxes, nc=3, nc_source="inferred") == []


def test_tiny_box_drops_below_min_pixel():
    """像素面积低于阈值的框被删除。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 3, "px_area": 20.0, "line_no": 1},
        {"box_id": 2, "img_id": 3, "px_area": 80.0, "line_no": 2},
    ])
    actions = rule_tiny_box(boxes, min_pixel=50)
    assert [(i, a.line_no) for i, a in actions] == [(3, 1)]


def test_bbox_iou_identical_boxes():
    """完全重合的框 IoU 为 1。"""
    box = (0.5, 0.5, 0.2, 0.2)
    assert bbox_iou(box, box) == pytest.approx(1.0)


def test_bbox_iou_disjoint_boxes():
    """不相交的框 IoU 为 0。"""
    assert bbox_iou((0.1, 0.1, 0.1, 0.1),
                    (0.9, 0.9, 0.1, 0.1)) == 0.0


def test_dup_box_keeps_first_line():
    """同图同类高 IoU 重复框保留行号最小的一个，删其余。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 7, "cls": 0, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 3},
        {"box_id": 2, "img_id": 7, "cls": 0, "x_c": 0.501,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 9},
    ])
    actions = rule_dup_box(boxes, iou_thresh=0.95)
    assert [(i, a.line_no) for i, a in actions] == [(7, 9)]


def test_dup_box_ignores_different_class():
    """类别不同的重叠框不算重复，位置重合是合理的。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 7, "cls": 0, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 1},
        {"box_id": 2, "img_id": 7, "cls": 1, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 2},
    ])
    assert rule_dup_box(boxes, iou_thresh=0.95) == []


def test_dup_box_deterministic_across_runs():
    """相同输入两次调用结果完全一致，保证清洗可重现。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 7, "cls": 0, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 5},
        {"box_id": 2, "img_id": 7, "cls": 0, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 2},
        {"box_id": 3, "img_id": 7, "cls": 0, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 8},
    ])
    first = rule_dup_box(boxes, iou_thresh=0.95)
    second = rule_dup_box(boxes, iou_thresh=0.95)
    assert first == second
    # 保留 line_no 最小的 2，删 5 与 8
    assert [a.line_no for _, a in first] == [5, 8]
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_clean_plan_line.py -v`
Expected: FAIL，`ImportError: cannot import name 'rule_by_error_code'`

- [ ] **Step 3: 实现其余行级规则**

在 `core/cleaning/plan.py` 的 `rule_coord_oob` 之后追加：

```python
def rule_by_error_code(boxes: pd.DataFrame, rule_id: str,
                       codes: Tuple[str, ...]) -> List[BoxAction]:
    """按错误码集合删除标注行的通用规则。

    bad_format / zero_wh / poly_broken 三条规则共用本函数，只是
    错误码集合与 rule_id 不同。rule_id 分开传入使审计文件能归因
    到具体规则，而不是笼统的「格式错误」。

    Args:
        boxes: boxes_df，需含 error_code / img_id / line_no 列。
        rule_id: 归因用的规则 id。
        codes: 命中的错误码元组。

    Returns:
        (img_id, LineAction) 列表，按 img_id 与 line_no 升序。
    """
    if boxes.empty:
        return []
    hit = boxes[boxes["error_code"].astype(str).isin(codes)]
    actions = [
        (int(row["img_id"]),
         LineAction(line_no=int(row["line_no"]), rule_id=rule_id,
                    kind=KIND_DROP))
        for _, row in hit.iterrows()
    ]
    actions.sort(key=lambda pair: (pair[0], pair[1].line_no))
    return actions


def rule_class_oob(boxes: pd.DataFrame, nc: int,
                   nc_source: str) -> List[BoxAction]:
    """类别号越界规则：删除超出 [0, nc) 的标注行。

    nc_source 不是 "data.yaml" 时整条规则跳过。没有权威类别数时
    按推断值删框会误删合法标注——质检层在同样条件下判「不适用」
    （core/metrics/label_validity.py:107），清洗必须跟随。

    Args:
        boxes: boxes_df，需含 cls / img_id / line_no 列。
        nc: 权威类别总数。
        nc_source: 类别数来源，"data.yaml" 或 "inferred"。

    Returns:
        (img_id, LineAction) 列表；跳过时为空列表。
    """
    if boxes.empty:
        return []
    if nc_source != "data.yaml":
        logger.info("class_oob 跳过：nc 来源为 %s，无权威类别数",
                    nc_source)
        return []
    cls_col = boxes["cls"].astype(int)
    hit = boxes[(cls_col >= int(nc)) | (cls_col < 0)]
    actions = [
        (int(row["img_id"]),
         LineAction(line_no=int(row["line_no"]),
                    rule_id="class_oob", kind=KIND_DROP))
        for _, row in hit.iterrows()
    ]
    actions.sort(key=lambda pair: (pair[0], pair[1].line_no))
    return actions


def rule_tiny_box(boxes: pd.DataFrame,
                  min_pixel: int) -> List[BoxAction]:
    """极小目标规则：删除像素面积低于阈值的标注行。

    Args:
        boxes: boxes_df，需含 px_area / img_id / line_no 列。
        min_pixel: 面积下限，取自 DEFAULT_THRESHOLDS。

    Returns:
        (img_id, LineAction) 列表，按 img_id 与 line_no 升序。
    """
    if boxes.empty:
        return []
    hit = boxes[boxes["px_area"].astype(float) < float(min_pixel)]
    actions = [
        (int(row["img_id"]),
         LineAction(line_no=int(row["line_no"]),
                    rule_id="tiny_box", kind=KIND_DROP))
        for _, row in hit.iterrows()
    ]
    actions.sort(key=lambda pair: (pair[0], pair[1].line_no))
    return actions


def bbox_iou(box_a: Tuple[float, float, float, float],
             box_b: Tuple[float, float, float, float]) -> float:
    """计算两个归一化中心点格式框的 IoU。

    Args:
        box_a: (x_c, y_c, w, h)。
        box_b: (x_c, y_c, w, h)。

    Returns:
        [0, 1] 区间的 IoU；并集面积非正时返回 0.0。
    """
    a_x1, a_y1 = box_a[0] - box_a[2] / 2, box_a[1] - box_a[3] / 2
    a_x2, a_y2 = box_a[0] + box_a[2] / 2, box_a[1] + box_a[3] / 2
    b_x1, b_y1 = box_b[0] - box_b[2] / 2, box_b[1] - box_b[3] / 2
    b_x2, b_y2 = box_b[0] + box_b[2] / 2, box_b[1] + box_b[3] / 2

    i_x1, i_y1 = max(a_x1, b_x1), max(a_y1, b_y1)
    i_x2, i_y2 = min(a_x2, b_x2), min(a_y2, b_y2)
    if i_x2 <= i_x1 or i_y2 <= i_y1:
        return 0.0
    inter = (i_x2 - i_x1) * (i_y2 - i_y1)
    union = box_a[2] * box_a[3] + box_b[2] * box_b[3] - inter
    return inter / union if union > 0 else 0.0


def rule_dup_box(boxes: pd.DataFrame,
                 iou_thresh: float) -> List[BoxAction]:
    """同类重复框规则：同图同类高 IoU 的框只保留行号最小的一个。

    保留行号最小者而非任意一个，使同一输入每次得到相同结果，
    清洗因此可重现，幂等测试也才有意义。

    Args:
        boxes: boxes_df，需含 img_id / cls / x_c / y_c / w / h /
            line_no 列。
        iou_thresh: 判定重复的 IoU 下限，取自 DEFAULT_THRESHOLDS。

    Returns:
        (img_id, LineAction) 列表，按 img_id 与 line_no 升序。
    """
    if boxes.empty:
        return []
    actions: List[BoxAction] = []
    for (img_id, _cls), group in boxes.groupby(["img_id", "cls"]):
        if len(group) < 2:
            continue
        rows = group.sort_values("line_no")[
            ["line_no", "x_c", "y_c", "w", "h"]].values.tolist()
        kept: List[Tuple[float, float, float, float]] = []
        for line_no, x_c, y_c, w, h in rows:
            box = (float(x_c), float(y_c), float(w), float(h))
            if any(bbox_iou(box, k) > iou_thresh for k in kept):
                actions.append((
                    int(img_id),
                    LineAction(line_no=int(line_no),
                               rule_id="dup_box", kind=KIND_DROP)))
            else:
                kept.append(box)
    actions.sort(key=lambda pair: (pair[0], pair[1].line_no))
    return actions
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_clean_plan_line.py -v`
Expected: PASS，23 passed

- [ ] **Step 5: 提交**

```bash
git add core/cleaning/plan.py tests/test_clean_plan_line.py
git commit -m "feat: 类别越界、格式错误、极小目标与重复框清洗规则"
```

---

## Task 4: 文件级规则与冲突仲裁

**Files:**
- Modify: `core/cleaning/plan.py`（追加函数）
- Test: `tests/test_clean_plan_file.py`

**Interfaces:**
- Consumes: Task 2 的 `SPLIT_PRIORITY` / `_SPLIT_FALLBACK`
- Produces:
  - `FileDrops` 数据类：`img_ids: Set[int]` / `orphan_labels: Set[Path]` / `reason_by_img: Dict[int, str]`
  - `rule_orphan_label(orphan_labels: List[Path]) -> Set[Path]`
  - `rule_exact_dup(images: pd.DataFrame) -> Set[int]`
  - `rule_split_leak(images: pd.DataFrame) -> Set[int]`
  - `rule_near_dup(images: pd.DataFrame, hamming: int, max_images: int) -> Set[int]`
  - `rule_unlabeled_image(images: pd.DataFrame) -> Set[int]`
  - `collect_file_drops(result: object, enabled: List[str], thresholds: Dict) -> FileDrops`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_clean_plan_file.py`：

```python
# -*- coding: utf-8 -*-
"""文件级清洗规则与冲突仲裁测试。"""
from pathlib import Path

import pandas as pd

from core.cleaning.plan import (
    rule_exact_dup,
    rule_near_dup,
    rule_orphan_label,
    rule_split_leak,
    rule_unlabeled_image,
)

_IMG_COLS = ["img_id", "split", "img_path", "label_path", "md5",
             "phash", "has_label_file", "box_count"]


def _images(rows):
    """构造最小可用的 images_df。

    Args:
        rows: 字典列表，每个字典对应一张图。

    Returns:
        含清洗所需列的 DataFrame，缺失字段填默认值。
    """
    if not rows:
        return pd.DataFrame(columns=_IMG_COLS)
    filled = []
    for row in rows:
        item = {"img_id": 0, "split": "train", "img_path": "",
                "label_path": "", "md5": "", "phash": "",
                "has_label_file": True, "box_count": 1}
        item.update(row)
        filled.append(item)
    return pd.DataFrame(filled)[_IMG_COLS]


def test_orphan_label_returns_all_paths():
    """全部孤儿标注文件都被标记为不拷贝。"""
    paths = [Path("/d/train/labels/a.txt"),
             Path("/d/train/labels/b.txt")]
    assert rule_orphan_label(paths) == set(paths)


def test_orphan_label_empty():
    """无孤儿标注时返回空集合。"""
    assert rule_orphan_label([]) == set()


def test_exact_dup_keeps_one_per_md5():
    """md5 相同的图只保留一张，其余标记删除。"""
    images = _images([
        {"img_id": 1, "md5": "aa"},
        {"img_id": 2, "md5": "aa"},
        {"img_id": 3, "md5": "bb"},
    ])
    assert rule_exact_dup(images) == {2}


def test_exact_dup_keeps_smallest_img_id():
    """保留 img_id 最小者，保证结果可重现。"""
    images = _images([
        {"img_id": 9, "md5": "aa"},
        {"img_id": 4, "md5": "aa"},
        {"img_id": 7, "md5": "aa"},
    ])
    assert rule_exact_dup(images) == {7, 9}


def test_exact_dup_ignores_empty_md5():
    """md5 为空（扫描失败）的图不参与去重。"""
    images = _images([
        {"img_id": 1, "md5": ""},
        {"img_id": 2, "md5": ""},
    ])
    assert rule_exact_dup(images) == set()


def test_split_leak_removes_val_side_only():
    """跨划分泄漏只删 val/test 侧，train 侧保留。"""
    images = _images([
        {"img_id": 1, "md5": "aa", "split": "train"},
        {"img_id": 2, "md5": "aa", "split": "val"},
    ])
    assert rule_split_leak(images) == {2}


def test_split_leak_prefers_val_over_test():
    """无 train 侧时按 train>val>test 优先级保留 val。"""
    images = _images([
        {"img_id": 1, "md5": "aa", "split": "test"},
        {"img_id": 2, "md5": "aa", "split": "val"},
    ])
    assert rule_split_leak(images) == {1}


def test_split_leak_ignores_non_leaked():
    """只出现在单个划分的图不受影响。"""
    images = _images([
        {"img_id": 1, "md5": "aa", "split": "train"},
        {"img_id": 2, "md5": "bb", "split": "val"},
    ])
    assert rule_split_leak(images) == set()


def test_near_dup_groups_by_hamming():
    """pHash 汉明距离在阈值内的图只保留一张。"""
    images = _images([
        {"img_id": 1, "phash": "0000000000000000"},
        {"img_id": 2, "phash": "0000000000000001"},
        {"img_id": 3, "phash": "ffffffffffffffff"},
    ])
    assert rule_near_dup(images, hamming=5,
                         max_images=1000) == {2}


def test_near_dup_skipped_over_limit():
    """图像数超过上限时整条规则跳过，与质检层保持一致。"""
    images = _images([
        {"img_id": 1, "phash": "0000000000000000"},
        {"img_id": 2, "phash": "0000000000000001"},
    ])
    assert rule_near_dup(images, hamming=5, max_images=1) == set()


def test_unlabeled_image_hits_missing_and_empty():
    """无标注文件与标注为空的图都算未标注。"""
    images = _images([
        {"img_id": 1, "has_label_file": False, "box_count": 0},
        {"img_id": 2, "has_label_file": True, "box_count": 0},
        {"img_id": 3, "has_label_file": True, "box_count": 5},
    ])
    assert rule_unlabeled_image(images) == {1, 2}
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_clean_plan_file.py -v`
Expected: FAIL，`ImportError: cannot import name 'rule_exact_dup'`

- [ ] **Step 3: 实现文件级规则**

在 `core/cleaning/plan.py` 末尾追加：

```python
def rule_orphan_label(orphan_labels: List[Path]) -> Set[Path]:
    """孤儿标注规则：没有同名图片的标注文件一律不拷贝。

    Args:
        orphan_labels: ScanResult.orphan_labels。

    Returns:
        不拷贝的标注文件路径集合。
    """
    return set(orphan_labels)


def _keep_one_per_group(images: pd.DataFrame, key: str) -> Set[int]:
    """按分组键保留 img_id 最小的一张，返回其余的 img_id。

    Args:
        images: 已过滤掉无效键的图片子表。
        key: 分组列名。

    Returns:
        应被删除的 img_id 集合。
    """
    drops: Set[int] = set()
    for _, group in images.groupby(key):
        ids = sorted(int(v) for v in group["img_id"])
        drops.update(ids[1:])
    return drops


def rule_exact_dup(images: pd.DataFrame) -> Set[int]:
    """精确重复规则：md5 相同的图只保留一张。

    md5 相同意味着文件字节完全一致，删掉不丢失任何信息。
    保留 img_id 最小者，使结果可重现。

    Args:
        images: images_df，需含 img_id / md5 列。

    Returns:
        应被删除的 img_id 集合。
    """
    if images.empty:
        return set()
    valid = images[images["md5"].astype(str) != ""]
    if valid.empty:
        return set()
    return _keep_one_per_group(valid, "md5")


def rule_split_leak(images: pd.DataFrame) -> Set[int]:
    """跨划分泄漏规则：一图多划分时只保留优先级最高的那份。

    优先级为 train > val > test（见 SPLIT_PRIORITY）。同优先级时
    保留 img_id 最小者。

    Args:
        images: images_df，需含 img_id / md5 / split 列。

    Returns:
        应被删除的 img_id 集合。
    """
    if images.empty:
        return set()
    valid = images[images["md5"].astype(str) != ""]
    if valid.empty:
        return set()
    drops: Set[int] = set()
    for _, group in valid.groupby("md5"):
        if group["split"].nunique() < 2:
            continue
        ranked = sorted(
            (SPLIT_PRIORITY.get(str(row["split"]),
                                _SPLIT_FALLBACK),
             int(row["img_id"]))
            for _, row in group.iterrows())
        drops.update(img_id for _, img_id in ranked[1:])
    return drops


def _hamming(hex_a: str, hex_b: str) -> int:
    """计算两个十六进制哈希字符串的汉明距离。

    Args:
        hex_a: 十六进制字符串。
        hex_b: 十六进制字符串。

    Returns:
        比特级汉明距离；任一字符串非法时返回一个极大值，
        使其不会被判为近似重复。
    """
    try:
        return bin(int(hex_a, 16) ^ int(hex_b, 16)).count("1")
    except ValueError:
        return 1 << 30


def rule_near_dup(images: pd.DataFrame, hamming: int,
                  max_images: int) -> Set[int]:
    """近似重复规则：pHash 汉明距离在阈值内的图只保留一张。

    图像数超过 max_images 时整条规则跳过——质检层在同样条件下
    跳过该项（core/metrics/image_quality.py:124），清洗必须跟随，
    否则会出现「质检说没问题、清洗却删了图」。

    Args:
        images: images_df，需含 img_id / phash 列。
        hamming: 汉明距离阈值。
        max_images: 图像数上限，超过则跳过。

    Returns:
        应被删除的 img_id 集合。
    """
    if images.empty:
        return set()
    if len(images) > max_images:
        logger.info("near_dup 跳过：图像数 %d 超过上限 %d",
                    len(images), max_images)
        return set()
    valid = images[images["phash"].astype(str) != ""]
    rows = sorted(
        (int(r["img_id"]), str(r["phash"]))
        for _, r in valid.iterrows())
    kept: List[str] = []
    drops: Set[int] = set()
    for img_id, phash in rows:
        if any(_hamming(phash, k) <= hamming for k in kept):
            drops.add(img_id)
        else:
            kept.append(phash)
    return drops


def rule_unlabeled_image(images: pd.DataFrame) -> Set[int]:
    """未标注图规则：无标注文件或标注为空的图一并不拷贝。

    该规则默认关闭。负样本是合理的训练素材设计
    （core/metrics/label_validity.py:171），默认删除会破坏数据集。

    Args:
        images: images_df，需含 img_id / has_label_file /
            box_count 列。

    Returns:
        应被删除的 img_id 集合。
    """
    if images.empty:
        return set()
    hit = images[(~images["has_label_file"].astype(bool))
                 | (images["box_count"].astype(int) == 0)]
    return {int(v) for v in hit["img_id"]}
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_clean_plan_file.py -v`
Expected: PASS，11 passed

- [ ] **Step 5: 写冲突仲裁的失败测试**

在 `tests/test_clean_plan_file.py` 末尾追加：

```python
from core.cleaning.plan import collect_file_drops


class _FakeSpec:
    """最小 DatasetSpec 替身，只提供清洗用到的字段。"""

    def __init__(self):
        self.nc = 2
        self.nc_source = "data.yaml"
        self.root = Path("/d")
        self.name = "demo"
        self.extra_dirs = []


class _FakeResult:
    """最小 ScanResult 替身。"""

    def __init__(self, images, orphans=None):
        self.images_df = images
        self.boxes_df = pd.DataFrame()
        self.orphan_labels = orphans or []
        self.task_type = "detect"
        self.spec = _FakeSpec()


_TH = {"phash_hamming_thresh": 5, "near_dup_max_images": 200000}


def test_split_leak_wins_over_exact_dup():
    """冲突 1：两条规则都想删同一张图时，归因记 split_leak。

    exact_dup 的「随便留一张」可能留下 val 那份导致泄漏未解除，
    split_leak 明确指定删 val/test 侧，语义更强，因此优先。
    """
    images = _images([
        {"img_id": 1, "md5": "aa", "split": "train"},
        {"img_id": 2, "md5": "aa", "split": "val"},
    ])
    drops = collect_file_drops(_FakeResult(images),
                               ["exact_dup", "split_leak"], _TH)
    assert drops.img_ids == {2}
    assert drops.reason_by_img[2] == "split_leak"


def test_only_enabled_rules_take_effect():
    """未启用的规则不产生任何删除。"""
    images = _images([
        {"img_id": 1, "md5": "aa", "split": "train"},
        {"img_id": 2, "md5": "aa", "split": "val"},
    ])
    drops = collect_file_drops(_FakeResult(images), ["coord_oob"],
                               _TH)
    assert drops.img_ids == set()


def test_orphan_labels_collected_when_enabled():
    """启用 orphan_label 时孤儿标注进入删除集合。"""
    orphans = [Path("/d/train/labels/x.txt")]
    drops = collect_file_drops(
        _FakeResult(_images([]), orphans=orphans),
        ["orphan_label"], _TH)
    assert drops.orphan_labels == set(orphans)
```

- [ ] **Step 6: 运行测试确认失败**

Run: `python -m pytest tests/test_clean_plan_file.py::test_split_leak_wins_over_exact_dup -v`
Expected: FAIL，`ImportError: cannot import name 'collect_file_drops'`

- [ ] **Step 7: 实现冲突仲裁**

在 `core/cleaning/plan.py` 末尾追加：

```python
@dataclass
class FileDrops:
    """文件级删除决策的汇总。

    Attributes:
        img_ids: 应被删除的图片 img_id 集合（图与其标注一并删除）。
        orphan_labels: 应被删除的孤儿标注文件路径集合。
        reason_by_img: img_id 到触发规则 id 的映射，用于审计归因。
    """

    img_ids: Set[int] = field(default_factory=set)
    orphan_labels: Set[Path] = field(default_factory=set)
    reason_by_img: Dict[int, str] = field(default_factory=dict)


# 文件级规则的仲裁优先级：靠前者归因优先。
# split_leak 排在 exact_dup 之前，因为它明确指定删 val/test 侧，
# 语义比 exact_dup 的「随便留一张」更强。
_FILE_RULE_ORDER = ("split_leak", "exact_dup", "near_dup",
                    "unlabeled_image")


def collect_file_drops(result: object, enabled: List[str],
                       thresholds: Dict) -> FileDrops:
    """汇总全部文件级规则的删除决策并完成冲突仲裁。

    同一张图被多条规则命中时，按 _FILE_RULE_ORDER 取靠前的规则
    作为归因，删除行为本身相同。

    Args:
        result: ScanResult 实例。
        enabled: 启用的 rule_id 列表。
        thresholds: 阈值字典。

    Returns:
        FileDrops 实例。
    """
    images = result.images_df
    active = set(enabled)
    hits: Dict[str, Set[int]] = {}
    if "split_leak" in active:
        hits["split_leak"] = rule_split_leak(images)
    if "exact_dup" in active:
        hits["exact_dup"] = rule_exact_dup(images)
    if "near_dup" in active:
        hits["near_dup"] = rule_near_dup(
            images, thresholds["phash_hamming_thresh"],
            thresholds["near_dup_max_images"])
    if "unlabeled_image" in active:
        hits["unlabeled_image"] = rule_unlabeled_image(images)

    drops = FileDrops()
    for rule_id in _FILE_RULE_ORDER:
        for img_id in sorted(hits.get(rule_id, set())):
            drops.img_ids.add(img_id)
            drops.reason_by_img.setdefault(img_id, rule_id)

    if "orphan_label" in active:
        drops.orphan_labels = rule_orphan_label(
            list(result.orphan_labels))
    logger.info("文件级删除：图片 %d 张，孤儿标注 %d 个",
                len(drops.img_ids), len(drops.orphan_labels))
    return drops
```

- [ ] **Step 8: 运行全部测试确认通过**

Run: `python -m pytest tests/test_clean_plan_file.py -v`
Expected: PASS，14 passed

- [ ] **Step 9: 提交**

```bash
git add core/cleaning/plan.py tests/test_clean_plan_file.py
git commit -m "feat: 文件级清洗规则与 split_leak 优先的冲突仲裁"
```

---

## Task 5: `encoding` 规则（唯一回读原文件）

**Files:**
- Modify: `core/cleaning/plan.py`（追加函数）
- Test: `tests/test_clean_encoding.py`

**Interfaces:**
- Consumes: Task 2 的模块级 logger
- Produces:
  - `decode_label_bytes(data: bytes) -> Optional[str]`
  - `rule_encoding(label_paths: List[Path]) -> Dict[Path, str]` —— 路径到转码后完整文本的映射

**为何单独一条：** `core/labels.py:129` 中非 UTF-8 文件解码失败时直接 `return [], "非 UTF-8 编码"`，该文件的所有行**在 `boxes_df` 里根本不存在**。这条规则无法从表驱动，必须回读原文件。这是 `plan.py` 纯函数原则的唯一例外。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_clean_encoding.py`：

```python
# -*- coding: utf-8 -*-
"""encoding 清洗规则测试：BOM 剥除与非 UTF-8 转码。"""
from core.cleaning.plan import decode_label_bytes, rule_encoding


def test_decode_plain_utf8():
    """普通 UTF-8 内容原样解出。"""
    assert decode_label_bytes(b"0 0.5 0.5 0.2 0.2\n") == \
        "0 0.5 0.5 0.2 0.2\n"


def test_decode_strips_bom():
    """UTF-8 BOM 被剥除。"""
    raw = b"\xef\xbb\xbf0 0.5 0.5 0.2 0.2\n"
    assert decode_label_bytes(raw) == "0 0.5 0.5 0.2 0.2\n"


def test_decode_gbk_fallback():
    """非 UTF-8 时回退 GBK 解码。"""
    raw = "# 备注\n0 0.5 0.5 0.2 0.2\n".encode("gbk")
    got = decode_label_bytes(raw)
    assert got is not None
    assert "备注" in got


def test_decode_latin1_last_resort():
    """GBK 也失败时回退 Latin-1，该编码对任意字节都不抛异常。"""
    assert decode_label_bytes(b"\xff\xfe 0.5\n") is not None


def test_rule_encoding_reports_bom_file(tmp_path):
    """含 BOM 的标注文件被列入需重写清单，且 BOM 已剥除。"""
    path = tmp_path / "a.txt"
    path.write_bytes(b"\xef\xbb\xbf0 0.5 0.5 0.2 0.2\n")
    got = rule_encoding([path])
    assert path in got
    assert got[path] == "0 0.5 0.5 0.2 0.2\n"


def test_rule_encoding_skips_clean_file(tmp_path):
    """已是干净 UTF-8 的文件不进清单，避免无谓重写。"""
    path = tmp_path / "b.txt"
    path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    assert rule_encoding([path]) == {}


def test_rule_encoding_handles_gbk_file(tmp_path):
    """GBK 文件被转码为 UTF-8 文本。"""
    path = tmp_path / "c.txt"
    path.write_bytes("# 中文\n0 0.5 0.5 0.2 0.2\n".encode("gbk"))
    got = rule_encoding([path])
    assert path in got
    assert "中文" in got[path]


def test_rule_encoding_missing_file_is_skipped(tmp_path):
    """路径不存在时跳过且不抛异常。"""
    assert rule_encoding([tmp_path / "nope.txt"]) == {}


def test_rule_encoding_empty_input():
    """空输入返回空字典。"""
    assert rule_encoding([]) == {}
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_clean_encoding.py -v`
Expected: FAIL，`ImportError: cannot import name 'decode_label_bytes'`

- [ ] **Step 3: 实现 `encoding` 规则**

在 `core/cleaning/plan.py` 末尾追加：

```python
_BOM = b"\xef\xbb\xbf"

# 解码回退链。Latin-1 放最后是因为它对任意字节都不会抛异常，
# 作为兜底能保证文件至少可读，不至于整份标注丢失。
_DECODE_CHAIN = ("utf-8", "gbk", "latin-1")


def decode_label_bytes(data: bytes) -> Optional[str]:
    """剥除 BOM 并按回退链解码标注文件字节。

    Args:
        data: 标注文件的原始字节。

    Returns:
        解码后的文本；全部编码均失败时返回 None。
    """
    if data.startswith(_BOM):
        data = data[len(_BOM):]
    for codec in _DECODE_CHAIN:
        try:
            return data.decode(codec)
        except UnicodeDecodeError:
            continue
    return None


def rule_encoding(label_paths: List[Path]) -> Dict[Path, str]:
    """编码异常规则：回读原文件，产出需重写为 UTF-8 的内容。

    这是 plan.py 唯一会碰磁盘的函数。非 UTF-8 文件解码失败时
    core/labels.py:129 直接返回空行列表，该文件的所有行都不会
    出现在 boxes_df 中，因此无法从表驱动，必须回读。

    Args:
        label_paths: 待检查的标注文件路径列表。

    Returns:
        需重写的文件路径到转码后完整文本的映射。已是干净 UTF-8
        的文件不出现在结果中，避免无谓重写。
    """
    out: Dict[Path, str] = {}
    for path in label_paths:
        if not path.is_file():
            continue
        try:
            data = path.read_bytes()
        except OSError as exc:
            logger.warning("encoding 跳过不可读文件 %s：%s",
                           path, exc)
            continue
        if not data.startswith(_BOM):
            try:
                data.decode("utf-8")
                continue
            except UnicodeDecodeError:
                pass
        text = decode_label_bytes(data)
        if text is None:
            logger.warning("encoding 无法解码 %s，已跳过", path)
            continue
        out[path] = text
    if out:
        logger.info("encoding 需重写 %d 个标注文件", len(out))
    return out
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_clean_encoding.py -v`
Expected: PASS，9 passed

- [ ] **Step 5: 提交**

```bash
git add core/cleaning/plan.py tests/test_clean_encoding.py
git commit -m "feat: encoding 清洗规则，回读原文件转码为 UTF-8"
```

---

## Task 6: 清洗计划组装

**Files:**
- Modify: `core/cleaning/plan.py`（追加 `build_plan` 及三个辅助函数）
- Test: `tests/test_clean_assemble.py`

**Interfaces:**
- Consumes: Task 2～5 的全部 `rule_*` 函数、`FileDrops`、`collect_file_drops`
- Produces: `build_plan(result: object, dst_root: Path, enabled: List[str], thresholds: Dict) -> CleanPlan`

**组装必须保证的三条：**

1. **删图必删其标注** —— 否则会留下孤儿标注，正是 `orphan_label` 刚清掉的东西
2. **删空的标注文件保留图片** —— 该图降级为负样本，不删图
3. **辅助文件一律原样拷贝** —— `data.yaml` 不拷贝会让复检时 `nc_source` 变成 `inferred`，`类别号越界` 判 NA 不计入分母，**分数虚高且是白捡的**

- [ ] **Step 1: 写失败测试**

创建 `tests/test_clean_assemble.py`：

```python
# -*- coding: utf-8 -*-
"""清洗计划组装测试：动作合并、执行顺序与不变量。"""
from pathlib import Path

import pandas as pd

from core.cleaning.plan import (
    KIND_DROP,
    KIND_LINK,
    KIND_REWRITE,
    KIND_SKIP,
    build_plan,
)


class _Spec:
    """最小 DatasetSpec 替身。"""

    def __init__(self, root):
        self.root = root
        self.name = "demo"
        self.nc = 2
        self.nc_source = "data.yaml"
        self.extra_dirs = []


class _Result:
    """最小 ScanResult 替身。"""

    def __init__(self, root, images, boxes, orphans=None):
        self.images_df = images
        self.boxes_df = boxes
        self.orphan_labels = orphans or []
        self.task_type = "detect"
        self.spec = _Spec(root)


_TH = {
    "phash_hamming_thresh": 5,
    "near_dup_max_images": 200000,
    "anno_min_pixel": 50,
    "dup_box_iou_thresh": 0.95,
}


def _make_dataset(tmp_path):
    """在 tmp_path 下摆一个两图一 yaml 的最小数据集。

    Args:
        tmp_path: pytest 提供的临时目录。

    Returns:
        (根目录, images_df, boxes_df)。
    """
    root = tmp_path / "ds"
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "labels").mkdir(parents=True)
    (root / "data.yaml").write_text("nc: 2\n", encoding="utf-8")
    for idx in (1, 2):
        (root / "train" / "images" / f"{idx}.jpg").write_bytes(
            b"\xff\xd8\xff")
        (root / "train" / "labels" / f"{idx}.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    images = pd.DataFrame([
        {"img_id": i, "split": "train",
         "img_path": str(root / "train" / "images" / f"{i}.jpg"),
         "label_path": str(root / "train" / "labels" / f"{i}.txt"),
         "md5": f"m{i}", "phash": f"{i:016x}",
         "has_label_file": True, "box_count": 1}
        for i in (1, 2)])
    boxes = pd.DataFrame([
        {"box_id": i, "img_id": i, "cls": 0, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "px_area": 900.0,
         "is_out_of_bound": False, "line_no": 1,
         "error_code": "", "shape_type": "bbox"}
        for i in (1, 2)])
    return root, images, boxes


def _by_rel(plan, rel):
    """从计划中取出指定相对路径的 FileAction。

    Args:
        plan: CleanPlan 实例。
        rel: 相对路径字符串。

    Returns:
        匹配的 FileAction，未找到时返回 None。
    """
    for act in plan.file_actions:
        if act.rel_path == Path(rel):
            return act
    return None


def test_healthy_dataset_all_link(tmp_path):
    """无问题的数据集全部走硬链接，无任何重写或跳过。"""
    root, images, boxes = _make_dataset(tmp_path)
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["coord_oob"], _TH)
    assert {a.kind for a in plan.file_actions} == {KIND_LINK}


def test_data_yaml_is_copied(tmp_path):
    """data.yaml 必须进计划，否则复检时分数不可比。"""
    root, images, boxes = _make_dataset(tmp_path)
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["coord_oob"], _TH)
    assert _by_rel(plan, "data.yaml") is not None


def test_oob_box_produces_rewrite(tmp_path):
    """越界框让对应标注文件变成 rewrite 并携带行级动作。"""
    root, images, boxes = _make_dataset(tmp_path)
    boxes.loc[0, "x_c"] = 1.80
    boxes.loc[0, "w"] = 0.30
    boxes.loc[0, "is_out_of_bound"] = True
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["coord_oob"], _TH)
    act = _by_rel(plan, "train/labels/1.txt")
    assert act.kind == KIND_REWRITE
    assert act.line_actions[0].kind == KIND_DROP


def test_deleted_image_also_deletes_its_label(tmp_path):
    """不变量：删图必删其标注，否则会造出孤儿标注。"""
    root, images, boxes = _make_dataset(tmp_path)
    images.loc[1, "md5"] = "m1"          # 与 img 1 精确重复
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["exact_dup"], _TH)
    assert _by_rel(plan, "train/images/2.jpg").kind == KIND_SKIP
    assert _by_rel(plan, "train/labels/2.txt").kind == KIND_SKIP


def test_emptied_label_keeps_image(tmp_path):
    """标注被删空时保留图片，该图降级为负样本而非一并删除。"""
    root, images, boxes = _make_dataset(tmp_path)
    boxes.loc[0, "error_code"] = "zero_wh"
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["zero_wh"], _TH)
    assert _by_rel(plan, "train/images/1.jpg").kind == KIND_LINK
    assert _by_rel(plan, "train/labels/1.txt").kind == KIND_REWRITE


def test_orphan_label_not_copied(tmp_path):
    """孤儿标注文件进计划但标记为不拷贝。"""
    root, images, boxes = _make_dataset(tmp_path)
    orphan = root / "train" / "labels" / "ghost.txt"
    orphan.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    plan = build_plan(
        _Result(root, images, boxes, orphans=[orphan]),
        tmp_path / "out", ["orphan_label"], _TH)
    assert _by_rel(plan, "train/labels/ghost.txt").kind == KIND_SKIP


def test_line_actions_sorted_by_line_no(tmp_path):
    """同一文件的行级动作按行号升序，便于 apply 顺序处理。"""
    root, images, boxes = _make_dataset(tmp_path)
    extra = boxes.iloc[[0]].copy()
    extra["box_id"] = 99
    extra["line_no"] = 5
    extra["error_code"] = "zero_wh"
    boxes.loc[0, "line_no"] = 2
    boxes.loc[0, "error_code"] = "zero_wh"
    boxes = pd.concat([boxes, extra], ignore_index=True)
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["zero_wh"], _TH)
    act = _by_rel(plan, "train/labels/1.txt")
    assert [a.line_no for a in act.line_actions] == [2, 5]


def test_plan_records_enabled_rules(tmp_path):
    """计划记录本次启用的规则，供报告与幂等判断使用。"""
    root, images, boxes = _make_dataset(tmp_path)
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["coord_oob", "zero_wh"],
                      _TH)
    assert plan.enabled_rules == ["coord_oob", "zero_wh"]
    assert plan.dst_root == tmp_path / "out"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_clean_assemble.py -v`
Expected: FAIL，`ImportError: cannot import name 'build_plan'`

- [ ] **Step 3: 实现计划组装**

在 `core/cleaning/plan.py` 末尾追加：

```python
def _collect_line_actions(result: object, enabled: List[str],
                          thresholds: Dict
                          ) -> Dict[int, List[LineAction]]:
    """汇总全部行级规则的动作，按 img_id 归组。

    同一行被多条规则命中时，删除优先于修复——删了就不必再修，
    反之先修再删是白做功。

    Args:
        result: ScanResult 实例。
        enabled: 启用的 rule_id 列表。
        thresholds: 阈值字典。

    Returns:
        img_id 到行级动作列表的映射，动作按 line_no 升序。
    """
    boxes = result.boxes_df
    active = set(enabled)
    pairs: List[BoxAction] = []
    if "coord_oob" in active:
        pairs += rule_coord_oob(boxes)
    if "class_oob" in active:
        pairs += rule_class_oob(boxes, result.spec.nc,
                                result.spec.nc_source)
    if "bad_format" in active:
        pairs += rule_by_error_code(boxes, "bad_format",
                                    _FORMAT_ERROR_CODES)
    if "zero_wh" in active:
        pairs += rule_by_error_code(boxes, "zero_wh",
                                    (ERR_ZERO_WH,))
    if "poly_broken" in active:
        pairs += rule_by_error_code(boxes, "poly_broken",
                                    _POLY_BROKEN_CODES)
    if "dup_box" in active:
        pairs += rule_dup_box(boxes,
                              thresholds["dup_box_iou_thresh"])
    if "tiny_box" in active:
        pairs += rule_tiny_box(boxes,
                               thresholds["anno_min_pixel"])

    grouped: Dict[int, Dict[int, LineAction]] = {}
    for img_id, action in pairs:
        slot = grouped.setdefault(img_id, {})
        exist = slot.get(action.line_no)
        if exist is None or (exist.kind == KIND_MODIFY
                             and action.kind == KIND_DROP):
            slot[action.line_no] = action
    return {img: [slot[n] for n in sorted(slot)]
            for img, slot in grouped.items()}


def _iter_extra_files(root: Path,
                      known: Set[Path]) -> Iterator[Path]:
    """遍历数据集下未被识别为图片或标注的其余文件。

    data.yaml 属于此类。它不拷贝会让复检时 nc_source 变成
    inferred，「类别号越界」判 NA 不计入分母，分数虚高且是白捡的。

    Args:
        root: 数据集根目录。
        known: 已被识别为图片或标注的绝对路径集合。

    Yields:
        需原样拷贝的文件绝对路径。
    """
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.resolve() not in known:
            yield path


def _label_action(label_path: Path, root: Path,
                  line_actions: List[LineAction],
                  needs_recode: bool) -> FileAction:
    """为一个保留下来的标注文件生成对应的文件动作。

    Args:
        label_path: 标注文件绝对路径。
        root: 数据集根目录。
        line_actions: 该文件的行级动作列表，可能为空。
        needs_recode: 该文件是否需要转码重写。

    Returns:
        FileAction 实例。
    """
    rel = label_path.relative_to(root)
    if not line_actions and not needs_recode:
        return FileAction(src=label_path, rel_path=rel,
                          kind=KIND_LINK)
    rule_ids = {a.rule_id for a in line_actions}
    if needs_recode:
        rule_ids.add("encoding")
    return FileAction(src=label_path, rel_path=rel,
                      kind=KIND_REWRITE,
                      rule_ids=sorted(rule_ids),
                      line_actions=line_actions)


def build_plan(result: object, dst_root: Path,
               enabled: List[str], thresholds: Dict) -> CleanPlan:
    """把扫描结果与启用规则组装成完整的清洗动作清单。

    保证三条不变量：删图必删其标注；标注被删空时保留图片（该图
    降级为负样本）；非图片非标注的文件一律原样拷贝。

    Args:
        result: ScanResult 实例。
        dst_root: 输出根目录。
        enabled: 启用的 rule_id 列表。
        thresholds: 阈值字典。

    Returns:
        CleanPlan 实例。
    """
    root = Path(result.spec.root)
    images = result.images_df
    drops = collect_file_drops(result, enabled, thresholds)
    line_map = _collect_line_actions(result, enabled, thresholds)

    rewrites: Dict[Path, str] = {}
    if "encoding" in enabled and not images.empty:
        rewrites = rule_encoding(
            [Path(p) for p in images["label_path"] if str(p)])

    actions: List[FileAction] = []
    known: Set[Path] = set()
    for _, row in images.iterrows():
        img_id = int(row["img_id"])
        img_path = Path(str(row["img_path"]))
        known.add(img_path.resolve())
        dropped = img_id in drops.img_ids
        reason = drops.reason_by_img.get(img_id, "")
        actions.append(FileAction(
            src=img_path, rel_path=img_path.relative_to(root),
            kind=KIND_SKIP if dropped else KIND_LINK,
            rule_ids=[reason] if dropped else []))

        if not str(row["label_path"]):
            continue
        label_path = Path(str(row["label_path"]))
        known.add(label_path.resolve())
        if dropped:
            # 不变量：删图必删其标注，否则留下孤儿标注
            actions.append(FileAction(
                src=label_path,
                rel_path=label_path.relative_to(root),
                kind=KIND_SKIP, rule_ids=[reason]))
            continue
        actions.append(_label_action(
            label_path, root, line_map.get(img_id, []),
            label_path in rewrites))

    for orphan in sorted(drops.orphan_labels):
        known.add(Path(orphan).resolve())
        actions.append(FileAction(
            src=Path(orphan),
            rel_path=Path(orphan).relative_to(root),
            kind=KIND_SKIP, rule_ids=["orphan_label"]))

    for extra in _iter_extra_files(root, known):
        actions.append(FileAction(
            src=extra, rel_path=extra.relative_to(root),
            kind=KIND_LINK))

    plan = CleanPlan(dataset_name=str(result.spec.name),
                     src_root=root, dst_root=Path(dst_root),
                     enabled_rules=list(enabled),
                     file_actions=actions)
    logger.info("清洗计划：文件 %d 个，其中重写 %d、跳过 %d",
                len(actions),
                sum(1 for a in actions if a.kind == KIND_REWRITE),
                sum(1 for a in actions if a.kind == KIND_SKIP))
    return plan
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_clean_assemble.py -v`
Expected: PASS，8 passed

- [ ] **Step 5: 运行全部清洗测试确认无回归**

Run: `python -m pytest tests/test_clean_rules.py tests/test_clean_plan_line.py tests/test_clean_plan_file.py tests/test_clean_encoding.py tests/test_clean_assemble.py -v`
Expected: PASS，65 passed

- [ ] **Step 6: 提交**

```bash
git add core/cleaning/plan.py tests/test_clean_assemble.py
git commit -m "feat: 清洗计划组装，保证删图必删标注与辅助文件拷贝"
```

---

## Task 7: 落盘执行

**Files:**
- Create: `core/cleaning/apply.py`
- Modify: `config/defaults.py`（追加 3 个常量）
- Test: `tests/test_clean_apply.py`

**Interfaces:**
- Consumes: Task 2 的 `CleanPlan` / `FileAction` / `LineAction` / `KIND_*`
- Produces:
  - `CleanStats` 数据类：`images_total` / `images_kept` / `images_removed` / `labels_total` / `labels_rewritten` / `labels_removed` / `boxes_modified` / `boxes_dropped` / `emptied_labels` 均为 `int`；`by_rule: Dict[str, Dict[str, int]]`；方法 `bump(rule_id: str, field_name: str) -> None`
  - `apply_plan(plan: CleanPlan, use_copy: bool = False) -> Tuple[CleanStats, List[Dict[str, str]]]`

- [ ] **Step 1: 追加常量**

在 `config/defaults.py` 中 `SPLIT_ALIASES` 定义之后、`DEFAULT_THRESHOLDS` 之前插入：

```python
# ========== 清洗产物文件名 ==========
CLEAN_REPORT_NAME: str = "_clean_report.csv"
CLEAN_ACTIONS_NAME: str = "_clean_actions.csv"

# 落盘先写 .partial 目录，全部成功后再改名。
# 中途失败留下的半成品数据集比没有更危险——用户可能拿它去训练
# 而不自知。
PARTIAL_SUFFIX: str = ".partial"
```

- [ ] **Step 2: 写失败测试**

创建 `tests/test_clean_apply.py`：

```python
# -*- coding: utf-8 -*-
"""清洗落盘测试：硬链接、重写、原子性与统计。"""
from pathlib import Path

import pytest

from core.cleaning.apply import apply_plan
from core.cleaning.plan import (
    KIND_DROP,
    KIND_LINK,
    KIND_MODIFY,
    KIND_REWRITE,
    KIND_SKIP,
    CleanPlan,
    FileAction,
    LineAction,
)


def _plan(tmp_path, actions):
    """构造一个指向 tmp_path 的最小 CleanPlan。

    Args:
        tmp_path: pytest 临时目录。
        actions: FileAction 列表。

    Returns:
        CleanPlan 实例。
    """
    return CleanPlan(dataset_name="demo",
                     src_root=tmp_path / "src",
                     dst_root=tmp_path / "dst",
                     enabled_rules=["coord_oob"],
                     file_actions=actions)


def _src_file(tmp_path, rel, text):
    """在 src 下创建一个文本文件并返回其路径。

    Args:
        tmp_path: pytest 临时目录。
        rel: 相对路径字符串。
        text: 文件内容。

    Returns:
        创建的文件绝对路径。
    """
    path = tmp_path / "src" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_link_copies_content(tmp_path):
    """link 动作在目标目录产生内容一致的文件。"""
    src = _src_file(tmp_path, "train/images/1.jpg", "IMG")
    plan = _plan(tmp_path, [FileAction(
        src=src, rel_path=Path("train/images/1.jpg"),
        kind=KIND_LINK)])
    apply_plan(plan)
    out = tmp_path / "dst" / "train/images/1.jpg"
    assert out.read_text(encoding="utf-8") == "IMG"


def test_skip_produces_no_file(tmp_path):
    """skip 动作不在目标目录产生文件。"""
    src = _src_file(tmp_path, "train/images/2.jpg", "IMG")
    plan = _plan(tmp_path, [FileAction(
        src=src, rel_path=Path("train/images/2.jpg"),
        kind=KIND_SKIP, rule_ids=["exact_dup"])])
    apply_plan(plan)
    assert not (tmp_path / "dst" / "train/images/2.jpg").exists()


def test_rewrite_drops_and_modifies_lines(tmp_path):
    """rewrite 按行号正确删除与改写，其余行原样保留。"""
    src = _src_file(tmp_path, "train/labels/1.txt",
                    "0 0.1 0.1 0.1 0.1\n"
                    "1 1.8 0.5 0.3 0.4\n"
                    "0 0.98 0.5 0.06 0.2\n")
    plan = _plan(tmp_path, [FileAction(
        src=src, rel_path=Path("train/labels/1.txt"),
        kind=KIND_REWRITE, rule_ids=["coord_oob"],
        line_actions=[
            LineAction(2, "coord_oob", KIND_DROP),
            LineAction(3, "coord_oob", KIND_MODIFY,
                       new_text="0 0.975000 0.500000 "
                                "0.050000 0.200000"),
        ])])
    apply_plan(plan)
    lines = (tmp_path / "dst" / "train/labels/1.txt").read_text(
        encoding="utf-8").splitlines()
    assert lines == ["0 0.1 0.1 0.1 0.1",
                     "0 0.975000 0.500000 0.050000 0.200000"]


def test_rewrite_can_empty_the_file(tmp_path):
    """全部行被删时产生空文件，而不是不产生文件。"""
    src = _src_file(tmp_path, "train/labels/2.txt",
                    "1 1.8 0.5 0.3 0.4\n")
    plan = _plan(tmp_path, [FileAction(
        src=src, rel_path=Path("train/labels/2.txt"),
        kind=KIND_REWRITE, rule_ids=["coord_oob"],
        line_actions=[LineAction(1, "coord_oob", KIND_DROP)])])
    stats, _ = apply_plan(plan)
    out = tmp_path / "dst" / "train/labels/2.txt"
    assert out.exists()
    assert out.read_text(encoding="utf-8") == ""
    assert stats.emptied_labels == 1


def test_partial_dir_removed_on_success(tmp_path):
    """成功后不留下 .partial 目录。"""
    src = _src_file(tmp_path, "a.txt", "x")
    plan = _plan(tmp_path, [FileAction(
        src=src, rel_path=Path("a.txt"), kind=KIND_LINK)])
    apply_plan(plan)
    assert not (tmp_path / "dst.partial").exists()
    assert (tmp_path / "dst").is_dir()


def test_existing_dst_raises(tmp_path):
    """输出目录已存在时报错，绝不覆盖既有审计记录。"""
    (tmp_path / "dst").mkdir()
    src = _src_file(tmp_path, "a.txt", "x")
    plan = _plan(tmp_path, [FileAction(
        src=src, rel_path=Path("a.txt"), kind=KIND_LINK)])
    with pytest.raises(FileExistsError):
        apply_plan(plan)


def test_partial_cleaned_on_failure(tmp_path):
    """中途失败时删除 .partial，不留半成品数据集。"""
    src = _src_file(tmp_path, "a.txt", "x")
    missing = tmp_path / "src" / "gone.txt"
    plan = _plan(tmp_path, [
        FileAction(src=src, rel_path=Path("a.txt"),
                   kind=KIND_LINK),
        FileAction(src=missing, rel_path=Path("gone.txt"),
                   kind=KIND_LINK),
    ])
    with pytest.raises(OSError):
        apply_plan(plan)
    assert not (tmp_path / "dst.partial").exists()
    assert not (tmp_path / "dst").exists()


def test_copy_mode_makes_real_copies(tmp_path):
    """use_copy 时产出真实副本，与源文件不共享 inode。"""
    src = _src_file(tmp_path, "a.jpg", "IMG")
    plan = _plan(tmp_path, [FileAction(
        src=src, rel_path=Path("a.jpg"), kind=KIND_LINK)])
    apply_plan(plan, use_copy=True)
    out = tmp_path / "dst" / "a.jpg"
    assert out.stat().st_ino != src.stat().st_ino


def test_stats_and_audit_rows(tmp_path):
    """统计计数与审计行内容正确，old_text 被回填。"""
    img = _src_file(tmp_path, "train/images/1.jpg", "IMG")
    lbl = _src_file(tmp_path, "train/labels/1.txt",
                    "0 0.1 0.1 0.1 0.1\n1 1.8 0.5 0.3 0.4\n")
    plan = _plan(tmp_path, [
        FileAction(src=img, rel_path=Path("train/images/1.jpg"),
                   kind=KIND_LINK),
        FileAction(src=lbl, rel_path=Path("train/labels/1.txt"),
                   kind=KIND_REWRITE, rule_ids=["coord_oob"],
                   line_actions=[
                       LineAction(2, "coord_oob", KIND_DROP)]),
    ])
    stats, rows = apply_plan(plan)
    assert stats.labels_rewritten == 1
    assert stats.boxes_dropped == 1
    assert stats.by_rule["coord_oob"]["dropped"] == 1
    audit = [r for r in rows if r["kind"] == KIND_DROP][0]
    assert audit["old_text"] == "1 1.8 0.5 0.3 0.4"
    assert audit["rel_path"] == "train/labels/1.txt"
```

- [ ] **Step 3: 运行测试确认失败**

Run: `python -m pytest tests/test_clean_apply.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'core.cleaning.apply'`

- [ ] **Step 4: 实现落盘**

创建 `core/cleaning/apply.py`：

```python
# -*- coding: utf-8 -*-
"""清洗计划落盘：唯一有副作用的模块。

使用方法：
    from core.cleaning.apply import apply_plan
    stats, audit_rows = apply_plan(plan, use_copy=False)

设计说明：先写 <dst>.partial 目录，全部动作成功后再 os.replace()
改名为 <dst>。中途失败删除 .partial 并抛异常——半成品数据集比没
有更危险，用户可能拿它去训练而不自知。

图片用硬链接搬运（从不修改，要么原样要么不拷），标注永远写真实
新文件（可能被改写，绝不能链接）。硬链接使新旧目录共享 inode，
若后续要对结果做原地图像处理，须用 use_copy=True。
"""
import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from config.defaults import PARTIAL_SUFFIX
from core.cleaning.plan import (
    KIND_DROP,
    KIND_MODIFY,
    KIND_REWRITE,
    KIND_SKIP,
    CleanPlan,
    FileAction,
)

logger = logging.getLogger(__name__)

_LABEL_SUFFIX = ".txt"


@dataclass
class CleanStats:
    """一次清洗的统计计数。

    Attributes:
        images_total: 源数据集非标注文件总数。
        images_kept: 保留的非标注文件数。
        images_removed: 未拷贝的非标注文件数。
        labels_total: 源数据集标注文件总数。
        labels_rewritten: 被改写的标注文件数。
        labels_removed: 未拷贝的标注文件数。
        boxes_modified: 被改写的标注行数。
        boxes_dropped: 被删除的标注行数。
        emptied_labels: 因删行而变空的标注文件数。
        by_rule: rule_id 到各类计数的映射。
    """

    images_total: int = 0
    images_kept: int = 0
    images_removed: int = 0
    labels_total: int = 0
    labels_rewritten: int = 0
    labels_removed: int = 0
    boxes_modified: int = 0
    boxes_dropped: int = 0
    emptied_labels: int = 0
    by_rule: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def bump(self, rule_id: str, field_name: str) -> None:
        """为指定规则的指定计数项加一。

        Args:
            rule_id: 规则 id，空串时不计数。
            field_name: 计数项名称，如 "dropped"。
        """
        if not rule_id:
            return
        slot = self.by_rule.setdefault(rule_id, {})
        slot[field_name] = slot.get(field_name, 0) + 1


def _is_label(action: FileAction) -> bool:
    """判断该动作对应的是不是标注文件。

    Args:
        action: 文件动作。

    Returns:
        后缀为 .txt 则返回 True。
    """
    return action.rel_path.suffix.lower() == _LABEL_SUFFIX


def _place_file(src: Path, dst: Path, use_copy: bool) -> None:
    """把源文件搬到目标位置，硬链接失败时回退真实拷贝。

    跨盘、跨文件系统、Windows 跨卷时 os.link 会抛 OSError，
    此时回退 shutil.copy2 并记 WARNING，不中断整次清洗。
    源文件不存在时显式抛 OSError，由上层清理 .partial。

    Args:
        src: 源文件路径。
        dst: 目标文件路径。
        use_copy: True 时直接真实拷贝，不尝试硬链接。

    Raises:
        OSError: 源文件不存在或拷贝失败。
    """
    if not src.is_file():
        raise OSError(f"源文件不存在：{src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if use_copy:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError as exc:
        logger.warning("硬链接失败已回退拷贝：%s（%s）", src, exc)
        shutil.copy2(src, dst)


def _rewrite_label(action: FileAction, dst: Path,
                   stats: CleanStats) -> List[Dict[str, str]]:
    """按行级动作改写标注文件并产出审计行。

    plan 阶段的 LineAction.old_text 为空，此处按行号从原文件回填，
    使审计文件能完整记录改动前后的内容。

    Args:
        action: kind 为 KIND_REWRITE 的文件动作。
        dst: 目标文件路径。
        stats: 统计对象，就地累加。

    Returns:
        审计行字典列表。

    Raises:
        OSError: 原文件不可读或目标不可写。
    """
    raw = action.src.read_text(encoding="utf-8", errors="replace")
    by_line = {a.line_no: a for a in action.line_actions}

    kept: List[str] = []
    rows: List[Dict[str, str]] = []
    for idx, text in enumerate(raw.splitlines(), start=1):
        act = by_line.get(idx)
        if act is None:
            kept.append(text)
            continue
        rows.append({"rule_id": act.rule_id, "kind": act.kind,
                     "rel_path": action.rel_path.as_posix(),
                     "line_no": str(idx), "old_text": text,
                     "new_text": act.new_text})
        if act.kind == KIND_DROP:
            stats.boxes_dropped += 1
            stats.bump(act.rule_id, "dropped")
        elif act.kind == KIND_MODIFY:
            stats.boxes_modified += 1
            stats.bump(act.rule_id, "modified")
            kept.append(act.new_text)

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(kept) + ("\n" if kept else ""),
                   encoding="utf-8")
    stats.labels_rewritten += 1
    if not kept:
        stats.emptied_labels += 1
    return rows


def _run_one(action: FileAction, partial: Path, use_copy: bool,
             stats: CleanStats) -> List[Dict[str, str]]:
    """执行单个文件动作并累加统计。

    Args:
        action: 文件动作。
        partial: .partial 输出根目录。
        use_copy: 是否强制真实拷贝。
        stats: 统计对象，就地累加。

    Returns:
        审计行字典列表。

    Raises:
        OSError: 文件操作失败。
    """
    is_label = _is_label(action)
    if is_label:
        stats.labels_total += 1
    else:
        stats.images_total += 1

    if action.kind == KIND_SKIP:
        if is_label:
            stats.labels_removed += 1
        else:
            stats.images_removed += 1
        for rule_id in action.rule_ids:
            stats.bump(rule_id, "removed_files")
        return [{"rule_id": ";".join(action.rule_ids),
                 "kind": KIND_SKIP,
                 "rel_path": action.rel_path.as_posix(),
                 "line_no": "0", "old_text": "", "new_text": ""}]

    dst = partial / action.rel_path
    if action.kind == KIND_REWRITE:
        return _rewrite_label(action, dst, stats)

    _place_file(action.src, dst, use_copy)
    if not is_label:
        stats.images_kept += 1
    return []


def apply_plan(plan: CleanPlan, use_copy: bool = False
               ) -> Tuple[CleanStats, List[Dict[str, str]]]:
    """执行清洗计划，把结果写入输出目录。

    Args:
        plan: 清洗动作清单。
        use_copy: True 时全量真实拷贝，不使用硬链接。

    Returns:
        (统计对象, 审计行列表)。

    Raises:
        FileExistsError: 输出目录已存在。重跑前需手动删除，
            静默覆盖会让上一次的审计记录消失。
        OSError: 写盘失败，此时 .partial 目录已被清理。
    """
    dst_root = Path(plan.dst_root)
    if dst_root.exists():
        raise FileExistsError(
            f"输出目录已存在：{dst_root}；"
            f"请先删除或改用 --clean-out 指定其他位置")

    partial = dst_root.with_name(dst_root.name + PARTIAL_SUFFIX)
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)

    stats = CleanStats()
    rows: List[Dict[str, str]] = []
    try:
        for action in plan.file_actions:
            rows.extend(_run_one(action, partial, use_copy, stats))
    except OSError:
        shutil.rmtree(partial, ignore_errors=True)
        logger.error("清洗写盘失败，已清理半成品目录 %s", partial)
        raise

    os.replace(partial, dst_root)
    logger.info("清洗落盘完成：文件保留 %d/%d，标注重写 %d",
                stats.images_kept, stats.images_total,
                stats.labels_rewritten)
    return stats, rows
```

- [ ] **Step 5: 运行测试确认通过**

Run: `python -m pytest tests/test_clean_apply.py -v`
Expected: PASS，9 passed

- [ ] **Step 6: 提交**

```bash
git add core/cleaning/apply.py config/defaults.py \
        tests/test_clean_apply.py
git commit -m "feat: 清洗落盘执行，含硬链接回退与 partial 原子改名"
```

---

## Task 8: 两份 CSV 报告

**Files:**
- Modify: `core/cleaning/apply.py`（追加写报告函数）
- Test: `tests/test_clean_report.py`

**Interfaces:**
- Consumes: Task 7 的 `CleanStats` 与审计行列表、Task 1 的 `CLEAN_RULES`
- Produces:
  - `write_actions_csv(path: Path, rows: List[Dict[str, str]]) -> None`
  - `write_report_csv(path: Path, plan: CleanPlan, stats: CleanStats, before: object, after: object, cleaned_at: str) -> None`

**格式约定：**
- `_clean_actions.csv` 固定 6 列：`rule_id,kind,rel_path,line_no,old_text,new_text`
- `_clean_report.csv` 固定 3 列：`section,key,value`，列表值以 `|` 分隔（不用逗号，避免引号转义）
- `cleaned_at` 为 ISO 8601 `YYYY-MM-DDTHH:MM:SS`，本地时区，无微秒
- `before` / `after` 为 `QualityReport`，用到其 `total_score` / `weighted_score` / `fused` / `fuse_reasons` 四个属性

- [ ] **Step 1: 写失败测试**

创建 `tests/test_clean_report.py`：

```python
# -*- coding: utf-8 -*-
"""清洗报告 CSV 格式测试。"""
import csv
from pathlib import Path

from core.cleaning.apply import (
    CleanStats,
    write_actions_csv,
    write_report_csv,
)
from core.cleaning.plan import CleanPlan


class _Report:
    """最小 QualityReport 替身。"""

    def __init__(self, total, weighted, fused, reasons):
        self.total_score = total
        self.weighted_score = weighted
        self.fused = fused
        self.fuse_reasons = reasons


def _read(path):
    """读取 CSV 为字典列表。

    Args:
        path: CSV 文件路径。

    Returns:
        字典列表。
    """
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_actions_csv_header_and_rows(tmp_path):
    """明细 CSV 固定 6 列且内容原样写出。"""
    out = tmp_path / "_clean_actions.csv"
    write_actions_csv(out, [{
        "rule_id": "coord_oob", "kind": "drop",
        "rel_path": "train/labels/1.txt", "line_no": "2",
        "old_text": "1 1.8 0.5 0.3 0.4", "new_text": "",
    }])
    rows = _read(out)
    assert list(rows[0].keys()) == [
        "rule_id", "kind", "rel_path", "line_no",
        "old_text", "new_text"]
    assert rows[0]["old_text"] == "1 1.8 0.5 0.3 0.4"


def test_actions_csv_empty_still_writes_header(tmp_path):
    """无任何动作时仍写表头，便于下游无条件读取。"""
    out = tmp_path / "_clean_actions.csv"
    write_actions_csv(out, [])
    text = out.read_text(encoding="utf-8")
    assert text.startswith("rule_id,kind,rel_path")


def test_report_csv_three_columns(tmp_path):
    """汇总 CSV 为 section,key,value 三列长表。"""
    out = tmp_path / "_clean_report.csv"
    plan = CleanPlan("demo", Path("/s"), Path("/d"),
                     ["coord_oob", "zero_wh"], [])
    stats = CleanStats(images_total=10, images_kept=9,
                       images_removed=1, boxes_dropped=3)
    stats.by_rule = {"coord_oob": {"dropped": 3}}
    write_report_csv(out, plan, stats,
                     _Report(59, 78.4, True, ["归一化坐标越界"]),
                     _Report(86, 86.2, False, []),
                     "2026-08-17T10:15:30")
    rows = _read(out)
    assert list(rows[0].keys()) == ["section", "key", "value"]
    flat = {(r["section"], r["key"]): r["value"] for r in rows}
    assert flat[("meta", "cleaned_at")] == "2026-08-17T10:15:30"
    assert flat[("summary", "images_kept")] == "9"
    assert flat[("by_rule", "coord_oob.dropped")] == "3"
    assert flat[("score", "before_total")] == "59"
    assert flat[("score", "after_fused")] == "false"


def test_report_csv_list_uses_pipe(tmp_path):
    """列表值以竖线分隔，避免与 CSV 逗号冲突。"""
    out = tmp_path / "_clean_report.csv"
    plan = CleanPlan("demo", Path("/s"), Path("/d"),
                     ["coord_oob", "zero_wh"], [])
    write_report_csv(out, plan, CleanStats(),
                     _Report(59, 78.4, True,
                             ["归一化坐标越界", "有标注无图片"]),
                     _Report(86, 86.2, False, []),
                     "2026-08-17T10:15:30")
    flat = {(r["section"], r["key"]): r["value"]
            for r in _read(out)}
    assert flat[("rules", "enabled")] == "coord_oob|zero_wh"
    assert flat[("score", "before_fuse_reasons")] == \
        "归一化坐标越界|有标注无图片"
    assert flat[("score", "after_fuse_reasons")] == ""


def test_report_csv_lists_disabled_rules(tmp_path):
    """未启用的规则也记录在案，便于复现同一次清洗。"""
    out = tmp_path / "_clean_report.csv"
    plan = CleanPlan("demo", Path("/s"), Path("/d"),
                     ["coord_oob"], [])
    write_report_csv(out, plan, CleanStats(),
                     _Report(59, 78.4, True, []),
                     _Report(86, 86.2, False, []),
                     "2026-08-17T10:15:30")
    flat = {(r["section"], r["key"]): r["value"]
            for r in _read(out)}
    assert "zero_wh" in flat[("rules", "disabled")]
    assert "coord_oob" not in flat[("rules", "disabled")]
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_clean_report.py -v`
Expected: FAIL，`ImportError: cannot import name 'write_actions_csv'`

- [ ] **Step 3: 实现两份报告**

在 `core/cleaning/apply.py` 的 import 区追加：

```python
import csv

from config.version import VERSION
from core.cleaning.rules import CLEAN_RULES
```

在文件末尾追加：

```python
_ACTION_FIELDS = ("rule_id", "kind", "rel_path", "line_no",
                  "old_text", "new_text")

# 列表值的分隔符。不用逗号是因为它会与 CSV 分隔符打架，
# 逼出引号转义，让文件难以用 grep/awk 直接处理。
_LIST_SEP = "|"


def write_actions_csv(path: Path,
                      rows: List[Dict[str, str]]) -> None:
    """流式写出清洗动作明细。

    行数无上限——5 万张图的数据集动作数轻松几十万条，因此按行
    流式写出而非先在内存里拼成一个大对象。

    Args:
        path: 输出文件路径。
        rows: 审计行字典列表。

    Raises:
        OSError: 写入失败。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_ACTION_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "")
                             for k in _ACTION_FIELDS})
    logger.info("已写出清洗明细 %s（%d 行）", path, len(rows))


def _score_rows(tag: str,
                report: object) -> List[Tuple[str, str, str]]:
    """把一份质检报告展开为 score 区段的行。

    Args:
        tag: "before" 或 "after"。
        report: QualityReport 实例。

    Returns:
        (section, key, value) 三元组列表。
    """
    return [
        ("score", f"{tag}_total", str(report.total_score)),
        ("score", f"{tag}_weighted",
         f"{report.weighted_score:.1f}"),
        ("score", f"{tag}_fused",
         "true" if report.fused else "false"),
        ("score", f"{tag}_fuse_reasons",
         _LIST_SEP.join(report.fuse_reasons)),
    ]


def _summary_rows(stats: CleanStats
                  ) -> List[Tuple[str, str, str]]:
    """把统计对象展开为 summary 区段的行。

    Args:
        stats: 统计对象。

    Returns:
        (section, key, value) 三元组列表。
    """
    names = ("images_total", "images_kept", "images_removed",
             "labels_total", "labels_rewritten", "labels_removed",
             "boxes_modified", "boxes_dropped", "emptied_labels")
    return [("summary", n, str(getattr(stats, n))) for n in names]


def write_report_csv(path: Path, plan: CleanPlan,
                     stats: CleanStats, before: object,
                     after: object, cleaned_at: str) -> None:
    """写出清洗汇总报告。

    采用 section,key,value 三列长表而非宽表：by_rule 的键随启用
    规则数变化，宽表会导致列数不固定，下游读取困难。

    Args:
        path: 输出文件路径。
        plan: 清洗动作清单。
        stats: 统计对象。
        before: 清洗前的 QualityReport。
        after: 清洗后的 QualityReport。
        cleaned_at: ISO 8601 时间字符串，形如
            "2026-08-17T10:15:30"。

    Raises:
        OSError: 写入失败。
    """
    enabled = list(plan.enabled_rules)
    disabled = [r.rule_id for r in CLEAN_RULES
                if r.rule_id not in set(enabled)]
    rows: List[Tuple[str, str, str]] = [
        ("meta", "tool_version", VERSION),
        ("meta", "dataset", plan.dataset_name),
        ("meta", "src_root", str(plan.src_root)),
        ("meta", "dst_root", str(plan.dst_root)),
        ("meta", "cleaned_at", cleaned_at),
        ("rules", "enabled", _LIST_SEP.join(enabled)),
        ("rules", "disabled", _LIST_SEP.join(disabled)),
    ]
    rows.extend(_summary_rows(stats))
    for rule_id in sorted(stats.by_rule):
        for name in sorted(stats.by_rule[rule_id]):
            rows.append(("by_rule", f"{rule_id}.{name}",
                         str(stats.by_rule[rule_id][name])))
    rows.extend(_score_rows("before", before))
    rows.extend(_score_rows("after", after))

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("section", "key", "value"))
        writer.writerows(rows)
    logger.info("已写出清洗汇总 %s", path)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_clean_report.py -v`
Expected: PASS，5 passed

- [ ] **Step 5: 提交**

```bash
git add core/cleaning/apply.py tests/test_clean_report.py
git commit -m "feat: 清洗两份 CSV 报告，汇总用三列长表"
```

---

## Task 9: CLI 集成、复检与端到端验证

**Files:**
- Modify: `cli.py`
- Test: `tests/test_clean_e2e.py`

**Interfaces:**
- Consumes: Task 1 的 `resolve_enabled_rules` / `format_rules_table`、Task 6 的 `build_plan`、Task 7 的 `apply_plan`、Task 8 的两个写报告函数
- Produces: `cli.main` 新增退出码 4；新增内部函数 `_split_ids` / `_recheck` / `_clean_and_recheck` / `_build_clean_opts`

**新增 6 个 CLI 参数：**

| 参数 | 说明 |
|---|---|
| `--clean` | 总开关。不写时全部代码路径与现在完全一致 |
| `--clean-on` | 额外启用的规则，逗号分隔 |
| `--clean-off` | 关闭的规则，逗号分隔 |
| `--clean-out` | 输出根目录，默认 `<TARGET>_cleaned` |
| `--clean-copy` | 强制真实拷贝，不用硬链接 |
| `--clean-list-rules` | 打印规则表后直接退出，不扫描 |

- [ ] **Step 1: 写端到端失败测试**

创建 `tests/test_clean_e2e.py`：

```python
# -*- coding: utf-8 -*-
"""清洗端到端测试：解除熔断、幂等、原目录零改动。"""
import hashlib

import cv2
import numpy as np

from cli import main


def _write_image(path, width=64, height=64):
    """写出一张纯色 JPEG。

    Args:
        path: 目标路径。
        width: 图像宽。
        height: 图像高。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _make_dataset(root, oob=False):
    """构造一个 6 图的最小检测数据集。

    Args:
        root: 数据集根目录。
        oob: True 时给第 1 张图注入一个严重越界框。

    Returns:
        数据集根目录。
    """
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(
        "nc: 2\nnames: ['a', 'b']\n", encoding="utf-8")
    for idx in range(1, 7):
        _write_image(root / "train" / "images" / f"{idx}.jpg",
                     width=64 + idx, height=64 + idx)
        label = root / "train" / "labels" / f"{idx}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    if oob:
        (root / "train" / "labels" / "1.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n1 1.80 0.5 0.30 0.4\n",
            encoding="utf-8")
    return root


def _snapshot(root):
    """对目录下全部文件做 md5 快照。

    Args:
        root: 目录路径。

    Returns:
        相对路径到 md5 的字典。
    """
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            out[str(path.relative_to(root))] = digest
    return out


def test_clean_lifts_the_fuse(tmp_path):
    """核心断言：清洗解除熔断，总分从封顶 59 摆脱出来。"""
    root = _make_dataset(tmp_path / "ds", oob=True)
    code = main([str(root), "--clean",
                 "--clean-out", str(tmp_path / "out")])
    assert code == 0
    report = (tmp_path / "out" / "_clean_report.csv").read_text(
        encoding="utf-8")
    assert "score,before_fused,true" in report
    assert "score,after_fused,false" in report


def test_source_dataset_untouched(tmp_path):
    """核心承诺：原目录一个字节都不动。"""
    root = _make_dataset(tmp_path / "ds", oob=True)
    before = _snapshot(root)
    main([str(root), "--clean",
          "--clean-out", str(tmp_path / "out")])
    assert _snapshot(root) == before


def test_cleaned_output_is_idempotent(tmp_path):
    """幂等：对清洗结果再清洗，不应再产生任何改动。"""
    root = _make_dataset(tmp_path / "ds", oob=True)
    first = tmp_path / "out1"
    main([str(root), "--clean", "--clean-out", str(first)])
    second = tmp_path / "out2"
    main([str(first), "--clean", "--clean-out", str(second)])
    lines = (second / "_clean_actions.csv").read_text(
        encoding="utf-8").strip().splitlines()
    assert len(lines) == 1          # 只有表头


def test_data_yaml_survives_cleaning(tmp_path):
    """data.yaml 被拷贝，否则复检时分数不可比。"""
    root = _make_dataset(tmp_path / "ds", oob=True)
    out = tmp_path / "out"
    main([str(root), "--clean", "--clean-out", str(out)])
    assert (out / "data.yaml").is_file()


def test_no_clean_flag_writes_nothing(tmp_path):
    """不写 --clean 时行为与现在完全一致，不产生任何文件。"""
    root = _make_dataset(tmp_path / "ds")
    before = sorted(p.name for p in tmp_path.iterdir())
    assert main([str(root)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_clean_on_without_clean_fails(tmp_path):
    """写了 --clean-on 却没写 --clean 时报错，避免误以为清洗了。"""
    root = _make_dataset(tmp_path / "ds")
    assert main([str(root), "--clean-on", "tiny_box"]) == 4


def test_existing_output_dir_refused(tmp_path):
    """输出目录已存在时报错退出，不覆盖既有审计记录。"""
    root = _make_dataset(tmp_path / "ds")
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    assert main([str(root), "--clean",
                 "--clean-out", str(out)]) == 4
    assert (out / "keep.txt").read_text(encoding="utf-8") == "x"


def test_unknown_rule_id_fails(tmp_path):
    """未知规则 id 报错退出。"""
    root = _make_dataset(tmp_path / "ds")
    assert main([str(root), "--clean",
                 "--clean-on", "no_such_rule"]) == 4


def test_conflicting_on_off_fails(tmp_path):
    """同一 id 同时出现在 on 与 off 时报错。"""
    root = _make_dataset(tmp_path / "ds")
    assert main([str(root), "--clean", "--clean-on", "tiny_box",
                 "--clean-off", "tiny_box"]) == 4


def test_list_rules_exits_without_scanning(capsys):
    """--clean-list-rules 打印规则表后直接退出。"""
    assert main(["--clean-list-rules"]) == 0
    out = capsys.readouterr().out
    assert "coord_oob" in out
    assert "unlabeled_image" in out
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_clean_e2e.py -v`
Expected: FAIL，argparse 报 `unrecognized arguments: --clean`

- [ ] **Step 3: 更新 `cli.py` 的模块注释与 import**

把 `cli.py` 顶部的模块 docstring 替换为：

```python
# -*- coding: utf-8 -*-
"""YOLO 数据集质量检测工具 · 命令行入口。

使用方法：
    # 检测单个数据集
    python cli.py /path/to/dataset

    # 批量检测父目录下的全部数据集
    python cli.py /path/to/datasets_parent

    # 指定线程数与缓存目录
    python cli.py /path/to/dataset --workers 8 --cache .cache

    # 调整日志级别
    python cli.py /path/to/dataset --log-level DEBUG

    # 清洗并输出到新目录（原数据集一个字节都不动）
    python cli.py /path/to/dataset --clean

    # 查看全部清洗规则
    python cli.py --clean-list-rules

    # 额外开启删除未标注图，关闭去重
    python cli.py /path/to/dataset --clean \
        --clean-on unlabeled_image --clean-off exact_dup

本入口用于核心引擎的端到端验证。图形界面见计划 2。
"""
```

在 import 区（`from core.cache import save_scan` 之前）追加：

```python
from datetime import datetime

from config.defaults import (
    CLEAN_ACTIONS_NAME,
    CLEAN_REPORT_NAME,
    DEFAULT_THRESHOLDS,
)
from core.cleaning.apply import (
    apply_plan,
    write_actions_csv,
    write_report_csv,
)
from core.cleaning.plan import build_plan
from core.cleaning.rules import (
    format_rules_table,
    resolve_enabled_rules,
)
from core.discovery import DatasetSpec
```

- [ ] **Step 4: 新增三个辅助函数**

在 `_print_report` 之后、`_build_parser` 之前插入：

```python
def _split_ids(raw: Optional[str]) -> Optional[List[str]]:
    """把逗号分隔的规则 id 串拆成列表。

    Args:
        raw: 原始字符串，None 表示未提供。

    Returns:
        去空白后的 id 列表；raw 为 None 时返回 None。
    """
    if raw is None:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def _recheck(dst_root: Path,
             workers: Optional[int]) -> Optional[QualityReport]:
    """对清洗产物重新扫描评分，得到真实的清洗后分数。

    分数不估算——「提高了多少分」必须由真实扫描得出，否则这个
    承诺无法验证。

    Args:
        dst_root: 清洗输出根目录。
        workers: 扫描线程数。

    Returns:
        清洗后的质检报告；产物无法识别为数据集时返回 None。
    """
    specs, _ = discover_datasets(dst_root)
    if not specs:
        logger.error("清洗产物无法识别为数据集：%s", dst_root)
        return None
    result = scan_dataset(specs[0], workers=workers)
    return score_dataset(specs[0].name, run_all_dimensions(result))


def _clean_and_recheck(result: ScanResult, before: QualityReport,
                       spec: DatasetSpec, multi: bool,
                       workers: Optional[int],
                       opts: Dict) -> None:
    """执行清洗、复检并写出两份报告。

    Args:
        result: 扫描结果。
        before: 清洗前的质检报告。
        spec: 数据集描述。
        multi: 是否批量模式，决定输出目录是否再套一层数据集名。
        workers: 扫描线程数。
        opts: 清洗选项字典，含 out_root / enabled / use_copy。

    Raises:
        FileExistsError: 输出目录已存在。
        OSError: 写盘失败。
    """
    out_root = Path(opts["out_root"])
    dst = out_root / spec.name if multi else out_root
    plan = build_plan(result, dst, opts["enabled"],
                      DEFAULT_THRESHOLDS)
    stats, rows = apply_plan(plan, use_copy=opts["use_copy"])
    write_actions_csv(dst / CLEAN_ACTIONS_NAME, rows)

    after = _recheck(dst, workers)
    if after is None:
        return
    stamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    write_report_csv(dst / CLEAN_REPORT_NAME, plan, stats,
                     before, after, stamp)
    logger.info("%s 清洗完成：总分 %d → %d（加权 %.1f → %.1f）",
                spec.name, before.total_score, after.total_score,
                before.weighted_score, after.weighted_score)
```

- [ ] **Step 5: 修改 `inspect_target` 接入清洗**

把 `inspect_target` 整体替换为：

```python
def inspect_target(target: Path, workers: Optional[int] = None,
                   cache_dir: Optional[Path] = None,
                   clean_opts: Optional[Dict] = None
                   ) -> List[QualityReport]:
    """对目标目录执行完整质检，自动区分单数据集与批量模式。

    Args:
        target: 用户指定的目录。
        workers: 扫描并发线程数，None 表示按预留 20% 自动计算。
        cache_dir: 缓存目录，None 表示不落盘。
        clean_opts: 清洗选项字典，含 out_root / enabled /
            use_copy 三个键；None 表示不清洗。

    Returns:
        QualityReport 列表，按总分降序排列。未发现任何数据集时
        返回空列表。

    Raises:
        ValueError: 目标目录不存在或不可读。
        FileExistsError: 清洗输出目录已存在。
        OSError: 清洗写盘失败。
    """
    specs, skipped = discover_datasets(target)
    for path in skipped:
        logger.warning("已跳过无法识别的目录：%s", path)
    if not specs:
        logger.error("未发现任何可识别的数据集：%s", target)
        return []

    multi = len(specs) > 1
    reports: List[QualityReport] = []
    for spec in specs:
        try:
            result = scan_dataset(spec, workers=workers)
        except ValueError as exc:
            logger.error("跳过数据集 %s：%s", spec.name, exc)
            continue
        if cache_dir is not None:
            save_scan(result, cache_dir)
        report = score_dataset(spec.name,
                               run_all_dimensions(result))
        reports.append(report)
        if clean_opts is not None:
            _clean_and_recheck(result, report, spec, multi,
                               workers, clean_opts)

    reports.sort(key=lambda r: r.total_score, reverse=True)
    return reports
```

- [ ] **Step 6: 修改 `_build_parser` 追加 6 个参数**

`target` 改为可选（`--clean-list-rules` 不需要目标目录）：

```python
def _build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。

    Returns:
        已配置好全部参数的 ArgumentParser 实例。
    """
    parser = argparse.ArgumentParser(
        description="YOLO 数据集质量检测工具（核心引擎 CLI）")
    parser.add_argument("target", type=str, nargs="?",
                        default=None,
                        help="数据集目录，或含多个数据集的父目录")
    # help 文本里的 % 需转义，否则 argparse 会当作格式化占位符
    parser.add_argument("--workers", type=int, default=None,
                        help="扫描线程数，默认按预留 20%% 自动计算")
    parser.add_argument("--cache", type=str, default=None,
                        help="扫描结果缓存目录，默认不落盘")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING",
                                 "ERROR"],
                        help="日志级别，默认 INFO")
    parser.add_argument("--clean", action="store_true",
                        help="启用清洗，输出到新目录，原数据集不动")
    parser.add_argument("--clean-on", type=str, default=None,
                        help="额外启用的清洗规则，逗号分隔")
    parser.add_argument("--clean-off", type=str, default=None,
                        help="关闭的清洗规则，逗号分隔")
    parser.add_argument("--clean-out", type=str, default=None,
                        help="清洗输出根目录，默认 <TARGET>_cleaned")
    parser.add_argument("--clean-copy", action="store_true",
                        help="强制真实拷贝，不使用硬链接")
    parser.add_argument("--clean-list-rules", action="store_true",
                        help="打印全部清洗规则后退出，不扫描")
    return parser
```

- [ ] **Step 7: 修改 `main`**

在 `_build_parser` 之后、`main` 之前插入：

```python
def _build_clean_opts(args: argparse.Namespace) -> Dict:
    """从命令行参数构造清洗选项字典。

    Args:
        args: 已解析的命令行参数。

    Returns:
        含 out_root / enabled / use_copy 三个键的字典。

    Raises:
        ValueError: 规则 id 未知或 on/off 冲突。
    """
    enabled = resolve_enabled_rules(_split_ids(args.clean_on),
                                    _split_ids(args.clean_off))
    out = (Path(args.clean_out) if args.clean_out
           else Path(str(args.target).rstrip("/\\") + "_cleaned"))
    logger.info("清洗已启用，输出到 %s，规则 %d 条",
                out, len(enabled))
    return {"out_root": out, "enabled": enabled,
            "use_copy": args.clean_copy}
```

把 `main` 整体替换为：

```python
def main(argv: Optional[List[str]] = None) -> int:
    """命令行入口。

    Args:
        argv: 参数列表，None 表示取 sys.argv[1:]。

    Returns:
        退出码：0 成功，2 目标目录不可用，3 未发现数据集，
        4 清洗失败。
    """
    args = _build_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s")

    if args.clean_list_rules:
        sys.stdout.write(format_rules_table() + "\n")
        return 0

    if args.target is None:
        logger.error("缺少目标目录。用法：python cli.py TARGET")
        return 2

    clean_opts = None
    if args.clean:
        try:
            clean_opts = _build_clean_opts(args)
        except ValueError as exc:
            logger.error("%s", exc)
            return 4
    elif args.clean_on or args.clean_off:
        logger.error(
            "指定了 --clean-on/--clean-off 但未指定 --clean，"
            "清洗不会执行；请补上 --clean 或删除这些参数")
        return 4

    target = Path(args.target)
    cache_dir = Path(args.cache) if args.cache else None
    try:
        reports = inspect_target(target, args.workers, cache_dir,
                                 clean_opts)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    except FileExistsError as exc:
        logger.error("%s", exc)
        return 4
    except OSError as exc:
        logger.error("清洗写盘失败：%s", exc)
        return 4

    if not reports:
        return 3

    logger.info("=" * 60)
    logger.info("质检完成，共 %d 个数据集（按总分降序）",
                len(reports))
    logger.info("=" * 60)
    for report in reports:
        _print_report(report)
    return 0
```

- [ ] **Step 8: 运行端到端测试确认通过**

Run: `python -m pytest tests/test_clean_e2e.py -v`
Expected: PASS，10 passed

- [ ] **Step 9: 运行全量测试确认无回归**

Run: `python -m pytest tests/ -v`
Expected: PASS，现有全部测试原样通过，无需修改任何既有测试

- [ ] **Step 10: 手工验证 `--clean-list-rules`**

Run: `python cli.py --clean-list-rules`
Expected: 打印 13 行规则表，含 `coord_oob` / `unlabeled_image` 等 id 与「开」「关」标记

- [ ] **Step 11: 提交**

```bash
git add cli.py tests/test_clean_e2e.py
git commit -m "feat: CLI 清洗入口，含复检与前后分数对比"
```

---

## 计划自检结果

### 1. Spec 覆盖检查

| Spec 章节 | 对应任务 | 状态 |
|---|---|---|
| 3.3 清洗子系统模块划分 | Task 1 / 2 / 7 | ✅ |
| 4 规则注册表（13 条，10 开 3 关） | Task 1 建表，Task 2～5 实现 | ✅ |
| 4.2 约束 1（near_dup 跟随上限） | Task 4 `rule_near_dup` | ✅ |
| 4.2 约束 2（class_oob 需权威 nc） | Task 3 `rule_class_oob` | ✅ |
| 4.2 约束 3（复用现有阈值） | Task 3 / 4 全部从 `thresholds` 取值 | ✅ |
| 4.3 冲突 1（split_leak 优先） | Task 4 `_FILE_RULE_ORDER` | ✅ |
| 4.3 冲突 2（删空保留图片） | Task 6 + Task 7 `emptied_labels` | ✅ |
| 4.4 执行顺序 | Task 6 `_collect_line_actions` + Task 7 `_rewrite_label` | ✅ |
| 4.7 `CleanRule` 代码形态 | Task 1 | ✅ |
| 5 数据结构 | Task 2 | ✅ |
| 5.1 删图必删标注不变量 | Task 6，测试 `test_deleted_image_also_deletes_its_label` | ✅ |
| 6.1 三类文件处理方式 | Task 7 `_place_file` + Task 6 `_iter_extra_files` | ✅ |
| 6.2 data.yaml 必须拷贝 | Task 6，测试 `test_data_yaml_is_copied` + E2E | ✅ |
| 6.3 硬链接回退 | Task 7 `_place_file` | ✅ |
| 6.4 `.partial` 原子性 | Task 7 `apply_plan` | ✅ |
| 7.1 `_clean_report.csv` 三列长表 | Task 8 | ✅ |
| 7.2 `_clean_actions.csv` 六列 | Task 8 | ✅ |
| 7.3 复检必须真扫描 | Task 9 `_recheck` | ✅ |
| 9 CLI 六参数 + 错误处理 + 退出码 4 | Task 9 | ✅ |
| 10 测试目标 1～11 | 见下表 | ✅ |

Spec 测试目标逐条落位：

| Spec 目标 | 落在 |
|---|---|
| 1 每条规则各自正确 | Task 2/3/4/5 共 43 个测试 |
| 2 coord_oob IoU 分流 | `test_coord_oob_slight_overflow_is_modified` / `_severe_overflow_is_dropped` / `_threshold_boundary_keeps_box` |
| 3 清洗解除熔断 | `test_clean_lifts_the_fuse` |
| 4 不产生孤儿标注 | `test_deleted_image_also_deletes_its_label` |
| 5 幂等 | `test_cleaned_output_is_idempotent` |
| 6 原目录零改动 | `test_source_dataset_untouched` |
| 7 冲突仲裁 | `test_split_leak_wins_over_exact_dup` |
| 8 data.yaml 被拷贝 | `test_data_yaml_survives_cleaning` |
| 9 不写 --clean 行为不变 | `test_no_clean_flag_writes_nothing` + Task 9 Step 9 全量回归 |
| 10 --clean-on 未配 --clean | `test_clean_on_without_clean_fails` |
| 11 输出目录已存在不覆盖 | `test_existing_output_dir_refused` |

**不在本计划范围（属计划 B）**：Spec 第八章全部、4.5、4.6、规则表第 14 条 `cross_check`、`LineAction` 的 `"add"` kind、测试目标 12～36。

### 2. 占位符扫描

无 TBD / TODO / 「类似 Task N」/ 无代码的实现步骤。每个实现步骤均给出完整可运行代码。

### 3. 类型一致性检查

| 名称 | 定义于 | 使用于 | 一致 |
|---|---|---|---|
| `LineAction(line_no, rule_id, kind, old_text, new_text)` | Task 2 | Task 3/7 | ✅ |
| `FileAction(src, rel_path, kind, rule_ids, line_actions)` | Task 2 | Task 6/7 | ✅ |
| `CleanPlan(dataset_name, src_root, dst_root, enabled_rules, file_actions)` | Task 2 | Task 6/7/8/9 | ✅ |
| `BoxAction = Tuple[int, LineAction]` | Task 2 | Task 3/6 | ✅ |
| `KIND_MODIFY/DROP/LINK/REWRITE/SKIP` | Task 2 | Task 6/7 | ✅ |
| `SPLIT_PRIORITY` / `_SPLIT_FALLBACK` | Task 2 常量区 | Task 4 `rule_split_leak` | ✅ |
| `resolve_enabled_rules(on, off)` | Task 1 | Task 9 | ✅ |
| `format_rules_table()` | Task 1 | Task 9 | ✅ |
| `CLEAN_RULES` | Task 1 | Task 8 `write_report_csv` | ✅ |
| `collect_file_drops(result, enabled, thresholds)` | Task 4 | Task 6 | ✅ |
| `build_plan(result, dst_root, enabled, thresholds)` | Task 6 | Task 9 | ✅ |
| `apply_plan(plan, use_copy) -> (CleanStats, rows)` | Task 7 | Task 9 | ✅ |
| `CleanStats.by_rule: Dict[str, Dict[str, int]]` | Task 7 | Task 8 | ✅ |
| `CleanStats.bump(rule_id, field_name)` | Task 7 | Task 7 内部 | ✅ |
| `write_actions_csv(path, rows)` | Task 8 | Task 9 | ✅ |
| `write_report_csv(path, plan, stats, before, after, cleaned_at)` | Task 8 | Task 9 | ✅ |
| `CLEAN_REPORT_NAME` / `CLEAN_ACTIONS_NAME` / `PARTIAL_SUFFIX` | Task 7 Step 1 | Task 7/9 | ✅ |

### 4. 自检中发现并已修正的四处

1. **`old_text` 无法在 plan 阶段填充** —— `boxes_df` 只有 `line_no`，没有原始行文本。若坚持在 plan 阶段填 `old_text`，`plan.py` 就必须读文件，破坏纯函数性质。已改为：plan 阶段留空，Task 7 的 `_rewrite_label` 读原文件时按行号回填，仅用于审计文件。Task 2 的 Interfaces 段已注明。
2. **`--clean-list-rules` 需要 `target` 可选** —— 原 `cli.py` 的 `target` 是必需位置参数，`python cli.py --clean-list-rules` 会被 argparse 直接拒绝。Task 9 Step 6 已把 `target` 改为 `nargs="?"`，并在 `main` 中补上「未提供 target 时返回 2」的分支。
3. **`_place_file` 需显式检查源文件存在** —— `os.link()` 对不存在的源抛 `OSError`，`shutil.copy2` 抛 `FileNotFoundError`（`OSError` 子类）。为让 `test_partial_cleaned_on_failure` 在硬链接与拷贝两种模式下都稳定失败，Task 7 的 `_place_file` 已在最前加显式 `is_file()` 检查。
4. **`SPLIT_PRIORITY` 定义位置** —— 初稿把它放在 Task 4，但 Task 4 的实现代码追加在 `plan.py` 末尾，而常量应集中在文件顶部。已移到 Task 2 Step 3 的常量区，Task 4 的 Interfaces 段标注为 Consumes。
5. **错误码写成了字符串字面量** —— 初稿的 `_collect_line_actions` 里写的是 `("lex", "token", "poly_odd")` 等字面量，而测试导入的是 `core.labels` 的 `ERR_*` 常量。两者当前取值一致，但常量值一旦改动，字面量既不报错也不再命中，**清洗会静默失效**。已在 Task 2 Step 3 的常量区导入 `ERR_*` 并定义 `_FORMAT_ERROR_CODES` / `_POLY_BROKEN_CODES`，Task 6 改为引用这两个常量。

### 5. 计划规模

9 个任务，58 个可勾选步骤。每个任务以「测试先失败 → 最小实现 → 测试通过 → 提交」收尾，
任务边界处均可独立交付并被评审拒绝或通过。
