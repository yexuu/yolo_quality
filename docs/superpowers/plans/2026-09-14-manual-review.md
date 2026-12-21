# 问题定位与人工复核 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 页② 对图像级问题圈出局部位置并给出判定说明，增加"人工判定：不是问题"勾选并持久化到数据集目录，人工否决的问题在页③ 清洗时豁免。

**Architecture:** 复核存储（`core/review.py`）以 CSV 落在数据集根目录，按（相对路径、检查项、行号）建键；清洗层新增 `CleanOverrides` 在文件级与行级汇总处按键过滤；分块定位（`core/localize.py`）复用整图指标与阈值逐块判定，预览层叠加半透明红块并显示说明文字。

**Tech Stack:** Python 3.9+、pandas、OpenCV、Pillow、PySide6 6.7.3、pytest（`QT_QPA_PLATFORM=offscreen`）。

**Spec:** `docs/superpowers/specs/2026-09-14-manual-review-design.md`

## Global Constraints

- PEP8，单行不超过 80 字符（按字符计），4 空格缩进。
- 所有函数带类型提示与 Google 风格中文 docstring。
- 禁止裸 except；文件写入 `encoding` 显式指定；写入后校验。
- `ui/` 只允许导入 `core/` 与 `config/`。
- 本项目不是 git 仓库，"Commit" 步骤改为运行全量测试确认绿色。
- 测试命令统一为 `.venv/bin/python -m pytest <path> -q`。
- 不改 `core/scoring.py`；`build_plan` 新参数默认 `None`，现有调用方不改。

---

## 文件结构

| 文件 | 职责 |
|---|---|
| `core/cleaning/rules.py` | 追加 4 条规则；新增 `ITEM_TO_RULE` 映射 |
| `core/cleaning/plan.py` | 4 条整图删除规则；`CleanOverrides`；三处过滤 |
| `core/metrics/image_quality.py` | 四项总是附带 findings |
| `core/review.py`（新） | `ReviewKey` / `ReviewStore` / `make_key` |
| `core/localize.py`（新） | `Localization` / `localize` / `explain` |
| `ui/preview.py` | `render_overlay` |
| `ui/result_tab.py` | 人工判定列、说明标签、store 注入 |
| `ui/worker.py` | `run_plan` 透传 overrides |
| `ui/app.py` / `ui/clean_tab.py` | 每数据集加载 store；预览计划时传 overrides |

---

### Task 1: 规则表追加四条规则与检查项映射

**Files:**
- Modify: `core/cleaning/rules.py:44-58`（`CLEAN_RULES`）、末尾追加 `ITEM_TO_RULE`
- Modify: `core/cleaning/rules.py:127`（docstring "13 行" 改 "17 行"）
- Test: `tests/test_clean_rules.py`

**Interfaces:**
- Produces: `ITEM_TO_RULE: Dict[str, str]`（检查项名 → rule_id）；4 个新 rule_id：`blur` `dark` `overexposed` `low_entropy`。

- [x] **Step 1: 改现有计数断言并新增测试**

把 `tests/test_clean_rules.py` 的 `test_rule_count` 与 `test_default_on_off_split` 改为：

```python
def test_rule_count():
    """规则表固定 17 条。"""
    assert len(CLEAN_RULES) == 17


def test_default_on_off_split():
    """10 条默认启用，7 条默认关闭。"""
    on = [r for r in CLEAN_RULES if r.default_on]
    off = [r for r in CLEAN_RULES if not r.default_on]
    assert len(on) == 10
    assert len(off) == 7
    assert {r.rule_id for r in off} == {
        "near_dup", "unlabeled_image", "tiny_box",
        "blur", "dark", "overexposed", "low_entropy"}
```

文件末尾追加：

```python
def test_image_quality_rules_are_l3_and_off():
    """图质四条规则均为整图删除且默认关闭。"""
    from core.cleaning.rules import LEVEL_L3
    for rid in ("blur", "dark", "overexposed", "low_entropy"):
        assert RULE_BY_ID[rid].level == LEVEL_L3
        assert RULE_BY_ID[rid].default_on is False


def test_item_to_rule_covers_every_rule():
    """每条规则至少被一个检查项引用，且映射值都是合法 rule_id。"""
    from core.cleaning.rules import ITEM_TO_RULE
    assert set(ITEM_TO_RULE.values()) == set(RULE_BY_ID)


def test_item_to_rule_image_quality_names():
    """图质四项按检查项中文名映射。"""
    from core.cleaning.rules import ITEM_TO_RULE
    assert ITEM_TO_RULE["模糊"] == "blur"
    assert ITEM_TO_RULE["过暗"] == "dark"
    assert ITEM_TO_RULE["过曝"] == "overexposed"
    assert ITEM_TO_RULE["低信息量"] == "low_entropy"
```

- [x] **Step 2: 运行确认失败**

Run: `.venv/bin/python -m pytest tests/test_clean_rules.py -q`
Expected: FAIL（`len(CLEAN_RULES) == 17` 断言失败；`ITEM_TO_RULE` ImportError）

- [x] **Step 3: 实现**

`CLEAN_RULES` 元组在 `CleanRule("tiny_box", ...)` 之后追加：

```python
    CleanRule("blur", "模糊", False, LEVEL_L3),
    CleanRule("dark", "过暗", False, LEVEL_L3),
    CleanRule("overexposed", "过曝", False, LEVEL_L3),
    CleanRule("low_entropy", "低信息量", False, LEVEL_L3),
```

`format_rules_table` docstring 的"13 行"改为"17 行"。文件末尾追加：

```python
# 质检检查项名称 → 清洗规则 id。人工否决某条问题时，靠这张表找到
# 它在清洗计划里对应的规则，从而豁免该图/该行。没有出现在表里的
# 检查项（分布类、语义类、EXIF）没有清洗规则，人工否决只记录。
ITEM_TO_RULE: Dict[str, str] = {
    "txt 格式错误": "bad_format",
    "类别号越界": "class_oob",
    "归一化坐标越界": "coord_oob",
    "零面积或负宽高框": "zero_wh",
    "多边形顶点数不足": "poly_broken",
    "多边形自交叉": "poly_broken",
    "同类高 IoU 重复框": "dup_box",
    "同类框完全包含": "dup_box",
    "极小目标": "tiny_box",
    "有标注无图片": "orphan_label",
    "未标注图": "unlabeled_image",
    "文件编码异常": "encoding",
    "精确重复": "exact_dup",
    "近似重复": "near_dup",
    "跨划分图像泄漏": "split_leak",
    "模糊": "blur",
    "过暗": "dark",
    "过曝": "overexposed",
    "低信息量": "low_entropy",
}
```

- [x] **Step 4: 运行确认通过**

Run: `.venv/bin/python -m pytest tests/test_clean_rules.py tests/test_cli.py -q`
Expected: PASS（`test_cli.py` 里若有"13 条规则"相关断言随之修正）

---

### Task 2: 四条整图删除规则实现

**Files:**
- Modify: `core/cleaning/plan.py`（`rule_unlabeled_image` 之后新增 4 个函数；`_FILE_RULE_ORDER`；`collect_file_drops` 分发）
- Test: `tests/test_clean_plan_file.py`

**Interfaces:**
- Produces: `rule_blur(images, thresh) -> Set[int]`，`rule_dark(images, thresh)`，`rule_overexposed(images, thresh)`，`rule_low_entropy(images, thresh)`。
- 依赖 `images_df` 列：`img_id` `is_corrupt` `lap_var` `gray_mean` `entropy`。

- [x] **Step 1: 写失败测试**

`tests/test_clean_plan_file.py` 的 `_IMG_COLS` 改为：

```python
_IMG_COLS = ["img_id", "split", "img_path", "label_path", "md5",
             "phash", "has_label_file", "box_count", "is_corrupt",
             "lap_var", "gray_mean", "entropy"]
```

`_images` 的默认字典追加 `"is_corrupt": False, "lap_var": 300.0,
"gray_mean": 128.0, "entropy": 7.0`。`_TH` 改为：

```python
_TH = {"phash_hamming_thresh": 5, "near_dup_max_images": 200000,
       "blur_lap_var_thresh": 15.0, "dark_mean_thresh": 40,
       "bright_mean_thresh": 215, "low_entropy_thresh": 4.0}
```

顶部 import 追加 `rule_blur, rule_dark, rule_low_entropy,
rule_overexposed`。末尾追加：

```python
def test_blur_rule_hits_below_thresh():
    """lap_var 低于阈值的图被删，损坏图不参与。"""
    images = _images([
        {"img_id": 1, "lap_var": 5.0},
        {"img_id": 2, "lap_var": 50.0},
        {"img_id": 3, "lap_var": 1.0, "is_corrupt": True},
    ])
    assert rule_blur(images, 15.0) == {1}


def test_dark_and_overexposed_rules():
    """灰度均值低于/高于阈值分别命中过暗/过曝。"""
    images = _images([
        {"img_id": 1, "gray_mean": 20.0},
        {"img_id": 2, "gray_mean": 128.0},
        {"img_id": 3, "gray_mean": 240.0},
    ])
    assert rule_dark(images, 40) == {1}
    assert rule_overexposed(images, 215) == {3}


def test_low_entropy_rule():
    """熵低于阈值命中。"""
    images = _images([
        {"img_id": 1, "entropy": 2.0},
        {"img_id": 2, "entropy": 7.0},
    ])
    assert rule_low_entropy(images, 4.0) == {1}


def test_image_quality_rules_only_when_enabled():
    """未启用 blur 时模糊图不删；启用后归因为 blur。"""
    images = _images([{"img_id": 1, "lap_var": 5.0}])
    off = collect_file_drops(_FakeResult(images), ["exact_dup"], _TH)
    assert off.img_ids == set()
    on = collect_file_drops(_FakeResult(images), ["blur"], _TH)
    assert on.img_ids == {1}
    assert on.reason_by_img[1] == "blur"


def test_image_quality_rules_have_lowest_priority():
    """同图既是精确重复又模糊时归因为 exact_dup。"""
    images = _images([
        {"img_id": 1, "md5": "aa"},
        {"img_id": 2, "md5": "aa", "lap_var": 5.0},
    ])
    drops = collect_file_drops(_FakeResult(images),
                               ["exact_dup", "blur"], _TH)
    assert drops.reason_by_img[2] == "exact_dup"
```

- [x] **Step 2: 运行确认失败**

Run: `.venv/bin/python -m pytest tests/test_clean_plan_file.py -q`
Expected: FAIL（ImportError: rule_blur）

- [x] **Step 3: 实现**

`core/cleaning/plan.py` 在 `rule_unlabeled_image` 之后追加：

```python
def _valid_images(images: pd.DataFrame) -> pd.DataFrame:
    """剔除损坏图：损坏图的亮度/模糊/熵全为 0，会被图质规则误删。

    Args:
        images: images_df。

    Returns:
        is_corrupt 为 False 的子表；无该列时原样返回。
    """
    if images.empty or "is_corrupt" not in images.columns:
        return images
    return images[~images["is_corrupt"].astype(bool)]


def rule_blur(images: pd.DataFrame, thresh: float) -> Set[int]:
    """整图删除规则：拉普拉斯方差低于阈值判为模糊。

    Args:
        images: images_df。
        thresh: blur_lap_var_thresh。

    Returns:
        命中的 img_id 集合。
    """
    valid = _valid_images(images)
    if valid.empty:
        return set()
    return set(valid.loc[valid["lap_var"] < thresh, "img_id"]
               .astype(int))


def rule_dark(images: pd.DataFrame, thresh: float) -> Set[int]:
    """整图删除规则：灰度均值低于阈值判为过暗。

    Args:
        images: images_df。
        thresh: dark_mean_thresh。

    Returns:
        命中的 img_id 集合。
    """
    valid = _valid_images(images)
    if valid.empty:
        return set()
    return set(valid.loc[valid["gray_mean"] < thresh, "img_id"]
               .astype(int))


def rule_overexposed(images: pd.DataFrame, thresh: float
                     ) -> Set[int]:
    """整图删除规则：灰度均值高于阈值判为过曝。

    Args:
        images: images_df。
        thresh: bright_mean_thresh。

    Returns:
        命中的 img_id 集合。
    """
    valid = _valid_images(images)
    if valid.empty:
        return set()
    return set(valid.loc[valid["gray_mean"] > thresh, "img_id"]
               .astype(int))


def rule_low_entropy(images: pd.DataFrame, thresh: float
                     ) -> Set[int]:
    """整图删除规则：直方图熵低于阈值判为低信息量。

    Args:
        images: images_df。
        thresh: low_entropy_thresh。

    Returns:
        命中的 img_id 集合。
    """
    valid = _valid_images(images)
    if valid.empty:
        return set()
    return set(valid.loc[valid["entropy"] < thresh, "img_id"]
               .astype(int))
```

`_FILE_RULE_ORDER` 改为：

```python
_FILE_RULE_ORDER = ("split_leak", "exact_dup", "near_dup",
                    "unlabeled_image", "blur", "dark",
                    "overexposed", "low_entropy")
```

`collect_file_drops` 在 `if "unlabeled_image" in active:` 块之后追加：

```python
    if "blur" in active:
        hits["blur"] = rule_blur(images,
                                 thresholds["blur_lap_var_thresh"])
    if "dark" in active:
        hits["dark"] = rule_dark(images, thresholds["dark_mean_thresh"])
    if "overexposed" in active:
        hits["overexposed"] = rule_overexposed(
            images, thresholds["bright_mean_thresh"])
    if "low_entropy" in active:
        hits["low_entropy"] = rule_low_entropy(
            images, thresholds["low_entropy_thresh"])
```

- [x] **Step 4: 运行确认通过**

Run: `.venv/bin/python -m pytest tests/test_clean_plan_file.py tests/test_clean_assemble.py tests/test_clean_e2e.py -q`
Expected: PASS

---

### Task 3: `CleanOverrides` 与三处过滤

**Files:**
- Modify: `core/cleaning/plan.py`（`FileDrops` 之前新增 `CleanOverrides`；`collect_file_drops`、`_collect_line_actions`、`build_plan` 加参数）
- Test: `tests/test_clean_plan_file.py`、`tests/test_clean_plan_line.py`、`tests/test_clean_assemble.py`

**Interfaces:**
- Produces: `CleanOverrides(files: Set[Tuple[int, str]], lines: Set[Tuple[int, int, str]], label_paths: Set[Path])`；`build_plan(result, dst_root, enabled, thresholds, overrides: Optional[CleanOverrides] = None)`；`collect_file_drops(..., overrides=None)`。

- [x] **Step 1: 写失败测试**

`tests/test_clean_plan_file.py` 末尾追加（import 追加 `CleanOverrides`）：

```python
def test_overrides_exempt_file_drop():
    """人工否决 (img_id, rule_id) 后该图不再删除。"""
    images = _images([
        {"img_id": 1, "md5": "aa"},
        {"img_id": 2, "md5": "aa"},
    ])
    ov = CleanOverrides(files={(2, "exact_dup")})
    drops = collect_file_drops(_FakeResult(images), ["exact_dup"],
                               _TH, ov)
    assert drops.img_ids == set()


def test_overrides_only_match_same_rule():
    """否决的是 near_dup，不影响 exact_dup 对同图的删除。"""
    images = _images([
        {"img_id": 1, "md5": "aa"},
        {"img_id": 2, "md5": "aa"},
    ])
    ov = CleanOverrides(files={(2, "near_dup")})
    drops = collect_file_drops(_FakeResult(images), ["exact_dup"],
                               _TH, ov)
    assert drops.img_ids == {2}


def test_overrides_exempt_orphan_label():
    """否决的孤儿标注路径不再列入删除。"""
    keep = Path("/d/train/labels/a.txt")
    drop = Path("/d/train/labels/b.txt")
    ov = CleanOverrides(label_paths={keep})
    drops = collect_file_drops(
        _FakeResult(_images([]), [keep, drop]), ["orphan_label"],
        _TH, ov)
    assert drops.orphan_labels == {drop}
```

`tests/test_clean_plan_line.py` 末尾追加（import 追加
`CleanOverrides, _collect_line_actions`）：

```python
class _LineResult:
    """最小 ScanResult 替身，只提供 boxes_df 与 spec。"""

    def __init__(self, boxes):
        self.boxes_df = boxes
        self.images_df = pd.DataFrame()
        self.orphan_labels = []

        class _Spec:
            nc = 2
            nc_source = "data.yaml"
        self.spec = _Spec()


def test_overrides_exempt_line_action():
    """人工否决 (img_id, line_no, rule_id) 后该行动作消失。"""
    boxes = _boxes([
        {"img_id": 1, "line_no": 1, "error_code": ERR_ZERO_WH},
        {"img_id": 1, "line_no": 2, "error_code": ERR_ZERO_WH},
    ])
    th = {"dup_box_iou_thresh": 0.9, "anno_min_pixel": 4}
    ov = CleanOverrides(lines={(1, 1, "zero_wh")})
    grouped = _collect_line_actions(_LineResult(boxes), ["zero_wh"],
                                    th, ov)
    assert [a.line_no for a in grouped[1]] == [2]
```

`tests/test_clean_assemble.py` 末尾追加一个用例，验证 `build_plan`
透传（先读该文件第 1～100 行确认 `_Result` 与 images/boxes 夹具的
构造方式，按其写法构造一份健康数据）：

```python
def test_build_plan_accepts_overrides(tmp_path):
    """overrides=None 与显式空 overrides 产出相同计划。"""
    from core.cleaning.plan import CleanOverrides
    root, images, boxes = _healthy_fixture(tmp_path)   # 按文件内已有方式
    a = build_plan(_Result(root, images, boxes), root / "out",
                   ["exact_dup"], DEFAULT_THRESHOLDS)
    b = build_plan(_Result(root, images, boxes), root / "out",
                   ["exact_dup"], DEFAULT_THRESHOLDS, CleanOverrides())
    assert [f.kind for f in a.file_actions] == \
        [f.kind for f in b.file_actions]
```

- [x] **Step 2: 运行确认失败**

Run: `.venv/bin/python -m pytest tests/test_clean_plan_file.py tests/test_clean_plan_line.py -q`
Expected: FAIL（ImportError: CleanOverrides）

- [x] **Step 3: 实现**

`core/cleaning/plan.py` 在 `class FileDrops` 之前追加：

```python
@dataclass
class CleanOverrides:
    """人工复核产生的清洗豁免键。

    Attributes:
        files: (img_id, rule_id)，该图在该规则下不删除。
        lines: (img_id, line_no, rule_id)，该行在该规则下不改不删。
        label_paths: 标注文件路径，孤儿标注不删、编码异常不改写。
    """

    files: Set[Tuple[int, str]] = field(default_factory=set)
    lines: Set[Tuple[int, int, str]] = field(default_factory=set)
    label_paths: Set[Path] = field(default_factory=set)
```

`collect_file_drops` 签名加 `overrides: Optional[CleanOverrides] = None`，
docstring 加 `overrides: 人工豁免键，None 表示无。`；在 `drops = FileDrops()`
之前插入：

```python
    ov = overrides or CleanOverrides()
    for rule_id, ids in hits.items():
        hits[rule_id] = {i for i in ids if (i, rule_id) not in ov.files}
```

`orphan_labels` 赋值改为：

```python
    if "orphan_label" in active:
        drops.orphan_labels = rule_orphan_label(
            [p for p in result.orphan_labels
             if p not in ov.label_paths])
```

`_collect_line_actions` 签名加 `overrides: Optional[CleanOverrides] = None`，
在 `grouped: Dict[...] = {}` 之前插入：

```python
    ov = overrides or CleanOverrides()
    pairs = [(img_id, action) for img_id, action in pairs
             if (img_id, action.line_no, action.rule_id)
             not in ov.lines]
```

`build_plan` 签名加 `overrides: Optional[CleanOverrides] = None`，
docstring 加参数说明；调用改为
`collect_file_drops(result, enabled, thresholds, overrides)` 与
`_collect_line_actions(result, enabled, thresholds, overrides)`；编码
改写的路径列表改为：

```python
    ov = overrides or CleanOverrides()
    if "encoding" in enabled and not images.empty:
        rewrites = rule_encoding(
            [Path(p) for p in images["label_path"]
             if str(p) and Path(p) not in ov.label_paths])
```

- [x] **Step 4: 运行确认通过**

Run: `.venv/bin/python -m pytest tests/test_clean_plan_file.py tests/test_clean_plan_line.py tests/test_clean_assemble.py tests/test_clean_e2e.py -q`
Expected: PASS

---

### Task 4: 图质四项总是附带 findings

**Files:**
- Modify: `core/metrics/image_quality.py:60-85`（`_ratio_check` 加 `always_list` 参数）、`:248-261`（四处调用）
- Test: `tests/test_image_quality.py`

- [x] **Step 1: 写失败测试**

```python
def test_blur_pass_level_still_lists_findings() -> None:
    """模糊占比未达告警时，命中图仍逐张列出供人工复核。"""
    images = [_img_row(i) for i in range(20)]
    images[0]["lap_var"] = 5.0
    dim = check_image_quality(_result(images))
    check = next(c for c in dim.checks if c.item == "模糊")
    assert check.level == LEVEL_PASS
    assert [f.img_id for f in check.findings] == [0]


def test_dark_bright_entropy_pass_level_list_findings() -> None:
    """过暗/过曝/低信息量在通过级别同样列出命中图。"""
    images = [_img_row(i) for i in range(40)]
    images[1]["gray_mean"] = 10.0
    images[2]["gray_mean"] = 250.0
    images[3]["entropy"] = 1.0
    dim = check_image_quality(_result(images))
    by_item = {c.item: c for c in dim.checks}
    assert [f.img_id for f in by_item["过暗"].findings] == [1]
    assert [f.img_id for f in by_item["过曝"].findings] == [2]
    assert [f.img_id for f in by_item["低信息量"].findings] == [3]


def test_corrupt_pass_level_has_no_findings() -> None:
    """非图质四项（如文件损坏）通过时仍不列 findings，行为不变。"""
    images = [_img_row(i) for i in range(10)]
    dim = check_image_quality(_result(images))
    check = next(c for c in dim.checks if c.item == "文件损坏")
    assert check.findings == []
```

- [x] **Step 2: 运行确认失败**

Run: `.venv/bin/python -m pytest tests/test_image_quality.py -q`
Expected: FAIL（findings 为空列表）

- [x] **Step 3: 实现**

`_ratio_check` 签名加 `always_list: bool = False`，docstring 加
`always_list: 通过级别也附带逐图 findings，供人工复核。`；末尾改为：

```python
    if level == LEVEL_PASS and not always_list:
        return make_check(item, level, detail)
    return make_check(item, level, detail,
                      _findings_from(hit, item, level, detail_col))
```

过暗、过曝、模糊、低信息量四处调用各加 `always_list=True`。

- [x] **Step 4: 运行确认通过**

Run: `.venv/bin/python -m pytest tests/test_image_quality.py tests/test_scoring.py tests/test_pipeline.py -q`
Expected: PASS

---

### Task 5: 复核存储 `core/review.py`

**Files:**
- Create: `core/review.py`
- Test: `tests/test_review.py`

**Interfaces:**
- Produces: `ReviewKey(file: str, item: str, line_no: int)`（frozen dataclass）；`make_key(root, file, item, line_no) -> ReviewKey`；`to_relative(root, file) -> str`；`ReviewStore.load(root)`, `.is_dismissed(key)`, `.set_dismissed(key, bool)`, `.save()`, `.to_overrides(result) -> CleanOverrides`, `.path: Path`；`REVIEW_FILE_NAME = "quality_review.csv"`。
- Consumes: `ITEM_TO_RULE`（Task 1）、`CleanOverrides`（Task 3）。

- [x] **Step 1: 写失败测试**

```python
# -*- coding: utf-8 -*-
"""复核存储测试：CSV 往返、原子写、键匹配与清洗豁免转换。"""
import csv
from pathlib import Path

import pandas as pd

from core.review import REVIEW_FILE_NAME, ReviewKey, ReviewStore, \
    make_key


def _key(item: str = "模糊", line_no: int = 0) -> ReviewKey:
    return ReviewKey("images/a.jpg", item, line_no)


def test_load_missing_file_is_empty(tmp_path: Path) -> None:
    """复核文件不存在时加载为空存储，不报错。"""
    store = ReviewStore.load(tmp_path)
    assert store.is_dismissed(_key()) is False


def test_set_save_load_roundtrip(tmp_path: Path) -> None:
    """勾选后保存，重新加载仍为已否决。"""
    store = ReviewStore.load(tmp_path)
    store.set_dismissed(_key(), True)
    store.save()
    assert (tmp_path / REVIEW_FILE_NAME).is_file()
    again = ReviewStore.load(tmp_path)
    assert again.is_dismissed(_key()) is True
    assert again.is_dismissed(_key(line_no=3)) is False


def test_unset_removes_row(tmp_path: Path) -> None:
    """取消勾选后保存，文件里该行消失。"""
    store = ReviewStore.load(tmp_path)
    store.set_dismissed(_key(), True)
    store.set_dismissed(_key("过暗"), True)
    store.set_dismissed(_key(), False)
    store.save()
    with open(tmp_path / REVIEW_FILE_NAME, encoding="utf-8-sig",
              newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["item"] for r in rows] == ["过暗"]
    assert rows[0]["verdict"] == "not_issue"
    assert rows[0]["reviewed_at"]


def test_load_skips_broken_rows(tmp_path: Path) -> None:
    """缺列或行号非整数的行跳过，其余正常加载。"""
    text = ("file,item,line_no,verdict,reviewed_at\n"
            "images/a.jpg,模糊,0,not_issue,2026-09-14T10:00:00\n"
            "images/b.jpg,模糊,abc,not_issue,2026-09-14T10:00:00\n"
            ",,,\n")
    (tmp_path / REVIEW_FILE_NAME).write_text(text, encoding="utf-8-sig")
    store = ReviewStore.load(tmp_path)
    assert store.is_dismissed(_key()) is True
    assert store.is_dismissed(ReviewKey("images/b.jpg", "模糊", 0)) \
        is False


def test_make_key_uses_relative_posix_path(tmp_path: Path) -> None:
    """绝对路径转为相对数据集根目录的正斜杠路径。"""
    abs_path = str(tmp_path / "images" / "train" / "a.jpg")
    key = make_key(tmp_path, abs_path, "模糊", 0)
    assert key.file == "images/train/a.jpg"


def test_make_key_outside_root_keeps_original(tmp_path: Path) -> None:
    """不在根目录下的路径原样保留，不抛异常。"""
    key = make_key(tmp_path, "/elsewhere/x.txt", "有标注无图片", 0)
    assert key.file == "/elsewhere/x.txt"


class _Result:
    def __init__(self, root: Path, images: pd.DataFrame) -> None:
        self.images_df = images

        class _Spec:
            pass
        self.spec = _Spec()
        self.spec.root = root


def test_to_overrides_maps_files_lines_and_paths(tmp_path: Path
                                                 ) -> None:
    """图像级→files，框级→lines，标注文件级→label_paths。"""
    images = pd.DataFrame([
        {"img_id": 0, "img_path": str(tmp_path / "images/a.jpg"),
         "label_path": str(tmp_path / "labels/a.txt")},
        {"img_id": 1, "img_path": str(tmp_path / "images/b.jpg"),
         "label_path": str(tmp_path / "labels/b.txt")},
    ])
    store = ReviewStore.load(tmp_path)
    store.set_dismissed(ReviewKey("images/a.jpg", "模糊", 0), True)
    store.set_dismissed(ReviewKey("labels/b.txt", "极小目标", 3), True)
    store.set_dismissed(ReviewKey("labels/c.txt", "有标注无图片", 0),
                        True)
    store.set_dismissed(ReviewKey("images/a.jpg", "类别不平衡", 0),
                        True)
    ov = store.to_overrides(_Result(tmp_path, images))
    assert ov.files == {(0, "blur")}
    assert ov.lines == {(1, 3, "tiny_box")}
    assert ov.label_paths == {tmp_path / "labels/c.txt"}
```

- [x] **Step 2: 运行确认失败**

Run: `.venv/bin/python -m pytest tests/test_review.py -q`
Expected: FAIL（ModuleNotFoundError: core.review）

- [x] **Step 3: 实现**

```python
# -*- coding: utf-8 -*-
"""人工复核存储：把「程序判定有问题、人工判定不是问题」的记录落到
数据集根目录的 CSV，并转换为清洗豁免键。

使用方法：
    from core.review import ReviewStore, make_key
    store = ReviewStore.load(dataset_root)
    key = make_key(dataset_root, "/abs/images/a.jpg", "模糊", 0)
    store.set_dismissed(key, True)
    store.save()
    overrides = store.to_overrides(scan_result)

设计说明：键用相对路径而非绝对路径，数据集挪目录、换机器重新检测
后仍能对上。文件存数据集根目录而非程序缓存目录，标注团队能直接
打开，也随数据集一起流转。每次勾选变更立即原子写盘：文件很小，
延迟合并省不下什么，却会在崩溃时丢记录。
"""
import csv
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict

from core.cleaning.plan import CleanOverrides
from core.cleaning.rules import ITEM_TO_RULE

logger = logging.getLogger(__name__)

REVIEW_FILE_NAME = "quality_review.csv"
VERDICT_NOT_ISSUE = "not_issue"

_COLUMNS = ("file", "item", "line_no", "verdict", "reviewed_at")

# 按路径豁免的规则：孤儿标注与编码异常在清洗层没有 img_id 可对应，
# 只能按标注文件路径匹配。
_PATH_RULES = ("orphan_label", "encoding")


@dataclass(frozen=True)
class ReviewKey:
    """一条复核记录的键。

    Attributes:
        file: 相对数据集根目录的路径，正斜杠分隔。
        item: 检查项名称。
        line_no: 标注行号，图像级问题为 0。
    """

    file: str
    item: str
    line_no: int


def to_relative(root: Path, file: str) -> str:
    """把路径转为相对 root 的正斜杠形式；不在 root 下则原样返回。

    Args:
        root: 数据集根目录。
        file: 绝对或相对路径字符串。

    Returns:
        相对路径（POSIX 分隔符）或原字符串。
    """
    try:
        return Path(file).resolve().relative_to(
            root.resolve()).as_posix()
    except ValueError:
        return file


def make_key(root: Path, file: str, item: str,
             line_no: int) -> ReviewKey:
    """由界面行信息构造复核键。

    Args:
        root: 数据集根目录。
        file: 问题清单里的文件路径（通常为绝对路径）。
        item: 检查项名称。
        line_no: 标注行号，图像级为 0。

    Returns:
        ReviewKey 实例。
    """
    return ReviewKey(to_relative(root, file), item, int(line_no))


class ReviewStore:
    """单个数据集的人工复核记录。"""

    def __init__(self, root: Path) -> None:
        """构造空存储。

        Args:
            root: 数据集根目录，复核文件写在其下。
        """
        self._root = Path(root)
        self._rows: Dict[ReviewKey, str] = {}

    @property
    def path(self) -> Path:
        """复核文件完整路径。"""
        return self._root / REVIEW_FILE_NAME

    @classmethod
    def load(cls, root: Path) -> "ReviewStore":
        """从数据集根目录加载；文件不存在返回空存储。

        损坏行（缺列、行号非整数）记 WARNING 后跳过，不中断加载。

        Args:
            root: 数据集根目录。

        Returns:
            ReviewStore 实例。
        """
        store = cls(root)
        if not store.path.is_file():
            return store
        try:
            with open(store.path, encoding="utf-8-sig",
                      newline="") as fh:
                for idx, row in enumerate(csv.DictReader(fh), 2):
                    store._absorb_row(row, idx)
        except OSError as exc:
            logger.warning("读取复核文件失败 %s：%s", store.path, exc)
        logger.info("复核文件加载：%s，%d 条", store.path,
                    len(store._rows))
        return store

    def _absorb_row(self, row: Dict[str, str], line_idx: int) -> None:
        """解析一行 CSV 记录并写入内存。

        Args:
            row: DictReader 产出的行。
            line_idx: 行号（含表头），用于日志定位。
        """
        try:
            file = (row.get("file") or "").strip()
            item = (row.get("item") or "").strip()
            line_no = int((row.get("line_no") or "").strip())
            stamp = (row.get("reviewed_at") or "").strip()
        except ValueError:
            logger.warning("复核文件第 %d 行行号非整数，已跳过",
                           line_idx)
            return
        if not file or not item:
            logger.warning("复核文件第 %d 行缺少 file/item，已跳过",
                           line_idx)
            return
        self._rows[ReviewKey(file, item, line_no)] = stamp

    def is_dismissed(self, key: ReviewKey) -> bool:
        """查询某条问题是否已被人工判定为「不是问题」。

        Args:
            key: 复核键。

        Returns:
            已否决返回 True。
        """
        return key in self._rows

    def set_dismissed(self, key: ReviewKey, dismissed: bool) -> None:
        """勾选或取消勾选一条问题（仅内存，需调用 save 落盘）。

        Args:
            key: 复核键。
            dismissed: True 记录为不是问题，False 移除记录。
        """
        if dismissed:
            self._rows[key] = datetime.now().isoformat(
                timespec="seconds")
        else:
            self._rows.pop(key, None)

    def save(self) -> None:
        """原子写盘：先写同目录临时文件再替换，写后校验行数。

        Raises:
            OSError: 目录不可写或替换失败。
        """
        tmp = self.path.with_suffix(".csv.tmp")
        os.makedirs(self._root, exist_ok=True)
        with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(_COLUMNS)
            for key in sorted(self._rows,
                              key=lambda k: (k.file, k.item, k.line_no)):
                writer.writerow([key.file, key.item, key.line_no,
                                 VERDICT_NOT_ISSUE, self._rows[key]])
        os.replace(tmp, self.path)
        with open(self.path, encoding="utf-8-sig", newline="") as fh:
            written = sum(1 for _ in csv.DictReader(fh))
        if written != len(self._rows):
            raise OSError(
                f"复核文件写入校验失败：期望 {len(self._rows)} 行，"
                f"实际 {written} 行（{self.path}）")
        logger.info("复核文件已保存：%s，%d 条", self.path,
                    len(self._rows))

    def to_overrides(self, result: object) -> CleanOverrides:
        """把复核记录转为清洗豁免键。

        Args:
            result: ScanResult，用 images_df 把相对路径映射到 img_id。

        Returns:
            CleanOverrides 实例；无映射规则的检查项被忽略。
        """
        root = Path(result.spec.root)
        img_by_rel: Dict[str, int] = {}
        images = result.images_df
        if not images.empty:
            for img_id, img_path, label_path in zip(
                    images["img_id"], images["img_path"],
                    images["label_path"]):
                img_by_rel[to_relative(root, str(img_path))] = int(img_id)
                if str(label_path):
                    img_by_rel[to_relative(root, str(label_path))] = \
                        int(img_id)
        ov = CleanOverrides()
        for key in self._rows:
            rule_id = ITEM_TO_RULE.get(key.item)
            if rule_id is None:
                continue
            if rule_id in _PATH_RULES:
                ov.label_paths.add(root / key.file)
                continue
            img_id = img_by_rel.get(key.file)
            if img_id is None:
                continue
            if key.line_no > 0:
                ov.lines.add((img_id, key.line_no, rule_id))
            else:
                ov.files.add((img_id, rule_id))
        return ov
```

- [x] **Step 4: 运行确认通过**

Run: `.venv/bin/python -m pytest tests/test_review.py -q`
Expected: PASS

---

### Task 6: 分块定位 `core/localize.py`

**Files:**
- Create: `core/localize.py`
- Test: `tests/test_localize.py`

**Interfaces:**
- Produces: `Localization(mask: np.ndarray, hit_ratio: float, grid: Tuple[int, int])`；`localize(gray, item, thresh, max_grid=8, min_tile=16) -> Localization`；`explain(item, value, thresh, loc) -> str`；`LOCALIZABLE_ITEMS: Tuple[str, ...]`；`THRESH_KEY_BY_ITEM: Dict[str, str]`；`VALUE_COL_BY_ITEM: Dict[str, str]`。
- Consumes: `core.imaging.compute_entropy`。

- [x] **Step 1: 写失败测试**

```python
# -*- coding: utf-8 -*-
"""分块定位测试：合成图上验证掩码只落在有问题的一侧。"""
import cv2
import numpy as np
import pytest

from core.localize import LOCALIZABLE_ITEMS, explain, localize


def _textured(h: int = 128, w: int = 128) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (h, w), dtype=np.uint8)


def test_blur_mask_only_on_blurred_half() -> None:
    """右半高斯模糊，命中块全在右半。"""
    gray = _textured()
    gray[:, 64:] = cv2.GaussianBlur(gray[:, 64:], (0, 0), 6)
    loc = localize(gray, "模糊", thresh=15.0)
    assert loc.grid == (8, 8)
    assert loc.mask[:, :4].sum() == 0
    assert loc.mask[:, 4:].all()
    assert loc.hit_ratio == pytest.approx(0.5)


def test_dark_mask_only_on_dark_half() -> None:
    """右半压暗，过暗块全在右半。"""
    gray = np.full((128, 128), 128, dtype=np.uint8)
    gray[:, 64:] = 10
    loc = localize(gray, "过暗", thresh=40)
    assert loc.mask[:, :4].sum() == 0
    assert loc.mask[:, 4:].all()


def test_overexposed_and_low_entropy() -> None:
    """过曝取高于阈值；低信息量取熵低于阈值。"""
    gray = _textured()
    gray[64:, :] = 250
    over = localize(gray, "过曝", thresh=215)
    assert over.mask[:4, :].sum() == 0 and over.mask[4:, :].all()
    low = localize(gray, "低信息量", thresh=4.0)
    assert low.mask[:4, :].sum() == 0 and low.mask[4:, :].all()


def test_small_image_shrinks_grid() -> None:
    """小图按最小块边长缩减网格，至少 1×1。"""
    loc = localize(np.zeros((20, 40), dtype=np.uint8), "过暗", 40)
    assert loc.grid == (1, 2)
    tiny = localize(np.zeros((5, 5), dtype=np.uint8), "过暗", 40)
    assert tiny.grid == (1, 1)


def test_unknown_item_raises() -> None:
    """非四项抛 ValueError。"""
    with pytest.raises(ValueError):
        localize(np.zeros((32, 32), dtype=np.uint8), "精确重复", 1.0)


def test_explain_mentions_value_thresh_and_ratio() -> None:
    """说明文字含整图数值、阈值与命中占比。"""
    gray = np.full((64, 64), 10, dtype=np.uint8)
    loc = localize(gray, "过暗", 40)
    text = explain("过暗", 10.0, 40, loc)
    assert "10.0" in text and "40" in text and "100%" in text


def test_localizable_items() -> None:
    """可定位项固定为图质四项。"""
    assert set(LOCALIZABLE_ITEMS) == {"模糊", "过暗", "过曝", "低信息量"}
```

- [x] **Step 2: 运行确认失败**

Run: `.venv/bin/python -m pytest tests/test_localize.py -q`
Expected: FAIL（ModuleNotFoundError: core.localize）

- [x] **Step 3: 实现**

```python
# -*- coding: utf-8 -*-
"""图像级问题的分块定位与判定说明。

使用方法：
    from core.localize import localize, explain
    loc = localize(gray, "模糊", thresh=15.0)
    text = explain("模糊", lap_var, 15.0, loc)

设计说明：整图指标（拉普拉斯方差、灰度均值、直方图熵）只能说
「这张图有问题」，说不出「哪里有问题」。这里把图切成网格，逐块
用与整图完全相同的指标与阈值再判一次，命中块在预览上覆红。指标
口径与阈值不另起一套，保证「整图判模糊」与「块判模糊」可互相
印证。模糊的块判定对平坦区域（天空、墙面）有固有误报，说明文字
里明确提示。
"""
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import cv2
import numpy as np

from core.imaging import compute_entropy

ITEM_BLUR = "模糊"
ITEM_DARK = "过暗"
ITEM_BRIGHT = "过曝"
ITEM_LOW_ENTROPY = "低信息量"

LOCALIZABLE_ITEMS: Tuple[str, ...] = (
    ITEM_BLUR, ITEM_DARK, ITEM_BRIGHT, ITEM_LOW_ENTROPY)

# 检查项 → DEFAULT_THRESHOLDS 键 / images_df 数值列，供结果页取值。
THRESH_KEY_BY_ITEM: Dict[str, str] = {
    ITEM_BLUR: "blur_lap_var_thresh",
    ITEM_DARK: "dark_mean_thresh",
    ITEM_BRIGHT: "bright_mean_thresh",
    ITEM_LOW_ENTROPY: "low_entropy_thresh",
}
VALUE_COL_BY_ITEM: Dict[str, str] = {
    ITEM_BLUR: "lap_var",
    ITEM_DARK: "gray_mean",
    ITEM_BRIGHT: "gray_mean",
    ITEM_LOW_ENTROPY: "entropy",
}


@dataclass
class Localization:
    """分块定位结果。

    Attributes:
        mask: 形状 (rows, cols) 的布尔数组，True 为命中块。
        hit_ratio: 命中块占比，[0, 1]。
        grid: (rows, cols)。
    """

    mask: np.ndarray
    hit_ratio: float
    grid: Tuple[int, int]


def _tile_metric(item: str) -> Callable[[np.ndarray], float]:
    """按检查项返回块指标函数，口径与 core.imaging 整图指标一致。

    Args:
        item: 检查项名称。

    Returns:
        接收灰度块、返回标量的函数。

    Raises:
        ValueError: 不是可定位的四项之一。
    """
    if item == ITEM_BLUR:
        return lambda t: float(cv2.Laplacian(t, cv2.CV_64F).var())
    if item in (ITEM_DARK, ITEM_BRIGHT):
        return lambda t: float(t.mean())
    if item == ITEM_LOW_ENTROPY:
        return compute_entropy
    raise ValueError(
        f"检查项 {item!r} 不支持分块定位，仅支持 {LOCALIZABLE_ITEMS}")


def _is_hit(item: str, value: float, thresh: float) -> bool:
    """按检查项方向比较：过曝为大于阈值，其余为小于阈值。

    Args:
        item: 检查项名称。
        value: 块指标值。
        thresh: 阈值。

    Returns:
        命中返回 True。
    """
    if item == ITEM_BRIGHT:
        return value > thresh
    return value < thresh


def localize(gray: np.ndarray, item: str, thresh: float,
             max_grid: int = 8, min_tile: int = 16) -> Localization:
    """把灰度图切成网格，逐块按整图口径判定，返回命中掩码。

    Args:
        gray: 单通道灰度图。
        item: 检查项名称，须为 LOCALIZABLE_ITEMS 之一。
        thresh: 与整图判定相同的阈值。
        max_grid: 网格每边最多块数。
        min_tile: 块的最小边长（像素），小图据此缩减网格。

    Returns:
        Localization 实例。

    Raises:
        ValueError: item 不支持，或 gray 不是二维数组。
    """
    if gray.ndim != 2:
        raise ValueError(f"需要单通道灰度图，实际维度 {gray.ndim}")
    metric = _tile_metric(item)
    h, w = gray.shape
    rows = max(1, min(max_grid, h // min_tile))
    cols = max(1, min(max_grid, w // min_tile))
    row_edges = np.linspace(0, h, rows + 1, dtype=int)
    col_edges = np.linspace(0, w, cols + 1, dtype=int)
    mask = np.zeros((rows, cols), dtype=bool)
    for r in range(rows):
        for c in range(cols):
            tile = gray[row_edges[r]:row_edges[r + 1],
                        col_edges[c]:col_edges[c + 1]]
            mask[r, c] = _is_hit(item, metric(tile), thresh)
    return Localization(mask=mask,
                        hit_ratio=float(mask.mean()),
                        grid=(rows, cols))


def explain(item: str, value: float, thresh: float,
            loc: Localization) -> str:
    """生成一句判定依据说明。

    Args:
        item: 检查项名称。
        value: 整图指标值（来自 images_df）。
        thresh: 阈值。
        loc: 分块定位结果。

    Returns:
        中文说明文本。

    Raises:
        ValueError: item 不支持。
    """
    ratio = f"{loc.hit_ratio:.0%}"
    if item == ITEM_BLUR:
        return (f"拉普拉斯方差 {value:.1f} < 阈值 {thresh}，判定为模糊"
                f"（值越小越模糊）。红色为局部方差低于阈值的块，占 "
                f"{ratio}。平坦区域（天空、墙面）方差天然偏低，请结合"
                f"有纹理的物体区域判断。")
    if item == ITEM_DARK:
        return (f"灰度均值 {value:.1f} < 阈值 {thresh}，判定为过暗。"
                f"红色为局部均值低于阈值的块，占 {ratio}。")
    if item == ITEM_BRIGHT:
        return (f"灰度均值 {value:.1f} > 阈值 {thresh}，判定为过曝。"
                f"红色为局部均值高于阈值的块，占 {ratio}。")
    if item == ITEM_LOW_ENTROPY:
        return (f"直方图熵 {value:.1f} < 阈值 {thresh}，判定为低信息量"
                f"（值越小画面越单调）。红色为局部熵低于阈值的块，占 "
                f"{ratio}。")
    raise ValueError(f"检查项 {item!r} 没有判定说明模板")
```

- [x] **Step 4: 运行确认通过**

Run: `.venv/bin/python -m pytest tests/test_localize.py -q`
Expected: PASS（若模糊用例右半块因随机纹理经模糊后方差仍高于 15，把测试的模糊 sigma 提到 10 再核对，不改实现）

---

### Task 7: 预览层 `render_overlay`

**Files:**
- Modify: `ui/preview.py`（新增 `render_overlay`）
- Test: `tests/test_preview.py`

**Interfaces:**
- Produces: `render_overlay(image: Image.Image, mask: np.ndarray) -> Image.Image`（RGB 入、RGB 出；mask 为 (rows, cols) 布尔数组，按图像尺寸等分映射）。

- [x] **Step 1: 写失败测试**

`tests/test_preview.py` import 追加 `import numpy as np` 与
`render_overlay`，末尾追加：

```python
def test_overlay_tints_hit_tiles_only() -> None:
    """命中块偏红，非命中块像素不变。"""
    image = Image.new("RGB", (80, 40), (0, 128, 0))
    mask = np.array([[False, True]])
    out = render_overlay(image, mask)
    assert out.mode == "RGB"
    assert out.getpixel((10, 20)) == (0, 128, 0)
    r, g, _b = out.getpixel((60, 20))
    assert r > 60 and g < 128


def test_overlay_all_false_is_identity() -> None:
    """全不命中时图像逐像素不变。"""
    image = Image.new("RGB", (32, 32), (10, 20, 30))
    out = render_overlay(image, np.zeros((2, 2), dtype=bool))
    assert list(out.getdata()) == list(image.getdata())
```

- [x] **Step 2: 运行确认失败**

Run: `.venv/bin/python -m pytest tests/test_preview.py -q`
Expected: FAIL（ImportError: render_overlay）

- [x] **Step 3: 实现**

`ui/preview.py` import 追加 `import numpy as np`；常量区追加：

```python
# 分块覆盖色：半透明红。alpha 90 在深浅图上都能看出块又不遮住内容。
COLOR_OVERLAY = (255, 0, 0, 90)
```

文件末尾追加：

```python
def render_overlay(image: Image.Image, mask: np.ndarray
                   ) -> Image.Image:
    """按分块掩码在图上叠加半透明红块。

    掩码 (rows, cols) 按图像宽高等分映射，与 core.localize 的切块
    方式一致（np.linspace 取整边界）。

    Args:
        image: RGB 图像。
        mask: 布尔数组，True 的块被覆盖。

    Returns:
        新的 RGB 图像，原图不修改。
    """
    if mask.size == 0 or not mask.any():
        return image.copy()
    base = image.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    rows, cols = mask.shape
    w, h = base.size
    row_edges = np.linspace(0, h, rows + 1, dtype=int)
    col_edges = np.linspace(0, w, cols + 1, dtype=int)
    for r in range(rows):
        for c in range(cols):
            if mask[r, c]:
                draw.rectangle(
                    (col_edges[c], row_edges[r],
                     col_edges[c + 1] - 1, row_edges[r + 1] - 1),
                    fill=COLOR_OVERLAY)
    return Image.alpha_composite(base, layer).convert("RGB")
```

- [x] **Step 4: 运行确认通过**

Run: `.venv/bin/python -m pytest tests/test_preview.py -q`
Expected: PASS

---

### Task 8: 结果页：人工判定列、说明标签、store 注入

**Files:**
- Modify: `ui/result_tab.py`
- Test: `tests/test_result_rows.py`、`tests/test_result_tab.py`

**Interfaces:**
- Produces: `collect_finding_rows(report, result, store: Optional[ReviewStore] = None)` 行字典新增 `dismissed`（`"1"`/`"0"`）；`ResultTab.set_store(name: str, store: ReviewStore)`；`ResultTab.store(name) -> Optional[ReviewStore]`。
- Consumes: `ReviewStore`/`make_key`（Task 5）、`localize`/`explain`/常量（Task 6）、`render_overlay`（Task 7）。

- [x] **Step 1: 写失败测试**

`tests/test_result_rows.py`：`_Result` 补 `spec.root`（import
`from pathlib import Path`）：

```python
class _Result:
    """最小 ScanResult 替身，只提供 images_df 与 spec.root。"""

    def __init__(self, images: pd.DataFrame) -> None:
        self.images_df = images

        class _Spec:
            root = Path("/abs")
        self.spec = _Spec()
```

末尾追加：

```python
def test_dismissed_defaults_to_zero_without_store() -> None:
    """未注入存储时 dismissed 全为 "0"。"""
    assert {r["dismissed"] for r in _rows()} == {"0"}


def test_dismissed_reflects_store(tmp_path: Path) -> None:
    """存储里已否决的行 dismissed 为 "1"。"""
    from core.review import ReviewKey, ReviewStore
    store = ReviewStore.load(tmp_path)
    store.set_dismissed(ReviewKey("b.txt", "极小目标", 7), True)
    rows = collect_finding_rows(_report(), _Result(_images()), store)
    by_item = {r["item"]: r["dismissed"] for r in rows}
    assert by_item["极小目标"] == "1"
    assert by_item["坐标越界"] == "0"
```

`tests/test_result_tab.py`：`_Result` 改为接受 `root`：

```python
class _Result:
    """最小 ScanResult 替身，提供 images_df / boxes_df / spec.root。"""

    def __init__(self, images: pd.DataFrame,
                 root: Path = Path("/abs")) -> None:
        self.images_df = images
        self.boxes_df = pd.DataFrame()

        class _Spec:
            pass
        self.spec = _Spec()
        self.spec.root = root
```

末尾追加：

```python
def test_check_writes_store_and_greys_row(qapp, tmp_path: Path) -> None:
    """勾选人工判定列后存储落盘，重新填表勾选状态还原。"""
    from PySide6 import QtCore
    from core.review import ReviewStore
    tab = ResultTab()
    tab.add_report("ds", _report(), _Result(_images(), root=tmp_path))
    tab.set_store("ds", ReviewStore.load(tmp_path))
    item = tab._table.item(0, 6)
    assert item.checkState() == QtCore.Qt.Unchecked
    item.setCheckState(QtCore.Qt.Checked)
    assert (tmp_path / "quality_review.csv").is_file()
    tab._refresh_table()
    assert tab._table.item(0, 6).checkState() == QtCore.Qt.Checked
    assert tab._rows[0]["dismissed"] == "1"
```

- [x] **Step 2: 运行确认失败**

Run: `.venv/bin/python -m pytest tests/test_result_rows.py tests/test_result_tab.py -q`
Expected: FAIL（KeyError: 'dismissed'；AttributeError: set_store）

- [x] **Step 3: 实现**

`ui/result_tab.py` 改动：

import 区追加：

```python
import cv2
from config.defaults import DEFAULT_THRESHOLDS
from core.localize import (
    LOCALIZABLE_ITEMS,
    THRESH_KEY_BY_ITEM,
    VALUE_COL_BY_ITEM,
    explain,
    localize,
)
from core.review import ReviewStore, make_key
from ui.preview import render_boxes, render_overlay
```

常量区追加 `_COL_DISMISS = 6` 与 `_GREY = QtGui.QColor("#9e9e9e")`。

`collect_finding_rows` 签名加 `store: Optional[ReviewStore] = None`，
docstring 加参数与 `dismissed` 键说明；行字典追加：

```python
                dismissed = "0"
                if store is not None:
                    key = make_key(Path(result.spec.root), path,
                                   finding.item, finding.line_no)
                    dismissed = "1" if store.is_dismissed(key) else "0"
                rows.append({..., "dismissed": dismissed})
```

`ResultTab.__init__`：
- 新增 `self._stores: Dict[str, ReviewStore] = {}`。
- 表格改为 7 列，表头追加 `"人工判定：不是问题"`；连接
  `self._table.itemChanged.connect(self._on_item_changed)`。
- 新增 `self._explain_label = QtWidgets.QLabel("")`，
  `setWordWrap(True)`，`setFixedWidth(_CANVAS_W)`；在 `_build` 的
  `preview_layout` 里加到 `_preview_hint` 之后。

新增方法：

```python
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
```

`clear` 里加 `self._stores.clear()`。`_show_current` 里
`collect_finding_rows(report, result, self._stores.get(name))`。

`_refresh_table` 改为：

```python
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
```

`_render` 在 `render_boxes` 成功后、编码 PNG 之前插入：

```python
        self._explain_label.setText(row.get("detail", ""))
        if row["item"] in LOCALIZABLE_ITEMS:
            image = self._overlay_and_explain(image, img_path, row,
                                              match.iloc[0])
```

新增：

```python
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
```

（需要 `import pandas as pd` 与 `from PIL import Image` 供类型提示。）
`_render` 里 `img_id < 0` 与 `match.empty` 两个早退分支各加
`self._explain_label.setText("")`。

- [x] **Step 4: 运行确认通过**

Run: `.venv/bin/python -m pytest tests/test_result_rows.py tests/test_result_tab.py tests/test_app.py -q`
Expected: PASS

---

### Task 9: worker 透传 overrides 与 App 装配

**Files:**
- Modify: `ui/worker.py:173-191`（`run_plan`）
- Modify: `ui/clean_tab.py`（`set_dataset` 记 `self._name`；新增 `dataset_name()`）
- Modify: `ui/app.py`（`_start_plan`、`EV_REPORT` 分支）
- Test: `tests/test_worker.py`、`tests/test_app.py`

**Interfaces:**
- Produces: `run_plan(result, dst, enabled, overrides: Optional[CleanOverrides], out)`；`CleanTab.dataset_name() -> Optional[str]`。
- Consumes: `ReviewStore`（Task 5）、`CleanOverrides`（Task 3）、`ResultTab.set_store/store`（Task 8）。

- [x] **Step 1: 写失败测试**

`tests/test_worker.py` 现有 `test_plan_emits_plan_and_summary` 的调用
改为 `worker.run_plan(result, tmp_path / "out", ["coord_oob"], None,
out)`；末尾追加：

```python
def test_plan_applies_overrides(tmp_path: Path) -> None:
    """传入 overrides 后被豁免的图不再 skip。"""
    from core.cleaning.plan import KIND_SKIP, CleanOverrides
    specs, _ = discover_datasets(_build(tmp_path))
    result, _ = inspect_one(specs[0], workers=2)
    img_id = int(result.images_df["img_id"].iloc[0])
    ov = CleanOverrides(files={(img_id, "blur")})
    out: "queue.Queue" = queue.Queue()
    worker.run_plan(result, tmp_path / "out", ["blur"], ov, out)
    plan = [e for e in _drain(out) if e[0] == worker.EV_PLAN][0][1]
    first = result.images_df["img_path"].iloc[0]
    kinds = {str(f.src): f.kind for f in plan.file_actions}
    assert kinds[str(first)] != KIND_SKIP
```

`tests/test_app.py` 追加（先读该文件确认 `MainWindow` 构造与事件
注入方式，按其已有写法投递一条 `EV_REPORT`；`result.spec.root` 设为
`tmp_path`）：

```python
def test_report_event_loads_review_store(qapp, tmp_path: Path) -> None:
    """收到报告事件后，结果页拿到该数据集的复核存储。"""
    window, report, result = _window_with_report(tmp_path)  # 按文件夹具
    window._handle_event((worker.EV_REPORT, "ds", report, result))
    store = window._result_tab.store("ds")
    assert store is not None
    assert store.path == tmp_path / "quality_review.csv"
```

`tests/test_clean_tab.py` 追加：

```python
def test_dataset_name_tracks_set_dataset(qapp) -> None:
    """set_dataset 后 dataset_name 返回该名字，未设置时为 None。"""
    tab = CleanTab(on_preview=lambda: None, on_apply=lambda: None)
    assert tab.dataset_name() is None
    tab.set_dataset("ds", _result(), _report())   # 按文件已有夹具
    assert tab.dataset_name() == "ds"
```

- [x] **Step 2: 运行确认失败**

Run: `.venv/bin/python -m pytest tests/test_worker.py tests/test_app.py tests/test_clean_tab.py -q`
Expected: FAIL（run_plan 参数个数不符；`store` 返回 None；`dataset_name` 不存在）

- [x] **Step 3: 实现**

`ui/worker.py`：import 追加 `CleanOverrides`；`run_plan` 改为：

```python
def run_plan(result: ScanResult, dst: Path, enabled: List[str],
             overrides: Optional[CleanOverrides],
             out: "queue.Queue") -> None:
    """构建清洗计划并回传规模统计，不碰磁盘。

    Args:
        result: 扫描结果。
        dst: 输出根目录。
        enabled: 启用的规则 id 列表。
        overrides: 人工复核产生的豁免键，None 表示无。
        out: 事件队列。
    """
    try:
        plan = build_plan(result, dst, enabled, DEFAULT_THRESHOLDS,
                          overrides)
```

`ui/clean_tab.py`：`__init__` 加 `self._name: Optional[str] = None`；
`set_dataset` 里加 `self._name = name`；新增：

```python
    def dataset_name(self) -> Optional[str]:
        """当前已设置的数据集名。

        Returns:
            数据集名；尚未设置时为 None。
        """
        return self._name
```

`ui/app.py`：import 追加 `from core.review import ReviewStore`；
`EV_REPORT` 分支在 `add_report` 之后加：

```python
            self._result_tab.set_store(
                name, ReviewStore.load(Path(result.spec.root)))
```

`_start_plan` 里 `worker.start(...)` 之前加：

```python
        store = self._result_tab.store(
            self._clean_tab.dataset_name() or "")
        overrides = (store.to_overrides(result)
                     if store is not None else None)
```

调用改为 `worker.start(worker.run_plan, result,
self._clean_tab.out_dir(), rules, overrides, self._queue)`。

- [x] **Step 4: 运行确认通过**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: 全部 PASS

---

### Task 10: 全量验证与行宽检查

- [x] **Step 1: 全量测试**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: PASS，无新增 warning。

- [x] **Step 2: 行宽检查（按字符数）**

```bash
.venv/bin/python - <<'EOF'
import glob
files = ["core/review.py", "core/localize.py", "core/cleaning/rules.py",
         "core/cleaning/plan.py", "core/metrics/image_quality.py",
         "ui/preview.py", "ui/result_tab.py", "ui/worker.py",
         "ui/app.py", "ui/clean_tab.py"] + glob.glob("tests/test_*.py")
for f in files:
    for i, l in enumerate(open(f, encoding="utf-8"), 1):
        if len(l.rstrip("\n")) > 80:
            print(f"{f}:{i}: {len(l.rstrip())}")
print("(检查完毕)")
EOF
```

Expected: 只输出"(检查完毕)"。

- [x] **Step 3: 无头截图冒烟**

用 `QT_QPA_PLATFORM=offscreen` 构造 `ResultTab`，加载一份含"模糊"
finding 的报告（真实小图，右半高斯模糊），调用 `_render`，
`content.grab().save(<scratchpad>/result_tab.png)`，用 Read 查看截图
确认红块覆盖在右半、说明文字与勾选列可见。
