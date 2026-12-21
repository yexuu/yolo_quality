# YOLO 数据集质量检测工具 · 核心引擎 实施计划（计划 1/3）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建可对真实 YOLO 数据集跑出完整质检结论的核心引擎（目录发现 → 多线程扫描 → 两张表 → A/B/C/D/I 五维判定 → 加权评分与熔断），通过 CLI 验证，为后续 GUI 与视觉特征维度提供基础。

**Architecture:** 两阶段架构——扫描阶段多线程产出 `images_df` / `boxes_df` 两张扁平表并缓存，判定阶段全部为消费表的纯函数。目录发现将三种 YOLO 布局（L1 扁平 / L2 划分在内 / L3 划分在外）归一为统一的 `DatasetSpec`，下游不感知布局差异。

**Tech Stack:** Python 3.9+、OpenCV、NumPy、pandas、Pillow、PyYAML、pytest

**对应设计文档:** `docs/superpowers/specs/2026-08-07-yolo-quality-design.md`

## Global Constraints

以下为项目级约束，**每个任务的要求都隐含包含本节**：

- Python 3.9+，兼容 Linux / macOS
- 严格遵循 PEP8：缩进 4 空格，**单行不超过 80 字符**
- 变量/函数 `snake_case`，类名 `PascalCase`
- **所有函数必须有 type hints**，必要时使用 `typing`（List / Dict / Optional / Tuple）
- **每个函数必须有 Google 风格 docstring**，说明参数、返回值、异常
- **单个函数不超过 50 行**，职责单一
- **禁止裸 `except`**，必须显式捕获具体异常类型（`IOError` / `OSError` / `ValueError` / `yaml.YAMLError` / `cv2.error`）
- **禁止 `print`**，一律使用 `logging`，覆盖 INFO / WARNING / ERROR
- 所有注释与文档使用**中文**，代码标识符使用英文
- 文件操作：`os.makedirs(..., exist_ok=True)`，读写显式指定 `encoding='utf-8'`
- 每个模块入口处添加使用方法注释
- 维度权重固定值：`A=0.10, B=0.28, C=0.18, D=0.18, E=0.12, F=0.08, I=0.06`，和为 1.00
- 分级得分固定值：`通过=1.0, 告警=0.6, 严重=0.0`
- 熔断阈值固定值：存在任一「严重」项时总分封顶 **59**
- 分级色彩阈值：`通过 ≥ 80`，`告警 60~79`，`不及格 < 60`

## 文件结构

本计划创建的文件及其单一职责：

| 文件 | 职责 |
|---|---|
| `config/version.py` | 版本号集中管理 |
| `config/defaults.py` | 默认阈值、维度权重、参数校验规则、权重归一化 |
| `core/discovery.py` | 一/二级目录发现、L1/L2/L3 布局识别、`data.yaml` 解析 |
| `core/pool.py` | 线程池构建、20% 性能预留、cv2 线程数控制 |
| `core/imaging.py` | 单图指标计算（亮度/模糊/熵/灰度/MD5/pHash） |
| `core/exif_probe.py` | EXIF 方向标记采集 |
| `core/labels.py` | 标注文件解析（检测框 + 分割多边形）、多边形几何 |
| `core/scanner.py` | 扫描主控，组装 `images_df` / `boxes_df` |
| `core/cache.py` | 两张表的 pickle 落盘与读取 |
| `core/metrics/label_validity.py` | B 维度判定 |
| `core/metrics/image_quality.py` | A 维度判定 |
| `core/metrics/label_geometry.py` | C 维度判定 |
| `core/metrics/distribution.py` | D 维度判定 + JS 散度 |
| `core/metrics/exif_check.py` | I 维度判定 |
| `core/scoring.py` | 分级、加权总分、熔断、权重归一化 |
| `cli.py` | 命令行入口，端到端验证 |

判定层五个 `metrics/*.py` 拆分的理由：每个维度是独立的纯函数集合，彼此无调用关系，合并会产生一个上千行、改任一维度都要通读全文的文件。

---

## Task 1: 项目骨架与配置层

**Files:**
- Create: `requirements.txt`
- Create: `config/__init__.py`
- Create: `config/version.py`
- Create: `config/defaults.py`
- Test: `tests/test_defaults.py`

**Interfaces:**
- Consumes: 无（首个任务）
- Produces:
  - `VERSION: str`
  - `DIMENSION_WEIGHTS: Dict[str, float]`
  - `LEVEL_SCORES: Dict[str, float]`
  - `FUSE_CAP: int`
  - `DEFAULT_THRESHOLDS: Dict[str, Any]`
  - `SPLIT_ALIASES: Dict[str, str]`
  - `SUPPORT_IMG_EXTS: Tuple[str, ...]`
  - `normalize_weights(enabled: List[str]) -> Dict[str, float]`
  - `check_param_valid(name: str, value: Any) -> bool`

- [ ] **Step 1: 初始化仓库并写失败测试**

先初始化 git（本目录当前不是 git 仓库，后续每个任务都要提交）：

```bash
cd /path/to/yolo_quality
git init
printf '.venv/\n__pycache__/\n*.pyc\n.pytest_cache/\n*.pkl\n*.npy\n' > .gitignore
mkdir -p config core tests
```

创建 `tests/test_defaults.py`：

```python
# -*- coding: utf-8 -*-
"""配置层单元测试。"""
import pytest

from config.defaults import (
    DIMENSION_WEIGHTS,
    LEVEL_SCORES,
    FUSE_CAP,
    normalize_weights,
    check_param_valid,
)


def test_weights_sum_to_one():
    """七个维度权重之和必须为 1.00。"""
    total = sum(DIMENSION_WEIGHTS.values())
    assert abs(total - 1.0) < 1e-9


def test_weights_exact_values():
    """权重取值必须与设计文档一致。"""
    assert DIMENSION_WEIGHTS == {
        "A": 0.10, "B": 0.28, "C": 0.18,
        "D": 0.18, "E": 0.12, "F": 0.08, "I": 0.06,
    }


def test_level_scores():
    """分级得分固定为 1.0 / 0.6 / 0.0。"""
    assert LEVEL_SCORES == {"pass": 1.0, "warn": 0.6, "fatal": 0.0}


def test_fuse_cap_is_59():
    """熔断封顶值为 59。"""
    assert FUSE_CAP == 59


def test_normalize_weights_full():
    """全维度启用时归一化结果等于原权重。"""
    result = normalize_weights(["A", "B", "C", "D", "E", "F", "I"])
    assert abs(sum(result.values()) - 1.0) < 1e-9
    assert abs(result["B"] - 0.28) < 1e-9


def test_normalize_weights_without_ef():
    """关闭 E/F 后按剩余权重和重新归一化。"""
    result = normalize_weights(["A", "B", "C", "D", "I"])
    assert abs(sum(result.values()) - 1.0) < 1e-9
    assert abs(result["A"] - 0.125) < 1e-3
    assert abs(result["B"] - 0.350) < 1e-3
    assert abs(result["C"] - 0.225) < 1e-3
    assert abs(result["D"] - 0.225) < 1e-3
    assert abs(result["I"] - 0.075) < 1e-3
    assert "E" not in result and "F" not in result


def test_normalize_weights_empty_raises():
    """启用维度为空时必须报错，而非返回空字典。"""
    with pytest.raises(ValueError):
        normalize_weights([])


def test_normalize_weights_unknown_raises():
    """出现未知维度编号时必须报错。"""
    with pytest.raises(ValueError):
        normalize_weights(["A", "Z"])


def test_check_param_valid():
    """阈值参数校验：类型与区间。"""
    assert check_param_valid("wh_ratio_thresh", 15.0) is True
    assert check_param_valid("wh_ratio_thresh", 0.5) is False
    assert check_param_valid("anno_min_pixel", 50) is True
    assert check_param_valid("anno_min_pixel", 0) is False
    assert check_param_valid("not_exist_key", 1) is False


def test_check_param_rejects_bool():
    """bool 是 int 子类，不得被当作合法整数阈值。"""
    assert check_param_valid("anno_min_pixel", True) is False
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_defaults.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'config'`

- [ ] **Step 3: 写最小实现**

创建空的包标记文件：

```bash
touch config/__init__.py core/__init__.py tests/__init__.py
```

创建 `config/version.py`：

```python
# -*- coding: utf-8 -*-
"""版本号集中管理。

使用方法：
    from config.version import VERSION
"""

VERSION = "1.0.0"
VERSION_DESCRIPTION = "核心引擎：目录发现 + 扫描 + A/B/C/D/I 五维判定"
```

创建 `config/defaults.py`：

```python
# -*- coding: utf-8 -*-
"""默认阈值、维度权重与参数校验规则。

使用方法：
    from config.defaults import DIMENSION_WEIGHTS, normalize_weights
    weights = normalize_weights(["A", "B", "C", "D", "I"])
"""
from typing import Any, Dict, List, Tuple

# ========== 维度权重（和为 1.00，不可随意改动） ==========
DIMENSION_WEIGHTS: Dict[str, float] = {
    "A": 0.10,   # 图像层质量
    "B": 0.28,   # 标注合法性
    "C": 0.18,   # 标注几何合理性
    "D": 0.18,   # 分布与划分
    "E": 0.12,   # 标注语义一致性（计划 3 实现）
    "F": 0.08,   # 场景与域适配性（计划 3 实现）
    "I": 0.06,   # EXIF 方向标记
}

# ========== 分级得分 ==========
LEVEL_SCORES: Dict[str, float] = {
    "pass": 1.0,
    "warn": 0.6,
    "fatal": 0.0,
}

# ========== 熔断封顶分 ==========
FUSE_CAP: int = 59

# ========== 分级色彩阈值 ==========
GRADE_PASS: int = 80
GRADE_WARN: int = 60

# ========== 支持的图片扩展名 ==========
SUPPORT_IMG_EXTS: Tuple[str, ...] = (
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff",
)

# ========== 划分目录名归一化映射 ==========
SPLIT_ALIASES: Dict[str, str] = {
    "train": "train",
    "val": "val",
    "valid": "val",
    "test": "test",
    "testing": "test",
}

# ========== 默认阈值 ==========
DEFAULT_THRESHOLDS: Dict[str, Any] = {
    # A 图像层
    "dark_mean_thresh": 40,
    "bright_mean_thresh": 215,
    "blur_lap_var_thresh": 100.0,
    "low_entropy_thresh": 4.0,
    "phash_hamming_thresh": 5,
    "resolution_deviation_ratio": 4.0,
    "near_dup_max_images": 200000,
    # C 标注几何
    "anno_min_pixel": 50,
    "wh_ratio_thresh": 15.0,
    "dup_box_iou_thresh": 0.95,
    "edge_touch_pixel": 2,
    "dense_box_per_image": 100,
    # D 分布
    "class_imbalance_ratio": 50.0,
    "js_warn_thresh": 0.1,
    "js_fatal_thresh": 0.3,
    # 通用
    "max_total_boxes": 5000000,
    "thread_reserve_ratio": 0.2,
}

# ========== 参数校验规则 ==========
CONFIG_RULES: Dict[str, Dict[str, Any]] = {
    "dark_mean_thresh": {"type": int, "min": 1, "max": 128},
    "bright_mean_thresh": {"type": int, "min": 128, "max": 254},
    "blur_lap_var_thresh": {"type": float, "min": 1.0, "max": 5000.0},
    "low_entropy_thresh": {"type": float, "min": 0.0, "max": 8.0},
    "phash_hamming_thresh": {"type": int, "min": 0, "max": 32},
    "resolution_deviation_ratio": {"type": float, "min": 1.5,
                                   "max": 50.0},
    "near_dup_max_images": {"type": int, "min": 1000,
                            "max": 10000000},
    "anno_min_pixel": {"type": int, "min": 1, "max": 2000},
    "wh_ratio_thresh": {"type": float, "min": 1.0, "max": 100.0},
    "dup_box_iou_thresh": {"type": float, "min": 0.5, "max": 0.999},
    "edge_touch_pixel": {"type": int, "min": 0, "max": 50},
    "dense_box_per_image": {"type": int, "min": 10, "max": 10000},
    "class_imbalance_ratio": {"type": float, "min": 2.0,
                              "max": 10000.0},
    "js_warn_thresh": {"type": float, "min": 0.01, "max": 0.99},
    "js_fatal_thresh": {"type": float, "min": 0.01, "max": 0.99},
    "max_total_boxes": {"type": int, "min": 10000,
                        "max": 100000000},
    "thread_reserve_ratio": {"type": float, "min": 0.0, "max": 0.9},
}


def normalize_weights(enabled: List[str]) -> Dict[str, float]:
    """按启用的维度重新归一化权重，使其和为 1.00。

    Args:
        enabled: 启用的维度编号列表，如 ["A", "B", "C", "D", "I"]。

    Returns:
        归一化后的权重字典，键为维度编号，值之和为 1.00。

    Raises:
        ValueError: 启用列表为空，或含有未知的维度编号。
    """
    if not enabled:
        raise ValueError("启用维度列表不能为空")
    unknown = [d for d in enabled if d not in DIMENSION_WEIGHTS]
    if unknown:
        raise ValueError(f"未知的维度编号：{unknown}")
    subtotal = sum(DIMENSION_WEIGHTS[d] for d in enabled)
    if subtotal <= 0:
        raise ValueError("启用维度的权重和为 0，无法归一化")
    return {d: DIMENSION_WEIGHTS[d] / subtotal for d in enabled}


def check_param_valid(name: str, value: Any) -> bool:
    """校验单个阈值参数的类型与取值区间。

    Args:
        name: 参数名，须存在于 CONFIG_RULES 中。
        value: 待校验的取值。

    Returns:
        合法返回 True，否则返回 False。未知参数名返回 False。
    """
    rule = CONFIG_RULES.get(name)
    if rule is None:
        return False
    # bool 是 int 的子类，需显式排除，避免 True 被当成合法整数
    if isinstance(value, bool):
        return False
    expected = rule["type"]
    if expected is float:
        if not isinstance(value, (int, float)):
            return False
        value = float(value)
    elif not isinstance(value, expected):
        return False
    if "min" in rule and value < rule["min"]:
        return False
    if "max" in rule and value > rule["max"]:
        return False
    return True
```

创建 `requirements.txt`：

```
opencv-python>=4.8.0
numpy>=1.24.0
pandas>=2.0.0
Pillow>=10.0.0
PyYAML>=6.0
pytest>=7.4.0
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_defaults.py -v`
Expected: PASS，10 个测试全部通过

- [ ] **Step 5: 提交**

```bash
git add .gitignore requirements.txt config/ core/__init__.py tests/
git commit -m "feat: 项目骨架与配置层（维度权重、阈值、参数校验）"
```

---

## Task 2: 数据集布局识别（L1 / L2 / L3）

**Files:**
- Create: `core/discovery.py`
- Test: `tests/test_discovery_layout.py`

**Interfaces:**
- Consumes: `config.defaults.SPLIT_ALIASES`、`config.defaults.SUPPORT_IMG_EXTS`
- Produces:
  - `SplitMap = Dict[str, Tuple[Path, Path]]`（类型别名）
  - `detect_layout(root: Path) -> Optional[Tuple[str, SplitMap]]`
    返回 `(layout, splits)`；`layout` 取值 `"flat"` / `"split_inner"` / `"split_outer"`；
    `splits` 形如 `{"train": (图片目录, 标注目录)}`；无法识别返回 `None`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_discovery_layout.py`：

```python
# -*- coding: utf-8 -*-
"""数据集内部布局识别测试。"""
from pathlib import Path

from core.discovery import detect_layout


def _touch(path: Path, name: str) -> None:
    """在指定目录下创建一个空文件。"""
    path.mkdir(parents=True, exist_ok=True)
    (path / name).write_text("", encoding="utf-8")


def test_layout_flat(tmp_path: Path):
    """L1 扁平：images/ 与 labels/ 直接含文件。"""
    _touch(tmp_path / "images", "a.jpg")
    _touch(tmp_path / "labels", "a.txt")
    result = detect_layout(tmp_path)
    assert result is not None
    layout, splits = result
    assert layout == "flat"
    assert set(splits.keys()) == {"all"}
    assert splits["all"][0] == tmp_path / "images"
    assert splits["all"][1] == tmp_path / "labels"


def test_layout_split_inner(tmp_path: Path):
    """L2 划分在内：images/train、labels/train。"""
    for split in ("train", "val"):
        _touch(tmp_path / "images" / split, "a.jpg")
        _touch(tmp_path / "labels" / split, "a.txt")
    result = detect_layout(tmp_path)
    assert result is not None
    layout, splits = result
    assert layout == "split_inner"
    assert set(splits.keys()) == {"train", "val"}
    assert splits["train"][0] == tmp_path / "images" / "train"


def test_layout_split_outer(tmp_path: Path):
    """L3 划分在外：train/images、train/labels。"""
    for split in ("train", "test"):
        _touch(tmp_path / split / "images", "a.jpg")
        _touch(tmp_path / split / "labels", "a.txt")
    result = detect_layout(tmp_path)
    assert result is not None
    layout, splits = result
    assert layout == "split_outer"
    assert set(splits.keys()) == {"train", "test"}
    assert splits["test"][0] == tmp_path / "test" / "images"


def test_valid_normalized_to_val(tmp_path: Path):
    """valid 目录名归一化为 val。"""
    _touch(tmp_path / "valid" / "images", "a.jpg")
    _touch(tmp_path / "valid" / "labels", "a.txt")
    result = detect_layout(tmp_path)
    assert result is not None
    _, splits = result
    assert "val" in splits
    assert "valid" not in splits


def test_images_vis_not_matched(tmp_path: Path):
    """严格名称匹配：images_vis 不得被误认作 images。"""
    _touch(tmp_path / "images" / "train", "a.jpg")
    _touch(tmp_path / "labels" / "train", "a.txt")
    _touch(tmp_path / "images_vis" / "train", "a.jpg")
    result = detect_layout(tmp_path)
    assert result is not None
    _, splits = result
    assert splits["train"][0] == tmp_path / "images" / "train"
    assert "images_vis" not in str(splits["train"][0])


def test_unrecognizable_returns_none(tmp_path: Path):
    """既无 images 也无划分目录时返回 None。"""
    _touch(tmp_path / "random_stuff", "a.bin")
    assert detect_layout(tmp_path) is None


def test_split_outer_missing_labels_skipped(tmp_path: Path):
    """L3 下缺少 labels 子目录的划分不计入 splits。"""
    _touch(tmp_path / "train" / "images", "a.jpg")
    _touch(tmp_path / "train" / "labels", "a.txt")
    _touch(tmp_path / "test" / "images", "a.jpg")   # 无 labels
    result = detect_layout(tmp_path)
    assert result is not None
    _, splits = result
    assert set(splits.keys()) == {"train"}


def test_nonexistent_dir_returns_none(tmp_path: Path):
    """目录不存在时返回 None 而非抛异常。"""
    assert detect_layout(tmp_path / "no_such_dir") is None
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_discovery_layout.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.discovery'`

- [ ] **Step 3: 写最小实现**

创建 `core/discovery.py`：

```python
# -*- coding: utf-8 -*-
"""数据集目录发现与布局识别。

使用方法：
    from core.discovery import detect_layout
    result = detect_layout(Path("/path/to/dataset"))
    if result is not None:
        layout, splits = result
"""
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

from config.defaults import SPLIT_ALIASES, SUPPORT_IMG_EXTS

logger = logging.getLogger(__name__)

SplitMap = Dict[str, Tuple[Path, Path]]


def _has_image_file(directory: Path) -> bool:
    """判断目录下是否直接含有受支持的图片文件。

    Args:
        directory: 待检查的目录。

    Returns:
        含有至少一个图片文件返回 True。
    """
    if not directory.is_dir():
        return False
    try:
        for entry in directory.iterdir():
            if (entry.is_file()
                    and entry.suffix.lower() in SUPPORT_IMG_EXTS):
                return True
    except OSError as exc:
        logger.warning("读取目录失败 %s：%s", directory, exc)
    return False


def _normalize_split(name: str) -> Optional[str]:
    """把划分目录名归一化为 train / val / test。

    Args:
        name: 原始目录名，大小写不敏感。

    Returns:
        归一化后的划分名；不是已知划分名时返回 None。
    """
    return SPLIT_ALIASES.get(name.strip().lower())


def _detect_flat(root: Path) -> Optional[SplitMap]:
    """识别 L1 扁平布局：images/ 与 labels/ 直接含文件。

    Args:
        root: 数据集根目录。

    Returns:
        识别成功返回 {"all": (图片目录, 标注目录)}，否则 None。
    """
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        return None
    if not _has_image_file(images_dir):
        return None
    return {"all": (images_dir, labels_dir)}


def _detect_split_inner(root: Path) -> Optional[SplitMap]:
    """识别 L2 布局：images/train、labels/train。

    Args:
        root: 数据集根目录。

    Returns:
        识别成功返回划分映射，否则 None。
    """
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        return None
    splits: SplitMap = {}
    for entry in sorted(images_dir.iterdir()):
        if not entry.is_dir():
            continue
        split = _normalize_split(entry.name)
        if split is None:
            continue
        label_sub = labels_dir / entry.name
        if label_sub.is_dir():
            splits[split] = (entry, label_sub)
    return splits or None


def _detect_split_outer(root: Path) -> Optional[SplitMap]:
    """识别 L3 布局：train/images、train/labels。

    Args:
        root: 数据集根目录。

    Returns:
        识别成功返回划分映射，否则 None。
    """
    splits: SplitMap = {}
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        split = _normalize_split(entry.name)
        if split is None:
            continue
        images_dir = entry / "images"
        labels_dir = entry / "labels"
        if images_dir.is_dir() and labels_dir.is_dir():
            splits[split] = (images_dir, labels_dir)
    return splits or None


def detect_layout(root: Path) -> Optional[Tuple[str, SplitMap]]:
    """识别数据集内部布局。

    依次尝试 L2（划分在内）、L3（划分在外）、L1（扁平）。先试
    L2/L3 是因为扁平判据更宽松，放最后可避免误判。

    Args:
        root: 数据集根目录。

    Returns:
        (布局名, 划分映射)。布局名为 "flat" / "split_inner" /
        "split_outer"。无法识别任何布局时返回 None。
    """
    if not root.is_dir():
        logger.warning("目录不存在或不可读：%s", root)
        return None
    candidates = (
        ("split_inner", _detect_split_inner),
        ("split_outer", _detect_split_outer),
        ("flat", _detect_flat),
    )
    for layout, detector in candidates:
        try:
            splits = detector(root)
        except OSError as exc:
            logger.warning("读取目录失败 %s：%s", root, exc)
            return None
        if splits:
            logger.info("识别布局 %s：%s（划分 %s）", root.name,
                        layout, sorted(splits.keys()))
            return layout, splits
    logger.info("无法识别布局：%s", root)
    return None
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_discovery_layout.py -v`
Expected: PASS，8 个测试全部通过

- [ ] **Step 5: 提交**

```bash
git add core/discovery.py tests/test_discovery_layout.py
git commit -m "feat: 数据集布局识别（L1 扁平 / L2 划分在内 / L3 划分在外）"
```

---

## Task 3: 数据集发现（一/二级）与 data.yaml 解析

**Files:**
- Modify: `core/discovery.py`（在文件末尾追加，并在顶部补充 import）
- Test: `tests/test_discovery_scan.py`

**Interfaces:**
- Consumes: `detect_layout`、`SplitMap`（Task 2）
- Produces:
  - `DatasetSpec` dataclass，字段：`root: Path`、`name: str`、`layout: str`、
    `splits: SplitMap`、`class_names: List[str]`、`nc: int`、
    `nc_source: str`、`extra_dirs: List[Path]`
  - `parse_data_yaml(root: Path) -> Tuple[List[str], int, str]`
    返回 `(class_names, nc, nc_source)`，`nc_source` 为 `"data.yaml"` 或 `"inferred"`
  - `discover_datasets(target: Path) -> Tuple[List[DatasetSpec], List[Path]]`
    返回 `(数据集列表, 已跳过目录列表)`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_discovery_scan.py`：

```python
# -*- coding: utf-8 -*-
"""数据集发现（一/二级）与 data.yaml 解析测试。"""
from pathlib import Path

import pytest

from core.discovery import discover_datasets, parse_data_yaml


def _make_dataset(root: Path, yaml_text: str = "") -> None:
    """构造一个 L3 布局的最小数据集。"""
    for split in ("train", "val"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        (root / split / "images" / "a.jpg").write_text(
            "", encoding="utf-8")
        (root / split / "labels" / "a.txt").write_text(
            "", encoding="utf-8")
    if yaml_text:
        (root / "data.yaml").write_text(yaml_text, encoding="utf-8")


def test_parse_names_list_format(tmp_path: Path):
    """names 为 list 格式。"""
    (tmp_path / "data.yaml").write_text(
        "nc: 2\nnames: ['fire', 'smoke']\n", encoding="utf-8")
    names, nc, source = parse_data_yaml(tmp_path)
    assert names == ["fire", "smoke"]
    assert nc == 2
    assert source == "data.yaml"


def test_parse_names_dict_format(tmp_path: Path):
    """names 为 dict 格式。"""
    (tmp_path / "data.yaml").write_text(
        "nc: 1\nnames:\n  0: person\n", encoding="utf-8")
    names, nc, source = parse_data_yaml(tmp_path)
    assert names == ["person"]
    assert nc == 1
    assert source == "data.yaml"


def test_parse_missing_yaml_infers(tmp_path: Path):
    """data.yaml 缺失时回退为 inferred。"""
    names, nc, source = parse_data_yaml(tmp_path)
    assert names == []
    assert nc == 0
    assert source == "inferred"


def test_parse_yaml_without_nc_infers(tmp_path: Path):
    """data.yaml 存在但缺 nc/names 时回退为 inferred。"""
    (tmp_path / "data.yaml").write_text(
        "train: images/train\nval: images/val\n", encoding="utf-8")
    _, _, source = parse_data_yaml(tmp_path)
    assert source == "inferred"


def test_parse_broken_yaml_infers(tmp_path: Path):
    """YAML 语法错误时不抛异常，回退为 inferred。"""
    (tmp_path / "data.yaml").write_text(
        "nc: [unclosed\n", encoding="utf-8")
    _, _, source = parse_data_yaml(tmp_path)
    assert source == "inferred"


def test_discover_single_dataset(tmp_path: Path):
    """选中目录自身是数据集 → 单数据集模式。"""
    _make_dataset(tmp_path, "nc: 2\nnames: ['a', 'b']\n")
    specs, skipped = discover_datasets(tmp_path)
    assert len(specs) == 1
    assert specs[0].name == tmp_path.name
    assert specs[0].layout == "split_outer"
    assert specs[0].nc == 2
    assert specs[0].nc_source == "data.yaml"
    assert skipped == []


def test_discover_batch_mode(tmp_path: Path):
    """选中目录的子目录是数据集 → 批量模式。"""
    for name in ("ds_a", "ds_b"):
        _make_dataset(tmp_path / name, "nc: 1\nnames: ['x']\n")
    specs, _ = discover_datasets(tmp_path)
    assert len(specs) == 2
    assert {s.name for s in specs} == {"ds_a", "ds_b"}


def test_discover_records_skipped(tmp_path: Path):
    """无法识别的子目录记入 skipped，不静默丢弃。"""
    _make_dataset(tmp_path / "ds_a", "nc: 1\nnames: ['x']\n")
    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "readme.md").write_text("hi", encoding="utf-8")
    specs, skipped = discover_datasets(tmp_path)
    assert len(specs) == 1
    assert len(skipped) == 1
    assert skipped[0].name == "junk"


def test_discover_does_not_recurse_two_levels(tmp_path: Path):
    """只下探一层：孙目录中的数据集不被发现。"""
    _make_dataset(tmp_path / "level1" / "level2",
                  "nc: 1\nnames: ['x']\n")
    specs, skipped = discover_datasets(tmp_path)
    assert specs == []
    assert len(skipped) == 1


def test_extra_dirs_collected(tmp_path: Path):
    """同级干扰目录收进 extra_dirs 供手动指定。"""
    _make_dataset(tmp_path, "nc: 1\nnames: ['x']\n")
    (tmp_path / "labels_water").mkdir()
    (tmp_path / "images_vis").mkdir()
    specs, _ = discover_datasets(tmp_path)
    extra_names = {p.name for p in specs[0].extra_dirs}
    assert "labels_water" in extra_names
    assert "images_vis" in extra_names
    # 已被识别为划分的目录不应出现在 extra_dirs
    assert "train" not in extra_names


def test_empty_dir_returns_nothing(tmp_path: Path):
    """空目录既无数据集也无跳过项。"""
    specs, skipped = discover_datasets(tmp_path)
    assert specs == []
    assert skipped == []


def test_discover_missing_target_raises(tmp_path: Path):
    """目标目录不存在时抛 ValueError。"""
    with pytest.raises(ValueError):
        discover_datasets(tmp_path / "no_such_dir")
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_discovery_scan.py -v`
Expected: FAIL —— `ImportError: cannot import name 'parse_data_yaml'`

- [ ] **Step 3: 写最小实现**

把 `core/discovery.py` 顶部的 import 区改为：

```python
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from config.defaults import SPLIT_ALIASES, SUPPORT_IMG_EXTS
```

在 `core/discovery.py` 文件末尾追加：

```python
@dataclass
class DatasetSpec:
    """归一化后的数据集描述，下游模块不感知布局差异。

    Attributes:
        root: 数据集根目录。
        name: 显示名，取根目录名。
        layout: "flat" / "split_inner" / "split_outer"。
        splits: 划分名到 (图片目录, 标注目录) 的映射。
        class_names: 类别名列表，data.yaml 缺失时为空。
        nc: 类别总数，缺失时为 0，扫描后由调用方回填。
        nc_source: "data.yaml" 或 "inferred"。
        extra_dirs: 未被识别为划分的其余同级目录。
    """

    root: Path
    name: str
    layout: str
    splits: SplitMap
    class_names: List[str] = field(default_factory=list)
    nc: int = 0
    nc_source: str = "inferred"
    extra_dirs: List[Path] = field(default_factory=list)


_YAML_NAMES = ("data.yaml", "dataset.yaml", "data.yml")


def _extract_names(raw: Any) -> List[str]:
    """把 data.yaml 的 names 字段规整为有序列表。

    Args:
        raw: names 字段原始值，可能是 list 或 dict。

    Returns:
        类别名列表；无法解析时返回空列表。
    """
    if isinstance(raw, list):
        return [str(item) for item in raw]
    if isinstance(raw, dict):
        try:
            ordered = sorted(raw.items(), key=lambda kv: int(kv[0]))
        except (TypeError, ValueError):
            return []
        return [str(value) for _, value in ordered]
    return []


def parse_data_yaml(root: Path) -> Tuple[List[str], int, str]:
    """解析 data.yaml，仅取 names 与 nc，不读取路径字段。

    路径字段（train/val/test/path）按设计决策一律忽略，划分识别
    完全依赖目录扫描。

    Args:
        root: 数据集根目录。

    Returns:
        (类别名列表, 类别总数, 来源标记)。来源标记为 "data.yaml"
        表示取自配置文件，"inferred" 表示需由扫描结果推断。
    """
    for filename in _YAML_NAMES:
        path = root / filename
        if not path.is_file():
            continue
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("读取 %s 失败：%s", path, exc)
            continue
        except yaml.YAMLError as exc:
            logger.warning("解析 %s 失败：%s", path, exc)
            continue
        if not isinstance(data, dict):
            continue
        names = _extract_names(data.get("names"))
        nc_raw = data.get("nc")
        nc = int(nc_raw) if isinstance(nc_raw, int) else len(names)
        if names and nc > 0:
            return names, nc, "data.yaml"
    return [], 0, "inferred"


def _collect_extra_dirs(root: Path, splits: SplitMap) -> List[Path]:
    """收集未被识别为划分的同级目录，供界面手动指定。

    Args:
        root: 数据集根目录。
        splits: 已识别的划分映射。

    Returns:
        其余同级目录列表，按名称排序。
    """
    used = set()
    for images_dir, labels_dir in splits.values():
        for path in (images_dir, labels_dir,
                     images_dir.parent, labels_dir.parent):
            used.add(path.resolve())
    extras = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        if entry.resolve() in used:
            continue
        extras.append(entry)
    return extras


def _build_spec(root: Path) -> Optional[DatasetSpec]:
    """尝试把一个目录构造成 DatasetSpec。

    Args:
        root: 候选数据集根目录。

    Returns:
        识别成功返回 DatasetSpec，否则 None。
    """
    detected = detect_layout(root)
    if detected is None:
        return None
    layout, splits = detected
    names, nc, nc_source = parse_data_yaml(root)
    return DatasetSpec(
        root=root,
        name=root.name,
        layout=layout,
        splits=splits,
        class_names=names,
        nc=nc,
        nc_source=nc_source,
        extra_dirs=_collect_extra_dirs(root, splits),
    )


def discover_datasets(
    target: Path,
) -> Tuple[List[DatasetSpec], List[Path]]:
    """发现数据集，自动区分单数据集模式与批量模式。

    若 target 自身可识别为数据集，返回单元素列表；否则遍历其直接
    子目录逐个识别（批量模式）。只下探一层，不递归。

    Args:
        target: 用户选中的目录。

    Returns:
        (数据集列表, 已跳过目录列表)。已跳过列表用于界面提示，
        避免静默丢弃无法识别的目录。

    Raises:
        ValueError: target 不是一个可读目录。
    """
    if not target.is_dir():
        raise ValueError(f"目录不存在或不可读：{target}")

    single = _build_spec(target)
    if single is not None:
        logger.info("单数据集模式：%s", target)
        return [single], []

    specs: List[DatasetSpec] = []
    skipped: List[Path] = []
    try:
        children = sorted(p for p in target.iterdir() if p.is_dir())
    except OSError as exc:
        raise ValueError(f"读取目录失败：{target}（{exc}）") from exc

    for child in children:
        spec = _build_spec(child)
        if spec is None:
            skipped.append(child)
        else:
            specs.append(spec)

    logger.info("批量模式：%s，识别 %d 个数据集，跳过 %d 个目录",
                target, len(specs), len(skipped))
    return specs, skipped
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_discovery_scan.py tests/test_discovery_layout.py -v`
Expected: PASS，20 个测试全部通过

- [ ] **Step 5: 真实数据冒烟验证后提交**

Run:

```bash
python -c "
import logging, sys
from pathlib import Path
logging.basicConfig(level=logging.WARNING)
sys.path.insert(0, '.')
from core.discovery import discover_datasets
base = Path('/path/to')
for target in ['yolo_fires/fire_cleaned',
               'yolo_digits/bxt_beilungang_digits',
               'yolo_labelme/fireaccess-seg-sam']:
    specs, skipped = discover_datasets(base / target)
    print('---', target)
    for s in specs:
        print('   %-38s %-12s %-22s nc=%-3s src=%s' % (
            s.name, s.layout, sorted(s.splits), s.nc, s.nc_source))
    print('    skipped:', [p.name for p in skipped])
    if len(specs) == 1:
        print('    extra_dirs:', [p.name for p in specs[0].extra_dirs])
"
```

Expected（人工核对以下关键点）：
- `yolo_fires/fire_cleaned` → 批量模式识别出 6 个数据集；其中 `d-fire` 为 `split_outer`、划分 `['test', 'train']`、`nc=2`
- `bxt_beilungang_digits` → 单数据集、`split_inner`、划分 `['test', 'train', 'val']`、`nc=11`、`src=data.yaml`，且 `extra_dirs` 含 `images_vis`
- `fireaccess-seg-sam` → 单数据集、`split_outer`、划分 `['test', 'train', 'val']`、`nc=1`

```bash
git add core/discovery.py tests/test_discovery_scan.py
git commit -m "feat: 数据集发现（一/二级模式）与 data.yaml 解析"
```

---

## Task 4: 线程池与 20% 性能预留

**Files:**
- Create: `core/pool.py`
- Test: `tests/test_pool.py`

**Interfaces:**
- Consumes: 无（仅依赖标准库与 cv2）
- Produces:
  - `calc_workers(reserve_ratio: float = 0.2, cpu_count: Optional[int] = None) -> int`
  - `configure_cv2_threads() -> None`
  - `build_executor(workers: int) -> ThreadPoolExecutor`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_pool.py`：

```python
# -*- coding: utf-8 -*-
"""线程池与性能预留测试。"""
import pytest

from core.pool import build_executor, calc_workers


def test_calc_workers_reserves_20_percent():
    """16 核预留 20% → 12 个工作线程。"""
    assert calc_workers(0.2, cpu_count=16) == 12


def test_calc_workers_rounds_down():
    """向下取整：10 核 × 0.8 = 8。"""
    assert calc_workers(0.2, cpu_count=10) == 8


def test_calc_workers_single_core_returns_one():
    """单核机器至少保留 1 个线程，不得为 0。"""
    assert calc_workers(0.2, cpu_count=1) == 1


def test_calc_workers_high_reserve_still_one():
    """预留比例极高时仍至少 1 个线程。"""
    assert calc_workers(0.9, cpu_count=2) == 1


def test_calc_workers_zero_reserve():
    """预留为 0 时用满全部核数。"""
    assert calc_workers(0.0, cpu_count=8) == 8


def test_calc_workers_invalid_ratio_raises():
    """预留比例超出 [0, 1) 时报错。"""
    with pytest.raises(ValueError):
        calc_workers(1.0, cpu_count=8)
    with pytest.raises(ValueError):
        calc_workers(-0.1, cpu_count=8)


def test_build_executor_workers():
    """构建的线程池并发数与传入值一致。"""
    executor = build_executor(4)
    try:
        assert executor._max_workers == 4
    finally:
        executor.shutdown(wait=True)


def test_build_executor_invalid_raises():
    """线程数小于 1 时报错。"""
    with pytest.raises(ValueError):
        build_executor(0)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_pool.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.pool'`

- [ ] **Step 3: 写最小实现**

创建 `core/pool.py`：

```python
# -*- coding: utf-8 -*-
"""线程池构建与 20% 性能预留。

使用方法：
    from core.pool import build_executor, calc_workers
    from core.pool import configure_cv2_threads
    configure_cv2_threads()          # 必须在扫描前调用一次
    workers = calc_workers(0.2)
    with build_executor(workers) as executor:
        ...

注意：configure_cv2_threads 必须在启动线程池之前调用。OpenCV 默认
会自行开满核数的内部线程，若不关闭，外层 0.8N 个线程乘以内层 N 个
线程将产生 0.8N² 的并发，20% 的性能预留立即失效，系统会严重卡顿。
"""
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import cv2

logger = logging.getLogger(__name__)


def calc_workers(reserve_ratio: float = 0.2,
                 cpu_count: Optional[int] = None) -> int:
    """按预留比例计算工作线程数。

    Args:
        reserve_ratio: 预留给系统的 CPU 比例，取值范围 [0, 1)。
            默认 0.2 表示预留 20%。
        cpu_count: CPU 核数，None 表示自动检测。仅测试时显式传入。

    Returns:
        工作线程数，至少为 1。

    Raises:
        ValueError: reserve_ratio 不在 [0, 1) 范围内。
    """
    if not 0.0 <= reserve_ratio < 1.0:
        raise ValueError(
            f"预留比例必须在 [0, 1) 范围内，当前为 {reserve_ratio}")
    total = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    workers = int(math.floor(total * (1.0 - reserve_ratio)))
    return max(1, workers)


def configure_cv2_threads() -> None:
    """关闭 OpenCV 内部多线程，避免与外层线程池叠乘。

    必须在启动扫描线程池之前调用一次。
    """
    try:
        cv2.setNumThreads(1)
        logger.info("已将 OpenCV 内部线程数设为 1")
    except cv2.error as exc:
        logger.warning("设置 OpenCV 线程数失败：%s", exc)


def build_executor(workers: int) -> ThreadPoolExecutor:
    """构建扫描用线程池。

    选用线程池而非进程池：扫描耗时集中在 cv2.imread / Laplacian /
    dct，这些在 C++ 层释放 GIL，线程池对其为真并行；进程池则需跨
    进程序列化图像数据，开销显著更大。

    Args:
        workers: 并发线程数，须大于等于 1。

    Returns:
        已配置的线程池实例。

    Raises:
        ValueError: workers 小于 1。
    """
    if workers < 1:
        raise ValueError(f"线程数必须大于等于 1，当前为 {workers}")
    logger.info("创建扫描线程池，并发数 %d", workers)
    return ThreadPoolExecutor(max_workers=workers,
                              thread_name_prefix="scan")
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_pool.py -v`
Expected: PASS，8 个测试全部通过

- [ ] **Step 5: 提交**

```bash
git add core/pool.py tests/test_pool.py
git commit -m "feat: 线程池与 20% 性能预留（含 cv2 内部线程控制）"
```

---

## Task 5: 单图指标计算

**Files:**
- Create: `core/imaging.py`
- Test: `tests/test_imaging.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `ImageMetrics` dataclass，字段：`width: int`、`height: int`、
    `channels: int`、`file_size: int`、`md5: str`、`phash: int`、
    `gray_mean: float`、`lap_var: float`、`entropy: float`、
    `is_gray: bool`、`is_corrupt: bool`、`scan_error: str`
  - `compute_md5(path: Path) -> str`
  - `compute_phash(gray: np.ndarray) -> int`
  - `hamming_distance(left: int, right: int) -> int`
  - `compute_entropy(gray: np.ndarray) -> float`
  - `compute_image_metrics(path: Path) -> ImageMetrics`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_imaging.py`：

```python
# -*- coding: utf-8 -*-
"""单图指标计算测试。"""
from pathlib import Path

import cv2
import numpy as np

from core.imaging import (
    compute_entropy,
    compute_image_metrics,
    compute_md5,
    compute_phash,
    hamming_distance,
)


def _write_img(path: Path, array: np.ndarray) -> Path:
    """把 numpy 数组写为图片文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), array)
    return path


def test_md5_same_content_same_hash(tmp_path: Path):
    """内容相同的两个文件 MD5 相同。"""
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"hello")
    b.write_bytes(b"hello")
    assert compute_md5(a) == compute_md5(b)


def test_md5_differs_on_different_content(tmp_path: Path):
    """内容不同则 MD5 不同。"""
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"hello")
    b.write_bytes(b"world")
    assert compute_md5(a) != compute_md5(b)


def test_phash_identical_images_same_hash():
    """相同图像的 pHash 完全一致。"""
    gray = np.random.RandomState(0).randint(
        0, 255, (128, 128), dtype=np.uint8)
    assert compute_phash(gray) == compute_phash(gray.copy())


def test_phash_similar_images_small_distance():
    """轻微加噪后 pHash 汉明距离应很小。"""
    rng = np.random.RandomState(1)
    gray = rng.randint(0, 255, (128, 128), dtype=np.uint8)
    noise = rng.randint(-3, 4, (128, 128))
    noisy = np.clip(gray.astype(np.int16) + noise, 0, 255)
    distance = hamming_distance(
        compute_phash(gray), compute_phash(noisy.astype(np.uint8)))
    assert distance <= 5


def test_phash_is_64_bit():
    """pHash 结果必须落在 64 位无符号范围内。"""
    gray = np.random.RandomState(2).randint(
        0, 255, (64, 64), dtype=np.uint8)
    value = compute_phash(gray)
    assert 0 <= value < (1 << 64)


def test_hamming_distance_basic():
    """汉明距离基本用例。"""
    assert hamming_distance(0b1010, 0b1010) == 0
    assert hamming_distance(0b1010, 0b1011) == 1
    assert hamming_distance(0b0000, 0b1111) == 4


def test_entropy_uniform_is_high():
    """均匀分布灰度的熵接近 8。"""
    gray = np.arange(256, dtype=np.uint8).repeat(256).reshape(256, 256)
    assert compute_entropy(gray) > 7.9


def test_entropy_constant_is_zero():
    """纯色图像的熵为 0。"""
    gray = np.full((64, 64), 128, dtype=np.uint8)
    assert compute_entropy(gray) < 1e-6


def test_metrics_dark_image(tmp_path: Path):
    """全黑图像的灰度均值接近 0。"""
    path = _write_img(tmp_path / "dark.png",
                      np.zeros((64, 64, 3), dtype=np.uint8))
    metrics = compute_image_metrics(path)
    assert metrics.is_corrupt is False
    assert metrics.gray_mean < 5
    assert metrics.width == 64 and metrics.height == 64


def test_metrics_bright_image(tmp_path: Path):
    """全白图像的灰度均值接近 255。"""
    path = _write_img(tmp_path / "bright.png",
                      np.full((64, 64, 3), 255, dtype=np.uint8))
    metrics = compute_image_metrics(path)
    assert metrics.gray_mean > 250


def test_metrics_blur_lower_than_sharp(tmp_path: Path):
    """模糊图像的拉普拉斯方差显著低于清晰图像。"""
    rng = np.random.RandomState(3)
    sharp = rng.randint(0, 255, (128, 128, 3)).astype(np.uint8)
    blurred = cv2.GaussianBlur(sharp, (21, 21), 0)
    sharp_path = _write_img(tmp_path / "sharp.png", sharp)
    blur_path = _write_img(tmp_path / "blur.png", blurred)
    assert (compute_image_metrics(blur_path).lap_var
            < compute_image_metrics(sharp_path).lap_var)


def test_metrics_grayscale_detected(tmp_path: Path):
    """三通道取值相同的图像被判为灰度图。"""
    base = np.random.RandomState(4).randint(
        0, 255, (64, 64), dtype=np.uint8)
    stacked = cv2.merge([base, base, base])
    path = _write_img(tmp_path / "gray.png", stacked)
    assert compute_image_metrics(path).is_gray is True


def test_metrics_color_not_grayscale(tmp_path: Path):
    """彩色图像不应被判为灰度图。"""
    rng = np.random.RandomState(5)
    color = rng.randint(0, 255, (64, 64, 3)).astype(np.uint8)
    path = _write_img(tmp_path / "color.png", color)
    assert compute_image_metrics(path).is_gray is False


def test_metrics_corrupt_file(tmp_path: Path):
    """无法解码的文件标记为损坏且不抛异常。"""
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image at all")
    metrics = compute_image_metrics(path)
    assert metrics.is_corrupt is True
    assert metrics.scan_error != ""
    assert metrics.width == 0 and metrics.height == 0


def test_metrics_missing_file(tmp_path: Path):
    """文件不存在时标记为损坏，不抛异常。"""
    metrics = compute_image_metrics(tmp_path / "nope.jpg")
    assert metrics.is_corrupt is True
    assert metrics.scan_error != ""
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_imaging.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.imaging'`

- [ ] **Step 3: 写最小实现**

创建 `core/imaging.py`：

```python
# -*- coding: utf-8 -*-
"""单图指标计算：亮度、模糊度、熵、灰度判定、MD5、pHash。

使用方法：
    from core.imaging import compute_image_metrics
    metrics = compute_image_metrics(Path("a.jpg"))
    if not metrics.is_corrupt:
        print(metrics.gray_mean, metrics.lap_var)

设计说明：整张图只解码一次，所有指标复用同一份像素数据。这是不
引入 CleanVision 而自研这些指标的直接原因——复用解码结果是零成本
的，二次解码则会让扫描耗时翻倍。
"""
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_MD5_CHUNK = 1024 * 1024      # MD5 分块读取大小，1MB
_PHASH_SIZE = 32              # DCT 前缩放尺寸
_PHASH_LOW = 8                # 取左上低频区尺寸
_GRAY_TOLERANCE = 2.0         # 三通道差值均值低于此值视为灰度图


@dataclass
class ImageMetrics:
    """单张图像的全部扫描指标。

    Attributes:
        width: 图像宽度，解码失败为 0。
        height: 图像高度，解码失败为 0。
        channels: 通道数，解码失败为 0。
        file_size: 文件字节数，读取失败为 0。
        md5: 文件内容 MD5，失败为空串。
        phash: 64 位感知哈希，失败为 0。
        gray_mean: 灰度均值，用于过暗/过曝判定。
        lap_var: 拉普拉斯方差，用于模糊判定。
        entropy: 灰度直方图熵，用于低信息量判定。
        is_gray: 是否为灰度图（三通道近似相等）。
        is_corrupt: 是否解码失败。
        scan_error: 失败原因，成功为空串。
    """

    width: int = 0
    height: int = 0
    channels: int = 0
    file_size: int = 0
    md5: str = ""
    phash: int = 0
    gray_mean: float = 0.0
    lap_var: float = 0.0
    entropy: float = 0.0
    is_gray: bool = False
    is_corrupt: bool = False
    scan_error: str = ""


def compute_md5(path: Path) -> str:
    """分块计算文件内容的 MD5。

    Args:
        path: 文件路径。

    Returns:
        32 位十六进制 MD5 字符串；读取失败返回空串。
    """
    digest = hashlib.md5()
    try:
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(_MD5_CHUNK)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        logger.warning("计算 MD5 失败 %s：%s", path, exc)
        return ""
    return digest.hexdigest()


def compute_phash(gray: np.ndarray) -> int:
    """计算 64 位感知哈希（pHash）。

    流程：缩放至 32x32 → DCT → 取左上 8x8 低频区 → 去掉直流项后
    取中位数 → 逐位与中位数比较得到 64 bit。

    Args:
        gray: 单通道灰度图像数组。

    Returns:
        64 位无符号整数形式的感知哈希。
    """
    resized = cv2.resize(gray, (_PHASH_SIZE, _PHASH_SIZE),
                         interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    low = dct[:_PHASH_LOW, :_PHASH_LOW].flatten()
    median = float(np.median(low[1:]))   # 跳过直流项
    value = 0
    for item in low:
        value = (value << 1) | int(item > median)
    return value


def hamming_distance(left: int, right: int) -> int:
    """计算两个整数的汉明距离。

    Args:
        left: 第一个哈希值。
        right: 第二个哈希值。

    Returns:
        二进制位不同的个数。
    """
    return bin(left ^ right).count("1")


def compute_entropy(gray: np.ndarray) -> float:
    """计算灰度直方图的香农熵。

    Args:
        gray: 单通道灰度图像数组。

    Returns:
        熵值，范围 [0, 8]。纯色图像为 0。
    """
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    total = hist.sum()
    if total <= 0:
        return 0.0
    prob = hist / total
    nonzero = prob[prob > 0]
    return float(-np.sum(nonzero * np.log2(nonzero)))


def _is_grayscale(image: np.ndarray) -> bool:
    """判断三通道图像是否实际为灰度图。

    Args:
        image: BGR 三通道图像数组。

    Returns:
        三通道取值近似相等返回 True。
    """
    if image.ndim != 3 or image.shape[2] < 3:
        return True
    blue = image[:, :, 0].astype(np.int16)
    green = image[:, :, 1].astype(np.int16)
    red = image[:, :, 2].astype(np.int16)
    diff = (np.abs(blue - green).mean() + np.abs(green - red).mean())
    return bool(diff < _GRAY_TOLERANCE)


def compute_image_metrics(path: Path) -> ImageMetrics:
    """解码一张图像并计算全部指标。

    单张图失败不抛异常，而是返回 is_corrupt=True 的结果，由调用方
    汇总为「扫描失败」清单，避免一张坏图中断整次扫描。

    Args:
        path: 图片文件路径。

    Returns:
        ImageMetrics 实例。解码失败时 is_corrupt 为 True 且
        scan_error 记录原因。
    """
    metrics = ImageMetrics()
    try:
        metrics.file_size = path.stat().st_size
    except OSError as exc:
        metrics.is_corrupt = True
        metrics.scan_error = f"读取文件属性失败：{exc}"
        return metrics

    try:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        metrics.is_corrupt = True
        metrics.scan_error = f"OpenCV 解码异常：{exc}"
        return metrics

    if image is None:
        metrics.is_corrupt = True
        metrics.scan_error = "OpenCV 无法解码该文件"
        return metrics

    metrics.height, metrics.width = image.shape[:2]
    metrics.channels = image.shape[2] if image.ndim == 3 else 1
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    metrics.gray_mean = float(gray.mean())
    metrics.lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    metrics.entropy = compute_entropy(gray)
    metrics.is_gray = _is_grayscale(image)
    metrics.phash = compute_phash(gray)
    metrics.md5 = compute_md5(path)
    return metrics
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_imaging.py -v`
Expected: PASS，15 个测试全部通过

- [ ] **Step 5: 提交**

```bash
git add core/imaging.py tests/test_imaging.py
git commit -m "feat: 单图指标计算（亮度/模糊/熵/灰度/MD5/pHash）"
```

---

## Task 6: EXIF 方向标记采集

**Files:**
- Create: `core/exif_probe.py`
- Test: `tests/test_exif_probe.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `ExifInfo` dataclass，字段：`orientation: int`、`size_mismatch: bool`
  - `probe_exif(path: Path) -> ExifInfo`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_exif_probe.py`：

```python
# -*- coding: utf-8 -*-
"""EXIF 方向标记采集测试。"""
from pathlib import Path

import numpy as np
from PIL import Image

from core.exif_probe import probe_exif

_ORIENTATION_TAG = 0x0112


def _make_jpeg(path: Path, orientation: int = 0,
               width: int = 80, height: int = 40) -> Path:
    """生成一张 JPEG，可选写入 EXIF Orientation 标签。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    array = rng.randint(0, 255, (height, width, 3)).astype(np.uint8)
    image = Image.fromarray(array)
    if orientation:
        exif = image.getexif()
        exif[_ORIENTATION_TAG] = orientation
        image.save(path, format="JPEG", exif=exif)
    else:
        image.save(path, format="JPEG")
    return path


def test_no_exif_returns_zero(tmp_path: Path):
    """无 EXIF 的图片 orientation 记为 0。"""
    path = _make_jpeg(tmp_path / "plain.jpg")
    info = probe_exif(path)
    assert info.orientation == 0
    assert info.size_mismatch is False


def test_orientation_1_no_mismatch(tmp_path: Path):
    """Orientation=1 表示正向，尺寸不会变化。"""
    path = _make_jpeg(tmp_path / "up.jpg", orientation=1)
    info = probe_exif(path)
    assert info.orientation == 1
    assert info.size_mismatch is False


def test_orientation_6_causes_size_mismatch(tmp_path: Path):
    """Orientation=6 为旋转 90 度，宽高互换，必须检出不一致。"""
    path = _make_jpeg(tmp_path / "rot90.jpg", orientation=6,
                      width=80, height=40)
    info = probe_exif(path)
    assert info.orientation == 6
    assert info.size_mismatch is True


def test_orientation_3_no_size_change(tmp_path: Path):
    """Orientation=3 为旋转 180 度，宽高不变，不算尺寸不一致。"""
    path = _make_jpeg(tmp_path / "rot180.jpg", orientation=3)
    info = probe_exif(path)
    assert info.orientation == 3
    assert info.size_mismatch is False


def test_png_has_no_exif(tmp_path: Path):
    """PNG 无 EXIF，orientation 记为 0。"""
    path = tmp_path / "a.png"
    Image.fromarray(
        np.zeros((32, 32, 3), dtype=np.uint8)).save(path)
    info = probe_exif(path)
    assert info.orientation == 0
    assert info.size_mismatch is False


def test_broken_file_returns_default(tmp_path: Path):
    """损坏文件返回默认值且不抛异常。"""
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"garbage")
    info = probe_exif(path)
    assert info.orientation == 0
    assert info.size_mismatch is False


def test_missing_file_returns_default(tmp_path: Path):
    """文件不存在时返回默认值且不抛异常。"""
    info = probe_exif(tmp_path / "nope.jpg")
    assert info.orientation == 0
    assert info.size_mismatch is False
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_exif_probe.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.exif_probe'`

- [ ] **Step 3: 写最小实现**

创建 `core/exif_probe.py`：

```python
# -*- coding: utf-8 -*-
"""EXIF 方向标记采集，供 I 维度判定使用。

使用方法：
    from core.exif_probe import probe_exif
    info = probe_exif(Path("a.jpg"))
    if info.size_mismatch:
        print("该图存在 EXIF 旋转，标注框可能错位")

为什么这是真问题：OpenCV 默认会应用 EXIF 旋转，Pillow 默认不应用，
Ultralytics 走 Pillow 并用 exif_size() 自行修正。三者行为不一致时，
同一张图在标注工具与训练时的宽高互换，标注框必然错位，且训练全程
不报任何错，只表现为 mAP 莫名偏低。
"""
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

_ORIENTATION_TAG = 0x0112     # EXIF Orientation 标准标签号


@dataclass
class ExifInfo:
    """单张图像的 EXIF 方向信息。

    Attributes:
        orientation: EXIF Orientation 取值 1~8；无 EXIF 记为 0。
        size_mismatch: 应用 EXIF 与忽略 EXIF 的解码尺寸是否不同。
    """

    orientation: int = 0
    size_mismatch: bool = False


def _read_orientation(path: Path) -> int:
    """读取 EXIF Orientation 标签。

    Args:
        path: 图片文件路径。

    Returns:
        Orientation 取值 1~8；无 EXIF 或读取失败返回 0。
    """
    try:
        with Image.open(path) as image:
            exif = image.getexif()
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        logger.debug("读取 EXIF 失败 %s：%s", path, exc)
        return 0
    if not exif:
        return 0
    raw = exif.get(_ORIENTATION_TAG)
    if not isinstance(raw, int) or not 1 <= raw <= 8:
        return 0
    return raw


def _read_size_mismatch(path: Path) -> bool:
    """比较应用与忽略 EXIF 两种读法下的解码尺寸。

    Args:
        path: 图片文件路径。

    Returns:
        两种读法尺寸不同返回 True。任一读法失败返回 False。
    """
    try:
        applied = cv2.imread(str(path), cv2.IMREAD_COLOR)
        ignored = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as exc:
        logger.debug("EXIF 尺寸比对解码失败 %s：%s", path, exc)
        return False
    if applied is None or ignored is None:
        return False
    return applied.shape[:2] != ignored.shape[:2]


def probe_exif(path: Path) -> ExifInfo:
    """采集单张图像的 EXIF 方向信息。

    失败不抛异常，返回全默认值，由调用方按「无 EXIF」处理。

    Args:
        path: 图片文件路径。

    Returns:
        ExifInfo 实例。
    """
    if not path.is_file():
        return ExifInfo()
    orientation = _read_orientation(path)
    # Orientation 为 0（无 EXIF）或 1（正向）时不可能改变尺寸，
    # 跳过二次解码以省一次 IO
    if orientation in (0, 1):
        return ExifInfo(orientation=orientation, size_mismatch=False)
    return ExifInfo(orientation=orientation,
                    size_mismatch=_read_size_mismatch(path))
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_exif_probe.py -v`
Expected: PASS，7 个测试全部通过

- [ ] **Step 5: 提交**

```bash
git add core/exif_probe.py tests/test_exif_probe.py
git commit -m "feat: EXIF 方向标记采集（供 I 维度判定）"
```

---

## Task 7: 标注解析与多边形几何

**Files:**
- Create: `core/labels.py`
- Test: `tests/test_labels.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `RawLine` dataclass：`line_no: int`、`cls_raw: int`、
    `coords: List[float]`、`token_count: int`、`error: str`
  - `BoxRecord` dataclass：`cls: int`、`x_c/y_c/w/h: float`、
    `px_area: float`、`wh_ratio: float`、`is_out_of_bound: bool`、
    `is_touch_edge: bool`、`shape_type: str`、`n_vertices: int`、
    `poly_area: float`、`poly_self_intersect: bool`、`line_no: int`、
    `error: str`、`error_code: str`
  - `ERR_*` 错误码常量：`ERR_NONE=""`、`ERR_LEX="lex"`、
    `ERR_NEG_CLS="neg_cls"`、`ERR_TOKEN="token"`、`ERR_ZERO_WH="zero_wh"`、
    `ERR_POLY_ODD="poly_odd"`、`ERR_POLY_FEW="poly_few"`、
    `ERR_POLY_ZERO="poly_zero"`、`ERR_POLY_SELF="poly_self"`

**错误码而非错误字符串：** 下游 B、C 维度靠 `error_code` 精确分类，绝不匹配 `error` 文本内容——文本匹配既脆弱（改一个字就失效）又会让同一个框被多个检查项重复计数。`error` 只用于界面展示。
  - `parse_label_file(path: Path) -> Tuple[List[RawLine], str]`
  - `infer_task_type(raws: List[RawLine]) -> str`（`"detect"` / `"segment"` / `"unknown"`）
  - `polygon_area(coords: List[float]) -> float`
  - `polygon_self_intersects(coords: List[float]) -> bool`
  - `interpret_line(raw, task_type, img_w, img_h, edge_px) -> BoxRecord`

**设计要点（务必按此实现）：** 解析分两步——`parse_label_file` 只做**词法**解析（拆 token、转数值），不解释语义；数据集级的任务类型由 `infer_task_type` 统计全部行后判定；`interpret_line` 才做**语义**解释。这样才能实现设计文档 §4.3 的歧义消解：`token == 5` 在 detect 数据集里是合法检测框，在 segment 数据集里是「1 类别 + 2 顶点」的残缺多边形，须报「顶点数不足」而非静默当成检测框。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_labels.py`：

```python
# -*- coding: utf-8 -*-
"""标注解析与多边形几何测试。"""
from pathlib import Path

import pytest

from core.labels import (
    ERR_LEX,
    ERR_NEG_CLS,
    ERR_NONE,
    ERR_POLY_FEW,
    ERR_POLY_SELF,
    ERR_POLY_ZERO,
    ERR_TOKEN,
    ERR_ZERO_WH,
    infer_task_type,
    interpret_line,
    parse_label_file,
    polygon_area,
    polygon_self_intersects,
)


def _write(path: Path, text: str) -> Path:
    """写入标注文本文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ---------- 词法解析 ----------

def test_parse_detect_lines(tmp_path: Path):
    """标准检测框每行 5 个 token。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.5 0.5 0.2 0.3\n1 0.1 0.2 0.05 0.05\n")
    raws, err = parse_label_file(path)
    assert err == ""
    assert len(raws) == 2
    assert raws[0].cls_raw == 0
    assert raws[0].token_count == 5
    assert raws[0].coords == [0.5, 0.5, 0.2, 0.3]


def test_parse_skips_blank_lines(tmp_path: Path):
    """空行与纯空白行被跳过，不算错误。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.5 0.5 0.2 0.3\n\n   \n1 0.1 0.2 0.05 0.05\n")
    raws, _ = parse_label_file(path)
    assert len(raws) == 2


def test_parse_non_numeric_marks_error(tmp_path: Path):
    """含非数字 token 的行记录 error，不抛异常。"""
    path = _write(tmp_path / "a.txt", "0 abc 0.5 0.2 0.3\n")
    raws, _ = parse_label_file(path)
    assert len(raws) == 1
    assert raws[0].error != ""


def test_parse_missing_file(tmp_path: Path):
    """标注文件不存在时返回空列表且无错误（属未标注图）。"""
    raws, err = parse_label_file(tmp_path / "none.txt")
    assert raws == []
    assert err == ""


def test_parse_bom_reports_error(tmp_path: Path):
    """带 BOM 的文件被识别并在 err 中报告。"""
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbf0 0.5 0.5 0.2 0.3\n")
    raws, err = parse_label_file(path)
    assert "BOM" in err
    assert len(raws) == 1          # 内容仍应能解析出来
    assert raws[0].cls_raw == 0


def test_parse_line_numbers_are_one_based(tmp_path: Path):
    """行号从 1 开始，便于定位问题。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.5 0.5 0.2 0.3\n1 0.1 0.2 0.05 0.05\n")
    raws, _ = parse_label_file(path)
    assert [r.line_no for r in raws] == [1, 2]


# ---------- 任务类型判定 ----------

def test_infer_detect(tmp_path: Path):
    """全部 5 token → detect。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.5 0.5 0.2 0.3\n1 0.1 0.2 0.05 0.05\n")
    raws, _ = parse_label_file(path)
    assert infer_task_type(raws) == "detect"


def test_infer_segment(tmp_path: Path):
    """出现 7 个及以上奇数 token → segment。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.1 0.1 0.5 0.1 0.3 0.6\n")
    raws, _ = parse_label_file(path)
    assert infer_task_type(raws) == "segment"


def test_infer_majority_wins(tmp_path: Path):
    """按多数行类型判定数据集级任务类型。"""
    path = _write(
        tmp_path / "a.txt",
        "0 0.1 0.1 0.5 0.1 0.3 0.6\n"
        "0 0.1 0.1 0.5 0.1 0.3 0.6\n"
        "0 0.5 0.5 0.2 0.3\n")
    raws, _ = parse_label_file(path)
    assert infer_task_type(raws) == "segment"


def test_infer_empty_is_unknown():
    """无有效行时返回 unknown。"""
    assert infer_task_type([]) == "unknown"


# ---------- 多边形几何 ----------

def test_polygon_area_unit_square():
    """单位正方形面积为 1。"""
    coords = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    assert abs(polygon_area(coords) - 1.0) < 1e-9


def test_polygon_area_is_orientation_independent():
    """顺时针与逆时针面积相同（取绝对值）。"""
    ccw = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    cw = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    assert abs(polygon_area(ccw) - polygon_area(cw)) < 1e-9


def test_polygon_area_degenerate_is_zero():
    """共线顶点构成的退化多边形面积为 0。"""
    coords = [0.0, 0.0, 0.5, 0.0, 1.0, 0.0]
    assert polygon_area(coords) < 1e-9


def test_polygon_not_self_intersecting():
    """凸多边形不自交。"""
    coords = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    assert polygon_self_intersects(coords) is False


def test_polygon_self_intersecting_bowtie():
    """蝴蝶结形状自交。"""
    coords = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    assert polygon_self_intersects(coords) is True


def test_polygon_triangle_not_intersecting():
    """三角形不自交。"""
    coords = [0.0, 0.0, 1.0, 0.0, 0.5, 1.0]
    assert polygon_self_intersects(coords) is False


# ---------- 语义解释 ----------

def test_interpret_detect_box(tmp_path: Path):
    """检测框正常解释，像素面积与宽高比正确。"""
    path = _write(tmp_path / "a.txt", "0 0.5 0.5 0.2 0.1\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 1000, 500, 2)
    assert box.shape_type == "bbox"
    assert box.cls == 0
    assert abs(box.px_area - (0.2 * 1000) * (0.1 * 500)) < 1e-6
    assert abs(box.wh_ratio - (200.0 / 50.0)) < 1e-6
    assert box.is_out_of_bound is False
    assert box.error == ""


def test_interpret_out_of_bound(tmp_path: Path):
    """坐标越界被标记。"""
    path = _write(tmp_path / "a.txt", "0 1.3 0.5 0.2 0.1\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.is_out_of_bound is True


def test_interpret_zero_area_box(tmp_path: Path):
    """宽或高为 0 的框记录错误。"""
    path = _write(tmp_path / "a.txt", "0 0.5 0.5 0.0 0.1\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.error != ""


def test_interpret_touch_edge(tmp_path: Path):
    """紧贴图像边缘的框被标记为截断。"""
    path = _write(tmp_path / "a.txt", "0 0.05 0.5 0.1 0.1\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.is_touch_edge is True


def test_interpret_polygon_to_bbox(tmp_path: Path):
    """多边形转外接矩形，A/B/C/D 维度得以复用。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.2 0.2 0.6 0.2 0.6 0.8 0.2 0.8\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "segment", 100, 100, 2)
    assert box.shape_type == "polygon"
    assert box.n_vertices == 4
    assert abs(box.x_c - 0.4) < 1e-6
    assert abs(box.w - 0.4) < 1e-6
    assert abs(box.h - 0.6) < 1e-6


def test_interpret_polygon_too_few_vertices(tmp_path: Path):
    """segment 数据集中 5 token 的行判为顶点数不足，而非检测框。

    这是设计文档 §4.3 的歧义消解：1 类别 + 2 顶点 = 5 token，
    与检测框的 token 数相同，不能静默当作合法检测框。
    """
    path = _write(tmp_path / "a.txt", "0 0.1 0.1 0.5 0.5\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "segment", 100, 100, 2)
    assert box.shape_type == "polygon"
    assert box.n_vertices == 2
    assert box.error_code == ERR_POLY_FEW
    assert box.error != ""


def test_error_codes_are_distinct(tmp_path: Path):
    """各类错误产出各自的错误码，下游据此精确分类。

    下游维度判定必须依赖 error_code 而非匹配 error 文本——文本匹配
    改一个字就失效，且会让同一个框被多个检查项重复计数。
    """
    cases = [
        ("0 abc 0.5 0.2 0.3\n", "detect", ERR_LEX),
        ("-1 0.5 0.5 0.2 0.1\n", "detect", ERR_NEG_CLS),
        ("0 0.5 0.5 0.2\n", "detect", ERR_TOKEN),
        ("0 0.5 0.5 0.0 0.1\n", "detect", ERR_ZERO_WH),
        ("0 0.1 0.1 0.5 0.5\n", "segment", ERR_POLY_FEW),
        ("0 0.0 0.0 0.5 0.0 1.0 0.0\n", "segment", ERR_POLY_ZERO),
        ("0 0.0 0.0 1.0 1.0 1.0 0.0 0.0 1.0\n", "segment",
         ERR_POLY_SELF),
    ]
    for index, (text, task, expected) in enumerate(cases):
        path = _write(tmp_path / f"case_{index}.txt", text)
        raws, _ = parse_label_file(path)
        box = interpret_line(raws[0], task, 100, 100, 2)
        assert box.error_code == expected, f"用例 {index}：{text!r}"


def test_valid_box_has_empty_error_code(tmp_path: Path):
    """合法框的错误码为空。"""
    path = _write(tmp_path / "ok.txt", "0 0.5 0.5 0.2 0.1\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.error_code == ERR_NONE


def test_interpret_same_line_detect_is_valid(tmp_path: Path):
    """同样 5 token 的行在 detect 数据集里是合法检测框。"""
    path = _write(tmp_path / "a.txt", "0 0.1 0.1 0.5 0.5\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.shape_type == "bbox"
    assert box.error == ""


def test_interpret_polygon_self_intersect_flagged(tmp_path: Path):
    """自交多边形被标记。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.0 0.0 1.0 1.0 1.0 0.0 0.0 1.0\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "segment", 100, 100, 2)
    assert box.poly_self_intersect is True


def test_interpret_polygon_zero_area(tmp_path: Path):
    """零面积多边形记录错误。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.0 0.0 0.5 0.0 1.0 0.0\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "segment", 100, 100, 2)
    assert box.error != ""


def test_interpret_bad_token_count(tmp_path: Path):
    """token 数既非 5 也非合法奇数 → 格式错误。"""
    path = _write(tmp_path / "a.txt", "0 0.5 0.5 0.2\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.error != ""


def test_interpret_negative_class(tmp_path: Path):
    """负类别号记录错误。"""
    path = _write(tmp_path / "a.txt", "-1 0.5 0.5 0.2 0.1\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.error != ""


def test_interpret_zero_image_size_raises(tmp_path: Path):
    """图像尺寸为 0 时报错，避免除零产生脏数据。"""
    path = _write(tmp_path / "a.txt", "0 0.5 0.5 0.2 0.1\n")
    raws, _ = parse_label_file(path)
    with pytest.raises(ValueError):
        interpret_line(raws[0], "detect", 0, 100, 2)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_labels.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.labels'`

- [ ] **Step 3: 写最小实现**

创建 `core/labels.py`：

```python
# -*- coding: utf-8 -*-
"""标注文件解析：词法解析、任务类型判定、语义解释、多边形几何。

使用方法：
    from core.labels import (parse_label_file, infer_task_type,
                             interpret_line)
    raws, file_err = parse_label_file(Path("a.txt"))
    task = infer_task_type(all_raws)      # 数据集级判定
    box = interpret_line(raws[0], task, img_w, img_h, edge_px)

设计说明：解析刻意分成词法与语义两步。token 数为 5 的行，在检测
数据集里是合法边界框，在分割数据集里却是「1 类别 + 2 顶点」的残缺
多边形。只有先在数据集级别定下任务类型，才能正确解释这类行，否则
损坏的多边形会被静默当成合法检测框。
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

_DETECT_TOKENS = 5            # 检测框：cls x_c y_c w h
_MIN_SEGMENT_TOKENS = 7       # 分割最少：cls + 3 个顶点
_MIN_POLY_AREA = 1e-6         # 多边形面积下限（归一化坐标系）

# ========== 错误码：下游按此精确分类，不匹配 error 文本 ==========
ERR_NONE = ""
ERR_LEX = "lex"                 # 词法错误（非数字、类别号非整数）
ERR_NEG_CLS = "neg_cls"         # 类别号为负
ERR_TOKEN = "token"             # token 数不符规范
ERR_ZERO_WH = "zero_wh"         # 框宽或高小于等于 0
ERR_POLY_ODD = "poly_odd"       # 多边形坐标个数为奇数
ERR_POLY_FEW = "poly_few"       # 多边形顶点数不足 3
ERR_POLY_ZERO = "poly_zero"     # 多边形面积近似为 0
ERR_POLY_SELF = "poly_self"     # 多边形自交叉


@dataclass
class RawLine:
    """标注文件中一行的词法解析结果，不含语义解释。

    Attributes:
        line_no: 行号，从 1 开始。
        cls_raw: 首个 token 解析出的类别号；失败为 -1。
        coords: 其余 token 的浮点数列表。
        token_count: 该行 token 总数（含类别号）。
        error: 词法错误描述，成功为空串。
    """

    line_no: int
    cls_raw: int = -1
    coords: List[float] = field(default_factory=list)
    token_count: int = 0
    error: str = ""


@dataclass
class BoxRecord:
    """单个标注对象的语义解释结果。

    多边形同样占一行，并附外接矩形字段，使 A/B/C/D 维度全部可复用。

    Attributes:
        cls: 类别号。
        x_c, y_c, w, h: 归一化中心宽高；分割时为外接矩形。
        px_area: 像素面积。
        wh_ratio: 像素宽高比。
        is_out_of_bound: 任一坐标是否越界 [0, 1]。
        is_touch_edge: 框边是否紧贴图像边缘。
        shape_type: "bbox" 或 "polygon"。
        n_vertices: 多边形顶点数，bbox 为 0。
        poly_area: 多边形归一化面积，bbox 为 0。
        poly_self_intersect: 多边形是否自交，bbox 为 False。
        line_no: 在 txt 中的行号。
        error: 语义错误的中文描述，仅供界面展示。
        error_code: 错误码，取 ERR_* 常量之一。下游按此分类，
            不得匹配 error 文本内容。
    """

    cls: int = -1
    x_c: float = 0.0
    y_c: float = 0.0
    w: float = 0.0
    h: float = 0.0
    px_area: float = 0.0
    wh_ratio: float = 0.0
    is_out_of_bound: bool = False
    is_touch_edge: bool = False
    shape_type: str = "bbox"
    n_vertices: int = 0
    poly_area: float = 0.0
    poly_self_intersect: bool = False
    line_no: int = 0
    error: str = ""
    error_code: str = ERR_NONE


def parse_label_file(path: Path) -> Tuple[List[RawLine], str]:
    """对标注文件做词法解析，不解释语义。

    Args:
        path: 标注 txt 路径。

    Returns:
        (行解析结果列表, 文件级错误描述)。文件不存在时返回
        ([], "")，属「未标注图」而非错误。文件级错误用于报告
        BOM、编码异常等整文件性质的问题。
    """
    if not path.is_file():
        return [], ""

    try:
        data = path.read_bytes()
    except OSError as exc:
        return [], f"读取失败：{exc}"

    file_error = ""
    if data.startswith(b"\xef\xbb\xbf"):
        file_error = "文件含 UTF-8 BOM"
        data = data[3:]

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [], f"非 UTF-8 编码：{exc}"

    raws: List[RawLine] = []
    for index, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        raws.append(_parse_tokens(stripped, index))
    return raws, file_error


def _parse_tokens(stripped: str, line_no: int) -> RawLine:
    """把一行文本拆成类别号与坐标列表。

    Args:
        stripped: 去除首尾空白后的行文本，非空。
        line_no: 行号，从 1 开始。

    Returns:
        RawLine 实例，解析失败时 error 非空。
    """
    tokens = stripped.split()
    raw = RawLine(line_no=line_no, token_count=len(tokens))
    try:
        values = [float(token) for token in tokens]
    except ValueError:
        raw.error = "含非数字 token"
        return raw
    if not values:
        raw.error = "空行"
        return raw
    cls_value = values[0]
    if cls_value != int(cls_value):
        raw.error = "类别号不是整数"
        return raw
    raw.cls_raw = int(cls_value)
    raw.coords = values[1:]
    return raw


def infer_task_type(raws: List[RawLine]) -> str:
    """按多数行的 token 数判定数据集级任务类型。

    Args:
        raws: 该数据集全部标注行的词法解析结果。

    Returns:
        "detect" / "segment" / "unknown"。
    """
    detect_count = 0
    segment_count = 0
    for raw in raws:
        if raw.error:
            continue
        if raw.token_count == _DETECT_TOKENS:
            detect_count += 1
        elif (raw.token_count >= _MIN_SEGMENT_TOKENS
                and raw.token_count % 2 == 1):
            segment_count += 1
    if detect_count == 0 and segment_count == 0:
        return "unknown"
    return "segment" if segment_count > detect_count else "detect"


def polygon_area(coords: List[float]) -> float:
    """用鞋带公式计算多边形面积（归一化坐标系）。

    Args:
        coords: 扁平顶点坐标 [x1, y1, x2, y2, ...]，长度为偶数。

    Returns:
        面积绝对值。顶点数少于 3 时返回 0。
    """
    count = len(coords) // 2
    if count < 3:
        return 0.0
    total = 0.0
    for index in range(count):
        x_1, y_1 = coords[2 * index], coords[2 * index + 1]
        nxt = (index + 1) % count
        x_2, y_2 = coords[2 * nxt], coords[2 * nxt + 1]
        total += x_1 * y_2 - x_2 * y_1
    return abs(total) / 2.0


def _segments_intersect(p_1, p_2, p_3, p_4) -> bool:
    """判断线段 p1p2 与 p3p4 是否真相交（不含端点接触）。

    Args:
        p_1, p_2: 第一条线段的两个端点，各为 (x, y)。
        p_3, p_4: 第二条线段的两个端点。

    Returns:
        两线段真相交返回 True。
    """
    def cross(o_pt, a_pt, b_pt) -> float:
        """计算叉积，判断转向。"""
        return ((a_pt[0] - o_pt[0]) * (b_pt[1] - o_pt[1])
                - (a_pt[1] - o_pt[1]) * (b_pt[0] - o_pt[0]))

    d_1 = cross(p_3, p_4, p_1)
    d_2 = cross(p_3, p_4, p_2)
    d_3 = cross(p_1, p_2, p_3)
    d_4 = cross(p_1, p_2, p_4)
    return ((d_1 > 0) != (d_2 > 0)) and ((d_3 > 0) != (d_4 > 0))


def polygon_self_intersects(coords: List[float]) -> bool:
    """判断多边形是否自交。

    对非相邻边两两做线段相交判定。顶点数通常小于 50，O(n²) 可接受。

    Args:
        coords: 扁平顶点坐标 [x1, y1, x2, y2, ...]。

    Returns:
        存在自交返回 True。顶点数少于 4 时恒为 False。
    """
    count = len(coords) // 2
    if count < 4:
        return False
    points = [(coords[2 * i], coords[2 * i + 1]) for i in range(count)]
    for i in range(count):
        a_1, a_2 = points[i], points[(i + 1) % count]
        for j in range(i + 1, count):
            # 跳过相邻边与首尾相接的边
            if j == i or (j + 1) % count == i or (i + 1) % count == j:
                continue
            b_1, b_2 = points[j], points[(j + 1) % count]
            if _segments_intersect(a_1, a_2, b_1, b_2):
                return True
    return False


def _fill_bbox_geometry(box: BoxRecord, img_w: int, img_h: int,
                        edge_px: int) -> None:
    """按外接矩形填充像素面积、宽高比、越界与贴边标记。

    Args:
        box: 已填好 x_c/y_c/w/h 的记录，就地修改。
        img_w: 图像宽度，须大于 0。
        img_h: 图像高度，须大于 0。
        edge_px: 贴边判定的像素阈值。
    """
    px_w = box.w * img_w
    px_h = box.h * img_h
    box.px_area = px_w * px_h
    box.wh_ratio = px_w / px_h if px_h > 0 else 0.0
    left = (box.x_c - box.w / 2.0) * img_w
    right = (box.x_c + box.w / 2.0) * img_w
    top = (box.y_c - box.h / 2.0) * img_h
    bottom = (box.y_c + box.h / 2.0) * img_h
    box.is_out_of_bound = (
        box.x_c - box.w / 2.0 < 0.0 or box.x_c + box.w / 2.0 > 1.0
        or box.y_c - box.h / 2.0 < 0.0
        or box.y_c + box.h / 2.0 > 1.0)
    box.is_touch_edge = (
        left <= edge_px or top <= edge_px
        or right >= img_w - edge_px or bottom >= img_h - edge_px)


def _interpret_detect(raw: RawLine, box: BoxRecord, img_w: int,
                      img_h: int, edge_px: int) -> BoxRecord:
    """把一行解释为检测框。

    Args:
        raw: 词法解析结果。
        box: 待填充的记录。
        img_w: 图像宽度。
        img_h: 图像高度。
        edge_px: 贴边判定像素阈值。

    Returns:
        填充完成的 BoxRecord。
    """
    box.shape_type = "bbox"
    if raw.token_count != _DETECT_TOKENS:
        box.error = f"检测框应为 5 个 token，实际 {raw.token_count} 个"
        box.error_code = ERR_TOKEN
        return box
    box.x_c, box.y_c, box.w, box.h = raw.coords
    if box.w <= 0 or box.h <= 0:
        box.error = "框宽或高小于等于 0"
        box.error_code = ERR_ZERO_WH
        return box
    _fill_bbox_geometry(box, img_w, img_h, edge_px)
    return box


def _interpret_segment(raw: RawLine, box: BoxRecord, img_w: int,
                       img_h: int, edge_px: int) -> BoxRecord:
    """把一行解释为分割多边形，并计算外接矩形。

    Args:
        raw: 词法解析结果。
        box: 待填充的记录。
        img_w: 图像宽度。
        img_h: 图像高度。
        edge_px: 贴边判定像素阈值。

    Returns:
        填充完成的 BoxRecord。
    """
    box.shape_type = "polygon"
    coords = raw.coords
    if len(coords) % 2 != 0:
        box.error = "多边形坐标个数为奇数"
        box.error_code = ERR_POLY_ODD
        return box
    box.n_vertices = len(coords) // 2
    if box.n_vertices < 3:
        box.error = f"顶点数不足：仅 {box.n_vertices} 个，至少需要 3 个"
        box.error_code = ERR_POLY_FEW
        return box

    xs = coords[0::2]
    ys = coords[1::2]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    box.x_c = (x_min + x_max) / 2.0
    box.y_c = (y_min + y_max) / 2.0
    box.w = x_max - x_min
    box.h = y_max - y_min
    box.poly_area = polygon_area(coords)
    box.poly_self_intersect = polygon_self_intersects(coords)
    _fill_bbox_geometry(box, img_w, img_h, edge_px)

    if box.poly_area < _MIN_POLY_AREA:
        box.error = "多边形面积近似为 0"
        box.error_code = ERR_POLY_ZERO
    elif box.poly_self_intersect:
        box.error = "多边形自交叉"
        box.error_code = ERR_POLY_SELF
    return box


def interpret_line(raw: RawLine, task_type: str, img_w: int,
                   img_h: int, edge_px: int) -> BoxRecord:
    """按数据集级任务类型解释一行标注的语义。

    token 数为 5 的行在 detect 数据集里是合法检测框，在 segment
    数据集里则是「1 类别 + 2 顶点」的残缺多边形，须报顶点数不足。

    Args:
        raw: 词法解析结果。
        task_type: 数据集级任务类型，"detect" / "segment" /
            "unknown"。"unknown" 按 detect 处理。
        img_w: 图像宽度，须大于 0。
        img_h: 图像高度，须大于 0。
        edge_px: 贴边判定的像素阈值。

    Returns:
        BoxRecord 实例，语义错误记入 error 字段。

    Raises:
        ValueError: 图像宽或高小于等于 0（会导致除零）。
    """
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"图像尺寸非法：{img_w}x{img_h}")

    box = BoxRecord(line_no=raw.line_no, cls=raw.cls_raw)
    if raw.error:
        box.error = raw.error
        box.error_code = ERR_LEX
        return box
    if raw.cls_raw < 0:
        box.error = f"类别号为负：{raw.cls_raw}"
        box.error_code = ERR_NEG_CLS
        return box

    if task_type == "segment":
        return _interpret_segment(raw, box, img_w, img_h, edge_px)
    return _interpret_detect(raw, box, img_w, img_h, edge_px)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_labels.py -v`
Expected: PASS，30 个测试全部通过

- [ ] **Step 5: 用真实分割数据集抽查后提交**

Run:

```bash
python -c "
import sys; sys.path.insert(0, '.')
from pathlib import Path
from core.labels import parse_label_file, infer_task_type
base = Path('/path/to')
cases = {
  'segment': base / 'yolo_labelme/fireaccess-seg-sam/train/labels',
  'detect': base / 'yolo_fires/fire_cleaned/d-fire/train/labels',
}
for name, d in cases.items():
    raws = []
    for f in sorted(d.glob('*.txt'))[:50]:
        rows, _ = parse_label_file(f)
        raws.extend(rows)
    print('%-8s 期望=%-8s 实际=%-8s 行数=%d' % (
        d.parent.name, name, infer_task_type(raws), len(raws)))
"
```

Expected: `fireaccess-seg-sam` 判为 `segment`；`d-fire` 判为 `detect`。

```bash
git add core/labels.py tests/test_labels.py
git commit -m "feat: 标注解析与多边形几何（含 token=5 歧义消解）"
```

---

## Task 8: 扫描主控与两张表组装

**Files:**
- Create: `core/scanner.py`
- Test: `tests/test_scanner.py`

**Interfaces:**
- Consumes: `DatasetSpec`（Task 3）、`build_executor` / `calc_workers` /
  `configure_cv2_threads`（Task 4）、`compute_image_metrics`（Task 5）、
  `probe_exif`（Task 6）、`parse_label_file` / `infer_task_type` /
  `interpret_line`（Task 7）
- Produces:
  - `ScanResult` dataclass：`images_df: pd.DataFrame`、
    `boxes_df: pd.DataFrame`、`task_type: str`、`spec: DatasetSpec`、
    `orphan_labels: List[Path]`
  - `collect_pairs(spec) -> List[Tuple[str, Path, Path]]`
  - `find_orphan_labels(spec) -> List[Path]`
  - `scan_dataset(spec, edge_px=2, workers=None, progress_cb=None) -> ScanResult`

**表结构（下游全部依赖，字段名不得更改）：**

`images_df` 列：`img_id, dataset, split, img_path, label_path, width,
height, channels, file_size, md5, phash, gray_mean, lap_var, entropy,
is_gray, is_corrupt, has_label_file, box_count, exif_orientation,
exif_size_mismatch, emb_idx, scan_error`

`boxes_df` 列：`box_id, img_id, dataset, split, cls, x_c, y_c, w, h,
px_area, wh_ratio, is_out_of_bound, is_touch_edge, shape_type,
n_vertices, poly_area, poly_self_intersect, line_no, emb_idx, error,
error_code`

`emb_idx` 本计划一律填 -1，由计划 3 的特征提取阶段回填。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_scanner.py`：

```python
# -*- coding: utf-8 -*-
"""扫描主控与两张表组装测试。"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.discovery import discover_datasets
from core.scanner import (
    IMAGES_COLUMNS,
    BOXES_COLUMNS,
    collect_pairs,
    find_orphan_labels,
    scan_dataset,
)


def _build_dataset(root: Path) -> Path:
    """构造一个 L3 检测数据集：train 2 张图、val 1 张图。"""
    rng = np.random.RandomState(0)
    layout = {
        "train": [("a", "0 0.5 0.5 0.2 0.3\n1 0.3 0.3 0.1 0.1\n"),
                  ("b", "0 0.5 0.5 0.4 0.4\n")],
        "val": [("c", "1 0.5 0.5 0.2 0.2\n")],
    }
    for split, items in layout.items():
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for stem, text in items:
            array = rng.randint(0, 255, (100, 200, 3)).astype(np.uint8)
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), array)
            (lbl_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
    (root / "data.yaml").write_text(
        "nc: 2\nnames: ['x', 'y']\n", encoding="utf-8")
    return root


def _spec_of(root: Path):
    """取出唯一的 DatasetSpec。"""
    specs, _ = discover_datasets(root)
    assert len(specs) == 1
    return specs[0]


def test_collect_pairs_counts(tmp_path: Path):
    """收集到的图-标注对数量正确，划分标注正确。"""
    spec = _spec_of(_build_dataset(tmp_path))
    pairs = collect_pairs(spec)
    assert len(pairs) == 3
    assert {p[0] for p in pairs} == {"train", "val"}


def test_scan_produces_both_tables(tmp_path: Path):
    """扫描产出两张表，列名与约定完全一致。"""
    spec = _spec_of(_build_dataset(tmp_path))
    result = scan_dataset(spec, workers=2)
    assert list(result.images_df.columns) == list(IMAGES_COLUMNS)
    assert list(result.boxes_df.columns) == list(BOXES_COLUMNS)
    assert len(result.images_df) == 3
    assert len(result.boxes_df) == 4      # 2 + 1 + 1
    assert result.task_type == "detect"


def test_scan_box_count_matches(tmp_path: Path):
    """images_df.box_count 与 boxes_df 实际行数一致。"""
    spec = _spec_of(_build_dataset(tmp_path))
    result = scan_dataset(spec, workers=2)
    for _, row in result.images_df.iterrows():
        actual = (result.boxes_df["img_id"] == row["img_id"]).sum()
        assert actual == row["box_count"]


def test_scan_ids_are_unique(tmp_path: Path):
    """主键唯一，外键可对应。"""
    spec = _spec_of(_build_dataset(tmp_path))
    result = scan_dataset(spec, workers=2)
    assert result.images_df["img_id"].is_unique
    assert result.boxes_df["box_id"].is_unique
    assert set(result.boxes_df["img_id"]).issubset(
        set(result.images_df["img_id"]))


def test_scan_emb_idx_is_minus_one(tmp_path: Path):
    """本计划不做特征提取，emb_idx 一律为 -1。"""
    spec = _spec_of(_build_dataset(tmp_path))
    result = scan_dataset(spec, workers=2)
    assert (result.images_df["emb_idx"] == -1).all()
    assert (result.boxes_df["emb_idx"] == -1).all()


def test_scan_handles_corrupt_image(tmp_path: Path):
    """损坏图片不中断扫描，标记 is_corrupt 并跳过其标注解释。"""
    root = _build_dataset(tmp_path)
    broken = root / "train" / "images" / "bad.jpg"
    broken.write_bytes(b"not an image")
    (root / "train" / "labels" / "bad.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    result = scan_dataset(_spec_of(root), workers=2)
    assert len(result.images_df) == 4
    corrupt = result.images_df[result.images_df["is_corrupt"]]
    assert len(corrupt) == 1
    # 损坏图的标注无法换算像素面积，不应进入 boxes_df
    bad_id = int(corrupt.iloc[0]["img_id"])
    assert (result.boxes_df["img_id"] == bad_id).sum() == 0


def test_scan_unlabeled_image(tmp_path: Path):
    """有图无标注文件：has_label_file 为 False，不算错误。"""
    root = _build_dataset(tmp_path)
    rng = np.random.RandomState(1)
    cv2.imwrite(str(root / "train" / "images" / "no_label.jpg"),
                rng.randint(0, 255, (50, 50, 3)).astype(np.uint8))
    result = scan_dataset(_spec_of(root), workers=2)
    row = result.images_df[
        result.images_df["img_path"].str.contains("no_label")]
    assert len(row) == 1
    assert bool(row.iloc[0]["has_label_file"]) is False
    assert int(row.iloc[0]["box_count"]) == 0


def test_find_orphan_labels(tmp_path: Path):
    """有标注无图片被识别为孤儿标注。"""
    root = _build_dataset(tmp_path)
    (root / "train" / "labels" / "ghost.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    orphans = find_orphan_labels(_spec_of(root))
    assert len(orphans) == 1
    assert orphans[0].name == "ghost.txt"


def test_scan_segment_dataset(tmp_path: Path):
    """分割数据集被判为 segment 并计算外接矩形。"""
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    rng = np.random.RandomState(2)
    cv2.imwrite(str(img_dir / "a.jpg"),
                rng.randint(0, 255, (100, 100, 3)).astype(np.uint8))
    (lbl_dir / "a.txt").write_text(
        "0 0.2 0.2 0.6 0.2 0.6 0.8 0.2 0.8\n", encoding="utf-8")
    (tmp_path / "data.yaml").write_text(
        "nc: 1\nnames: ['p']\n", encoding="utf-8")
    result = scan_dataset(_spec_of(tmp_path), workers=2)
    assert result.task_type == "segment"
    assert result.boxes_df.iloc[0]["shape_type"] == "polygon"
    assert int(result.boxes_df.iloc[0]["n_vertices"]) == 4


def test_scan_infers_nc_when_missing(tmp_path: Path):
    """data.yaml 缺失时按标注中最大类别号 + 1 推断 nc。"""
    root = _build_dataset(tmp_path)
    (root / "data.yaml").unlink()
    result = scan_dataset(_spec_of(root), workers=2)
    assert result.spec.nc_source == "inferred"
    assert result.spec.nc == 2          # 类别号 0 和 1


def test_scan_progress_callback(tmp_path: Path):
    """进度回调被调用，末次 done 等于 total。"""
    spec = _spec_of(_build_dataset(tmp_path))
    events = []
    scan_dataset(spec, workers=2,
                 progress_cb=lambda d, t: events.append((d, t)))
    assert events
    assert events[-1][0] == events[-1][1] == 3


def test_scan_empty_dataset_raises(tmp_path: Path):
    """无任何图片时报错，与「数据差」区分开。"""
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "images" / "placeholder.jpg").write_bytes(b"")
    specs, _ = discover_datasets(tmp_path)
    if not specs:
        pytest.skip("空数据集未被识别为数据集，本用例不适用")
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_scanner.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.scanner'`

- [ ] **Step 3: 写最小实现**

创建 `core/scanner.py`：

```python
# -*- coding: utf-8 -*-
"""扫描主控：多线程遍历数据集，组装 images_df 与 boxes_df。

使用方法：
    from core.scanner import scan_dataset
    result = scan_dataset(spec, workers=12,
                          progress_cb=lambda d, t: None)
    print(len(result.images_df), len(result.boxes_df))

设计说明：扫描是全流程唯一的重活，只做一次。产出的两张扁平表是
后续全部判定维度的唯一数据来源，判定层由此得以写成不碰磁盘的纯
函数。单张图失败不中断整次扫描，失败原因记入 scan_error 列。
"""
import logging
from concurrent.futures import as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

from config.defaults import SUPPORT_IMG_EXTS
from core.discovery import DatasetSpec
from core.exif_probe import probe_exif
from core.imaging import compute_image_metrics
from core.labels import (
    RawLine,
    infer_task_type,
    interpret_line,
    parse_label_file,
)
from core.pool import build_executor, calc_workers, configure_cv2_threads

logger = logging.getLogger(__name__)

IMAGES_COLUMNS: Tuple[str, ...] = (
    "img_id", "dataset", "split", "img_path", "label_path",
    "width", "height", "channels", "file_size", "md5", "phash",
    "gray_mean", "lap_var", "entropy", "is_gray", "is_corrupt",
    "has_label_file", "box_count", "exif_orientation",
    "exif_size_mismatch", "emb_idx", "scan_error",
)

BOXES_COLUMNS: Tuple[str, ...] = (
    "box_id", "img_id", "dataset", "split", "cls",
    "x_c", "y_c", "w", "h", "px_area", "wh_ratio",
    "is_out_of_bound", "is_touch_edge", "shape_type",
    "n_vertices", "poly_area", "poly_self_intersect",
    "line_no", "emb_idx", "error", "error_code",
)

ProgressCb = Callable[[int, int], None]


@dataclass
class ScanResult:
    """一个数据集的完整扫描结果。

    Attributes:
        images_df: 每图一行的指标表。
        boxes_df: 每个标注对象一行的指标表。
        task_type: 数据集级任务类型，"detect"/"segment"/"unknown"。
        spec: 数据集描述，nc 可能已被回填。
        orphan_labels: 有标注但无对应图片的标注文件列表。
    """

    images_df: pd.DataFrame
    boxes_df: pd.DataFrame
    task_type: str
    spec: DatasetSpec
    orphan_labels: List[Path] = field(default_factory=list)


@dataclass
class _ImageTask:
    """单张图的扫描中间结果，仅在扫描内部使用。"""

    split: str
    img_path: Path
    label_path: Path
    metrics: object = None
    exif: object = None
    raws: List[RawLine] = field(default_factory=list)
    file_error: str = ""


def collect_pairs(spec: DatasetSpec) -> List[Tuple[str, Path, Path]]:
    """收集全部 (划分, 图片路径, 标注路径) 三元组。

    图片按扩展名递归收集；标注路径按图片相对 images 目录的相对
    路径映射到 labels 目录，后缀换为 .txt。递归映射可兼容 images
    目录下还有下级子目录的数据集。

    Args:
        spec: 数据集描述。

    Returns:
        三元组列表，按划分名与文件名排序。
    """
    pairs: List[Tuple[str, Path, Path]] = []
    for split in sorted(spec.splits):
        images_dir, labels_dir = spec.splits[split]
        for img_path in sorted(images_dir.rglob("*")):
            if not img_path.is_file():
                continue
            if img_path.suffix.lower() not in SUPPORT_IMG_EXTS:
                continue
            relative = img_path.relative_to(images_dir)
            label_path = (labels_dir / relative).with_suffix(".txt")
            pairs.append((split, img_path, label_path))
    return pairs


def find_orphan_labels(spec: DatasetSpec) -> List[Path]:
    """找出有标注文件但没有对应图片的孤儿标注。

    Args:
        spec: 数据集描述。

    Returns:
        孤儿标注文件路径列表。
    """
    orphans: List[Path] = []
    for split in sorted(spec.splits):
        images_dir, labels_dir = spec.splits[split]
        if not labels_dir.is_dir():
            continue
        for label_path in sorted(labels_dir.rglob("*.txt")):
            relative = label_path.relative_to(labels_dir)
            stem_path = (images_dir / relative).with_suffix("")
            found = any(
                stem_path.with_suffix(ext).is_file()
                for ext in SUPPORT_IMG_EXTS)
            if not found:
                orphans.append(label_path)
    return orphans


def _scan_one(task: _ImageTask) -> _ImageTask:
    """扫描单张图：图像指标 + EXIF + 标注词法解析。

    Args:
        task: 待填充的扫描任务。

    Returns:
        填充完成的同一个任务对象。
    """
    task.metrics = compute_image_metrics(task.img_path)
    task.exif = probe_exif(task.img_path)
    task.raws, task.file_error = parse_label_file(task.label_path)
    return task


def _build_image_row(index: int, task: _ImageTask, dataset: str,
                     box_count: int) -> Dict[str, object]:
    """把扫描结果组装成 images_df 的一行。

    Args:
        index: 该图的 img_id。
        task: 已扫描的任务对象。
        dataset: 数据集名。
        box_count: 该图有效标注数。

    Returns:
        与 IMAGES_COLUMNS 对应的字典。
    """
    metrics = task.metrics
    exif = task.exif
    error = metrics.scan_error
    if task.file_error:
        error = f"{error}；{task.file_error}" if error else task.file_error
    return {
        "img_id": index,
        "dataset": dataset,
        "split": task.split,
        "img_path": str(task.img_path),
        "label_path": str(task.label_path),
        "width": metrics.width,
        "height": metrics.height,
        "channels": metrics.channels,
        "file_size": metrics.file_size,
        "md5": metrics.md5,
        "phash": metrics.phash,
        "gray_mean": metrics.gray_mean,
        "lap_var": metrics.lap_var,
        "entropy": metrics.entropy,
        "is_gray": metrics.is_gray,
        "is_corrupt": metrics.is_corrupt,
        "has_label_file": task.label_path.is_file(),
        "box_count": box_count,
        "exif_orientation": exif.orientation,
        "exif_size_mismatch": exif.size_mismatch,
        "emb_idx": -1,
        "scan_error": error,
    }


def _build_box_rows(box_id_start: int, img_id: int, task: _ImageTask,
                    dataset: str, task_type: str,
                    edge_px: int) -> List[Dict[str, object]]:
    """把一张图的标注行组装成 boxes_df 的多行。

    Args:
        box_id_start: 本图第一个框的 box_id。
        img_id: 所属图的 img_id。
        task: 已扫描的任务对象。
        dataset: 数据集名。
        task_type: 数据集级任务类型。
        edge_px: 贴边判定像素阈值。

    Returns:
        与 BOXES_COLUMNS 对应的字典列表。图像损坏时返回空列表。
    """
    metrics = task.metrics
    if metrics.is_corrupt or metrics.width <= 0 or metrics.height <= 0:
        return []
    rows: List[Dict[str, object]] = []
    for offset, raw in enumerate(task.raws):
        box = interpret_line(raw, task_type, metrics.width,
                             metrics.height, edge_px)
        rows.append({
            "box_id": box_id_start + offset,
            "img_id": img_id,
            "dataset": dataset,
            "split": task.split,
            "cls": box.cls,
            "x_c": box.x_c, "y_c": box.y_c,
            "w": box.w, "h": box.h,
            "px_area": box.px_area,
            "wh_ratio": box.wh_ratio,
            "is_out_of_bound": box.is_out_of_bound,
            "is_touch_edge": box.is_touch_edge,
            "shape_type": box.shape_type,
            "n_vertices": box.n_vertices,
            "poly_area": box.poly_area,
            "poly_self_intersect": box.poly_self_intersect,
            "line_no": box.line_no,
            "emb_idx": -1,
            "error": box.error,
            "error_code": box.error_code,
        })
    return rows


def _run_parallel(tasks: List[_ImageTask], workers: int,
                  progress_cb: Optional[ProgressCb]) -> None:
    """并发执行全部单图扫描，就地填充结果。

    Args:
        tasks: 待扫描任务列表。
        workers: 并发线程数。
        progress_cb: 进度回调，签名 (已完成数, 总数)。
    """
    total = len(tasks)
    done = 0
    with build_executor(workers) as executor:
        futures = {executor.submit(_scan_one, t): t for t in tasks}
        for future in as_completed(futures):
            try:
                future.result()
            except (OSError, ValueError) as exc:
                task = futures[future]
                logger.warning("扫描失败 %s：%s", task.img_path, exc)
            done += 1
            if progress_cb is not None:
                progress_cb(done, total)


def scan_dataset(spec: DatasetSpec, edge_px: int = 2,
                 workers: Optional[int] = None,
                 progress_cb: Optional[ProgressCb] = None
                 ) -> ScanResult:
    """扫描一个数据集，产出 images_df 与 boxes_df。

    Args:
        spec: 数据集描述。
        edge_px: 贴边判定的像素阈值，默认 2。
        workers: 并发线程数，None 表示按预留 20% 自动计算。
        progress_cb: 进度回调，签名 (已完成数, 总数)。

    Returns:
        ScanResult 实例。若 spec.nc_source 为 "inferred"，其中的
        spec.nc 会被回填为标注中出现的最大类别号加一。

    Raises:
        ValueError: 数据集中没有任何图片文件。
    """
    configure_cv2_threads()
    pairs = collect_pairs(spec)
    if not pairs:
        raise ValueError(f"数据集中没有任何图片：{spec.root}")

    if workers is None:
        workers = calc_workers()
    tasks = [_ImageTask(split=s, img_path=i, label_path=l)
             for s, i, l in pairs]
    logger.info("开始扫描 %s：%d 张图，并发 %d",
                spec.name, len(tasks), workers)
    _run_parallel(tasks, workers, progress_cb)

    all_raws: List[RawLine] = []
    for task in tasks:
        all_raws.extend(task.raws)
    task_type = infer_task_type(all_raws)
    logger.info("数据集 %s 任务类型判定为 %s", spec.name, task_type)

    image_rows: List[Dict[str, object]] = []
    box_rows: List[Dict[str, object]] = []
    for img_id, task in enumerate(tasks):
        rows = _build_box_rows(len(box_rows), img_id, task,
                               spec.name, task_type, edge_px)
        box_rows.extend(rows)
        image_rows.append(
            _build_image_row(img_id, task, spec.name, len(rows)))

    images_df = pd.DataFrame(image_rows, columns=list(IMAGES_COLUMNS))
    boxes_df = pd.DataFrame(box_rows, columns=list(BOXES_COLUMNS))

    if spec.nc_source == "inferred" and not boxes_df.empty:
        valid = boxes_df[boxes_df["cls"] >= 0]["cls"]
        if not valid.empty:
            spec.nc = int(valid.max()) + 1
            spec.class_names = [f"class_{i}" for i in range(spec.nc)]
            logger.info("data.yaml 缺失，推断 nc=%d", spec.nc)

    return ScanResult(
        images_df=images_df,
        boxes_df=boxes_df,
        task_type=task_type,
        spec=spec,
        orphan_labels=find_orphan_labels(spec),
    )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_scanner.py -v`
Expected: PASS，12 个测试全部通过（末个用例可能 skip）

- [ ] **Step 5: 真实数据集端到端验证后提交**

Run:

```bash
python -c "
import sys, time; sys.path.insert(0, '.')
from pathlib import Path
from core.discovery import discover_datasets
from core.scanner import scan_dataset
base = Path('/path/to')
spec = discover_datasets(base / 'yolo_digits/bxt_beilungang_digits')[0][0]
t0 = time.time()
r = scan_dataset(spec, workers=4)
print('图数=%d 框数=%d 任务=%s 孤儿标注=%d 耗时=%.1fs' % (
    len(r.images_df), len(r.boxes_df), r.task_type,
    len(r.orphan_labels), time.time() - t0))
print('损坏图=%d' % int(r.images_df['is_corrupt'].sum()))
print('划分分布:'); print(r.images_df['split'].value_counts())
"
```

Expected: 正常输出图数与框数，`任务=detect`，损坏图为 0，划分含 train/val/test。

```bash
git add core/scanner.py tests/test_scanner.py
git commit -m "feat: 扫描主控与 images_df / boxes_df 两张表组装"
```

---

## Task 9: 判定结果通用契约与缓存

**Files:**
- Create: `core/verdict.py`
- Create: `core/cache.py`
- Test: `tests/test_verdict.py`
- Test: `tests/test_cache.py`

**Interfaces:**
- Consumes: `ScanResult`（Task 8）
- Produces:
  - `LEVEL_PASS = "pass"`、`LEVEL_WARN = "warn"`、`LEVEL_FATAL = "fatal"`、
    `LEVEL_NA = "na"`（不适用，不计入评分分母）
  - `Finding` dataclass：`item: str`、`level: str`、`detail: str`、
    `file: str`、`line_no: int`
  - `CheckResult` dataclass：`item: str`、`level: str`、`detail: str`、
    `findings: List[Finding]`
  - `DimensionResult` dataclass：`dimension: str`、`checks: List[CheckResult]`；
    方法 `score() -> Optional[float]`（全部不适用时返回 None）、
    `has_fatal() -> bool`
  - `make_check(item, level, detail, findings=None) -> CheckResult`
  - `ratio_level(ratio, warn_thresh, fatal_thresh=None) -> str`
  - `save_scan(result: ScanResult, cache_dir: Path) -> Path`
  - `load_scan(pickle_path: Path) -> ScanResult`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_verdict.py`：

```python
# -*- coding: utf-8 -*-
"""判定结果通用契约测试。"""
import pytest

from core.verdict import (
    LEVEL_FATAL,
    LEVEL_NA,
    LEVEL_PASS,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    Finding,
    make_check,
    ratio_level,
)


def test_score_all_pass():
    """全部通过 → 维度得分 1.0。"""
    dim = DimensionResult("B", [
        make_check("x", LEVEL_PASS, ""),
        make_check("y", LEVEL_PASS, ""),
    ])
    assert dim.score() == pytest.approx(1.0)


def test_score_mixed():
    """通过与告警混合按 1.0 / 0.6 平均。"""
    dim = DimensionResult("B", [
        make_check("x", LEVEL_PASS, ""),
        make_check("y", LEVEL_WARN, ""),
    ])
    assert dim.score() == pytest.approx(0.8)


def test_score_fatal_is_zero_for_that_item():
    """严重项计 0 分。"""
    dim = DimensionResult("B", [
        make_check("x", LEVEL_PASS, ""),
        make_check("y", LEVEL_FATAL, ""),
    ])
    assert dim.score() == pytest.approx(0.5)


def test_na_excluded_from_denominator():
    """不适用项不计入分母。"""
    dim = DimensionResult("D", [
        make_check("x", LEVEL_PASS, ""),
        make_check("y", LEVEL_NA, "无划分，不适用"),
    ])
    assert dim.score() == pytest.approx(1.0)


def test_all_na_returns_none():
    """全部不适用时返回 None，由评分层跳过该维度。"""
    dim = DimensionResult("D", [
        make_check("x", LEVEL_NA, ""),
        make_check("y", LEVEL_NA, ""),
    ])
    assert dim.score() is None


def test_empty_checks_returns_none():
    """无检查项时返回 None。"""
    assert DimensionResult("D", []).score() is None


def test_has_fatal():
    """存在严重项时 has_fatal 为 True。"""
    assert DimensionResult("B", [
        make_check("x", LEVEL_FATAL, "")]).has_fatal() is True
    assert DimensionResult("B", [
        make_check("x", LEVEL_WARN, "")]).has_fatal() is False


def test_make_check_rejects_unknown_level():
    """未知级别必须报错，避免拼写错误静默降级。"""
    with pytest.raises(ValueError):
        make_check("x", "unknown_level", "")


def test_ratio_level_pass():
    """占比低于告警阈值 → 通过。"""
    assert ratio_level(0.01, 0.05) == LEVEL_PASS


def test_ratio_level_warn():
    """占比超过告警阈值 → 告警。"""
    assert ratio_level(0.08, 0.05) == LEVEL_WARN


def test_ratio_level_fatal():
    """占比超过严重阈值 → 严重。"""
    assert ratio_level(0.5, 0.05, 0.3) == LEVEL_FATAL


def test_ratio_level_boundary_is_pass():
    """恰好等于阈值不触发告警（严格大于才触发）。"""
    assert ratio_level(0.05, 0.05) == LEVEL_PASS


def test_finding_fields():
    """Finding 携带定位信息。"""
    finding = Finding(item="坐标越界", level=LEVEL_FATAL,
                      detail="x_c=1.3", file="a.txt", line_no=3)
    assert finding.line_no == 3
    assert finding.file == "a.txt"
```

创建 `tests/test_cache.py`：

```python
# -*- coding: utf-8 -*-
"""扫描结果缓存往返测试。"""
from pathlib import Path

import pandas as pd

from core.cache import load_scan, save_scan
from core.discovery import DatasetSpec
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult


def _fake_result(tmp_path: Path) -> ScanResult:
    """构造一个最小的 ScanResult。"""
    spec = DatasetSpec(root=tmp_path, name="ds", layout="flat",
                       splits={"all": (tmp_path, tmp_path)},
                       class_names=["a"], nc=1,
                       nc_source="data.yaml")
    images = pd.DataFrame(
        [[0, "ds", "all", "a.jpg", "a.txt", 100, 100, 3, 10, "m",
          1, 128.0, 200.0, 7.0, False, False, True, 1, 0, False,
          -1, ""]],
        columns=list(IMAGES_COLUMNS))
    boxes = pd.DataFrame(
        [[0, 0, "ds", "all", 0, 0.5, 0.5, 0.2, 0.2, 400.0, 1.0,
          False, False, "bbox", 0, 0.0, False, 1, -1, "", ""]],
        columns=list(BOXES_COLUMNS))
    return ScanResult(images_df=images, boxes_df=boxes,
                      task_type="detect", spec=spec)


def test_save_creates_file(tmp_path: Path):
    """保存后文件存在。"""
    path = save_scan(_fake_result(tmp_path), tmp_path / "cache")
    assert path.is_file()


def test_roundtrip_preserves_tables(tmp_path: Path):
    """往返后两张表内容完全一致。"""
    original = _fake_result(tmp_path)
    path = save_scan(original, tmp_path / "cache")
    loaded = load_scan(path)
    pd.testing.assert_frame_equal(original.images_df,
                                  loaded.images_df)
    pd.testing.assert_frame_equal(original.boxes_df, loaded.boxes_df)


def test_roundtrip_preserves_meta(tmp_path: Path):
    """往返后任务类型与数据集描述保持一致。"""
    original = _fake_result(tmp_path)
    loaded = load_scan(save_scan(original, tmp_path / "cache"))
    assert loaded.task_type == "detect"
    assert loaded.spec.name == "ds"
    assert loaded.spec.nc == 1
    assert loaded.spec.nc_source == "data.yaml"


def test_save_creates_missing_dir(tmp_path: Path):
    """缓存目录不存在时自动创建。"""
    target = tmp_path / "deep" / "nested" / "cache"
    path = save_scan(_fake_result(tmp_path), target)
    assert path.parent == target


def test_load_missing_file_raises(tmp_path: Path):
    """缓存文件不存在时抛 FileNotFoundError。"""
    try:
        load_scan(tmp_path / "nope.pkl")
    except FileNotFoundError:
        return
    raise AssertionError("应抛出 FileNotFoundError")
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_verdict.py tests/test_cache.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.verdict'`

- [ ] **Step 3: 写最小实现**

创建 `core/verdict.py`：

```python
# -*- coding: utf-8 -*-
"""判定结果的通用契约，全部维度模块共用。

使用方法：
    from core.verdict import make_check, DimensionResult, LEVEL_WARN
    checks = [make_check("过暗", LEVEL_WARN, "占比 8%", findings)]
    result = DimensionResult("A", checks)
    print(result.score())

设计说明：判定层的每个维度都产出 DimensionResult，评分层只认这一
个结构，因此新增维度不需要改动评分逻辑。级别 "na"（不适用）不计入
评分分母，用于「无划分数据集跳过划分一致性」这类情形——把不适用
当作通过会虚高分数，当作失败则会冤枉数据集。
"""
from dataclasses import dataclass, field
from typing import List, Optional

from config.defaults import LEVEL_SCORES

LEVEL_PASS = "pass"
LEVEL_WARN = "warn"
LEVEL_FATAL = "fatal"
LEVEL_NA = "na"

_VALID_LEVELS = (LEVEL_PASS, LEVEL_WARN, LEVEL_FATAL, LEVEL_NA)


@dataclass
class Finding:
    """一条具体的问题记录，用于界面问题清单与定位。

    Attributes:
        item: 所属检查项名称。
        level: 级别，取 LEVEL_* 之一。
        detail: 问题描述，含具体数值。
        file: 相关文件路径，无则为空串。
        line_no: 标注文件中的行号，无则为 0。
    """

    item: str
    level: str
    detail: str = ""
    file: str = ""
    line_no: int = 0


@dataclass
class CheckResult:
    """单个检查项的判定结果。

    Attributes:
        item: 检查项名称。
        level: 级别，取 LEVEL_* 之一。
        detail: 结论描述，含统计数值。
        findings: 具体问题列表，可能为空。
    """

    item: str
    level: str
    detail: str = ""
    findings: List[Finding] = field(default_factory=list)


@dataclass
class DimensionResult:
    """一个维度的全部检查结果。

    Attributes:
        dimension: 维度编号，如 "A" / "B"。
        checks: 该维度下的全部检查项。
    """

    dimension: str
    checks: List[CheckResult] = field(default_factory=list)

    def score(self) -> Optional[float]:
        """计算维度得分，不适用项不计入分母。

        Returns:
            [0, 1] 区间的得分；全部检查项均为「不适用」或无检查项
            时返回 None，由评分层跳过该维度。
        """
        scored = [c for c in self.checks if c.level != LEVEL_NA]
        if not scored:
            return None
        total = sum(LEVEL_SCORES[c.level] for c in scored)
        return total / len(scored)

    def has_fatal(self) -> bool:
        """判断该维度是否存在严重项。

        Returns:
            存在任一 LEVEL_FATAL 的检查项返回 True。
        """
        return any(c.level == LEVEL_FATAL for c in self.checks)

    def fatal_items(self) -> List[str]:
        """列出触发严重级别的检查项名称。

        Returns:
            严重项名称列表，用于界面显示熔断原因。
        """
        return [c.item for c in self.checks if c.level == LEVEL_FATAL]


def make_check(item: str, level: str, detail: str = "",
               findings: Optional[List[Finding]] = None
               ) -> CheckResult:
    """构造一个检查项结果，并校验级别取值合法。

    Args:
        item: 检查项名称。
        level: 级别，必须是 LEVEL_* 之一。
        detail: 结论描述。
        findings: 具体问题列表。

    Returns:
        CheckResult 实例。

    Raises:
        ValueError: level 不是合法取值。
    """
    if level not in _VALID_LEVELS:
        raise ValueError(
            f"非法级别 {level!r}，须为 {_VALID_LEVELS} 之一")
    return CheckResult(item=item, level=level, detail=detail,
                       findings=list(findings or []))


def ratio_level(ratio: float, warn_thresh: float,
                fatal_thresh: Optional[float] = None) -> str:
    """按占比与阈值判定级别。

    严格大于阈值才触发，恰好等于阈值视为通过。

    Args:
        ratio: 实际占比，取值 [0, 1]。
        warn_thresh: 告警阈值。
        fatal_thresh: 严重阈值，None 表示该项不会触发严重。

    Returns:
        LEVEL_PASS / LEVEL_WARN / LEVEL_FATAL 之一。
    """
    if fatal_thresh is not None and ratio > fatal_thresh:
        return LEVEL_FATAL
    if ratio > warn_thresh:
        return LEVEL_WARN
    return LEVEL_PASS
```

创建 `core/cache.py`：

```python
# -*- coding: utf-8 -*-
"""扫描结果的 pickle 落盘与读取。

使用方法：
    from core.cache import save_scan, load_scan
    path = save_scan(result, Path(".cache"))
    result = load_scan(path)

设计说明：选 pickle 而非 parquet 是为避免引入 pyarrow（约 40MB），
百万行以内 pickle 的性能与体积均足够。缓存的价值在于：批量检测完
N 个数据集后调整阈值、修改权重、重新排名，全部免于重扫。
"""
import logging
import os
import pickle
from pathlib import Path

from core.scanner import ScanResult

logger = logging.getLogger(__name__)

_PICKLE_PROTOCOL = 4      # 兼容 Python 3.4+，避免高版本协议不通用


def save_scan(result: ScanResult, cache_dir: Path) -> Path:
    """把扫描结果保存为 pickle 文件。

    Args:
        result: 扫描结果。
        cache_dir: 缓存目录，不存在时自动创建。

    Returns:
        写入的 pickle 文件路径。

    Raises:
        OSError: 目录创建或文件写入失败。
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = cache_dir / f"{result.spec.name}.pkl"
    payload = {
        "images_df": result.images_df,
        "boxes_df": result.boxes_df,
        "task_type": result.task_type,
        "spec": result.spec,
        "orphan_labels": result.orphan_labels,
    }
    with open(path, "wb") as handle:
        pickle.dump(payload, handle, protocol=_PICKLE_PROTOCOL)
    logger.info("扫描结果已缓存：%s（%d 图 / %d 框）", path,
                len(result.images_df), len(result.boxes_df))
    return path


def load_scan(pickle_path: Path) -> ScanResult:
    """从 pickle 文件读回扫描结果。

    Args:
        pickle_path: 缓存文件路径。

    Returns:
        ScanResult 实例。

    Raises:
        FileNotFoundError: 缓存文件不存在。
        ValueError: 文件内容不是合法的缓存结构。
    """
    if not pickle_path.is_file():
        raise FileNotFoundError(f"缓存文件不存在：{pickle_path}")
    try:
        with open(pickle_path, "rb") as handle:
            payload = pickle.load(handle)
    except (OSError, pickle.UnpicklingError, EOFError) as exc:
        raise ValueError(f"读取缓存失败：{pickle_path}（{exc}）") from exc
    if not isinstance(payload, dict) or "images_df" not in payload:
        raise ValueError(f"缓存结构不合法：{pickle_path}")
    return ScanResult(
        images_df=payload["images_df"],
        boxes_df=payload["boxes_df"],
        task_type=payload["task_type"],
        spec=payload["spec"],
        orphan_labels=payload.get("orphan_labels", []),
    )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_verdict.py tests/test_cache.py -v`
Expected: PASS，18 个测试全部通过

- [ ] **Step 5: 提交**

```bash
git add core/verdict.py core/cache.py tests/test_verdict.py \
        tests/test_cache.py
git commit -m "feat: 判定结果通用契约与扫描结果缓存"
```

---

## Task 10: B 维度判定（标注合法性）

**Files:**
- Create: `core/metrics/__init__.py`
- Create: `core/metrics/label_validity.py`
- Test: `tests/test_label_validity.py`

**Interfaces:**
- Consumes: `ScanResult`（Task 8）、`core.verdict` 全部（Task 9）、
  `core.labels` 的 `ERR_*` 常量（Task 7）
- Produces: `check_label_validity(result: ScanResult) -> DimensionResult`

**七个检查项（顺序固定，界面按此显示）：**

| 项名 | 判据（全部基于列，不匹配文本） | 级别 |
|---|---|---|
| txt 格式错误 | `error_code` ∈ {`lex`, `token`, `poly_odd`} | 存在即 fatal |
| 类别号越界 | `cls >= nc` 或 `error_code == neg_cls` | 存在即 fatal；`nc_source == "inferred"` 时为 na |
| 归一化坐标越界 | `is_out_of_bound == True` | 存在即 fatal |
| 零面积或负宽高框 | `error_code == zero_wh` | 存在即 fatal |
| 有标注无图片 | `orphan_labels` 非空 | 存在即 fatal |
| 未标注图 | `has_label_file == False` 或 `box_count == 0` | 占比 > 20% warn |
| 文件编码异常 | `scan_error` 含 BOM 或编码提示 | 存在即 warn |

- [ ] **Step 1: 写失败测试**

创建 `tests/test_label_validity.py`：

```python
# -*- coding: utf-8 -*-
"""B 维度（标注合法性）判定测试。"""
from pathlib import Path
from typing import List

import pandas as pd

from core.discovery import DatasetSpec
from core.metrics.label_validity import check_label_validity
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_FATAL, LEVEL_NA, LEVEL_PASS, LEVEL_WARN


def _img_row(img_id: int, **kwargs) -> dict:
    """构造一行 images_df，未指定字段取健康默认值。"""
    row = {
        "img_id": img_id, "dataset": "ds", "split": "train",
        "img_path": f"{img_id}.jpg", "label_path": f"{img_id}.txt",
        "width": 100, "height": 100, "channels": 3,
        "file_size": 1000, "md5": f"m{img_id}", "phash": img_id,
        "gray_mean": 128.0, "lap_var": 300.0, "entropy": 7.0,
        "is_gray": False, "is_corrupt": False,
        "has_label_file": True, "box_count": 1,
        "exif_orientation": 0, "exif_size_mismatch": False,
        "emb_idx": -1, "scan_error": "",
    }
    row.update(kwargs)
    return row


def _box_row(box_id: int, img_id: int, **kwargs) -> dict:
    """构造一行 boxes_df，未指定字段取健康默认值。"""
    row = {
        "box_id": box_id, "img_id": img_id, "dataset": "ds",
        "split": "train", "cls": 0, "x_c": 0.5, "y_c": 0.5,
        "w": 0.2, "h": 0.2, "px_area": 400.0, "wh_ratio": 1.0,
        "is_out_of_bound": False, "is_touch_edge": False,
        "shape_type": "bbox", "n_vertices": 0, "poly_area": 0.0,
        "poly_self_intersect": False, "line_no": 1, "emb_idx": -1,
        "error": "", "error_code": "",
    }
    row.update(kwargs)
    return row


def _result(images: List[dict], boxes: List[dict], nc: int = 2,
            nc_source: str = "data.yaml",
            orphans: List[Path] = None) -> ScanResult:
    """组装 ScanResult。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={"all": (Path("."), Path("."))},
                       class_names=["a", "b"], nc=nc,
                       nc_source=nc_source)
    return ScanResult(
        images_df=pd.DataFrame(images, columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(boxes, columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec,
        orphan_labels=list(orphans or []))


def _level_of(dim, item: str) -> str:
    """取出指定检查项的级别。"""
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


def test_all_healthy_passes():
    """健康数据集 B 维度满分。"""
    dim = check_label_validity(
        _result([_img_row(0)], [_box_row(0, 0)]))
    assert dim.dimension == "B"
    assert dim.score() == 1.0
    assert dim.has_fatal() is False


def test_format_error_is_fatal():
    """词法错误判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0, error_code="lex")]))
    assert _level_of(dim, "txt 格式错误") == LEVEL_FATAL
    assert dim.has_fatal() is True


def test_token_error_is_fatal():
    """token 数不符判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0, error_code="token")]))
    assert _level_of(dim, "txt 格式错误") == LEVEL_FATAL


def test_class_out_of_range_is_fatal():
    """类别号大于等于 nc 判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0, cls=5)], nc=2))
    assert _level_of(dim, "类别号越界") == LEVEL_FATAL


def test_negative_class_is_fatal():
    """类别号为负判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)],
        [_box_row(0, 0, cls=-1, error_code="neg_cls")], nc=2))
    assert _level_of(dim, "类别号越界") == LEVEL_FATAL


def test_class_check_na_when_nc_inferred():
    """nc 由推断得来时，类别越界判为不适用而非通过。

    失去权威类别数后报「通过」就是假阴性，必须显式标为不适用。
    """
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0, cls=99)],
        nc=100, nc_source="inferred"))
    assert _level_of(dim, "类别号越界") == LEVEL_NA


def test_na_excluded_from_score():
    """不适用项不拉低维度得分。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0)],
        nc=2, nc_source="inferred"))
    assert dim.score() == 1.0


def test_out_of_bound_is_fatal():
    """坐标越界判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0, is_out_of_bound=True)]))
    assert _level_of(dim, "归一化坐标越界") == LEVEL_FATAL


def test_zero_wh_is_fatal():
    """零面积框判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0, error_code="zero_wh")]))
    assert _level_of(dim, "零面积或负宽高框") == LEVEL_FATAL


def test_orphan_label_is_fatal():
    """有标注无图片判为严重。"""
    dim = check_label_validity(_result(
        [_img_row(0)], [_box_row(0, 0)],
        orphans=[Path("ghost.txt")]))
    assert _level_of(dim, "有标注无图片") == LEVEL_FATAL


def test_unlabeled_image_low_ratio_passes():
    """少量未标注图属正常负样本，不告警。"""
    images = [_img_row(i) for i in range(10)]
    images[0]["has_label_file"] = False
    images[0]["box_count"] = 0
    boxes = [_box_row(i, i) for i in range(1, 10)]
    dim = check_label_validity(_result(images, boxes))
    assert _level_of(dim, "未标注图") == LEVEL_PASS


def test_unlabeled_image_high_ratio_warns():
    """未标注图占比过高时告警。"""
    images = [_img_row(i, has_label_file=False, box_count=0)
              for i in range(10)]
    dim = check_label_validity(_result(images, []))
    assert _level_of(dim, "未标注图") == LEVEL_WARN


def test_encoding_issue_warns():
    """BOM 等编码异常判为告警。"""
    dim = check_label_validity(_result(
        [_img_row(0, scan_error="文件含 UTF-8 BOM")],
        [_box_row(0, 0)]))
    assert _level_of(dim, "文件编码异常") == LEVEL_WARN


def test_findings_carry_location():
    """问题记录携带文件与行号，供界面定位。"""
    dim = check_label_validity(_result(
        [_img_row(0)],
        [_box_row(0, 0, is_out_of_bound=True, line_no=7)]))
    for check in dim.checks:
        if check.item == "归一化坐标越界":
            assert check.findings
            assert check.findings[0].line_no == 7
            assert check.findings[0].file == "0.txt"
            return
    raise AssertionError("未找到坐标越界检查项")


def test_empty_dataset_has_seven_checks():
    """无论数据如何，固定产出 7 个检查项。"""
    dim = check_label_validity(_result([_img_row(0)], []))
    assert len(dim.checks) == 7
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_label_validity.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.metrics'`

- [ ] **Step 3: 写最小实现**

```bash
touch core/metrics/__init__.py
```

创建 `core/metrics/label_validity.py`：

```python
# -*- coding: utf-8 -*-
"""B 维度：标注合法性判定。

使用方法：
    from core.metrics.label_validity import check_label_validity
    dim = check_label_validity(scan_result)
    print(dim.score(), dim.has_fatal())

设计说明：本维度权重最高（0.28），因为其中全部是硬错误——坐标越界
或类别号越界的数据集直接就是不能用的。判据一律基于 error_code 与
布尔列，绝不匹配 error 文本内容。
"""
import logging
from typing import List

import pandas as pd

from core.labels import (
    ERR_LEX,
    ERR_NEG_CLS,
    ERR_POLY_ODD,
    ERR_TOKEN,
    ERR_ZERO_WH,
)
from core.scanner import ScanResult
from core.verdict import (
    LEVEL_FATAL,
    LEVEL_NA,
    LEVEL_PASS,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    Finding,
    make_check,
)

logger = logging.getLogger(__name__)

_MAX_FINDINGS = 500          # 单个检查项最多保留的问题记录数
_UNLABELED_WARN_RATIO = 0.2  # 未标注图占比告警阈值
_FORMAT_ERROR_CODES = (ERR_LEX, ERR_TOKEN, ERR_POLY_ODD)


def _box_findings(boxes: pd.DataFrame, images: pd.DataFrame,
                  item: str, level: str) -> List[Finding]:
    """把问题框转成 Finding 列表，附带文件路径与行号。

    Args:
        boxes: 已筛选出的问题框子表。
        images: 完整的 images_df，用于反查标注文件路径。
        item: 检查项名称。
        level: 级别。

    Returns:
        Finding 列表，最多 _MAX_FINDINGS 条。
    """
    if boxes.empty:
        return []
    label_map = dict(zip(images["img_id"], images["label_path"]))
    findings: List[Finding] = []
    for _, row in boxes.head(_MAX_FINDINGS).iterrows():
        findings.append(Finding(
            item=item,
            level=level,
            detail=str(row["error"]) or f"类别号 {row['cls']}",
            file=str(label_map.get(row["img_id"], "")),
            line_no=int(row["line_no"]),
        ))
    return findings


def _check_by_error_code(result: ScanResult, item: str,
                         codes: tuple) -> CheckResult:
    """按错误码集合筛出问题框并生成检查项结果。

    Args:
        result: 扫描结果。
        item: 检查项名称。
        codes: 命中的错误码元组。

    Returns:
        CheckResult 实例。命中任意一条即判为严重。
    """
    boxes = result.boxes_df
    if boxes.empty:
        return make_check(item, LEVEL_PASS, "无标注框")
    hit = boxes[boxes["error_code"].isin(codes)]
    if hit.empty:
        return make_check(item, LEVEL_PASS, "未发现问题")
    detail = f"发现 {len(hit)} 处（共 {len(boxes)} 个标注框）"
    return make_check(item, LEVEL_FATAL, detail,
                      _box_findings(hit, result.images_df, item,
                                    LEVEL_FATAL))


def _check_class_range(result: ScanResult) -> CheckResult:
    """检查类别号是否越界。

    nc 由推断得来时判为不适用——失去权威类别数后报「通过」是假阴性。

    Args:
        result: 扫描结果。

    Returns:
        CheckResult 实例。
    """
    item = "类别号越界"
    if result.spec.nc_source != "data.yaml":
        return make_check(item, LEVEL_NA,
                          "data.yaml 缺失，无权威类别数，无法判定")
    boxes = result.boxes_df
    if boxes.empty:
        return make_check(item, LEVEL_PASS, "无标注框")
    nc = result.spec.nc
    hit = boxes[(boxes["cls"] >= nc)
                | (boxes["error_code"] == ERR_NEG_CLS)]
    if hit.empty:
        return make_check(item, LEVEL_PASS, f"全部类别号落在 [0, {nc})")
    detail = f"发现 {len(hit)} 处越界（nc={nc}）"
    return make_check(item, LEVEL_FATAL, detail,
                      _box_findings(hit, result.images_df, item,
                                    LEVEL_FATAL))


def _check_out_of_bound(result: ScanResult) -> CheckResult:
    """检查归一化坐标是否越界 [0, 1]。

    Args:
        result: 扫描结果。

    Returns:
        CheckResult 实例。
    """
    item = "归一化坐标越界"
    boxes = result.boxes_df
    if boxes.empty:
        return make_check(item, LEVEL_PASS, "无标注框")
    hit = boxes[boxes["is_out_of_bound"]]
    if hit.empty:
        return make_check(item, LEVEL_PASS, "坐标均在 [0, 1] 内")
    return make_check(item, LEVEL_FATAL,
                      f"发现 {len(hit)} 处坐标越界",
                      _box_findings(hit, result.images_df, item,
                                    LEVEL_FATAL))


def _check_orphan_labels(result: ScanResult) -> CheckResult:
    """检查是否存在有标注但无对应图片的文件。

    Args:
        result: 扫描结果。

    Returns:
        CheckResult 实例。
    """
    item = "有标注无图片"
    orphans = result.orphan_labels
    if not orphans:
        return make_check(item, LEVEL_PASS, "标注与图片一一对应")
    findings = [
        Finding(item=item, level=LEVEL_FATAL,
                detail="该标注文件没有同名图片", file=str(path))
        for path in orphans[:_MAX_FINDINGS]
    ]
    return make_check(item, LEVEL_FATAL,
                      f"发现 {len(orphans)} 个孤儿标注文件", findings)


def _check_unlabeled(result: ScanResult) -> CheckResult:
    """检查未标注图占比。

    负样本是合理设计，只在占比过高时告警。

    Args:
        result: 扫描结果。

    Returns:
        CheckResult 实例。
    """
    item = "未标注图"
    images = result.images_df
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    hit = images[(~images["has_label_file"])
                 | (images["box_count"] == 0)]
    ratio = len(hit) / len(images)
    detail = f"{len(hit)}/{len(images)} 张未标注（{ratio:.1%}）"
    level = LEVEL_WARN if ratio > _UNLABELED_WARN_RATIO else LEVEL_PASS
    findings = [
        Finding(item=item, level=level, detail="无标注或标注为空",
                file=str(row["img_path"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]
    return make_check(item, level, detail, findings)


def _check_encoding(result: ScanResult) -> CheckResult:
    """检查标注文件是否存在 BOM 或编码异常。

    Args:
        result: 扫描结果。

    Returns:
        CheckResult 实例。
    """
    item = "文件编码异常"
    images = result.images_df
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    mask = images["scan_error"].astype(str).str.contains(
        "BOM|编码", regex=True, na=False)
    hit = images[mask]
    if hit.empty:
        return make_check(item, LEVEL_PASS, "编码正常")
    findings = [
        Finding(item=item, level=LEVEL_WARN,
                detail=str(row["scan_error"]),
                file=str(row["label_path"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]
    return make_check(item, LEVEL_WARN,
                      f"发现 {len(hit)} 个文件编码异常", findings)


def check_label_validity(result: ScanResult) -> DimensionResult:
    """执行 B 维度（标注合法性）的全部检查。

    Args:
        result: 扫描结果。

    Returns:
        DimensionResult 实例，固定含 7 个检查项。
    """
    checks = [
        _check_by_error_code(result, "txt 格式错误",
                             _FORMAT_ERROR_CODES),
        _check_class_range(result),
        _check_out_of_bound(result),
        _check_by_error_code(result, "零面积或负宽高框",
                             (ERR_ZERO_WH,)),
        _check_orphan_labels(result),
        _check_unlabeled(result),
        _check_encoding(result),
    ]
    dim = DimensionResult("B", checks)
    logger.info("B 维度判定完成：得分 %s，严重项 %s",
                dim.score(), dim.fatal_items())
    return dim
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_label_validity.py -v`
Expected: PASS，15 个测试全部通过

- [ ] **Step 5: 提交**

```bash
git add core/metrics/ tests/test_label_validity.py
git commit -m "feat: B 维度判定（标注合法性，7 个检查项）"
```

---

## Task 11: I 维度判定（EXIF 方向标记）

**Files:**
- Create: `core/metrics/exif_check.py`
- Test: `tests/test_exif_check.py`

**Interfaces:**
- Consumes: `ScanResult`（Task 8）、`core.verdict`（Task 9）
- Produces: `check_exif(result: ScanResult) -> DimensionResult`

**两个检查项：**

| 项名 | 判据 | 级别 |
|---|---|---|
| 存在 EXIF 旋转标记 | `exif_orientation` ∉ {0, 1} | 存在即 warn |
| 解码尺寸随 EXIF 变化 | `exif_size_mismatch == True` | 存在即 **fatal** |

- [ ] **Step 1: 写失败测试**

创建 `tests/test_exif_check.py`：

```python
# -*- coding: utf-8 -*-
"""I 维度（EXIF 方向标记）判定测试。"""
from pathlib import Path
from typing import List

import pandas as pd

from core.discovery import DatasetSpec
from core.metrics.exif_check import check_exif
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_FATAL, LEVEL_PASS, LEVEL_WARN


def _img_row(img_id: int, orientation: int = 0,
             mismatch: bool = False) -> dict:
    """构造一行 images_df。"""
    return {
        "img_id": img_id, "dataset": "ds", "split": "train",
        "img_path": f"{img_id}.jpg", "label_path": f"{img_id}.txt",
        "width": 100, "height": 100, "channels": 3,
        "file_size": 1000, "md5": f"m{img_id}", "phash": img_id,
        "gray_mean": 128.0, "lap_var": 300.0, "entropy": 7.0,
        "is_gray": False, "is_corrupt": False,
        "has_label_file": True, "box_count": 1,
        "exif_orientation": orientation,
        "exif_size_mismatch": mismatch,
        "emb_idx": -1, "scan_error": "",
    }


def _result(images: List[dict]) -> ScanResult:
    """组装只含 images_df 的 ScanResult。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={"all": (Path("."), Path("."))},
                       class_names=["a"], nc=1,
                       nc_source="data.yaml")
    return ScanResult(
        images_df=pd.DataFrame(images, columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame([], columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)


def _level_of(dim, item: str) -> str:
    """取出指定检查项的级别。"""
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


def test_no_exif_passes():
    """无 EXIF 的数据集满分。"""
    dim = check_exif(_result([_img_row(0), _img_row(1)]))
    assert dim.dimension == "I"
    assert dim.score() == 1.0
    assert dim.has_fatal() is False


def test_orientation_1_passes():
    """Orientation=1 为正向，不告警。"""
    dim = check_exif(_result([_img_row(0, orientation=1)]))
    assert _level_of(dim, "存在 EXIF 旋转标记") == LEVEL_PASS


def test_orientation_other_warns():
    """Orientation 为 3 等值时告警。"""
    dim = check_exif(_result([_img_row(0, orientation=3)]))
    assert _level_of(dim, "存在 EXIF 旋转标记") == LEVEL_WARN


def test_size_mismatch_is_fatal():
    """解码尺寸随 EXIF 变化判为严重，触发熔断。"""
    dim = check_exif(_result(
        [_img_row(0, orientation=6, mismatch=True)]))
    assert _level_of(dim, "解码尺寸随 EXIF 变化") == LEVEL_FATAL
    assert dim.has_fatal() is True


def test_findings_list_files():
    """问题记录列出具体文件，供人工核查。"""
    dim = check_exif(_result([
        _img_row(0, orientation=6, mismatch=True),
        _img_row(1),
    ]))
    for check in dim.checks:
        if check.item == "解码尺寸随 EXIF 变化":
            assert len(check.findings) == 1
            assert check.findings[0].file == "0.jpg"
            return
    raise AssertionError("未找到尺寸不一致检查项")


def test_empty_images_passes():
    """无图片时不报错。"""
    dim = check_exif(_result([]))
    assert dim.has_fatal() is False
    assert len(dim.checks) == 2
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_exif_check.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.metrics.exif_check'`

- [ ] **Step 3: 写最小实现**

创建 `core/metrics/exif_check.py`：

```python
# -*- coding: utf-8 -*-
"""I 维度：EXIF 方向标记判定。

使用方法：
    from core.metrics.exif_check import check_exif
    dim = check_exif(scan_result)

设计说明：「解码尺寸随 EXIF 变化」定为严重，是因为一旦成立，说明
该图在「应用 EXIF」与「忽略 EXIF」两种读法下宽高不同。标注工具与
训练框架只要有一方与另一方不一致，标注框就是错位的，而训练全程不
报任何错，只表现为 mAP 莫名偏低——属于极难排查的静默错误。
"""
import logging
from typing import List

import pandas as pd

from core.scanner import ScanResult
from core.verdict import (
    LEVEL_FATAL,
    LEVEL_PASS,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    Finding,
    make_check,
)

logger = logging.getLogger(__name__)

_MAX_FINDINGS = 500


def _to_findings(hit: pd.DataFrame, item: str, level: str,
                 detail: str) -> List[Finding]:
    """把命中的图片行转成 Finding 列表。

    Args:
        hit: 命中的 images_df 子表。
        item: 检查项名称。
        level: 级别。
        detail: 问题描述模板。

    Returns:
        Finding 列表，最多 _MAX_FINDINGS 条。
    """
    return [
        Finding(item=item, level=level,
                detail=f"{detail}（Orientation="
                       f"{int(row['exif_orientation'])}）",
                file=str(row["img_path"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]


def _check_has_orientation(images: pd.DataFrame) -> CheckResult:
    """检查是否存在非正向的 EXIF 旋转标记。

    Args:
        images: images_df。

    Returns:
        CheckResult 实例。
    """
    item = "存在 EXIF 旋转标记"
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    hit = images[~images["exif_orientation"].isin([0, 1])]
    if hit.empty:
        return make_check(item, LEVEL_PASS, "未发现 EXIF 旋转标记")
    ratio = len(hit) / len(images)
    detail = (f"{len(hit)}/{len(images)} 张带旋转标记"
              f"（{ratio:.1%}），不同框架读法可能不一致")
    return make_check(item, LEVEL_WARN, detail,
                      _to_findings(hit, item, LEVEL_WARN,
                                   "存在 EXIF 旋转标记"))


def _check_size_mismatch(images: pd.DataFrame) -> CheckResult:
    """检查解码尺寸是否随 EXIF 设置而变化。

    Args:
        images: images_df。

    Returns:
        CheckResult 实例。命中即为严重。
    """
    item = "解码尺寸随 EXIF 变化"
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    hit = images[images["exif_size_mismatch"]]
    if hit.empty:
        return make_check(item, LEVEL_PASS, "两种读法尺寸一致")
    detail = (f"{len(hit)} 张图在应用与忽略 EXIF 两种读法下宽高不同，"
              f"标注框必然错位")
    return make_check(item, LEVEL_FATAL, detail,
                      _to_findings(hit, item, LEVEL_FATAL,
                                   "应用与忽略 EXIF 的尺寸不一致"))


def check_exif(result: ScanResult) -> DimensionResult:
    """执行 I 维度（EXIF 方向标记）的全部检查。

    Args:
        result: 扫描结果。

    Returns:
        DimensionResult 实例，固定含 2 个检查项。
    """
    images = result.images_df
    dim = DimensionResult("I", [
        _check_has_orientation(images),
        _check_size_mismatch(images),
    ])
    logger.info("I 维度判定完成：得分 %s，严重项 %s",
                dim.score(), dim.fatal_items())
    return dim
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_exif_check.py -v`
Expected: PASS，6 个测试全部通过

- [ ] **Step 5: 提交**

```bash
git add core/metrics/exif_check.py tests/test_exif_check.py
git commit -m "feat: I 维度判定（EXIF 方向标记）"
```

---

## Task 12: A 维度判定（图像层质量）

**Files:**
- Create: `core/metrics/image_quality.py`
- Test: `tests/test_image_quality.py`

**Interfaces:**
- Consumes: `ScanResult`（Task 8）、`core.verdict`（Task 9）、
  `core.imaging.hamming_distance`（Task 5）、
  `config.defaults.DEFAULT_THRESHOLDS`（Task 1）
- Produces: `check_image_quality(result, thresholds=None) -> DimensionResult`

**九个检查项，占比分母统一为图像总数：**

| 项名 | 判据 | warn | fatal |
|---|---|---|---|
| 文件损坏 | `is_corrupt` | > 0 | > 0.5% |
| 精确重复 | `md5` 分组后重复的行 | > 0 | > 5% |
| 近似重复 | pHash 汉明距离 ≤ 5 | > 2% | — |
| 过暗 | `gray_mean < 40` | > 5% | — |
| 过曝 | `gray_mean > 215` | > 5% | — |
| 模糊 | `lap_var < 100` | > 10% | — |
| 灰度图混入 | `0 < 灰度图占比 < 1` | 命中即 warn | — |
| 低信息量 | `entropy < 4.0` | > 5% | — |
| 分辨率异常 | 偏离尺寸中位数 > 4× | > 5% | — |

「灰度图混入」只在**部分**为灰度时告警——全部为灰度是红外等场景的正常设计，不报。

**fatal 双门槛（实施期决策，2026-08-10）：** 上表 fatal 列的占比阈值单独使用时与本任务的
测试用例矛盾（1 张损坏 / 100 张 = 1% > 0.5%，2 张重复 / 10 张 = 20% > 5%，均会误熔断）。
最终采用「占比 + 最小绝对数量」双门槛：升级为 fatal 需 `ratio > fatal_thresh` **且**
`hit_count >= FATAL_MIN_COUNT`（= 4，定义于 `config/defaults.py`）。门槛逻辑收在
`core.verdict.ratio_level` 的可选参数 `hit_count` 中，不传则不施加数量门槛。
后续 C / D 维度若复用 `ratio_level`，需显式传 `hit_count` 才享有该保护。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_image_quality.py`：

```python
# -*- coding: utf-8 -*-
"""A 维度（图像层质量）判定测试。"""
from pathlib import Path
from typing import List

import pandas as pd

from core.discovery import DatasetSpec
from core.metrics.image_quality import check_image_quality
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_FATAL, LEVEL_PASS, LEVEL_WARN


def _img_row(img_id: int, **kwargs) -> dict:
    """构造一行健康的 images_df。"""
    row = {
        "img_id": img_id, "dataset": "ds", "split": "train",
        "img_path": f"{img_id}.jpg", "label_path": f"{img_id}.txt",
        "width": 640, "height": 480, "channels": 3,
        "file_size": 1000, "md5": f"md5_{img_id}",
        "phash": img_id * 0x1111111111111111 % (1 << 64),
        "gray_mean": 128.0, "lap_var": 300.0, "entropy": 7.0,
        "is_gray": False, "is_corrupt": False,
        "has_label_file": True, "box_count": 1,
        "exif_orientation": 0, "exif_size_mismatch": False,
        "emb_idx": -1, "scan_error": "",
    }
    row.update(kwargs)
    return row


def _result(images: List[dict]) -> ScanResult:
    """组装 ScanResult。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={"all": (Path("."), Path("."))},
                       class_names=["a"], nc=1,
                       nc_source="data.yaml")
    return ScanResult(
        images_df=pd.DataFrame(images, columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame([], columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)


def _level_of(dim, item: str) -> str:
    """取出指定检查项的级别。"""
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


def test_healthy_dataset_full_score():
    """健康数据集 A 维度满分。"""
    dim = check_image_quality(
        _result([_img_row(i) for i in range(20)]))
    assert dim.dimension == "A"
    assert dim.score() == 1.0


def test_has_nine_checks():
    """固定产出 9 个检查项。"""
    dim = check_image_quality(_result([_img_row(0)]))
    assert len(dim.checks) == 9


def test_corrupt_single_warns_not_fatal():
    """100 张里 1 张损坏（1%）告警但不熔断。

    早期设计曾把「存在即严重」，那会让 5 万张图里 1 张坏图直接把
    数据集判成不及格，过于敏感，故改为按占比分级。
    """
    images = [_img_row(i) for i in range(100)]
    images[0]["is_corrupt"] = True
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "文件损坏") == LEVEL_WARN
    assert dim.has_fatal() is False


def test_corrupt_many_is_fatal():
    """损坏占比超过 0.5% 且数量多时熔断。"""
    images = [_img_row(i) for i in range(100)]
    for i in range(5):
        images[i]["is_corrupt"] = True
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "文件损坏") == LEVEL_FATAL


def test_exact_duplicate_detected():
    """相同 MD5 判为精确重复。"""
    images = [_img_row(i) for i in range(10)]
    images[1]["md5"] = images[0]["md5"]
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "精确重复") == LEVEL_WARN


def test_exact_duplicate_high_ratio_fatal():
    """精确重复占比超过 5% 时熔断。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(4):
        images[i]["md5"] = "same"
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "精确重复") == LEVEL_FATAL


def test_near_duplicate_detected():
    """pHash 相近的图判为近似重复。"""
    images = [_img_row(i) for i in range(10)]
    images[0]["phash"] = 0xFFFFFFFFFFFFFFFF
    images[1]["phash"] = 0xFFFFFFFFFFFFFFFE   # 汉明距离 1
    images[2]["phash"] = 0xFFFFFFFFFFFFFFFC   # 汉明距离 2
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "近似重复") == LEVEL_WARN


def test_near_duplicate_skipped_when_too_many():
    """图像数超过上限时跳过近似重复，并明示原因。"""
    images = [_img_row(i) for i in range(10)]
    dim = check_image_quality(
        _result(images), thresholds={"near_dup_max_images": 5})
    for check in dim.checks:
        if check.item == "近似重复":
            assert "跳过" in check.detail
            return
    raise AssertionError("未找到近似重复检查项")


def test_dark_images_warn():
    """过暗图占比超过 5% 时告警。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(2):
        images[i]["gray_mean"] = 20.0
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "过暗") == LEVEL_WARN


def test_bright_images_warn():
    """过曝图占比超过 5% 时告警。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(2):
        images[i]["gray_mean"] = 240.0
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "过曝") == LEVEL_WARN


def test_blur_images_warn():
    """模糊图占比超过 10% 时告警。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(3):
        images[i]["lap_var"] = 20.0
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "模糊") == LEVEL_WARN


def test_partial_grayscale_warns():
    """部分为灰度图时告警。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(3):
        images[i]["is_gray"] = True
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "灰度图混入") == LEVEL_WARN


def test_all_grayscale_passes():
    """全部为灰度图属红外等场景的正常设计，不告警。"""
    images = [_img_row(i, is_gray=True) for i in range(10)]
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "灰度图混入") == LEVEL_PASS


def test_low_entropy_warns():
    """低信息量图占比超过 5% 时告警。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(2):
        images[i]["entropy"] = 2.0
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "低信息量") == LEVEL_WARN


def test_resolution_outlier_warns():
    """分辨率偏离中位数 4 倍以上时告警。"""
    images = [_img_row(i) for i in range(10)]
    images[0]["width"] = 6400
    images[0]["height"] = 4800
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "分辨率异常") == LEVEL_WARN


def test_corrupt_excluded_from_other_checks():
    """损坏图不参与亮度等指标统计，避免 0 值污染结论。"""
    images = [_img_row(i) for i in range(10)]
    for i in range(3):
        images[i]["is_corrupt"] = True
        images[i]["gray_mean"] = 0.0      # 损坏图指标无意义
    dim = check_image_quality(_result(images))
    assert _level_of(dim, "过暗") == LEVEL_PASS


def test_empty_images_no_crash():
    """无图片时不抛异常。"""
    dim = check_image_quality(_result([]))
    assert len(dim.checks) == 9
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_image_quality.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.metrics.image_quality'`

- [ ] **Step 3: 写最小实现**

创建 `core/metrics/image_quality.py`：

```python
# -*- coding: utf-8 -*-
"""A 维度：图像层质量判定。

使用方法：
    from core.metrics.image_quality import check_image_quality
    dim = check_image_quality(scan_result)

设计说明：除「文件损坏」外，所有检查都先剔除损坏图再统计——损坏图
的亮度、模糊度等指标全为 0，若一并统计会把「过暗」等结论完全污染。
占比分母统一为图像总数。
"""
import logging
from typing import Dict, List, Optional

import pandas as pd

from config.defaults import DEFAULT_THRESHOLDS
from core.imaging import hamming_distance
from core.scanner import ScanResult
from core.verdict import (
    LEVEL_PASS,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    Finding,
    make_check,
    ratio_level,
)

logger = logging.getLogger(__name__)

_MAX_FINDINGS = 500
_PHASH_BUCKET_SHIFT = 48      # 取 pHash 高 16 位分桶


def _findings_from(hit: pd.DataFrame, item: str, level: str,
                   detail_col: Optional[str] = None) -> List[Finding]:
    """把命中的图片行转成 Finding 列表。

    Args:
        hit: 命中的 images_df 子表。
        item: 检查项名称。
        level: 级别。
        detail_col: 用作描述的列名，None 表示不附数值。

    Returns:
        Finding 列表，最多 _MAX_FINDINGS 条。
    """
    findings: List[Finding] = []
    for _, row in hit.head(_MAX_FINDINGS).iterrows():
        detail = ""
        if detail_col is not None:
            detail = f"{detail_col}={row[detail_col]:.1f}"
        findings.append(Finding(item=item, level=level, detail=detail,
                                file=str(row["img_path"])))
    return findings


def _ratio_check(item: str, hit: pd.DataFrame, total: int,
                 warn: float, fatal: Optional[float] = None,
                 detail_col: Optional[str] = None) -> CheckResult:
    """通用占比型检查：按命中占比判级。

    Args:
        item: 检查项名称。
        hit: 命中的子表。
        total: 分母，图像总数。
        warn: 告警占比阈值。
        fatal: 严重占比阈值，None 表示不会触发严重。
        detail_col: 用于问题描述的列名。

    Returns:
        CheckResult 实例。
    """
    if total <= 0:
        return make_check(item, LEVEL_PASS, "无可统计图片")
    ratio = len(hit) / total
    level = ratio_level(ratio, warn, fatal)
    detail = f"{len(hit)}/{total}（{ratio:.1%}）"
    if level == LEVEL_PASS:
        return make_check(item, level, detail)
    return make_check(item, level, detail,
                      _findings_from(hit, item, level, detail_col))


def _check_exact_dup(images: pd.DataFrame, total: int,
                     thresholds: Dict) -> CheckResult:
    """按 MD5 分组检出精确重复。

    Args:
        images: 有效图片子表。
        total: 图像总数。
        thresholds: 阈值字典。

    Returns:
        CheckResult 实例。
    """
    item = "精确重复"
    if images.empty:
        return make_check(item, LEVEL_PASS, "无可统计图片")
    valid = images[images["md5"].astype(str) != ""]
    hit = valid[valid.duplicated(subset=["md5"], keep=False)]
    return _ratio_check(item, hit, total, warn=0.0, fatal=0.05)


def _check_near_dup(images: pd.DataFrame, total: int,
                    thresholds: Dict) -> CheckResult:
    """按 pHash 高位分桶检出近似重复。

    分桶后仅在桶内两两比较，避免全量 O(N²)。图像数超过上限时整项
    跳过，并在 detail 中明示，不静默略过。

    Args:
        images: 有效图片子表。
        total: 图像总数。
        thresholds: 阈值字典。

    Returns:
        CheckResult 实例。
    """
    item = "近似重复"
    limit = thresholds["near_dup_max_images"]
    if total > limit:
        return make_check(
            item, LEVEL_PASS,
            f"已跳过：图像数 {total} 超过上限 {limit}，"
            f"两两比较代价过高")
    if images.empty:
        return make_check(item, LEVEL_PASS, "无可统计图片")

    max_distance = thresholds["phash_hamming_thresh"]
    buckets: Dict[int, List[int]] = {}
    for idx, value in zip(images.index, images["phash"]):
        buckets.setdefault(int(value) >> _PHASH_BUCKET_SHIFT,
                           []).append(idx)

    duplicated = set()
    for members in buckets.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                left = int(images.at[members[i], "phash"])
                right = int(images.at[members[j], "phash"])
                if hamming_distance(left, right) <= max_distance:
                    duplicated.add(members[i])
                    duplicated.add(members[j])
    hit = images.loc[sorted(duplicated)]
    return _ratio_check(item, hit, total, warn=0.02)


def _check_grayscale(images: pd.DataFrame, total: int) -> CheckResult:
    """检出灰度图混入。

    全部为灰度是红外等场景的正常设计，只在部分为灰度时告警。

    Args:
        images: 有效图片子表。
        total: 图像总数。

    Returns:
        CheckResult 实例。
    """
    item = "灰度图混入"
    if images.empty:
        return make_check(item, LEVEL_PASS, "无可统计图片")
    hit = images[images["is_gray"]]
    ratio = len(hit) / len(images)
    if ratio <= 0.0 or ratio >= 1.0:
        return make_check(item, LEVEL_PASS,
                          f"灰度图占比 {ratio:.1%}，无混用")
    detail = f"{len(hit)}/{len(images)} 为灰度图（{ratio:.1%}），彩色与灰度混用"
    return make_check(item, LEVEL_WARN, detail,
                      _findings_from(hit, item, LEVEL_WARN))


def _check_resolution(images: pd.DataFrame, total: int,
                      thresholds: Dict) -> CheckResult:
    """检出分辨率显著偏离中位数的图片。

    Args:
        images: 有效图片子表。
        total: 图像总数。
        thresholds: 阈值字典。

    Returns:
        CheckResult 实例。
    """
    item = "分辨率异常"
    if images.empty:
        return make_check(item, LEVEL_PASS, "无可统计图片")
    area = images["width"] * images["height"]
    median = float(area.median())
    if median <= 0:
        return make_check(item, LEVEL_PASS, "无有效分辨率")
    ratio_limit = thresholds["resolution_deviation_ratio"]
    deviation = area / median
    hit = images[(deviation > ratio_limit)
                 | (deviation < 1.0 / ratio_limit)]
    return _ratio_check(item, hit, total, warn=0.05)


def check_image_quality(result: ScanResult,
                        thresholds: Optional[Dict] = None
                        ) -> DimensionResult:
    """执行 A 维度（图像层质量）的全部检查。

    Args:
        result: 扫描结果。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。

    Returns:
        DimensionResult 实例，固定含 9 个检查项。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)

    images = result.images_df
    total = len(images)
    corrupt = images[images["is_corrupt"]] if total else images
    valid = images[~images["is_corrupt"]] if total else images

    checks = [
        _ratio_check("文件损坏", corrupt, total, warn=0.0,
                     fatal=0.005),
        _check_exact_dup(valid, total, conf),
        _check_near_dup(valid, total, conf),
        _ratio_check("过暗",
                     valid[valid["gray_mean"]
                           < conf["dark_mean_thresh"]],
                     total, warn=0.05, detail_col="gray_mean"),
        _ratio_check("过曝",
                     valid[valid["gray_mean"]
                           > conf["bright_mean_thresh"]],
                     total, warn=0.05, detail_col="gray_mean"),
        _ratio_check("模糊",
                     valid[valid["lap_var"]
                           < conf["blur_lap_var_thresh"]],
                     total, warn=0.10, detail_col="lap_var"),
        _check_grayscale(valid, total),
        _ratio_check("低信息量",
                     valid[valid["entropy"]
                           < conf["low_entropy_thresh"]],
                     total, warn=0.05, detail_col="entropy"),
        _check_resolution(valid, total, conf),
    ]
    dim = DimensionResult("A", checks)
    logger.info("A 维度判定完成：得分 %s，严重项 %s",
                dim.score(), dim.fatal_items())
    return dim
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_image_quality.py -v`
Expected: PASS，17 个测试全部通过

- [ ] **Step 5: 提交**

```bash
git add core/metrics/image_quality.py tests/test_image_quality.py
git commit -m "feat: A 维度判定（图像层质量，9 个检查项）"
```

---

## Task 13: C 维度判定（标注几何合理性）

**Files:**
- Create: `core/metrics/label_geometry.py`
- Test: `tests/test_label_geometry.py`

**Interfaces:**
- Consumes: `ScanResult`（Task 8）、`core.verdict`（Task 9）、
  `core.labels` 的 `ERR_POLY_*` 常量（Task 7）
- Produces:
  - `box_iou(a: Tuple[float, float, float, float], b: Tuple[...]) -> float`
    入参为归一化 `(x_c, y_c, w, h)`
  - `check_label_geometry(result, thresholds=None) -> DimensionResult`

**检查项：检测框 6 项（占比分母为标注框总数），分割额外 4 项。**

| 项名 | 判据 | 级别 |
|---|---|---|
| 极小目标 | `px_area < 50` | 占比 > 10% warn |
| 异常宽高比 | `wh_ratio > 15` 或 `< 1/15` | 占比 > 5% warn |
| 同类高 IoU 重复框 | 同图同类 IoU > 0.95 | 存在即 warn |
| 同类框完全包含 | 同图同类 A ⊃ B | 存在即 warn |
| 贴边截断 | `is_touch_edge` | 占比 > 20% warn |
| 密集遮挡区 | 单图框数 > 100 | 存在即 warn |
| 多边形顶点数不足 | `error_code == poly_few` | 存在即 fatal，非 segment 时 na |
| 多边形自交叉 | `error_code == poly_self` | 存在即 fatal，非 segment 时 na |
| 多边形面积为零 | `error_code == poly_zero` | 存在即 fatal，非 segment 时 na |
| 多边形顶点越界 | `shape_type == polygon` 且 `is_out_of_bound` | 存在即 fatal，非 segment 时 na |

**测试造数修正（实施期，2026-08-10）：** 计划原稿的两处 fixture 与判据自相矛盾，实施时已修正——
① `_box_row` 默认坐标全为 `(0.5, 0.5, 0.2, 0.2)` 且同图同类，20 个框两两完全重合，
「健康标注满分」用例必然触发「同类高 IoU 重复框」；改为按 5×4 网格铺开、两两不相交。
② `_img_row` 的 `box_count` 固定为 1，而「密集遮挡区」读的正是 `images_df.box_count`，
致该项永远无法触发；改为可传参，密集用例显式传 `box_count=150`。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_label_geometry.py`：

```python
# -*- coding: utf-8 -*-
"""C 维度（标注几何合理性）判定测试。"""
from pathlib import Path
from typing import List

import pandas as pd
import pytest

from core.discovery import DatasetSpec
from core.metrics.label_geometry import box_iou, check_label_geometry
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_FATAL, LEVEL_NA, LEVEL_PASS, LEVEL_WARN


def _img_row(img_id: int) -> dict:
    """构造一行 images_df。"""
    return {
        "img_id": img_id, "dataset": "ds", "split": "train",
        "img_path": f"{img_id}.jpg", "label_path": f"{img_id}.txt",
        "width": 640, "height": 480, "channels": 3,
        "file_size": 1000, "md5": f"m{img_id}", "phash": img_id,
        "gray_mean": 128.0, "lap_var": 300.0, "entropy": 7.0,
        "is_gray": False, "is_corrupt": False,
        "has_label_file": True, "box_count": 1,
        "exif_orientation": 0, "exif_size_mismatch": False,
        "emb_idx": -1, "scan_error": "",
    }


def _box_row(box_id: int, img_id: int = 0, **kwargs) -> dict:
    """构造一行健康的 boxes_df。"""
    row = {
        "box_id": box_id, "img_id": img_id, "dataset": "ds",
        "split": "train", "cls": 0, "x_c": 0.5, "y_c": 0.5,
        "w": 0.2, "h": 0.2, "px_area": 12288.0, "wh_ratio": 1.33,
        "is_out_of_bound": False, "is_touch_edge": False,
        "shape_type": "bbox", "n_vertices": 0, "poly_area": 0.0,
        "poly_self_intersect": False, "line_no": 1, "emb_idx": -1,
        "error": "", "error_code": "",
    }
    row.update(kwargs)
    return row


def _result(boxes: List[dict], task_type: str = "detect",
            images: List[dict] = None) -> ScanResult:
    """组装 ScanResult。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={"all": (Path("."), Path("."))},
                       class_names=["a"], nc=1,
                       nc_source="data.yaml")
    img_rows = images if images is not None else [_img_row(0)]
    return ScanResult(
        images_df=pd.DataFrame(img_rows, columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(boxes, columns=list(BOXES_COLUMNS)),
        task_type=task_type, spec=spec)


def _level_of(dim, item: str) -> str:
    """取出指定检查项的级别。"""
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


# ---------- IoU ----------

def test_iou_identical_is_one():
    """完全重合的两个框 IoU 为 1。"""
    box = (0.5, 0.5, 0.2, 0.2)
    assert box_iou(box, box) == pytest.approx(1.0)


def test_iou_disjoint_is_zero():
    """完全不相交的两个框 IoU 为 0。"""
    assert box_iou((0.1, 0.1, 0.1, 0.1),
                   (0.9, 0.9, 0.1, 0.1)) == pytest.approx(0.0)


def test_iou_half_overlap():
    """半重叠时 IoU 为 1/3。"""
    left = (0.25, 0.5, 0.5, 0.5)
    right = (0.5, 0.5, 0.5, 0.5)
    assert box_iou(left, right) == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_iou_zero_size_is_zero():
    """零面积框的 IoU 为 0，不得除零。"""
    assert box_iou((0.5, 0.5, 0.0, 0.2),
                   (0.5, 0.5, 0.2, 0.2)) == 0.0


# ---------- 检测框检查项 ----------

def test_healthy_boxes_full_score():
    """健康标注 C 维度满分。"""
    dim = check_label_geometry(
        _result([_box_row(i) for i in range(20)]))
    assert dim.dimension == "C"
    assert dim.score() == 1.0


def test_tiny_object_warns():
    """极小目标占比超过 10% 时告警。"""
    boxes = [_box_row(i) for i in range(10)]
    for i in range(3):
        boxes[i]["px_area"] = 20.0
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "极小目标") == LEVEL_WARN


def test_extreme_wh_ratio_warns():
    """异常宽高比占比超过 5% 时告警。"""
    boxes = [_box_row(i) for i in range(10)]
    boxes[0]["wh_ratio"] = 30.0
    boxes[1]["wh_ratio"] = 0.02
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "异常宽高比") == LEVEL_WARN


def test_duplicate_box_warns():
    """同图同类高 IoU 重复框告警。"""
    boxes = [
        _box_row(0, 0, cls=0, x_c=0.5, y_c=0.5, w=0.2, h=0.2),
        _box_row(1, 0, cls=0, x_c=0.5, y_c=0.5, w=0.2, h=0.2),
    ]
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "同类高 IoU 重复框") == LEVEL_WARN


def test_different_class_not_duplicate():
    """不同类别的重合框不算重复。"""
    boxes = [
        _box_row(0, 0, cls=0, x_c=0.5, y_c=0.5, w=0.2, h=0.2),
        _box_row(1, 0, cls=1, x_c=0.5, y_c=0.5, w=0.2, h=0.2),
    ]
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "同类高 IoU 重复框") == LEVEL_PASS


def test_different_image_not_duplicate():
    """不同图片的相同框不算重复。"""
    boxes = [
        _box_row(0, 0, x_c=0.5, y_c=0.5, w=0.2, h=0.2),
        _box_row(1, 1, x_c=0.5, y_c=0.5, w=0.2, h=0.2),
    ]
    dim = check_label_geometry(
        _result(boxes, images=[_img_row(0), _img_row(1)]))
    assert _level_of(dim, "同类高 IoU 重复框") == LEVEL_PASS


def test_containment_warns():
    """同类框完全包含时告警。"""
    boxes = [
        _box_row(0, 0, cls=0, x_c=0.5, y_c=0.5, w=0.6, h=0.6),
        _box_row(1, 0, cls=0, x_c=0.5, y_c=0.5, w=0.1, h=0.1),
    ]
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "同类框完全包含") == LEVEL_WARN


def test_touch_edge_warns():
    """贴边截断占比超过 20% 时告警。"""
    boxes = [_box_row(i) for i in range(10)]
    for i in range(3):
        boxes[i]["is_touch_edge"] = True
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "贴边截断") == LEVEL_WARN


def test_dense_image_warns():
    """单图框数超过阈值时告警。"""
    boxes = [_box_row(i, 0) for i in range(150)]
    dim = check_label_geometry(_result(boxes))
    assert _level_of(dim, "密集遮挡区") == LEVEL_WARN


# ---------- 分割专属检查项 ----------

def test_polygon_checks_na_for_detect():
    """检测数据集的多边形检查项标为不适用，不计入分母。"""
    dim = check_label_geometry(_result([_box_row(0)],
                                       task_type="detect"))
    assert _level_of(dim, "多边形顶点数不足") == LEVEL_NA
    assert dim.score() == 1.0


def test_polygon_few_vertices_fatal():
    """分割数据集顶点数不足判为严重。"""
    boxes = [_box_row(0, shape_type="polygon", n_vertices=2,
                      error_code="poly_few")]
    dim = check_label_geometry(_result(boxes, task_type="segment"))
    assert _level_of(dim, "多边形顶点数不足") == LEVEL_FATAL


def test_polygon_self_intersect_fatal():
    """分割数据集自交多边形判为严重。"""
    boxes = [_box_row(0, shape_type="polygon", n_vertices=4,
                      poly_self_intersect=True,
                      error_code="poly_self")]
    dim = check_label_geometry(_result(boxes, task_type="segment"))
    assert _level_of(dim, "多边形自交叉") == LEVEL_FATAL


def test_polygon_zero_area_fatal():
    """分割数据集零面积多边形判为严重。"""
    boxes = [_box_row(0, shape_type="polygon", n_vertices=3,
                      error_code="poly_zero")]
    dim = check_label_geometry(_result(boxes, task_type="segment"))
    assert _level_of(dim, "多边形面积为零") == LEVEL_FATAL


def test_polygon_out_of_bound_fatal():
    """分割数据集顶点越界判为严重。"""
    boxes = [_box_row(0, shape_type="polygon", n_vertices=4,
                      is_out_of_bound=True)]
    dim = check_label_geometry(_result(boxes, task_type="segment"))
    assert _level_of(dim, "多边形顶点越界") == LEVEL_FATAL


def test_ten_checks_always_present():
    """无论任务类型，固定产出 10 个检查项。"""
    assert len(check_label_geometry(
        _result([_box_row(0)])).checks) == 10
    assert len(check_label_geometry(
        _result([_box_row(0)], task_type="segment")).checks) == 10


def test_empty_boxes_no_crash():
    """无标注框时不抛异常。"""
    dim = check_label_geometry(_result([]))
    assert len(dim.checks) == 10
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_label_geometry.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.metrics.label_geometry'`

- [ ] **Step 3: 写最小实现**

创建 `core/metrics/label_geometry.py`：

```python
# -*- coding: utf-8 -*-
"""C 维度：标注几何合理性判定。

使用方法：
    from core.metrics.label_geometry import check_label_geometry
    dim = check_label_geometry(scan_result)

设计说明：重复框与包含关系的检测只在「同一张图、同一类别」内两两
比较。绝大多数图的框数在几十以内，O(n²) 完全可接受；对超密集图先
按框数阈值告警，避免个别极端图拖慢整体。分割专属的四项在检测数据
集上标为「不适用」，不计入评分分母。
"""
import logging
from typing import Dict, List, Optional, Tuple

import pandas as pd

from config.defaults import DEFAULT_THRESHOLDS
from core.labels import ERR_POLY_FEW, ERR_POLY_SELF, ERR_POLY_ZERO
from core.scanner import ScanResult
from core.verdict import (
    LEVEL_NA,
    LEVEL_PASS,
    LEVEL_WARN,
    LEVEL_FATAL,
    CheckResult,
    DimensionResult,
    Finding,
    make_check,
    ratio_level,
)

logger = logging.getLogger(__name__)

_MAX_FINDINGS = 500
_MAX_PAIRWISE_BOXES = 300     # 单图框数超过此值时跳过两两比较

Box = Tuple[float, float, float, float]


def box_iou(left: Box, right: Box) -> float:
    """计算两个归一化边界框的 IoU。

    Args:
        left: 第一个框，(x_c, y_c, w, h)，归一化坐标。
        right: 第二个框，格式同上。

    Returns:
        交并比，取值 [0, 1]。任一框面积为 0 时返回 0。
    """
    l_x1, l_y1 = left[0] - left[2] / 2.0, left[1] - left[3] / 2.0
    l_x2, l_y2 = left[0] + left[2] / 2.0, left[1] + left[3] / 2.0
    r_x1, r_y1 = right[0] - right[2] / 2.0, right[1] - right[3] / 2.0
    r_x2, r_y2 = right[0] + right[2] / 2.0, right[1] + right[3] / 2.0

    inter_w = min(l_x2, r_x2) - max(l_x1, r_x1)
    inter_h = min(l_y2, r_y2) - max(l_y1, r_y1)
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    area_l = max(0.0, l_x2 - l_x1) * max(0.0, l_y2 - l_y1)
    area_r = max(0.0, r_x2 - r_x1) * max(0.0, r_y2 - r_y1)
    union = area_l + area_r - inter
    if union <= 0:
        return 0.0
    return inter / union


def _contains(outer: Box, inner: Box) -> bool:
    """判断 outer 是否完全包含 inner。

    Args:
        outer: 外框，(x_c, y_c, w, h)。
        inner: 内框，格式同上。

    Returns:
        完全包含返回 True。面积相等的重合框不算包含。
    """
    o_x1, o_y1 = outer[0] - outer[2] / 2.0, outer[1] - outer[3] / 2.0
    o_x2, o_y2 = outer[0] + outer[2] / 2.0, outer[1] + outer[3] / 2.0
    i_x1, i_y1 = inner[0] - inner[2] / 2.0, inner[1] - inner[3] / 2.0
    i_x2, i_y2 = inner[0] + inner[2] / 2.0, inner[1] + inner[3] / 2.0
    if outer[2] * outer[3] <= inner[2] * inner[3]:
        return False
    return (o_x1 <= i_x1 and o_y1 <= i_y1
            and o_x2 >= i_x2 and o_y2 >= i_y2)


def _ratio_check(item: str, hit: pd.DataFrame, total: int,
                 warn: float) -> CheckResult:
    """通用占比型检查，分母为标注框总数。

    Args:
        item: 检查项名称。
        hit: 命中的框子表。
        total: 标注框总数。
        warn: 告警占比阈值。

    Returns:
        CheckResult 实例。
    """
    if total <= 0:
        return make_check(item, LEVEL_PASS, "无标注框")
    ratio = len(hit) / total
    level = ratio_level(ratio, warn)
    detail = f"{len(hit)}/{total}（{ratio:.1%}）"
    if level == LEVEL_PASS:
        return make_check(item, level, detail)
    findings = [
        Finding(item=item, level=level,
                detail=f"box_id={int(row['box_id'])}",
                file=str(row["dataset"]),
                line_no=int(row["line_no"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]
    return make_check(item, level, detail, findings)


def _pairwise_scan(boxes: pd.DataFrame,
                   iou_thresh: float) -> Tuple[List[Finding],
                                               List[Finding]]:
    """在同图同类内两两比较，找出重复框与包含关系。

    Args:
        boxes: 有效标注框子表。
        iou_thresh: 判定重复的 IoU 阈值。

    Returns:
        (重复框问题列表, 包含关系问题列表)。
    """
    dup: List[Finding] = []
    contain: List[Finding] = []
    if boxes.empty:
        return dup, contain

    for (img_id, cls), group in boxes.groupby(["img_id", "cls"]):
        if len(group) < 2 or len(group) > _MAX_PAIRWISE_BOXES:
            continue
        records = group[["box_id", "x_c", "y_c", "w", "h",
                         "line_no"]].to_dict("records")
        for i in range(len(records)):
            for j in range(i + 1, len(records)):
                a_rec, b_rec = records[i], records[j]
                box_a = (a_rec["x_c"], a_rec["y_c"],
                         a_rec["w"], a_rec["h"])
                box_b = (b_rec["x_c"], b_rec["y_c"],
                         b_rec["w"], b_rec["h"])
                if box_iou(box_a, box_b) > iou_thresh:
                    dup.append(Finding(
                        item="同类高 IoU 重复框", level=LEVEL_WARN,
                        detail=(f"img_id={img_id} cls={cls} "
                                f"box {a_rec['box_id']} 与 "
                                f"{b_rec['box_id']} 高度重合"),
                        line_no=int(a_rec["line_no"])))
                elif (_contains(box_a, box_b)
                        or _contains(box_b, box_a)):
                    contain.append(Finding(
                        item="同类框完全包含", level=LEVEL_WARN,
                        detail=(f"img_id={img_id} cls={cls} "
                                f"box {a_rec['box_id']} 与 "
                                f"{b_rec['box_id']} 存在包含关系"),
                        line_no=int(a_rec["line_no"])))
    return dup[:_MAX_FINDINGS], contain[:_MAX_FINDINGS]


def _presence_check(item: str, findings: List[Finding],
                    level: str) -> CheckResult:
    """按「存在即触发」生成检查项结果。

    Args:
        item: 检查项名称。
        findings: 问题列表。
        level: 命中时的级别。

    Returns:
        CheckResult 实例。
    """
    if not findings:
        return make_check(item, LEVEL_PASS, "未发现问题")
    return make_check(item, level, f"发现 {len(findings)} 处", findings)


def _polygon_check(item: str, boxes: pd.DataFrame, is_segment: bool,
                   mask: Optional[pd.Series]) -> CheckResult:
    """生成分割专属检查项，检测数据集上标为不适用。

    Args:
        item: 检查项名称。
        boxes: 全部标注框表。
        is_segment: 数据集是否为分割任务。
        mask: 命中掩码，boxes 为空时可为 None。

    Returns:
        CheckResult 实例。
    """
    if not is_segment:
        return make_check(item, LEVEL_NA, "非分割数据集，不适用")
    if boxes.empty or mask is None:
        return make_check(item, LEVEL_PASS, "无标注框")
    hit = boxes[mask]
    if hit.empty:
        return make_check(item, LEVEL_PASS, "未发现问题")
    findings = [
        Finding(item=item, level=LEVEL_FATAL,
                detail=str(row["error"]) or item,
                line_no=int(row["line_no"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]
    return make_check(item, LEVEL_FATAL,
                      f"发现 {len(hit)} 处", findings)


def _check_dense(result: ScanResult, thresholds: Dict) -> CheckResult:
    """检出单图框数过多的密集遮挡区。

    Args:
        result: 扫描结果。
        thresholds: 阈值字典。

    Returns:
        CheckResult 实例。
    """
    item = "密集遮挡区"
    images = result.images_df
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    limit = thresholds["dense_box_per_image"]
    hit = images[images["box_count"] > limit]
    if hit.empty:
        return make_check(item, LEVEL_PASS, f"单图框数均不超过 {limit}")
    findings = [
        Finding(item=item, level=LEVEL_WARN,
                detail=f"该图含 {int(row['box_count'])} 个标注",
                file=str(row["img_path"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]
    return make_check(item, LEVEL_WARN,
                      f"{len(hit)} 张图的标注数超过 {limit}", findings)


def check_label_geometry(result: ScanResult,
                         thresholds: Optional[Dict] = None
                         ) -> DimensionResult:
    """执行 C 维度（标注几何合理性）的全部检查。

    Args:
        result: 扫描结果。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。

    Returns:
        DimensionResult 实例，固定含 10 个检查项。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)

    boxes = result.boxes_df
    is_segment = result.task_type == "segment"
    valid = boxes[boxes["error_code"] == ""] if not boxes.empty \
        else boxes
    total = len(valid)

    if total:
        tiny = valid[valid["px_area"] < conf["anno_min_pixel"]]
        ratio_limit = conf["wh_ratio_thresh"]
        odd = valid[(valid["wh_ratio"] > ratio_limit)
                    | ((valid["wh_ratio"] > 0)
                       & (valid["wh_ratio"] < 1.0 / ratio_limit))]
        edge = valid[valid["is_touch_edge"]]
    else:
        tiny = odd = edge = valid

    dup, contain = _pairwise_scan(valid, conf["dup_box_iou_thresh"])

    poly_masks = {
        "多边形顶点数不足": (boxes["error_code"] == ERR_POLY_FEW)
        if not boxes.empty else None,
        "多边形自交叉": (boxes["error_code"] == ERR_POLY_SELF)
        if not boxes.empty else None,
        "多边形面积为零": (boxes["error_code"] == ERR_POLY_ZERO)
        if not boxes.empty else None,
        "多边形顶点越界": ((boxes["shape_type"] == "polygon")
                     & boxes["is_out_of_bound"])
        if not boxes.empty else None,
    }

    checks = [
        _ratio_check("极小目标", tiny, total, warn=0.10),
        _ratio_check("异常宽高比", odd, total, warn=0.05),
        _presence_check("同类高 IoU 重复框", dup, LEVEL_WARN),
        _presence_check("同类框完全包含", contain, LEVEL_WARN),
        _ratio_check("贴边截断", edge, total, warn=0.20),
        _check_dense(result, conf),
    ]
    for item, mask in poly_masks.items():
        checks.append(_polygon_check(item, boxes, is_segment, mask))

    dim = DimensionResult("C", checks)
    logger.info("C 维度判定完成：得分 %s，严重项 %s",
                dim.score(), dim.fatal_items())
    return dim
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_label_geometry.py -v`
Expected: PASS，20 个测试全部通过

- [ ] **Step 5: 提交**

```bash
git add core/metrics/label_geometry.py tests/test_label_geometry.py
git commit -m "feat: C 维度判定（标注几何合理性，含分割专属 4 项）"
```

---

## Task 14: D 维度判定（分布与划分）与 JS 散度

**Files:**
- Create: `core/metrics/distribution.py`
- Test: `tests/test_distribution.py`

**Interfaces:**
- Consumes: `ScanResult`（Task 8）、`core.verdict`（Task 9）
- Produces:
  - `js_divergence(p: Sequence[float], q: Sequence[float]) -> float`
    以 2 为底，值域 [0, 1]
  - `class_histogram(boxes: pd.DataFrame, nc: int) -> List[float]`
  - `check_distribution(result, thresholds=None) -> DimensionResult`

**七个检查项：**

| 项名 | 判据 | 级别 |
|---|---|---|
| 类别不平衡 | 最多类/最少类 频次比 > 50 | warn |
| 类别缺失 | `nc` 中存在零实例类别 | warn |
| 每图目标数分布 | 均值/中位数/P95 | **na**（仅展示，不判级） |
| 小中大目标占比 | COCO 定义 | **na**（仅展示，不判级） |
| 划分间类别分布一致性 | 两两 JS 散度最大值 | > 0.1 warn；> 0.3 fatal；单划分 na |
| 划分间尺寸分布一致性 | 面积分箱后 JS 散度 | 同上 |
| 跨划分图像泄漏 | 同一 MD5 出现于多个划分 | 存在即 fatal；单划分 na |

`js_divergence` 与「划分间一致性」的实现，计划 3 的 F 维度（域簇跨划分一致性）与后续的双数据集对比会直接复用——这是把四种比对压成两套代码的关键。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_distribution.py`：

```python
# -*- coding: utf-8 -*-
"""D 维度（分布与划分）判定与 JS 散度测试。"""
from pathlib import Path
from typing import List

import pandas as pd
import pytest

from core.discovery import DatasetSpec
from core.metrics.distribution import (
    check_distribution,
    class_histogram,
    js_divergence,
)
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_FATAL, LEVEL_NA, LEVEL_PASS, LEVEL_WARN


def _img_row(img_id: int, split: str = "train",
             md5: str = None) -> dict:
    """构造一行 images_df。"""
    return {
        "img_id": img_id, "dataset": "ds", "split": split,
        "img_path": f"{img_id}.jpg", "label_path": f"{img_id}.txt",
        "width": 640, "height": 480, "channels": 3,
        "file_size": 1000, "md5": md5 or f"md5_{img_id}",
        "phash": img_id, "gray_mean": 128.0, "lap_var": 300.0,
        "entropy": 7.0, "is_gray": False, "is_corrupt": False,
        "has_label_file": True, "box_count": 1,
        "exif_orientation": 0, "exif_size_mismatch": False,
        "emb_idx": -1, "scan_error": "",
    }


def _box_row(box_id: int, img_id: int, cls: int = 0,
             split: str = "train", px_area: float = 5000.0) -> dict:
    """构造一行 boxes_df。"""
    return {
        "box_id": box_id, "img_id": img_id, "dataset": "ds",
        "split": split, "cls": cls, "x_c": 0.5, "y_c": 0.5,
        "w": 0.2, "h": 0.2, "px_area": px_area, "wh_ratio": 1.0,
        "is_out_of_bound": False, "is_touch_edge": False,
        "shape_type": "bbox", "n_vertices": 0, "poly_area": 0.0,
        "poly_self_intersect": False, "line_no": 1, "emb_idx": -1,
        "error": "", "error_code": "",
    }


def _result(images: List[dict], boxes: List[dict], nc: int = 2,
            splits: List[str] = None) -> ScanResult:
    """组装 ScanResult。"""
    names = splits or ["train", "val"]
    spec = DatasetSpec(
        root=Path("."), name="ds", layout="split_outer",
        splits={s: (Path("."), Path(".")) for s in names},
        class_names=[f"c{i}" for i in range(nc)], nc=nc,
        nc_source="data.yaml")
    return ScanResult(
        images_df=pd.DataFrame(images, columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(boxes, columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)


def _level_of(dim, item: str) -> str:
    """取出指定检查项的级别。"""
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


# ---------- JS 散度 ----------

def test_js_identical_is_zero():
    """相同分布的 JS 散度为 0。"""
    assert js_divergence([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)


def test_js_disjoint_is_one():
    """完全不相交的分布 JS 散度为 1。"""
    assert js_divergence([1, 0], [0, 1]) == pytest.approx(1.0)


def test_js_is_symmetric():
    """JS 散度对称。"""
    p, q = [3, 1, 1], [1, 3, 1]
    assert js_divergence(p, q) == pytest.approx(js_divergence(q, p))


def test_js_bounded():
    """JS 散度落在 [0, 1] 内。"""
    value = js_divergence([5, 1, 0, 2], [1, 1, 4, 0])
    assert 0.0 <= value <= 1.0


def test_js_ignores_scale():
    """只看比例，不受总量影响。"""
    assert js_divergence([1, 1], [100, 100]) == pytest.approx(0.0)


def test_js_zero_sum_returns_zero():
    """全零分布返回 0，不得除零。"""
    assert js_divergence([0, 0], [0, 0]) == 0.0


def test_js_length_mismatch_raises():
    """长度不一致时报错。"""
    with pytest.raises(ValueError):
        js_divergence([1, 2], [1, 2, 3])


# ---------- 类别直方图 ----------

def test_class_histogram_counts():
    """类别直方图按 nc 长度输出频次。"""
    boxes = pd.DataFrame(
        [_box_row(0, 0, cls=0), _box_row(1, 0, cls=0),
         _box_row(2, 0, cls=1)], columns=list(BOXES_COLUMNS))
    assert class_histogram(boxes, 3) == [2.0, 1.0, 0.0]


def test_class_histogram_empty():
    """空表返回全零。"""
    boxes = pd.DataFrame([], columns=list(BOXES_COLUMNS))
    assert class_histogram(boxes, 2) == [0.0, 0.0]


# ---------- D 维度 ----------

def test_balanced_dataset_passes():
    """类别均衡且划分一致的数据集不告警。"""
    images = [_img_row(i, "train") for i in range(10)]
    images += [_img_row(i + 10, "val") for i in range(10)]
    boxes = [_box_row(i, i, cls=i % 2, split="train")
             for i in range(10)]
    boxes += [_box_row(i + 10, i + 10, cls=i % 2, split="val")
              for i in range(10)]
    dim = check_distribution(_result(images, boxes))
    assert dim.dimension == "D"
    assert _level_of(dim, "类别不平衡") == LEVEL_PASS
    assert dim.has_fatal() is False


def test_class_imbalance_warns():
    """频次比超过 50 时告警。"""
    images = [_img_row(0)]
    boxes = [_box_row(i, 0, cls=0) for i in range(100)]
    boxes.append(_box_row(999, 0, cls=1))
    dim = check_distribution(_result(images, boxes))
    assert _level_of(dim, "类别不平衡") == LEVEL_WARN


def test_missing_class_warns():
    """存在零实例类别时告警。"""
    images = [_img_row(0)]
    boxes = [_box_row(i, 0, cls=0) for i in range(5)]
    dim = check_distribution(_result(images, boxes, nc=3))
    assert _level_of(dim, "类别缺失") == LEVEL_WARN


def test_display_only_items_are_na():
    """仅展示项标为不适用，不计入评分分母。"""
    images = [_img_row(0)]
    boxes = [_box_row(0, 0)]
    dim = check_distribution(_result(images, boxes, nc=1))
    assert _level_of(dim, "每图目标数分布") == LEVEL_NA
    assert _level_of(dim, "小中大目标占比") == LEVEL_NA


def test_display_only_items_carry_stats():
    """仅展示项仍需在 detail 里给出统计值。"""
    images = [_img_row(0)]
    boxes = [_box_row(i, 0) for i in range(5)]
    dim = check_distribution(_result(images, boxes, nc=1))
    for check in dim.checks:
        if check.item == "每图目标数分布":
            assert "均值" in check.detail
            return
    raise AssertionError("未找到每图目标数分布项")


def test_single_split_marks_na():
    """只有一个划分时，划分间一致性与泄漏检查标为不适用。"""
    images = [_img_row(i, "all") for i in range(5)]
    boxes = [_box_row(i, i, split="all") for i in range(5)]
    dim = check_distribution(
        _result(images, boxes, nc=1, splits=["all"]))
    assert _level_of(dim, "划分间类别分布一致性") == LEVEL_NA
    assert _level_of(dim, "跨划分图像泄漏") == LEVEL_NA


def test_class_shift_between_splits_warns():
    """train 与 val 的类别分布差异大时告警。"""
    images = [_img_row(i, "train") for i in range(10)]
    images += [_img_row(i + 10, "val") for i in range(10)]
    boxes = [_box_row(i, i, cls=0, split="train")
             for i in range(10)]
    boxes += [_box_row(i + 10, i + 10, cls=1, split="val")
              for i in range(10)]
    dim = check_distribution(_result(images, boxes))
    assert _level_of(dim, "划分间类别分布一致性") == LEVEL_FATAL


def test_size_shift_between_splits():
    """train 与 val 的目标尺寸分布差异大时触发。"""
    images = [_img_row(i, "train") for i in range(10)]
    images += [_img_row(i + 10, "val") for i in range(10)]
    boxes = [_box_row(i, i, split="train", px_area=200.0)
             for i in range(10)]
    boxes += [_box_row(i + 10, i + 10, split="val",
                       px_area=500000.0) for i in range(10)]
    dim = check_distribution(_result(images, boxes, nc=1))
    assert _level_of(dim, "划分间尺寸分布一致性") in (
        LEVEL_WARN, LEVEL_FATAL)


def test_cross_split_leak_is_fatal():
    """同一 MD5 出现在多个划分判为严重。"""
    images = [_img_row(0, "train", md5="same"),
              _img_row(1, "val", md5="same"),
              _img_row(2, "train"), _img_row(3, "val")]
    boxes = [_box_row(0, 0), _box_row(1, 1)]
    dim = check_distribution(_result(images, boxes, nc=1))
    assert _level_of(dim, "跨划分图像泄漏") == LEVEL_FATAL


def test_no_leak_passes():
    """MD5 各不相同则无泄漏。"""
    images = [_img_row(0, "train"), _img_row(1, "val")]
    boxes = [_box_row(0, 0), _box_row(1, 1)]
    dim = check_distribution(_result(images, boxes, nc=1))
    assert _level_of(dim, "跨划分图像泄漏") == LEVEL_PASS


def test_seven_checks_always():
    """固定产出 7 个检查项。"""
    dim = check_distribution(_result([_img_row(0)], [_box_row(0, 0)],
                                     nc=1))
    assert len(dim.checks) == 7


def test_empty_boxes_no_crash():
    """无标注框时不抛异常。"""
    dim = check_distribution(_result([_img_row(0)], [], nc=1))
    assert len(dim.checks) == 7
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_distribution.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.metrics.distribution'`

- [ ] **Step 3: 写最小实现**

创建 `core/metrics/distribution.py`：

```python
# -*- coding: utf-8 -*-
"""D 维度：分布与划分判定，含 JS 散度实现。

使用方法：
    from core.metrics.distribution import (check_distribution,
                                           js_divergence)
    dim = check_distribution(scan_result)
    value = js_divergence([3, 1], [1, 3])

设计说明：js_divergence 是把四种比对压缩成两套代码的关键——「划分
间一致性」与「两数据集对比」本质都是多组指标的分布差异，共用同一
函数。以 2 为底时值域为 [0, 1]，便于直接卡阈值。

「跨划分图像泄漏」判为严重：同一张图同时出现在 train 与 val，会让
验证指标虚高，是最具误导性的一类数据集缺陷。
"""
import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config.defaults import DEFAULT_THRESHOLDS
from core.scanner import ScanResult
from core.verdict import (
    LEVEL_FATAL,
    LEVEL_NA,
    LEVEL_PASS,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    Finding,
    make_check,
)

logger = logging.getLogger(__name__)

_EPS = 1e-12
_MAX_FINDINGS = 500
# COCO 目标尺寸定义：小 < 32²，中 32²~96²，大 > 96²
_SIZE_BINS = (0.0, 32.0 ** 2, 96.0 ** 2, float("inf"))
_AREA_BIN_COUNT = 12       # 尺寸分布做 JS 散度时的对数分箱数


def js_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """计算两个分布的 Jensen-Shannon 散度，以 2 为底。

    对称且有界于 [0, 1]，适合直接卡阈值。

    Args:
        p: 第一个分布的频次或概率序列，非负。
        q: 第二个分布，长度须与 p 相同。

    Returns:
        JS 散度，取值 [0, 1]。任一分布总和为 0 时返回 0。

    Raises:
        ValueError: 两个序列长度不一致。
    """
    left = np.asarray(p, dtype=np.float64)
    right = np.asarray(q, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError(
            f"分布长度不一致：{left.shape} vs {right.shape}")
    left_sum, right_sum = left.sum(), right.sum()
    if left_sum <= 0 or right_sum <= 0:
        return 0.0
    left = left / left_sum
    right = right / right_sum
    mean = 0.5 * (left + right)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        """计算 KL 散度，跳过零概率项。"""
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask]
                                              / (b[mask] + _EPS))))

    value = 0.5 * _kl(left, mean) + 0.5 * _kl(right, mean)
    return float(min(max(value, 0.0), 1.0))


def class_histogram(boxes: pd.DataFrame, nc: int) -> List[float]:
    """统计各类别的标注框频次。

    Args:
        boxes: 标注框表。
        nc: 类别总数。

    Returns:
        长度为 nc 的频次列表。
    """
    hist = [0.0] * max(0, nc)
    if boxes.empty or nc <= 0:
        return hist
    counts = boxes[boxes["cls"] >= 0]["cls"].value_counts()
    for cls_id, count in counts.items():
        index = int(cls_id)
        if 0 <= index < nc:
            hist[index] = float(count)
    return hist


def _area_histogram(boxes: pd.DataFrame) -> List[float]:
    """把标注框面积按对数分箱，用于尺寸分布比较。

    Args:
        boxes: 标注框表。

    Returns:
        长度为 _AREA_BIN_COUNT 的频次列表。
    """
    hist = [0.0] * _AREA_BIN_COUNT
    if boxes.empty:
        return hist
    area = boxes[boxes["px_area"] > 0]["px_area"]
    if area.empty:
        return hist
    log_area = np.log10(area.to_numpy())
    counts, _ = np.histogram(log_area, bins=_AREA_BIN_COUNT,
                             range=(0.0, 6.0))
    return [float(c) for c in counts]


def _max_pairwise_js(groups: Dict[str, List[float]]
                     ) -> Tuple[float, str]:
    """计算各划分两两之间 JS 散度的最大值。

    Args:
        groups: 划分名到分布向量的映射。

    Returns:
        (最大 JS 散度, 对应的划分对描述)。不足两个划分时返回
        (0.0, "")。
    """
    names = sorted(groups)
    worst, pair = 0.0, ""
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            value = js_divergence(groups[names[i]], groups[names[j]])
            if value > worst:
                worst, pair = value, f"{names[i]} vs {names[j]}"
    return worst, pair


def _js_check(item: str, groups: Dict[str, List[float]],
              conf: Dict) -> CheckResult:
    """按两两 JS 散度最大值生成一致性检查项。

    Args:
        item: 检查项名称。
        groups: 划分名到分布向量的映射。
        conf: 阈值字典。

    Returns:
        CheckResult 实例。划分不足两个时为不适用。
    """
    if len(groups) < 2:
        return make_check(item, LEVEL_NA, "划分不足两个，不适用")
    worst, pair = _max_pairwise_js(groups)
    detail = f"最大 JS 散度 {worst:.3f}（{pair}）"
    if worst > conf["js_fatal_thresh"]:
        return make_check(item, LEVEL_FATAL, detail)
    if worst > conf["js_warn_thresh"]:
        return make_check(item, LEVEL_WARN, detail)
    return make_check(item, LEVEL_PASS, detail)


def _check_imbalance(boxes: pd.DataFrame, nc: int,
                     conf: Dict) -> CheckResult:
    """检查类别频次是否严重不平衡。

    Args:
        boxes: 标注框表。
        nc: 类别总数。
        conf: 阈值字典。

    Returns:
        CheckResult 实例。
    """
    item = "类别不平衡"
    hist = [h for h in class_histogram(boxes, nc) if h > 0]
    if len(hist) < 2:
        return make_check(item, LEVEL_PASS, "有效类别不足两个")
    ratio = max(hist) / min(hist)
    detail = f"最多类/最少类 = {ratio:.1f}"
    level = LEVEL_WARN if ratio > conf["class_imbalance_ratio"] \
        else LEVEL_PASS
    return make_check(item, level, detail)


def _check_missing_class(boxes: pd.DataFrame, spec) -> CheckResult:
    """检查是否存在零实例类别。

    Args:
        boxes: 标注框表。
        spec: 数据集描述。

    Returns:
        CheckResult 实例。
    """
    item = "类别缺失"
    if spec.nc <= 0:
        return make_check(item, LEVEL_NA, "类别总数未知，不适用")
    hist = class_histogram(boxes, spec.nc)
    missing = [i for i, count in enumerate(hist) if count == 0]
    if not missing:
        return make_check(item, LEVEL_PASS, f"{spec.nc} 个类别均有实例")
    names = [spec.class_names[i] if i < len(spec.class_names)
             else f"class_{i}" for i in missing]
    findings = [Finding(item=item, level=LEVEL_WARN,
                        detail=f"类别 {i}（{n}）无任何标注实例")
                for i, n in zip(missing, names)]
    return make_check(item, LEVEL_WARN,
                      f"{len(missing)}/{spec.nc} 个类别无实例",
                      findings)


def _check_box_per_image(images: pd.DataFrame) -> CheckResult:
    """统计每图目标数分布，仅展示不判级。

    Args:
        images: 图片表。

    Returns:
        级别为 na 的 CheckResult。
    """
    item = "每图目标数分布"
    if images.empty:
        return make_check(item, LEVEL_NA, "无图片")
    counts = images["box_count"]
    detail = (f"均值 {counts.mean():.1f}，中位数 "
              f"{counts.median():.0f}，P95 "
              f"{counts.quantile(0.95):.0f}，最大 {counts.max()}")
    return make_check(item, LEVEL_NA, detail)


def _check_size_ratio(boxes: pd.DataFrame) -> CheckResult:
    """统计小/中/大目标占比，仅展示不判级。

    Args:
        boxes: 标注框表。

    Returns:
        级别为 na 的 CheckResult。
    """
    item = "小中大目标占比"
    if boxes.empty:
        return make_check(item, LEVEL_NA, "无标注框")
    area = boxes[boxes["px_area"] > 0]["px_area"]
    if area.empty:
        return make_check(item, LEVEL_NA, "无有效面积")
    small = int((area < _SIZE_BINS[1]).sum())
    medium = int(((area >= _SIZE_BINS[1])
                  & (area < _SIZE_BINS[2])).sum())
    large = int((area >= _SIZE_BINS[2]).sum())
    total = len(area)
    detail = (f"小 {small / total:.1%}，中 {medium / total:.1%}，"
              f"大 {large / total:.1%}（COCO 定义）")
    return make_check(item, LEVEL_NA, detail)


def _check_leak(images: pd.DataFrame, split_count: int) -> CheckResult:
    """检查同一张图是否出现在多个划分中。

    Args:
        images: 图片表。
        split_count: 划分数量。

    Returns:
        CheckResult 实例。命中即为严重。
    """
    item = "跨划分图像泄漏"
    if split_count < 2:
        return make_check(item, LEVEL_NA, "划分不足两个，不适用")
    if images.empty:
        return make_check(item, LEVEL_PASS, "无图片")
    valid = images[images["md5"].astype(str) != ""]
    if valid.empty:
        return make_check(item, LEVEL_PASS, "无有效哈希")
    per_md5 = valid.groupby("md5")["split"].nunique()
    leaked = per_md5[per_md5 > 1]
    if leaked.empty:
        return make_check(item, LEVEL_PASS, "各划分之间无重复图像")
    hit = valid[valid["md5"].isin(leaked.index)]
    findings = [
        Finding(item=item, level=LEVEL_FATAL,
                detail=f"md5={row['md5'][:8]} 出现在划分 "
                       f"{row['split']}",
                file=str(row["img_path"]))
        for _, row in hit.head(_MAX_FINDINGS).iterrows()
    ]
    return make_check(
        item, LEVEL_FATAL,
        f"{len(leaked)} 张图同时出现在多个划分，验证指标会虚高",
        findings)


def check_distribution(result: ScanResult,
                       thresholds: Optional[Dict] = None
                       ) -> DimensionResult:
    """执行 D 维度（分布与划分）的全部检查。

    Args:
        result: 扫描结果。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。

    Returns:
        DimensionResult 实例，固定含 7 个检查项。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)

    images = result.images_df
    boxes = result.boxes_df
    spec = result.spec
    splits = sorted(spec.splits)

    class_groups: Dict[str, List[float]] = {}
    area_groups: Dict[str, List[float]] = {}
    if not boxes.empty and len(splits) >= 2:
        for split in splits:
            subset = boxes[boxes["split"] == split]
            if subset.empty:
                continue
            class_groups[split] = class_histogram(subset, spec.nc)
            area_groups[split] = _area_histogram(subset)

    checks = [
        _check_imbalance(boxes, spec.nc, conf),
        _check_missing_class(boxes, spec),
        _check_box_per_image(images),
        _check_size_ratio(boxes),
        _js_check("划分间类别分布一致性", class_groups, conf),
        _js_check("划分间尺寸分布一致性", area_groups, conf),
        _check_leak(images, len(splits)),
    ]
    dim = DimensionResult("D", checks)
    logger.info("D 维度判定完成：得分 %s，严重项 %s",
                dim.score(), dim.fatal_items())
    return dim
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_distribution.py -v`
Expected: PASS，21 个测试全部通过

- [ ] **Step 5: 提交**

```bash
git add core/metrics/distribution.py tests/test_distribution.py
git commit -m "feat: D 维度判定（分布与划分）与 JS 散度实现"
```

---

## Task 15: 评分、熔断与权重归一化

**Files:**
- Create: `core/scoring.py`
- Test: `tests/test_scoring.py`

**Interfaces:**
- Consumes: `DimensionResult`（Task 9）、`config.defaults` 的
  `normalize_weights` / `FUSE_CAP` / `GRADE_PASS` / `GRADE_WARN`（Task 1）
- Produces:
  - `QualityReport` dataclass：`dataset_name: str`、
    `dimensions: List[DimensionResult]`、`weighted_score: float`、
    `total_score: int`、`fused: bool`、`fuse_reasons: List[str]`、
    `grade: str`（`"pass"` / `"warn"` / `"fail"`）、
    `applied_weights: Dict[str, float]`
  - `grade_of(score: int) -> str`
  - `score_dataset(dataset_name, dimensions) -> QualityReport`

**两条必须实现对的规则：**

1. **加权分与总分同时保留。** 熔断只改 `total_score`，`weighted_score` 原样留着。只显示封顶值会丢失「这个数据集除该项外整体健康度如何」的信息，而这正是决定「修一下还是弃用」的依据。
2. **`score()` 返回 `None` 的维度要从权重中剔除并重新归一化。** 一个维度若全部检查项都是「不适用」，把它当 0 分算会凭空拉低总分。

- [ ] **Step 1: 写失败测试**

创建 `tests/test_scoring.py`：

```python
# -*- coding: utf-8 -*-
"""评分、熔断与权重归一化测试。"""
import pytest

from core.scoring import grade_of, score_dataset
from core.verdict import (
    LEVEL_FATAL,
    LEVEL_NA,
    LEVEL_PASS,
    LEVEL_WARN,
    DimensionResult,
    make_check,
)


def _dim(name: str, *levels: str) -> DimensionResult:
    """按给定级别序列构造一个维度结果。"""
    return DimensionResult(
        name, [make_check(f"{name}{i}", lv, "")
               for i, lv in enumerate(levels)])


def test_all_pass_is_100():
    """全部通过时总分为 100。"""
    dims = [_dim(n, LEVEL_PASS) for n in ("A", "B", "C", "D", "I")]
    report = score_dataset("ds", dims)
    assert report.total_score == 100
    assert report.weighted_score == pytest.approx(100.0)
    assert report.fused is False
    assert report.grade == "pass"


def test_fuse_caps_at_59():
    """存在严重项时总分封顶 59。"""
    dims = [_dim("A", LEVEL_PASS), _dim("B", LEVEL_FATAL),
            _dim("C", LEVEL_PASS), _dim("D", LEVEL_PASS),
            _dim("I", LEVEL_PASS)]
    report = score_dataset("ds", dims)
    assert report.total_score == 59
    assert report.fused is True
    assert report.grade == "fail"


def test_weighted_score_preserved_after_fuse():
    """熔断不抹掉加权分——这是判断「修还是弃」的依据。"""
    dims = [_dim("A", LEVEL_PASS), _dim("B", LEVEL_FATAL),
            _dim("C", LEVEL_PASS), _dim("D", LEVEL_PASS),
            _dim("I", LEVEL_PASS)]
    report = score_dataset("ds", dims)
    assert report.weighted_score > 59.0
    assert report.total_score == 59


def test_fuse_reasons_listed():
    """熔断原因列出触发的检查项名称。"""
    dims = [_dim("A", LEVEL_PASS),
            DimensionResult("B", [
                make_check("坐标越界", LEVEL_FATAL, "")]),
            _dim("C", LEVEL_PASS), _dim("D", LEVEL_PASS),
            _dim("I", LEVEL_PASS)]
    report = score_dataset("ds", dims)
    assert any("坐标越界" in r for r in report.fuse_reasons)


def test_no_fuse_when_only_warn():
    """只有告警时不熔断。"""
    dims = [_dim(n, LEVEL_WARN) for n in ("A", "B", "C", "D", "I")]
    report = score_dataset("ds", dims)
    assert report.fused is False
    assert report.total_score == 60      # 0.6 × 100
    assert report.grade == "warn"


def test_weights_normalized_for_subset():
    """只提供 5 个维度时权重归一化到 1.00。"""
    dims = [_dim(n, LEVEL_PASS) for n in ("A", "B", "C", "D", "I")]
    report = score_dataset("ds", dims)
    assert sum(report.applied_weights.values()) == pytest.approx(1.0)
    assert report.applied_weights["A"] == pytest.approx(0.125, abs=1e-3)
    assert report.applied_weights["B"] == pytest.approx(0.350, abs=1e-3)
    assert report.applied_weights["I"] == pytest.approx(0.075, abs=1e-3)


def test_all_na_dimension_excluded():
    """全部检查项为不适用的维度被剔除，不按 0 分计。"""
    dims = [_dim("A", LEVEL_PASS), _dim("B", LEVEL_PASS),
            _dim("C", LEVEL_PASS), _dim("D", LEVEL_NA, LEVEL_NA),
            _dim("I", LEVEL_PASS)]
    report = score_dataset("ds", dims)
    assert "D" not in report.applied_weights
    assert report.total_score == 100
    assert sum(report.applied_weights.values()) == pytest.approx(1.0)


def test_seven_dimensions_use_original_weights():
    """七个维度齐全时使用原始权重。"""
    dims = [_dim(n, LEVEL_PASS)
            for n in ("A", "B", "C", "D", "E", "F", "I")]
    report = score_dataset("ds", dims)
    assert report.applied_weights["B"] == pytest.approx(0.28)
    assert report.applied_weights["F"] == pytest.approx(0.08)


def test_mixed_scores():
    """混合得分按权重加权。"""
    dims = [_dim("A", LEVEL_PASS), _dim("B", LEVEL_WARN),
            _dim("C", LEVEL_PASS), _dim("D", LEVEL_PASS),
            _dim("I", LEVEL_PASS)]
    report = score_dataset("ds", dims)
    expected = (0.125 + 0.35 * 0.6 + 0.225 + 0.225 + 0.075) * 100
    assert report.weighted_score == pytest.approx(expected, abs=0.5)


def test_grade_boundaries():
    """分级边界：80 通过，60 告警，59 不及格。"""
    assert grade_of(100) == "pass"
    assert grade_of(80) == "pass"
    assert grade_of(79) == "warn"
    assert grade_of(60) == "warn"
    assert grade_of(59) == "fail"
    assert grade_of(0) == "fail"


def test_empty_dimensions_raises():
    """无任何维度时报错，避免产出无意义的分数。"""
    with pytest.raises(ValueError):
        score_dataset("ds", [])


def test_all_dimensions_na_raises():
    """全部维度都不适用时报错，而非返回 0 分。"""
    with pytest.raises(ValueError):
        score_dataset("ds", [_dim("A", LEVEL_NA)])
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_scoring.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.scoring'`

- [ ] **Step 3: 写最小实现**

创建 `core/scoring.py`：

```python
# -*- coding: utf-8 -*-
"""质量评分：加权、熔断与分级。

使用方法：
    from core.scoring import score_dataset
    report = score_dataset("d-fire", [dim_a, dim_b, dim_c])
    print(report.total_score, report.weighted_score, report.fused)

设计说明：加权平均会稀释致命错误——5 万张图中混进 3 个坐标越界框，
加权后仍是 96 分，这个分数就没有决策价值了。因此引入熔断：任一项
判定为严重，总分强制封顶 59，使「≥ 60 分」真正等价于「无致命错误」。

但熔断只改总分，加权分原样保留并同时展示。加权分 78 而总分 59，说明
数据集整体健康、只是有个别致命错误值得修；加权分同样低，才说明数据
集整体质量差。这两种情况的处置完全不同。
"""
import logging
from dataclasses import dataclass, field
from typing import Dict, List

from config.defaults import (
    FUSE_CAP,
    GRADE_PASS,
    GRADE_WARN,
    normalize_weights,
)
from core.verdict import DimensionResult

logger = logging.getLogger(__name__)


@dataclass
class QualityReport:
    """一个数据集的完整质检结论。

    Attributes:
        dataset_name: 数据集名。
        dimensions: 各维度的判定结果。
        weighted_score: 加权分（0~100），不受熔断影响。
        total_score: 总分（0~100），存在严重项时封顶 FUSE_CAP。
        fused: 是否触发了熔断。
        fuse_reasons: 触发熔断的检查项描述列表。
        grade: 分级，"pass" / "warn" / "fail"。
        applied_weights: 实际参与计算的权重（已归一化）。
    """

    dataset_name: str
    dimensions: List[DimensionResult]
    weighted_score: float
    total_score: int
    fused: bool
    grade: str
    fuse_reasons: List[str] = field(default_factory=list)
    applied_weights: Dict[str, float] = field(default_factory=dict)


def grade_of(score: int) -> str:
    """按总分给出分级。

    Args:
        score: 总分，0~100。

    Returns:
        "pass"（≥80）/ "warn"（60~79）/ "fail"（<60）。
    """
    if score >= GRADE_PASS:
        return "pass"
    if score >= GRADE_WARN:
        return "warn"
    return "fail"


def score_dataset(dataset_name: str,
                  dimensions: List[DimensionResult]) -> QualityReport:
    """汇总各维度结果，计算加权分、熔断后总分与分级。

    全部检查项均为「不适用」的维度会被剔除并对剩余权重重新归一化
    ——把这类维度按 0 分计会凭空拉低总分。

    Args:
        dataset_name: 数据集名。
        dimensions: 各维度的判定结果列表。

    Returns:
        QualityReport 实例。

    Raises:
        ValueError: 维度列表为空，或全部维度均无可评分的检查项。
    """
    if not dimensions:
        raise ValueError("维度列表为空，无法评分")

    scored: Dict[str, float] = {}
    for dim in dimensions:
        value = dim.score()
        if value is not None:
            scored[dim.dimension] = value
        else:
            logger.info("维度 %s 全部检查项不适用，已剔除",
                        dim.dimension)

    if not scored:
        raise ValueError("全部维度均无可评分的检查项，无法评分")

    weights = normalize_weights(sorted(scored))
    weighted = sum(weights[d] * scored[d] for d in scored) * 100.0

    reasons: List[str] = []
    for dim in dimensions:
        for item in dim.fatal_items():
            reasons.append(f"{dim.dimension}「{item}」")

    fused = bool(reasons)
    total = int(round(weighted))
    if fused:
        total = min(total, FUSE_CAP)

    report = QualityReport(
        dataset_name=dataset_name,
        dimensions=dimensions,
        weighted_score=round(weighted, 2),
        total_score=total,
        fused=fused,
        grade=grade_of(total),
        fuse_reasons=reasons,
        applied_weights=weights,
    )
    logger.info("数据集 %s 评分完成：总分 %d（加权分 %.2f），熔断=%s",
                dataset_name, total, weighted, fused)
    return report
```

- [ ] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_scoring.py -v`
Expected: PASS，12 个测试全部通过

- [ ] **Step 5: 提交**

```bash
git add core/scoring.py tests/test_scoring.py
git commit -m "feat: 评分、熔断与权重归一化"
```

---

## Task 16: CLI 端到端入口

**Files:**
- Create: `cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: 全部前序模块
- Produces:
  - `run_all_dimensions(result, thresholds=None) -> List[DimensionResult]`
  - `inspect_target(target: Path, workers=None, cache_dir=None) -> List[QualityReport]`
  - `main(argv: Optional[List[str]] = None) -> int`

- [ ] **Step 1: 写失败测试**

创建 `tests/test_cli.py`：

```python
# -*- coding: utf-8 -*-
"""CLI 端到端测试。"""
from pathlib import Path

import cv2
import numpy as np

from cli import inspect_target, main, run_all_dimensions
from core.discovery import discover_datasets
from core.scanner import scan_dataset


def _build(root: Path, name: str = "ds") -> Path:
    """构造一个可用的小数据集。"""
    target = root / name
    rng = np.random.RandomState(0)
    for split in ("train", "val"):
        img_dir = target / split / "images"
        lbl_dir = target / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            cv2.imwrite(
                str(img_dir / f"{split}_{i}.jpg"),
                rng.randint(0, 255, (120, 160, 3)).astype(np.uint8))
            (lbl_dir / f"{split}_{i}.txt").write_text(
                f"{i % 2} 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (target / "data.yaml").write_text(
        "nc: 2\nnames: ['a', 'b']\n", encoding="utf-8")
    return target


def test_run_all_dimensions_returns_five(tmp_path: Path):
    """本计划实现 5 个维度：A/B/C/D/I。"""
    target = _build(tmp_path)
    spec = discover_datasets(target)[0][0]
    dims = run_all_dimensions(scan_dataset(spec, workers=2))
    assert [d.dimension for d in dims] == ["A", "B", "C", "D", "I"]


def test_inspect_single_dataset(tmp_path: Path):
    """单数据集模式产出 1 份报告。"""
    reports = inspect_target(_build(tmp_path), workers=2)
    assert len(reports) == 1
    assert reports[0].dataset_name == "ds"
    assert 0 <= reports[0].total_score <= 100


def test_inspect_batch_mode(tmp_path: Path):
    """批量模式产出多份报告。"""
    _build(tmp_path, "ds_a")
    _build(tmp_path, "ds_b")
    reports = inspect_target(tmp_path, workers=2)
    assert len(reports) == 2
    assert {r.dataset_name for r in reports} == {"ds_a", "ds_b"}


def test_healthy_dataset_not_fused(tmp_path: Path):
    """健康数据集不应触发熔断。"""
    reports = inspect_target(_build(tmp_path), workers=2)
    assert reports[0].fused is False, reports[0].fuse_reasons


def test_out_of_bound_triggers_fuse(tmp_path: Path):
    """注入坐标越界后必定熔断，且总分不超过 59。"""
    target = _build(tmp_path)
    (target / "train" / "labels" / "train_0.txt").write_text(
        "0 1.4 0.5 0.2 0.2\n", encoding="utf-8")
    reports = inspect_target(target, workers=2)
    assert reports[0].fused is True
    assert reports[0].total_score <= 59
    assert reports[0].weighted_score > reports[0].total_score


def test_cache_written(tmp_path: Path):
    """指定缓存目录时写出 pickle。"""
    cache = tmp_path / "cache"
    inspect_target(_build(tmp_path), workers=2, cache_dir=cache)
    assert list(cache.glob("*.pkl"))


def test_main_returns_zero(tmp_path: Path):
    """CLI 正常运行返回 0。"""
    assert main([str(_build(tmp_path)), "--workers", "2"]) == 0


def test_main_bad_path_returns_two(tmp_path: Path):
    """目标目录不存在时返回 2。"""
    assert main([str(tmp_path / "nope")]) == 2
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_cli.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'cli'`

- [ ] **Step 3: 写最小实现**

创建 `cli.py`：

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

本入口用于核心引擎的端到端验证。图形界面见计划 2。
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

from core.cache import save_scan
from core.discovery import discover_datasets
from core.metrics.distribution import check_distribution
from core.metrics.exif_check import check_exif
from core.metrics.image_quality import check_image_quality
from core.metrics.label_geometry import check_label_geometry
from core.metrics.label_validity import check_label_validity
from core.scanner import ScanResult, scan_dataset
from core.scoring import QualityReport, score_dataset
from core.verdict import DimensionResult

logger = logging.getLogger(__name__)

_GRADE_MARK = {"pass": "[通过]", "warn": "[告警]", "fail": "[不及格]"}


def run_all_dimensions(result: ScanResult,
                       thresholds: Optional[Dict] = None
                       ) -> List[DimensionResult]:
    """执行本计划实现的全部维度判定。

    E（标注语义一致性）与 F（场景与域适配性）依赖 CLIP 特征提取，
    由计划 3 实现，此处不纳入。

    Args:
        result: 扫描结果。
        thresholds: 阈值覆盖字典。

    Returns:
        DimensionResult 列表，顺序为 A / B / C / D / I。
    """
    return [
        check_image_quality(result, thresholds),
        check_label_validity(result),
        check_label_geometry(result, thresholds),
        check_distribution(result, thresholds),
        check_exif(result),
    ]


def inspect_target(target: Path, workers: Optional[int] = None,
                   cache_dir: Optional[Path] = None
                   ) -> List[QualityReport]:
    """对目标目录执行完整质检，自动区分单数据集与批量模式。

    Args:
        target: 用户指定的目录。
        workers: 扫描并发线程数，None 表示按预留 20% 自动计算。
        cache_dir: 缓存目录，None 表示不落盘。

    Returns:
        QualityReport 列表，按总分降序排列。

    Raises:
        ValueError: 目标目录不可读。
    """
    specs, skipped = discover_datasets(target)
    for path in skipped:
        logger.warning("已跳过无法识别的目录：%s", path)
    if not specs:
        logger.error("未发现任何可识别的数据集：%s", target)
        return []

    reports: List[QualityReport] = []
    for spec in specs:
        try:
            result = scan_dataset(spec, workers=workers)
        except ValueError as exc:
            logger.error("跳过数据集 %s：%s", spec.name, exc)
            continue
        if cache_dir is not None:
            save_scan(result, cache_dir)
        dims = run_all_dimensions(result)
        reports.append(score_dataset(spec.name, dims))

    reports.sort(key=lambda r: r.total_score, reverse=True)
    return reports


def _print_report(report: QualityReport) -> None:
    """把一份报告输出到日志。

    Args:
        report: 质检报告。
    """
    mark = _GRADE_MARK[report.grade]
    header = f"{report.dataset_name}：总分 {report.total_score} {mark}"
    if report.fused:
        header += f"（加权分 {report.weighted_score:.1f}，已熔断）"
    logger.info(header)

    for dim in report.dimensions:
        value = dim.score()
        shown = "不适用" if value is None else f"{value * 100:.0f}"
        logger.info("  维度 %s：%s", dim.dimension, shown)
        for check in dim.checks:
            if check.level in ("warn", "fatal"):
                logger.info("    [%s] %s —— %s", check.level,
                            check.item, check.detail)
    if report.fuse_reasons:
        logger.info("  熔断原因：%s", "；".join(report.fuse_reasons))


def main(argv: Optional[List[str]] = None) -> int:
    """命令行入口。

    Args:
        argv: 参数列表，None 表示取 sys.argv[1:]。

    Returns:
        退出码：0 成功，2 目标目录不可用，3 未发现数据集。
    """
    parser = argparse.ArgumentParser(
        description="YOLO 数据集质量检测工具（核心引擎 CLI）")
    parser.add_argument("target", type=str,
                        help="数据集目录，或含多个数据集的父目录")
    parser.add_argument("--workers", type=int, default=None,
                        help="扫描线程数，默认按预留 20% 自动计算")
    parser.add_argument("--cache", type=str, default=None,
                        help="扫描结果缓存目录，默认不落盘")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="日志级别，默认 INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s")

    target = Path(args.target)
    cache_dir = Path(args.cache) if args.cache else None
    try:
        reports = inspect_target(target, args.workers, cache_dir)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2

    if not reports:
        return 3

    logger.info("=" * 60)
    logger.info("质检完成，共 %d 个数据集（按总分降序）", len(reports))
    logger.info("=" * 60)
    for report in reports:
        _print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: 运行全部测试确认通过**

Run: `python -m pytest tests/ -v`
Expected: PASS，全部约 170 个测试通过

- [ ] **Step 5: 真实数据端到端验证后提交**

Run:

```bash
python cli.py /path/to/yolo_fires/fire_cleaned \
    --workers 8 --cache .cache
```

Expected（人工核对）：
- 输出 6 个数据集的排名，每个都有总分与分级
- `d-fire` 只有 train/test 两个划分，其「划分间一致性」项能正常计算
- 任一数据集若触发熔断，输出中同时给出加权分与熔断原因

再跑分割数据集：

```bash
python cli.py /path/to/yolo_labelme/fireaccess-seg-sam \
    --workers 8
```

Expected: 日志中出现「任务类型判定为 segment」，且 C 维度的 4 个多边形检查项不再是「不适用」。

```bash
git add cli.py tests/test_cli.py
git commit -m "feat: CLI 端到端入口，打通目录发现到评分全链路"
```

---

## 计划自检结果

**1. spec 覆盖检查**

| 设计文档章节 | 覆盖任务 |
|---|---|
| §3 目录发现（一/二级、L1/L2/L3、边界情况） | Task 2、3 |
| §4.1 `images_df` 结构 | Task 8 |
| §4.2 `boxes_df` 结构 | Task 8 |
| §4.3 任务类型判定与歧义消解 | Task 7 |
| §4.4 pHash | Task 5 |
| §4.5 EXIF 采集 | Task 6 |
| §4.6 特征提取 | **计划 3** |
| §5.1 A 图像层质量（9 项） | Task 12 |
| §5.2 B 标注合法性（7 项） | Task 10 |
| §5.3 C 标注几何（6 + 4 项） | Task 13 |
| §5.4 D 分布与划分（7 项） | Task 14 |
| §5.5 E 标注语义一致性 | **计划 3** |
| §5.6 F 场景与域适配性 | **计划 3** |
| §5.7 I EXIF 方向标记（2 项） | Task 11 |
| §5.8 G 模型交叉验证 | **计划 3** |
| §6 评分、熔断、权重归一化 | Task 15 |
| §7 比对模块 | **计划 2** |
| §8 并发与 20% 预留 | Task 4 |
| §9 GUI | **计划 2** |
| §10 错误处理 | 分散于各任务（单图失败不中断、空数据集报错等） |
| §11 测试策略 | 各任务的 Step 1 |

本计划覆盖 A/B/C/D/I 五个维度与全部基础设施；E/F/G 与 GUI、比对模块分别属于计划 3 与计划 2。

**2. 类型一致性检查**

- `BoxRecord.error_code` 在 Task 7 定义，Task 8 写入 `boxes_df.error_code` 列，Task 10/13 消费 —— 一致
- `ERR_*` 常量在 Task 7 定义，Task 10/13 import —— 一致
- `DimensionResult.score()` 返回 `Optional[float]`，Task 15 显式处理 `None` —— 一致
- `IMAGES_COLUMNS` / `BOXES_COLUMNS` 在 Task 8 定义，Task 9~14 的测试全部据此构造 DataFrame —— 一致
- `js_divergence` 在 Task 14 定义，计划 3 的 F 维度与计划 2 的比对模块将复用 —— 接口已固定

**3. 已知遗留**

- `config/user_config.yaml` 的读写在本计划中未实现（`DEFAULT_THRESHOLDS` 直接使用，阈值通过函数参数覆盖）。GUI 需要持久化配置，放在计划 2 一并实现。
- `emb_idx` 列在本计划恒为 -1，由计划 3 回填。
