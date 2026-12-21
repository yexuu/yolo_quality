# E/F 维度（CLIP 语义与场景域检测）实施计划（计划 3/3）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在核心引擎（计划 1）与图形界面（计划 2）基础上，接入 CLIP 特征提取阶段，实现 E（标注语义一致性）与 F（场景与域适配性）两个维度的判定，并新增特征空间可视化（PCA 散点图），使这两个此前标注 `implemented=False` 的维度真正可用。

**Architecture:** 新增独立的特征提取阶段 `core/embedder.py`（与扫描阶段并列，串行执行在其后），产出整图特征 `img_emb` 与标注框特征 `box_emb`（均为 CLIP ViT-B/32 的 512 维归一化向量），通过 `images_df`/`boxes_df` 已预留的 `emb_idx` 列建立行到特征向量的映射。E/F 判定层（`core/metrics/semantic_consistency.py`、`core/metrics/scene_domain.py`）是消费 `ScanResult.img_emb`/`box_emb` 的纯函数，与 A/B/C/D/I 维度同构，不感知 CLIP 是否真的跑过——`img_emb`/`box_emb` 为 `None` 时全部子项判「不适用」，复用评分层已有的不适用维度剔除与权重重归一化机制，不需要新的评分逻辑。

**关键设计决策（补充设计文档未覆盖的工程细节）：** 特征提取是否运行与「E/F 维度是否启用」解耦——`inspect_one` 新增显式的 `embed: bool = False` 参数，只有调用方明确传 `embed=True` 时才会触发 CLIP 推理。这样：(1) 现有全部测试与 CLI/库的默认调用保持零改动、零 torch 依赖、秒级执行；(2) GUI 因为 E/F 复选框默认勾选，`ui/app.py` 会在勾选包含 E 或 F 时自动传 `embed=True`，忠实还原设计文档「默认开启」的产品意图；(3) CLI 新增显式 `--embed` 参数，默认关闭——命令行常用于脚本/CI，不应在用户没有明确要求的情况下触发一次网络下载与重推理。三处默认值不同，但都是「按调用场景显式声明」而非「静默探测环境」，避免了「同一份测试代码在装了 torch 的机器上和没装的机器上跑出不同结果」这种环境依赖的不确定性。

**Tech Stack:** Python 3.9+、PyTorch（CPU 版）、open_clip_torch（CLIP ViT-B/32）、scikit-learn（KMeans/silhouette）、matplotlib（特征空间散点图，仅 GUI 用）、已有的 OpenCV/NumPy/pandas/PySide6/pytest

**Spec:** `docs/superpowers/specs/2026-08-07-yolo-quality-design.md`（第 5.5/5.6 节 E/F 维度规格、第 8.3b 节并发策略、第九节 GUI 规格）

## Global Constraints

以下为项目级约束，**每个任务的要求都隐含包含本节**（与计划 1/2 一致，此处只列与本计划直接相关的部分）：

- Python 3.9+，兼容 Linux / macOS
- 严格遵循 PEP8：缩进 4 空格，**单行不超过 80 字符**
- 变量/函数 `snake_case`，类名 `PascalCase`
- **所有函数必须有 type hints**，必要时使用 `typing`
- **每个函数必须有 Google 风格 docstring**，说明参数、返回值、异常
- **单个函数不超过 50 行**，职责单一
- **禁止裸 `except`**，必须显式捕获具体异常类型
- **禁止 `print`**，一律使用 `logging`
- 所有注释与文档使用**中文**，代码标识符使用英文
- **不得修改** `core/scanner.py` 的 `IMAGES_COLUMNS`/`BOXES_COLUMNS` 列名与既有列（只能新增 `ScanResult` 的字段，不新增表列——`emb_idx` 列已在计划 1 预留）
- **不得修改**已实现维度（A/B/C/D/I）的判定逻辑与阈值语义
- CLIP 相关代码**只允许出现在 `core/embedder.py`**——判定层（`semantic_consistency.py`/`scene_domain.py`）只依赖 numpy/pandas/scikit-learn，不 import torch，保证 E/F 的判定逻辑测试无需安装 torch、不联网、秒级跑完
- 维度权重固定值不变：`E=0.12, F=0.08`（已在计划 1 写入 `DIMENSION_WEIGHTS`，本计划不改动数值，只把 `DIMENSION_INFO["E"/"F"]["implemented"]` 由 `False` 改为 `True`）

## 文件结构

本计划创建或修改的文件及其职责：

| 文件 | 操作 | 职责 |
|---|---|---|
| `requirements.txt` | 修改 | 新增 `torch`、`open_clip_torch`、`scikit-learn`、`matplotlib` |
| `config/defaults.py` | 修改 | E/F 相关阈值、CLIP 架构常量、`DIMENSION_INFO` 翻转 `implemented=True` |
| `core/scanner.py` | 修改 | `ScanResult` 新增 `img_emb`/`box_emb` 两个可选字段 |
| `core/labels.py` | 修改 | 抽出 `bbox_pixel_rect` 辅助函数，供 `embedder.py` 复用 |
| `core/embedder.py` | 新建 | CLIP 特征提取阶段：设备检测、模型加载、批量编码、框裁剪、按类采样降级、`emb_idx` 回填 |
| `core/metrics/semantic_consistency.py` | 新建 | E 维度判定：类内语义分裂、跨类混淆、类内离群、同类尺寸双峰、单图内同类尺寸离群 |
| `core/metrics/scene_domain.py` | 新建 | F 维度判定：场景域聚类、域覆盖单一、域簇失衡、域簇跨划分一致性、可选参考集域差异 |
| `core/pipeline.py` | 修改 | 接入 E/F 到 `_DIMENSION_CHECKS`；`inspect_one` 新增 `embed` 参数与优雅降级 |
| `cli.py` | 修改 | 新增 `--dims`、`--embed` 参数 |
| `ui/worker.py` | 修改 | `run_scan` 新增 `embed` 参数并透传 |
| `ui/app.py` | 修改 | 按勾选维度自动推导 `embed`，装配特征空间可视化标签页 |
| `ui/config_tab.py` | 修改 | 算力区新增设备（CUDA/CPU）与采样上限的只读展示 |
| `ui/plots_tab.py` | 新建 | 页④ 特征空间：matplotlib 嵌入 PySide6，E/F 两张 PCA 散点图 |

---

## Task 1: 依赖、配置与数据结构扩展

**Files:**
- Modify: `requirements.txt`
- Modify: `config/defaults.py`
- Modify: `core/scanner.py`
- Test: `tests/test_defaults.py`
- Test: `tests/test_scanner.py`（若不存在则新建，仅新增一个用例）

**Interfaces:**
- Consumes: 无（首个任务）
- Produces:
  - `config.defaults.CLIP_MODEL_NAME: str`、`CLIP_PRETRAINED: str`、`CLIP_EMBED_DIM: int`
  - `config.defaults.CLIP_BATCH_SIZE_GPU: int`、`CLIP_BATCH_SIZE_CPU: int`
  - `config.defaults.CLIP_MIN_BOX_EDGE_PX: int`、`CLIP_BOX_CONTEXT_EXPAND: float`
  - `DEFAULT_THRESHOLDS` 新增键：`clip_sample_per_class`、`e_silhouette_thresh`、`e_cluster_cos_dist_thresh`、`e_cross_class_cos_sim_thresh`、`e_outlier_sigma`、`e_outlier_ratio_warn`、`e_size_bimodal_ratio_thresh`、`e_size_bimodal_ratio_warn`、`f_domain_k`、`f_domain_dominant_ratio_warn`、`f_domain_imbalance_ratio_warn`、`f_reference_dist_warn`
  - `DIMENSION_INFO["E"]["implemented"] == True`、`DIMENSION_INFO["F"]["implemented"] == True`
  - `core.scanner.ScanResult.img_emb: Optional[np.ndarray] = None`
  - `core.scanner.ScanResult.box_emb: Optional[np.ndarray] = None`

- [x] **Step 1: 写失败测试**

在 `tests/test_defaults.py` 追加（文件已存在，直接在文件末尾追加以下函数，不改动已有内容）：

```python
def test_dimension_info_e_f_implemented():
    """E/F 维度经计划 3 实现后必须标记为 implemented=True。"""
    assert DIMENSION_INFO["E"]["implemented"] is True
    assert DIMENSION_INFO["F"]["implemented"] is True


def test_clip_thresholds_present_and_valid():
    """CLIP 相关阈值键齐全且默认值通过校验规则。"""
    from config.defaults import DEFAULT_THRESHOLDS

    keys = [
        "clip_sample_per_class", "e_silhouette_thresh",
        "e_cluster_cos_dist_thresh", "e_cross_class_cos_sim_thresh",
        "e_outlier_sigma", "e_outlier_ratio_warn",
        "e_size_bimodal_ratio_thresh", "e_size_bimodal_ratio_warn",
        "f_domain_k", "f_domain_dominant_ratio_warn",
        "f_domain_imbalance_ratio_warn", "f_reference_dist_warn",
    ]
    for key in keys:
        assert key in DEFAULT_THRESHOLDS
        assert check_param_valid(key, DEFAULT_THRESHOLDS[key]) is True
```

若 `tests/test_scanner.py` 不存在，新建：

```python
# -*- coding: utf-8 -*-
"""扫描结果数据结构测试。"""
import numpy as np

from core.scanner import ScanResult


def test_scan_result_embeddings_default_none() -> None:
    """未跑特征提取阶段时 img_emb/box_emb 默认为 None。"""
    import pandas as pd

    from core.discovery import DatasetSpec
    from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS
    from pathlib import Path

    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={}, class_names=[], nc=0,
                       nc_source="inferred")
    result = ScanResult(
        images_df=pd.DataFrame(columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)
    assert result.img_emb is None
    assert result.box_emb is None


def test_scan_result_accepts_embeddings() -> None:
    """ScanResult 可携带已提取的特征矩阵。"""
    import pandas as pd

    from core.discovery import DatasetSpec
    from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS
    from pathlib import Path

    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={}, class_names=[], nc=0,
                       nc_source="inferred")
    img_emb = np.zeros((3, 512), dtype=np.float32)
    result = ScanResult(
        images_df=pd.DataFrame(columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec, img_emb=img_emb)
    assert result.img_emb.shape == (3, 512)
```

- [x] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_defaults.py tests/test_scanner.py -v`
Expected: FAIL —— `KeyError`/`AssertionError`（`DIMENSION_INFO["E"]["implemented"]` 仍为 `False`，`CLIP_MODEL_NAME` 不存在，`ScanResult` 无 `img_emb` 字段）

- [x] **Step 3: 安装新依赖**

追加到 `requirements.txt` 末尾：

```
torch>=2.0.0
open_clip_torch>=2.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
```

```bash
pip install -r requirements.txt
```

（torch 默认安装 CPU 版即可满足本计划全部测试；有 GPU 的生产环境按 PyTorch 官网指引换装 CUDA 版 wheel，不影响本计划任何接口。）

- [x] **Step 4: 实现 `config/defaults.py` 改动**

在 `DIMENSION_INFO` 中把 E、F 的 `"implemented"` 由 `False` 改为 `True`（`desc` 字段保持不变，已是准确描述）。

在文件靠近 `FATAL_MIN_COUNT` 的位置新增一组 CLIP 架构常量（这些是实现细节常量，不随用户配置改变，因此不放进 `DEFAULT_THRESHOLDS`）：

```python
# ========== CLIP 特征提取架构常量（不对用户开放配置） ==========
CLIP_MODEL_NAME: str = "ViT-B-32"
CLIP_PRETRAINED: str = "openai"
CLIP_EMBED_DIM: int = 512
CLIP_BATCH_SIZE_GPU: int = 256
CLIP_BATCH_SIZE_CPU: int = 32
CLIP_MIN_BOX_EDGE_PX: int = 8
CLIP_BOX_CONTEXT_EXPAND: float = 0.10
```

在 `DEFAULT_THRESHOLDS` 的 `# A 图像层` 分组之后新增一个分组：

```python
    # E/F 语义与场景域
    "clip_sample_per_class": 2000,
    "e_silhouette_thresh": 0.5,
    "e_cluster_cos_dist_thresh": 0.35,
    "e_cross_class_cos_sim_thresh": 0.90,
    "e_outlier_sigma": 3.0,
    "e_outlier_ratio_warn": 0.01,
    "e_size_bimodal_ratio_thresh": 20.0,
    "e_size_bimodal_ratio_warn": 0.05,
    "f_domain_k": 8,
    "f_domain_dominant_ratio_warn": 0.80,
    "f_domain_imbalance_ratio_warn": 20.0,
    "f_reference_dist_warn": 0.30,
```

对应在 `CONFIG_RULES` 新增校验规则：

```python
    "clip_sample_per_class": {"type": int, "min": 100, "max": 100000},
    "e_silhouette_thresh": {"type": float, "min": 0.0, "max": 1.0},
    "e_cluster_cos_dist_thresh": {"type": float, "min": 0.0,
                                  "max": 2.0},
    "e_cross_class_cos_sim_thresh": {"type": float, "min": 0.0,
                                     "max": 1.0},
    "e_outlier_sigma": {"type": float, "min": 1.0, "max": 10.0},
    "e_outlier_ratio_warn": {"type": float, "min": 0.0, "max": 1.0},
    "e_size_bimodal_ratio_thresh": {"type": float, "min": 2.0,
                                    "max": 1000.0},
    "e_size_bimodal_ratio_warn": {"type": float, "min": 0.0,
                                  "max": 1.0},
    "f_domain_k": {"type": int, "min": 2, "max": 50},
    "f_domain_dominant_ratio_warn": {"type": float, "min": 0.0,
                                     "max": 1.0},
    "f_domain_imbalance_ratio_warn": {"type": float, "min": 1.0,
                                      "max": 1000.0},
    "f_reference_dist_warn": {"type": float, "min": 0.0, "max": 1.0},
```

- [x] **Step 5: 实现 `core/scanner.py` 改动**

在文件顶部 `import` 区加入 `import numpy as np`（当前文件未导入 numpy）。在 `ScanResult` dataclass 的 `orphan_labels` 字段之后新增两个字段：

```python
    img_emb: Optional[np.ndarray] = None
    box_emb: Optional[np.ndarray] = None
```

并在类 docstring 的 `Attributes` 里补充两行说明：

```
        img_emb: 整图 CLIP 特征矩阵，形状 (n, 512)；未提取时为
            None。images_df 的 emb_idx 列是到本矩阵行的索引。
        box_emb: 标注框 CLIP 特征矩阵，形状 (m, 512)；未提取时为
            None。boxes_df 的 emb_idx 列是到本矩阵行的索引。
```

- [x] **Step 6: 运行测试确认通过**

Run: `python -m pytest tests/test_defaults.py tests/test_scanner.py -v`
Expected: PASS

- [x] **Step 7: 全量回归**

Run: `python -m pytest -q`
Expected: 全部通过（本任务不改动任何现有判定逻辑，只做纯新增）

- [x] **Step 8: Commit**

```bash
git add requirements.txt config/defaults.py core/scanner.py \
        tests/test_defaults.py tests/test_scanner.py
git commit -m "feat: 计划3 - E/F依赖、阈值与ScanResult特征字段"
```

---

## Task 2: 抽取 `bbox_pixel_rect` 辅助函数

**Files:**
- Modify: `core/labels.py:265-293`（`_fill_bbox_geometry`）
- Test: `tests/test_labels.py`

**Interfaces:**
- Consumes: 无
- Produces: `core.labels.bbox_pixel_rect(x_c: float, y_c: float, w: float, h: float, img_w: int, img_h: int) -> Tuple[float, float, float, float]`（供 Task 3 的 `core/embedder.py` 复用）

- [x] **Step 1: 写失败测试**

在 `tests/test_labels.py` 末尾追加：

```python
def test_bbox_pixel_rect_center_box():
    """归一化中心宽高换算为像素外接矩形。"""
    from core.labels import bbox_pixel_rect

    left, top, right, bottom = bbox_pixel_rect(
        0.5, 0.5, 0.2, 0.4, 100, 200)
    assert left == pytest.approx(40.0)
    assert right == pytest.approx(60.0)
    assert top == pytest.approx(60.0)
    assert bottom == pytest.approx(140.0)
```

- [x] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_labels.py::test_bbox_pixel_rect_center_box -v`
Expected: FAIL —— `ImportError: cannot import name 'bbox_pixel_rect'`

- [x] **Step 3: 实现重构**

在 `core/labels.py` 中，`_fill_bbox_geometry` 函数之前新增：

```python
def bbox_pixel_rect(x_c: float, y_c: float, w: float, h: float,
                    img_w: int, img_h: int
                    ) -> Tuple[float, float, float, float]:
    """按归一化中心宽高换算像素坐标外接矩形。

    Args:
        x_c: 归一化中心点 x 坐标。
        y_c: 归一化中心点 y 坐标。
        w: 归一化宽度。
        h: 归一化高度。
        img_w: 图像宽度（像素）。
        img_h: 图像高度（像素）。

    Returns:
        (left, top, right, bottom) 像素坐标，可能为负或超出图像
        范围（未裁剪到图像边界内），由调用方按需处理。
    """
    left = (x_c - w / 2.0) * img_w
    right = (x_c + w / 2.0) * img_w
    top = (y_c - h / 2.0) * img_h
    bottom = (y_c + h / 2.0) * img_h
    return left, top, right, bottom
```

把 `_fill_bbox_geometry` 里重复的四行坐标换算替换为调用：

```python
def _fill_bbox_geometry(box: BoxRecord, img_w: int, img_h: int,
                        edge_px: int) -> None:
    """..."""  # docstring 不变
    px_w = box.w * img_w
    px_h = box.h * img_h
    box.px_area = px_w * px_h
    box.wh_ratio = px_w / px_h if px_h > 0 else 0.0
    left, top, right, bottom = bbox_pixel_rect(
        box.x_c, box.y_c, box.w, box.h, img_w, img_h)
    box.is_out_of_bound = (
        left < -_OOB_PIXEL_TOL or top < -_OOB_PIXEL_TOL
        or right > img_w + _OOB_PIXEL_TOL
        or bottom > img_h + _OOB_PIXEL_TOL)
    box.is_touch_edge = (
        left <= edge_px or top <= edge_px
        or right >= img_w - edge_px or bottom >= img_h - edge_px)
```

- [x] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_labels.py -v`
Expected: 全部通过（含此前已有的越界/贴边用例——这是行为保持不变的重构）

- [x] **Step 5: Commit**

```bash
git add core/labels.py tests/test_labels.py
git commit -m "refactor: 从_fill_bbox_geometry抽出bbox_pixel_rect供embedder复用"
```

---

## Task 3: `core/embedder.py` —— CLIP 特征提取阶段

**Files:**
- Create: `core/embedder.py`
- Test: `tests/test_embedder.py`

**Interfaces:**
- Consumes: `core.scanner.ScanResult`（Task 1）、`core.labels.bbox_pixel_rect`（Task 2）、`config.defaults.CLIP_*` 常量与 `clip_sample_per_class` 阈值
- Produces:
  - `core.embedder.detect_device() -> str`
  - `core.embedder.load_clip_model(device: str) -> Tuple[object, object]`
  - `core.embedder.extract_embeddings(result: ScanResult, thresholds: Optional[Dict] = None, device: Optional[str] = None, model_loader: Callable[[str], Tuple[object, object]] = load_clip_model, on_progress: Optional[Callable[[str], None]] = None) -> ScanResult`

**本任务测试需要 Task 1 已安装的 torch/PIL 可用**（PIL 已是既有依赖）。测试通过向 `extract_embeddings` 注入一个不依赖真实 CLIP 权重的假 `model_loader`，避免联网下载与真实模型加载，保持测试秒级、确定性。

- [x] **Step 1: 写失败测试**

创建 `tests/test_embedder.py`：

```python
# -*- coding: utf-8 -*-
"""CLIP 特征提取阶段测试。

使用假模型加载器注入，不依赖真实 CLIP 权重下载，保持测试秒级、
可离线运行。真实模型加载的正确性由 core/embedder.py 里
load_clip_model 的实现直接对照 open_clip 官方接口保证，不在此处
用真实权重验证（那属于人工冒烟测试的范畴）。
"""
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from core.discovery import DatasetSpec
from core.embedder import extract_embeddings
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult


class _FakePreprocess:
    """假预处理：把 PIL 图转成固定形状张量，不做真实归一化。"""

    def __call__(self, image) -> torch.Tensor:
        return torch.zeros(3, 4, 4)


class _FakeModel:
    """假 CLIP 模型：用输入张量批内均值生成确定性 512 维向量。"""

    def encode_image(self, tensors: torch.Tensor) -> torch.Tensor:
        batch = tensors.shape[0]
        base = tensors.mean(dim=(1, 2, 3)).reshape(batch, 1)
        return base.expand(batch, 512).clone() + 1.0

    def eval(self) -> "_FakeModel":
        return self


def _fake_loader(device: str) -> Tuple[_FakeModel, _FakePreprocess]:
    return _FakeModel(), _FakePreprocess()


def _write_img(path: Path, color: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((64, 64, 3), color, dtype=np.uint8))


def _build_result(tmp_path: Path) -> ScanResult:
    """构造两张有效图 + 一张损坏图 + 每图一个检测框的扫描结果。"""
    img_dir = tmp_path / "images"
    _write_img(img_dir / "a.jpg", 50)
    _write_img(img_dir / "b.jpg", 200)
    (tmp_path / "images" / "c.jpg").write_bytes(b"broken")

    images = pd.DataFrame([
        {"img_id": 0, "dataset": "ds", "split": "train",
         "img_path": str(img_dir / "a.jpg"), "label_path": "a.txt",
         "width": 64, "height": 64, "channels": 3, "file_size": 1,
         "md5": "m0", "phash": 0, "gray_mean": 50.0, "lap_var": 0.0,
         "entropy": 0.0, "is_gray": False, "is_corrupt": False,
         "has_label_file": True, "box_count": 1,
         "exif_orientation": 0, "exif_size_mismatch": False,
         "emb_idx": -1, "scan_error": ""},
        {"img_id": 1, "dataset": "ds", "split": "train",
         "img_path": str(img_dir / "b.jpg"), "label_path": "b.txt",
         "width": 64, "height": 64, "channels": 3, "file_size": 1,
         "md5": "m1", "phash": 0, "gray_mean": 200.0, "lap_var": 0.0,
         "entropy": 0.0, "is_gray": False, "is_corrupt": False,
         "has_label_file": True, "box_count": 1,
         "exif_orientation": 0, "exif_size_mismatch": False,
         "emb_idx": -1, "scan_error": ""},
        {"img_id": 2, "dataset": "ds", "split": "train",
         "img_path": str(img_dir / "c.jpg"), "label_path": "c.txt",
         "width": 0, "height": 0, "channels": 0, "file_size": 1,
         "md5": "", "phash": 0, "gray_mean": 0.0, "lap_var": 0.0,
         "entropy": 0.0, "is_gray": False, "is_corrupt": True,
         "has_label_file": True, "box_count": 0,
         "exif_orientation": 0, "exif_size_mismatch": False,
         "emb_idx": -1, "scan_error": "解码失败"},
    ], columns=list(IMAGES_COLUMNS))

    boxes = pd.DataFrame([
        {"box_id": 0, "img_id": 0, "dataset": "ds", "split": "train",
         "cls": 0, "x_c": 0.5, "y_c": 0.5, "w": 0.5, "h": 0.5,
         "px_area": 1024.0, "wh_ratio": 1.0, "is_out_of_bound": False,
         "is_touch_edge": False, "shape_type": "bbox", "n_vertices": 0,
         "poly_area": 0.0, "poly_self_intersect": False, "line_no": 1,
         "emb_idx": -1, "error": "", "error_code": ""},
        {"box_id": 1, "img_id": 1, "dataset": "ds", "split": "train",
         "cls": 0, "x_c": 0.5, "y_c": 0.5, "w": 0.01, "h": 0.01,
         "px_area": 0.4, "wh_ratio": 1.0, "is_out_of_bound": False,
         "is_touch_edge": False, "shape_type": "bbox", "n_vertices": 0,
         "poly_area": 0.0, "poly_self_intersect": False, "line_no": 1,
         "emb_idx": -1, "error": "", "error_code": ""},
    ], columns=list(BOXES_COLUMNS))

    spec = DatasetSpec(root=tmp_path, name="ds", layout="flat",
                       splits={"all": (img_dir, img_dir)},
                       class_names=["a"], nc=1,
                       nc_source="data.yaml")
    return ScanResult(images_df=images, boxes_df=boxes,
                      task_type="detect", spec=spec)


def test_extract_embeddings_fills_img_emb(tmp_path: Path) -> None:
    """有效图片都产出特征，损坏图不参与。"""
    result = extract_embeddings(
        _build_result(tmp_path), device="cpu",
        model_loader=_fake_loader)
    assert result.img_emb.shape == (2, 512)
    assert result.images_df.loc[
        result.images_df["img_id"] == 0, "emb_idx"].iloc[0] == 0
    assert result.images_df.loc[
        result.images_df["img_id"] == 1, "emb_idx"].iloc[0] == 1
    assert result.images_df.loc[
        result.images_df["img_id"] == 2, "emb_idx"].iloc[0] == -1


def test_extract_embeddings_skips_tiny_box(tmp_path: Path) -> None:
    """短边小于 8px 的框跳过提特征，emb_idx 保持 -1。"""
    result = extract_embeddings(
        _build_result(tmp_path), device="cpu",
        model_loader=_fake_loader)
    # box_id=0 边长 32px（0.5*64），够大；box_id=1 边长 0.64px，太小
    assert result.boxes_df.loc[
        result.boxes_df["box_id"] == 0, "emb_idx"].iloc[0] == 0
    assert result.boxes_df.loc[
        result.boxes_df["box_id"] == 1, "emb_idx"].iloc[0] == -1
    assert result.box_emb.shape == (1, 512)


def test_extract_embeddings_cpu_samples_per_class(tmp_path: Path
                                                   ) -> None:
    """CPU 设备下按 clip_sample_per_class 对每类框做上限采样。"""
    result = extract_embeddings(
        _build_result(tmp_path), thresholds={
            "clip_sample_per_class": 1},
        device="cpu", model_loader=_fake_loader)
    sampled = (result.boxes_df["emb_idx"] >= 0).sum()
    assert sampled <= 1


def test_extract_embeddings_progress_called(tmp_path: Path) -> None:
    """两个子阶段都回调进度文案。"""
    seen: List[str] = []
    extract_embeddings(_build_result(tmp_path), device="cpu",
                       model_loader=_fake_loader,
                       on_progress=seen.append)
    assert len(seen) >= 2


def test_detect_device_returns_cpu_or_cuda() -> None:
    """设备检测只返回 cpu 或 cuda。"""
    from core.embedder import detect_device

    assert detect_device() in ("cpu", "cuda")
```

- [x] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_embedder.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'core.embedder'`

- [x] **Step 3: 实现 `core/embedder.py`**

```python
# -*- coding: utf-8 -*-
"""CLIP 特征提取：阶段二，产出整图与标注框的语义特征，供 E/F 维度
使用。

使用方法：
    from core.embedder import extract_embeddings
    result = extract_embeddings(scan_result)
    print(result.img_emb.shape, result.box_emb.shape)

设计说明：与扫描阶段（线程池、CPU 解码为主）并发策略不同，本阶段
是模型批量推理，走批处理——有 GPU 用大 batch 单进程推理；无 GPU 时
对标注框按类分层采样，控制纯 CPU 环境下的推理耗时（无 GPU 时该
阶段耗时可达全流程十倍以上）。模型只加载一次，跨批复用，避免重复
承担 350MB 权重加载与转移到设备的开销。
"""
import logging
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from config.defaults import (
    CLIP_BATCH_SIZE_CPU,
    CLIP_BATCH_SIZE_GPU,
    CLIP_BOX_CONTEXT_EXPAND,
    CLIP_EMBED_DIM,
    CLIP_MIN_BOX_EDGE_PX,
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
    DEFAULT_THRESHOLDS,
)
from core.labels import bbox_pixel_rect
from core.scanner import ScanResult

logger = logging.getLogger(__name__)

ModelLoader = Callable[[str], Tuple[object, object]]

_MODEL_CACHE: Dict[str, Tuple[object, object]] = {}


def detect_device() -> str:
    """检测可用推理设备。

    Returns:
        有可用 CUDA 设备时返回 "cuda"，否则 "cpu"。
    """
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_clip_model(device: str) -> Tuple[object, object]:
    """加载 CLIP 模型与预处理变换，同进程内按设备缓存。

    首次调用可能触发权重下载（约 350MB），需要联网；此后同一设备
    的重复调用直接复用缓存，不会重复加载。

    Args:
        device: "cuda" 或 "cpu"。

    Returns:
        (model, preprocess) 二元组。

    Raises:
        ModuleNotFoundError: torch 或 open_clip_torch 未安装。
    """
    if device in _MODEL_CACHE:
        return _MODEL_CACHE[device]
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED, device=device)
    model.eval()
    _MODEL_CACHE[device] = (model, preprocess)
    logger.info("CLIP 模型加载完成：%s（设备 %s）",
               CLIP_MODEL_NAME, device)
    return model, preprocess


def _crop_context(image: np.ndarray, left: float, top: float,
                  right: float, bottom: float
                  ) -> Optional[np.ndarray]:
    """按外接矩形外扩上下文比例裁剪，短边不足最小像素数时跳过。

    Args:
        image: BGR 图像数组。
        left: 外接矩形左边界（像素，未裁剪到图像范围）。
        top: 外接矩形上边界（像素）。
        right: 外接矩形右边界（像素）。
        bottom: 外接矩形下边界（像素）。

    Returns:
        裁剪出的 BGR 图像数组；短边不足或裁剪区域为空时返回 None。
    """
    img_h, img_w = image.shape[:2]
    box_w, box_h = right - left, bottom - top
    if min(box_w, box_h) < CLIP_MIN_BOX_EDGE_PX:
        return None
    expand_x = box_w * CLIP_BOX_CONTEXT_EXPAND
    expand_y = box_h * CLIP_BOX_CONTEXT_EXPAND
    x1 = max(0, int(left - expand_x))
    y1 = max(0, int(top - expand_y))
    x2 = min(img_w, int(right + expand_x))
    y2 = min(img_h, int(bottom + expand_y))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def _batch_encode(images: List[np.ndarray], model: object,
                  preprocess: object, device: str,
                  batch_size: int) -> np.ndarray:
    """批量推理一组 BGR 图像，返回 L2 归一化特征矩阵。

    Args:
        images: BGR 图像数组列表。
        model: 提供 encode_image(tensor) 的 CLIP 模型（或兼容假
            模型，供测试注入）。
        preprocess: 接收 PIL.Image、返回张量的预处理变换。
        device: 推理设备。
        batch_size: 批大小。

    Returns:
        形状 (len(images), CLIP_EMBED_DIM) 的 float32 特征矩阵；
        images 为空时返回形状 (0, CLIP_EMBED_DIM) 的空数组。
    """
    import torch
    from PIL import Image

    if not images:
        return np.zeros((0, CLIP_EMBED_DIM), dtype=np.float32)
    vectors: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            chunk = images[start:start + batch_size]
            tensors = torch.stack([
                preprocess(Image.fromarray(
                    cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                for img in chunk
            ]).to(device)
            features = model.encode_image(tensors)
            norm = features.norm(dim=-1, keepdim=True)
            norm = torch.clamp(norm, min=1e-12)
            features = features / norm
            vectors.append(features.cpu().numpy().astype(np.float32))
    return np.concatenate(vectors, axis=0)


def _sample_boxes_per_class(boxes: pd.DataFrame,
                            per_class: int) -> pd.DataFrame:
    """按类分层采样，控制无 GPU 环境下的推理耗时。

    Args:
        boxes: 候选框子表（已过滤掉错误框与负类别号）。
        per_class: 每类最多采样的框数。

    Returns:
        采样后的子表，按原始索引排序；每类框数不超过 per_class。
    """
    if boxes.empty:
        return boxes
    parts = [group.sample(min(len(group), per_class), random_state=0)
            for _, group in boxes.groupby("cls")]
    return pd.concat(parts).sort_index()


def _extract_image_embeddings(images_df: pd.DataFrame, model: object,
                              preprocess: object, device: str,
                              batch_size: int
                              ) -> Tuple[pd.DataFrame, np.ndarray]:
    """提取全部有效图片的整图特征并回填 emb_idx。

    Args:
        images_df: 图片表（将被就地复制修改，不改动传入对象）。
        model: CLIP 模型。
        preprocess: 预处理变换。
        device: 推理设备。
        batch_size: 批大小。

    Returns:
        (回填 emb_idx 后的图片表副本, 整图特征矩阵)。
    """
    images_df = images_df.copy()
    images_df["emb_idx"] = -1
    valid = images_df[~images_df["is_corrupt"]]
    crops, rows = [], []
    for row_idx, row in valid.iterrows():
        image = cv2.imread(str(row["img_path"]), cv2.IMREAD_COLOR)
        if image is None:
            continue
        crops.append(image)
        rows.append(row_idx)
    emb = _batch_encode(crops, model, preprocess, device, batch_size)
    images_df.loc[rows, "emb_idx"] = list(range(len(rows)))
    return images_df, emb


def _extract_box_embeddings(images_df: pd.DataFrame,
                            boxes_df: pd.DataFrame, model: object,
                            preprocess: object, device: str,
                            batch_size: int, per_class: int
                            ) -> Tuple[pd.DataFrame, np.ndarray]:
    """提取标注框裁剪特征并回填 emb_idx。

    Args:
        images_df: 图片表，用于按 img_id 反查路径。
        boxes_df: 标注框表（将被就地复制修改，不改动传入对象）。
        model: CLIP 模型。
        preprocess: 预处理变换。
        device: 推理设备。
        batch_size: 批大小。
        per_class: CPU 设备下每类最多采样的框数。

    Returns:
        (回填 emb_idx 后的标注框表副本, 标注框特征矩阵)。
    """
    boxes_df = boxes_df.copy()
    boxes_df["emb_idx"] = -1
    candidate = boxes_df[(boxes_df["error_code"] == "")
                         & (boxes_df["cls"] >= 0)]
    if device == "cpu":
        candidate = _sample_boxes_per_class(candidate, per_class)

    path_by_img_id = images_df.set_index("img_id")["img_path"]
    img_cache: Dict[int, Optional[np.ndarray]] = {}
    crops, rows = [], []
    for row_idx, row in candidate.iterrows():
        img_id = int(row["img_id"])
        if img_id not in img_cache:
            path = str(path_by_img_id.get(img_id, ""))
            img_cache[img_id] = (cv2.imread(path, cv2.IMREAD_COLOR)
                                 if path else None)
        image = img_cache[img_id]
        if image is None:
            continue
        img_h, img_w = image.shape[:2]
        left, top, right, bottom = bbox_pixel_rect(
            row["x_c"], row["y_c"], row["w"], row["h"], img_w, img_h)
        crop = _crop_context(image, left, top, right, bottom)
        if crop is None:
            continue
        crops.append(crop)
        rows.append(row_idx)
    emb = _batch_encode(crops, model, preprocess, device, batch_size)
    boxes_df.loc[rows, "emb_idx"] = list(range(len(rows)))
    return boxes_df, emb


def extract_embeddings(result: ScanResult,
                       thresholds: Optional[Dict] = None,
                       device: Optional[str] = None,
                       model_loader: ModelLoader = load_clip_model,
                       on_progress: Optional[
                           Callable[[str], None]] = None
                       ) -> ScanResult:
    """执行 CLIP 特征提取阶段，产出 img_emb/box_emb 并回填 emb_idx。

    Args:
        result: 扫描结果。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。
        device: 推理设备，None 表示自动检测。
        model_loader: 模型加载函数，签名 (device) -> (model,
            preprocess)。测试注入假实现，避免依赖真实权重下载。
        on_progress: 阶段进度回调，接收一句中文描述；None 表示不
            回调。

    Returns:
        新的 ScanResult：img_emb/box_emb 已填充，images_df/
        boxes_df 的 emb_idx 列已回填有效索引（未提特征的行仍为
        -1），原 result 不被修改。

    Raises:
        ModuleNotFoundError: torch 或 open_clip_torch 未安装。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)
    device = device or detect_device()
    model, preprocess = model_loader(device)
    batch_size = (CLIP_BATCH_SIZE_GPU if device == "cuda"
                 else CLIP_BATCH_SIZE_CPU)

    if on_progress is not None:
        on_progress("正在提取整图语义特征")
    images_df, img_emb = _extract_image_embeddings(
        result.images_df, model, preprocess, device, batch_size)

    if on_progress is not None:
        on_progress("正在提取标注框语义特征")
    boxes_df, box_emb = _extract_box_embeddings(
        images_df, result.boxes_df, model, preprocess, device,
        batch_size, conf["clip_sample_per_class"])

    logger.info("特征提取完成：整图 %d 个，标注框 %d 个（设备 %s）",
               img_emb.shape[0], box_emb.shape[0], device)
    return replace(result, images_df=images_df, boxes_df=boxes_df,
                   img_emb=img_emb, box_emb=box_emb)
```

- [x] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_embedder.py -v`
Expected: 全部通过

- [x] **Step 5: Commit**

```bash
git add core/embedder.py tests/test_embedder.py
git commit -m "feat: 新增core/embedder.py CLIP特征提取阶段"
```

---

## Task 4: `core/metrics/semantic_consistency.py` —— E 维度判定

**Files:**
- Create: `core/metrics/semantic_consistency.py`
- Test: `tests/test_semantic_consistency.py`

**Interfaces:**
- Consumes: `ScanResult.boxes_df`、`ScanResult.box_emb`（Task 1/3），`DEFAULT_THRESHOLDS` 的 `e_*` 键（Task 1）
- Produces: `core.metrics.semantic_consistency.check_semantic_consistency(result: ScanResult, thresholds: Optional[Dict] = None) -> DimensionResult`（维度编号 `"E"`，固定含 5 个检查项）

**本任务不依赖 torch**，只用 numpy/pandas/scikit-learn，测试全部注入合成特征向量。

- [x] **Step 1: 写失败测试**

创建 `tests/test_semantic_consistency.py`：

```python
# -*- coding: utf-8 -*-
"""E 维度（标注语义一致性）判定测试，全部使用合成特征，不跑 CLIP。

运行方式：
    python -m pytest tests/test_semantic_consistency.py -v
"""
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from core.discovery import DatasetSpec
from core.metrics.semantic_consistency import check_semantic_consistency
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_NA, LEVEL_PASS, LEVEL_WARN


def _box_row(box_id: int, cls: int, px_area: float = 1000.0,
            error_code: str = "") -> dict:
    return {
        "box_id": box_id, "img_id": box_id, "dataset": "ds",
        "split": "train", "cls": cls, "x_c": 0.5, "y_c": 0.5,
        "w": 0.1, "h": 0.1, "px_area": px_area, "wh_ratio": 1.0,
        "is_out_of_bound": False, "is_touch_edge": False,
        "shape_type": "bbox", "n_vertices": 0, "poly_area": 0.0,
        "poly_self_intersect": False, "line_no": 1,
        "emb_idx": box_id, "error": "", "error_code": error_code,
    }


def _result(boxes: List[dict], emb: np.ndarray) -> ScanResult:
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={"all": (Path("."), Path("."))},
                       class_names=["a", "b"], nc=2,
                       nc_source="data.yaml")
    images = pd.DataFrame(columns=list(IMAGES_COLUMNS))
    return ScanResult(
        images_df=images,
        boxes_df=pd.DataFrame(boxes, columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec, box_emb=emb)


def _level_of(dim, item: str) -> str:
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


def test_no_embeddings_all_na() -> None:
    """未提取特征（box_emb 为 None）时全部子项不适用。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={}, class_names=[], nc=0,
                       nc_source="inferred")
    result = ScanResult(
        images_df=pd.DataFrame(columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)
    dim = check_semantic_consistency(result)
    assert dim.dimension == "E"
    assert len(dim.checks) == 5
    assert all(c.level == LEVEL_NA for c in dim.checks)


def test_has_five_checks() -> None:
    """固定产出 5 个检查项。"""
    boxes = [_box_row(i, 0) for i in range(12)]
    emb = np.random.RandomState(0).normal(size=(12, 512))
    dim = check_semantic_consistency(_result(boxes, emb))
    assert len(dim.checks) == 5


def test_intra_class_split_detected() -> None:
    """同一类别的两团明显分离的高斯簇判为类内语义分裂。"""
    rng = np.random.RandomState(1)
    cluster_a = rng.normal(loc=0.0, scale=0.1, size=(15, 512))
    cluster_b = rng.normal(loc=5.0, scale=0.1, size=(15, 512))
    emb = np.vstack([cluster_a, cluster_b])
    boxes = [_box_row(i, 0) for i in range(30)]
    dim = check_semantic_consistency(_result(boxes, emb))
    assert _level_of(dim, "类内语义分裂") == LEVEL_WARN


def test_single_gaussian_not_split() -> None:
    """单一高斯簇不误报类内语义分裂。"""
    rng = np.random.RandomState(2)
    emb = rng.normal(loc=0.0, scale=0.1, size=(30, 512))
    boxes = [_box_row(i, 0) for i in range(30)]
    dim = check_semantic_consistency(_result(boxes, emb))
    assert _level_of(dim, "类内语义分裂") == LEVEL_PASS


def test_cross_class_confusion_detected() -> None:
    """两个类别的特征簇心高度相似时判为跨类语义混淆。"""
    rng = np.random.RandomState(3)
    base = rng.normal(loc=0.0, scale=0.05, size=(15, 512))
    same_ish = base + rng.normal(scale=0.01, size=(15, 512))
    boxes = ([_box_row(i, 0) for i in range(15)]
            + [_box_row(15 + i, 1) for i in range(15)])
    emb = np.vstack([base, same_ish])
    dim = check_semantic_consistency(_result(boxes, emb))
    assert _level_of(dim, "跨类语义混淆") == LEVEL_WARN


def test_intra_class_outlier_detected() -> None:
    """单框特征远离类别中心时判为类内离群标注。"""
    rng = np.random.RandomState(4)
    normal = rng.normal(loc=0.0, scale=0.1, size=(99, 512))
    outlier = rng.normal(loc=20.0, scale=0.1, size=(1, 512))
    emb = np.vstack([normal, outlier])
    boxes = [_box_row(i, 0) for i in range(100)]
    dim = check_semantic_consistency(_result(boxes, emb))
    assert _level_of(dim, "类内离群标注") == LEVEL_WARN


def test_size_bimodal_detected() -> None:
    """同类框像素面积呈明显双峰时判为同类尺寸双峰。"""
    boxes = ([_box_row(i, 0, px_area=100.0) for i in range(15)]
            + [_box_row(15 + i, 0, px_area=100000.0)
               for i in range(15)])
    emb = np.random.RandomState(5).normal(size=(30, 512))
    dim = check_semantic_consistency(_result(boxes, emb))
    assert _level_of(dim, "同类尺寸双峰") == LEVEL_WARN


def test_error_boxes_excluded() -> None:
    """error_code 非空的框不参与聚类比较。"""
    boxes = [_box_row(i, 0, error_code="zero_wh") for i in range(12)]
    emb = np.random.RandomState(6).normal(size=(12, 512))
    dim = check_semantic_consistency(_result(boxes, emb))
    # 全部被排除，等价于无有效框，各项应为通过而非误报
    assert _level_of(dim, "类内语义分裂") == LEVEL_PASS
```

- [x] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_semantic_consistency.py -v`
Expected: FAIL —— `ModuleNotFoundError`

- [x] **Step 3: 实现 `core/metrics/semantic_consistency.py`**

```python
# -*- coding: utf-8 -*-
"""E 维度：标注语义一致性判定，基于 box_emb 的类别内/类别间聚类
分析。

使用方法：
    from core.metrics.semantic_consistency import (
        check_semantic_consistency)
    dim = check_semantic_consistency(scan_result)

设计说明：全部子项只在 emb_idx >= 0（已成功提取特征）且
error_code 为空（标注本身合法）的框之间比较。box_emb 为 None
（特征提取阶段未运行）时，全部子项标记为「不适用」而非「通过」——
「没跑」与「跑了没问题」是两回事，直接给通过分会虚报健康度。

采样声明：无 GPU 环境下 core/embedder.py 已按类采样至多
clip_sample_per_class 个框，本模块只消费采样后的结果，不重复采样，
界面须自行说明该情形下结论是「线索」而非「判据」。
"""
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from config.defaults import DEFAULT_THRESHOLDS
from core.scanner import ScanResult
from core.verdict import (
    LEVEL_NA,
    LEVEL_PASS,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    Finding,
    make_check,
)

logger = logging.getLogger(__name__)

_MIN_CLUSTER_SAMPLES = 10   # 少于此数做二分聚类无统计意义
_ITEMS = ("类内语义分裂", "跨类语义混淆", "类内离群标注",
         "同类尺寸双峰", "单图内同类尺寸离群")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个向量的余弦相似度，模长为 0 时返回 0。"""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _valid_boxes(result: ScanResult) -> Optional[pd.DataFrame]:
    """取出已提特征且标注合法的框子表；特征不可用时返回 None。"""
    if result.box_emb is None:
        return None
    boxes = result.boxes_df
    return boxes[(boxes["emb_idx"] >= 0) & (boxes["cls"] >= 0)
                & (boxes["error_code"] == "")]


def _check_intra_class_split(boxes: pd.DataFrame, emb: np.ndarray,
                             conf: Dict) -> CheckResult:
    """类内语义分裂：每类做 KMeans(k=2)，轮廓系数与簇心余弦距离
    同时超阈值才判定该类内部存在两种语义标准。"""
    item = "类内语义分裂"
    findings: List[Finding] = []
    for cls_id, group in boxes.groupby("cls"):
        if len(group) < _MIN_CLUSTER_SAMPLES:
            continue
        vectors = emb[group["emb_idx"].to_numpy()]
        labels = KMeans(n_clusters=2, n_init=10,
                        random_state=0).fit_predict(vectors)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(vectors, labels)
        if score <= conf["e_silhouette_thresh"]:
            continue
        center_0 = vectors[labels == 0].mean(axis=0)
        center_1 = vectors[labels == 1].mean(axis=0)
        cos_dist = 1.0 - _cosine(center_0, center_1)
        if cos_dist <= conf["e_cluster_cos_dist_thresh"]:
            continue
        findings.append(Finding(
            item=item, level=LEVEL_WARN,
            detail=(f"类别 {cls_id} 轮廓系数 {score:.2f}，"
                   f"簇心余弦距离 {cos_dist:.2f}")))
    if not findings:
        return make_check(item, LEVEL_PASS, "各类别内部语义一致")
    return make_check(item, LEVEL_WARN,
                      f"{len(findings)} 个类别疑似语义分裂", findings)


def _class_centers(boxes: pd.DataFrame,
                   emb: np.ndarray) -> Dict[int, np.ndarray]:
    """计算每个类别的特征均值向量。"""
    centers: Dict[int, np.ndarray] = {}
    for cls_id, group in boxes.groupby("cls"):
        centers[int(cls_id)] = emb[
            group["emb_idx"].to_numpy()].mean(axis=0)
    return centers


def _check_cross_class_confusion(boxes: pd.DataFrame,
                                 emb: np.ndarray,
                                 conf: Dict) -> CheckResult:
    """跨类语义混淆：两个类别的特征簇心余弦相似度过高。"""
    item = "跨类语义混淆"
    centers = _class_centers(boxes, emb)
    ids = sorted(centers)
    findings: List[Finding] = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            sim = _cosine(centers[ids[i]], centers[ids[j]])
            if sim > conf["e_cross_class_cos_sim_thresh"]:
                findings.append(Finding(
                    item=item, level=LEVEL_WARN,
                    detail=(f"类别 {ids[i]} 与 {ids[j]} 簇心余弦"
                           f"相似度 {sim:.2f}")))
    if not findings:
        return make_check(item, LEVEL_PASS, "各类别语义可区分")
    return make_check(item, LEVEL_WARN,
                      f"{len(findings)} 对类别疑似混淆", findings)


def _check_intra_class_outlier(boxes: pd.DataFrame, emb: np.ndarray,
                               conf: Dict) -> CheckResult:
    """类内离群标注：单框特征与类别中心余弦距离超过均值+3σ。"""
    item = "类内离群标注"
    total = len(boxes)
    if total == 0:
        return make_check(item, LEVEL_PASS, "无可统计框")
    outlier_rows = []
    for cls_id, group in boxes.groupby("cls"):
        if len(group) < _MIN_CLUSTER_SAMPLES:
            continue
        idx = group["emb_idx"].to_numpy()
        vectors = emb[idx]
        center = vectors.mean(axis=0)
        dists = np.array([1.0 - _cosine(v, center) for v in vectors])
        mean, std = dists.mean(), dists.std()
        cutoff = mean + conf["e_outlier_sigma"] * std
        mask = dists > cutoff
        for row_id, is_out in zip(group["box_id"], mask):
            if is_out:
                outlier_rows.append(row_id)
    ratio = len(outlier_rows) / total
    if ratio <= conf["e_outlier_ratio_warn"]:
        return make_check(
            item, LEVEL_PASS,
            f"{len(outlier_rows)}/{total}（{ratio:.1%}）")
    findings = [Finding(item=item, level=LEVEL_WARN,
                        detail="疑似标错类别")
               for _ in outlier_rows[:500]]
    return make_check(
        item, LEVEL_WARN,
        f"{len(outlier_rows)}/{total}（{ratio:.1%}）", findings)


def _check_size_bimodal(boxes: pd.DataFrame,
                        conf: Dict) -> CheckResult:
    """同类尺寸双峰：同类框对数面积做 KMeans(k=2)，轮廓系数超阈值
    提示「标整车 vs 标车头」这类两套标注标准并存的问题。"""
    item = "同类尺寸双峰"
    findings: List[Finding] = []
    for cls_id, group in boxes.groupby("cls"):
        areas = group[group["px_area"] > 0]["px_area"]
        if len(areas) < _MIN_CLUSTER_SAMPLES:
            continue
        log_area = np.log10(areas.to_numpy()).reshape(-1, 1)
        labels = KMeans(n_clusters=2, n_init=10,
                        random_state=0).fit_predict(log_area)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(log_area, labels)
        if score > conf["e_silhouette_thresh"]:
            findings.append(Finding(
                item=item, level=LEVEL_WARN,
                detail=f"类别 {cls_id} 尺寸双峰，轮廓系数 {score:.2f}"))
    if not findings:
        return make_check(item, LEVEL_PASS, "各类别尺寸分布单峰")
    return make_check(item, LEVEL_WARN,
                      f"{len(findings)} 个类别尺寸双峰", findings)


def _check_size_outlier_in_image(boxes: pd.DataFrame,
                                 conf: Dict) -> CheckResult:
    """单图内同类尺寸离群：同图同类框面积最大/最小比超阈值。"""
    item = "单图内同类尺寸离群"
    total = len(boxes)
    if total == 0:
        return make_check(item, LEVEL_PASS, "无可统计框")
    hit_ids = []
    grouped = boxes[boxes["px_area"] > 0].groupby(["img_id", "cls"])
    for _, group in grouped:
        if len(group) < 2:
            continue
        ratio = group["px_area"].max() / group["px_area"].min()
        if ratio > conf["e_size_bimodal_ratio_thresh"]:
            hit_ids.extend(group["box_id"].tolist())
    ratio_all = len(hit_ids) / total
    if ratio_all <= conf["e_size_bimodal_ratio_warn"]:
        return make_check(
            item, LEVEL_PASS,
            f"{len(hit_ids)}/{total}（{ratio_all:.1%}）")
    findings = [Finding(item=item, level=LEVEL_WARN,
                        detail="同图同类尺寸差异过大")
               for _ in hit_ids[:500]]
    return make_check(
        item, LEVEL_WARN,
        f"{len(hit_ids)}/{total}（{ratio_all:.1%}）", findings)


def check_semantic_consistency(result: ScanResult,
                               thresholds: Optional[Dict] = None
                               ) -> DimensionResult:
    """执行 E 维度（标注语义一致性）的全部检查。

    Args:
        result: 扫描结果，须已跑过 core.embedder.extract_embeddings
            才有实质判定；未跑时全部子项为「不适用」。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。

    Returns:
        DimensionResult 实例，固定含 5 个检查项。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)

    boxes = _valid_boxes(result)
    if boxes is None:
        checks = [make_check(item, LEVEL_NA, "未提取语义特征，不适用")
                 for item in _ITEMS]
        return DimensionResult("E", checks)

    emb = result.box_emb
    checks = [
        _check_intra_class_split(boxes, emb, conf),
        _check_cross_class_confusion(boxes, emb, conf),
        _check_intra_class_outlier(boxes, emb, conf),
        _check_size_bimodal(boxes, conf),
        _check_size_outlier_in_image(boxes, conf),
    ]
    dim = DimensionResult("E", checks)
    logger.info("E 维度判定完成：得分 %s", dim.score())
    return dim
```

- [x] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_semantic_consistency.py -v`
Expected: 全部通过

- [x] **Step 5: Commit**

```bash
git add core/metrics/semantic_consistency.py \
        tests/test_semantic_consistency.py
git commit -m "feat: 新增E维度（标注语义一致性）判定"
```

---

## Task 5: `core/metrics/scene_domain.py` —— F 维度判定

**Files:**
- Create: `core/metrics/scene_domain.py`
- Test: `tests/test_scene_domain.py`

**Interfaces:**
- Consumes: `ScanResult.images_df`、`ScanResult.img_emb`（Task 1/3）、`core.metrics.distribution.js_divergence`（已有，计划 1）、`DEFAULT_THRESHOLDS` 的 `f_*` 键（Task 1）
- Produces: `core.metrics.scene_domain.check_scene_domain(result: ScanResult, thresholds: Optional[Dict] = None, reference_emb: Optional[np.ndarray] = None) -> DimensionResult`（维度编号 `"F"`，固定含 5 个检查项）

**本任务不依赖 torch**，测试全部注入合成特征向量。

- [x] **Step 1: 写失败测试**

创建 `tests/test_scene_domain.py`：

```python
# -*- coding: utf-8 -*-
"""F 维度（场景与域适配性）判定测试，全部使用合成特征，不跑 CLIP。

运行方式：
    python -m pytest tests/test_scene_domain.py -v
"""
from pathlib import Path

import numpy as np
import pandas as pd

from core.discovery import DatasetSpec
from core.metrics.scene_domain import check_scene_domain
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from core.verdict import LEVEL_FATAL, LEVEL_NA, LEVEL_PASS, LEVEL_WARN


def _img_row(img_id: int, split: str, emb_idx: int) -> dict:
    return {
        "img_id": img_id, "dataset": "ds", "split": split,
        "img_path": f"{img_id}.jpg", "label_path": f"{img_id}.txt",
        "width": 640, "height": 480, "channels": 3, "file_size": 1,
        "md5": f"m{img_id}", "phash": 0, "gray_mean": 128.0,
        "lap_var": 300.0, "entropy": 7.0, "is_gray": False,
        "is_corrupt": False, "has_label_file": True, "box_count": 1,
        "exif_orientation": 0, "exif_size_mismatch": False,
        "emb_idx": emb_idx, "scan_error": "",
    }


def _result(images, emb) -> ScanResult:
    spec = DatasetSpec(root=Path("."), name="ds", layout="split_inner",
                       splits={"train": (Path("."), Path(".")),
                              "val": (Path("."), Path("."))},
                       class_names=["a"], nc=1,
                       nc_source="data.yaml")
    return ScanResult(
        images_df=pd.DataFrame(images, columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame([], columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec, img_emb=emb)


def _level_of(dim, item: str) -> str:
    for check in dim.checks:
        if check.item == item:
            return check.level
    raise AssertionError(f"未找到检查项：{item}")


def test_no_embeddings_all_na() -> None:
    """未提取特征时全部子项不适用。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={}, class_names=[], nc=0,
                       nc_source="inferred")
    result = ScanResult(
        images_df=pd.DataFrame(columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)
    dim = check_scene_domain(result)
    assert dim.dimension == "F"
    assert len(dim.checks) == 5
    assert all(c.level in (LEVEL_NA,) for c in dim.checks)


def test_has_five_checks() -> None:
    """固定产出 5 个检查项。"""
    rng = np.random.RandomState(0)
    emb = rng.normal(size=(20, 512))
    images = [_img_row(i, "train", i) for i in range(20)]
    dim = check_scene_domain(_result(images, emb))
    assert len(dim.checks) == 5


def test_single_domain_dominant_warns() -> None:
    """单一簇占比超过阈值时判为域覆盖单一。"""
    rng = np.random.RandomState(1)
    main = rng.normal(loc=0.0, scale=0.05, size=(90, 512))
    minor = rng.normal(loc=10.0, scale=0.05, size=(10, 512))
    emb = np.vstack([main, minor])
    images = [_img_row(i, "train", i) for i in range(100)]
    dim = check_scene_domain(_result(images, emb),
                             thresholds={"f_domain_k": 2})
    assert _level_of(dim, "域覆盖单一") == LEVEL_WARN


def test_balanced_domains_pass() -> None:
    """多个规模接近的簇不触发域覆盖单一或域簇失衡。"""
    rng = np.random.RandomState(2)
    clusters = [rng.normal(loc=float(i) * 8.0, scale=0.05,
                           size=(25, 512)) for i in range(4)]
    emb = np.vstack(clusters)
    images = [_img_row(i, "train", i) for i in range(100)]
    dim = check_scene_domain(_result(images, emb),
                             thresholds={"f_domain_k": 4})
    assert _level_of(dim, "域覆盖单一") == LEVEL_PASS
    assert _level_of(dim, "域簇样本量失衡") == LEVEL_PASS


def test_cross_split_domain_inconsistency_fatal() -> None:
    """train 全落一簇、val 全落另一簇时判为跨划分不一致（严重）。"""
    rng = np.random.RandomState(3)
    train_emb = rng.normal(loc=0.0, scale=0.05, size=(20, 512))
    val_emb = rng.normal(loc=10.0, scale=0.05, size=(20, 512))
    emb = np.vstack([train_emb, val_emb])
    images = ([_img_row(i, "train", i) for i in range(20)]
             + [_img_row(20 + i, "val", 20 + i) for i in range(20)])
    dim = check_scene_domain(_result(images, emb),
                             thresholds={"f_domain_k": 2})
    assert _level_of(dim, "域簇跨划分一致性") == LEVEL_FATAL


def test_reference_set_not_configured_is_na() -> None:
    """未提供参考集时该项标注不适用。"""
    rng = np.random.RandomState(4)
    emb = rng.normal(size=(20, 512))
    images = [_img_row(i, "train", i) for i in range(20)]
    dim = check_scene_domain(_result(images, emb))
    assert _level_of(dim, "与参考集的域差异") == LEVEL_NA


def test_reference_set_far_warns() -> None:
    """参考集特征分布与数据集差异过大时告警。"""
    rng = np.random.RandomState(5)
    emb = rng.normal(loc=0.0, scale=0.05, size=(20, 512))
    reference = rng.normal(loc=15.0, scale=0.05, size=(20, 512))
    images = [_img_row(i, "train", i) for i in range(20)]
    dim = check_scene_domain(_result(images, emb),
                             thresholds={"f_domain_k": 2},
                             reference_emb=reference)
    assert _level_of(dim, "与参考集的域差异") == LEVEL_WARN
```

- [x] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_scene_domain.py -v`
Expected: FAIL —— `ModuleNotFoundError`

- [x] **Step 3: 实现 `core/metrics/scene_domain.py`**

```python
# -*- coding: utf-8 -*-
"""F 维度：场景与域适配性判定，基于 img_emb 的场景域聚类分析。

使用方法：
    from core.metrics.scene_domain import check_scene_domain
    dim = check_scene_domain(scan_result)

设计说明：域簇跨划分一致性复用 D 维度的 js_divergence 实现——类别
分布可以完全一致，但若 train 全是白天场景、val 全是夜晚场景，
验证结果毫无意义，这类问题只有在特征空间才看得见，是本维度最有
价值的一项。img_emb 为 None（特征提取阶段未运行）时，全部子项
标记为「不适用」。
"""
import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.cluster import KMeans

from config.defaults import DEFAULT_THRESHOLDS
from core.metrics.distribution import js_divergence
from core.scanner import ScanResult
from core.verdict import (
    LEVEL_FATAL,
    LEVEL_NA,
    LEVEL_PASS,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    make_check,
)

logger = logging.getLogger(__name__)

_ITEMS = ("场景域聚类", "域覆盖单一", "域簇样本量失衡",
         "域簇跨划分一致性", "与参考集的域差异")


def _valid_images(result: ScanResult):
    """取出已提特征的图片子表；特征不可用时返回 None。"""
    if result.img_emb is None:
        return None
    images = result.images_df
    return images[images["emb_idx"] >= 0]


def _fit_domains(emb: np.ndarray, k: int) -> np.ndarray:
    """对整图特征做 KMeans 聚类，k 大于样本数时自动降为样本数。"""
    k = max(1, min(k, len(emb)))
    if k <= 1:
        return np.zeros(len(emb), dtype=int)
    return KMeans(n_clusters=k, n_init=10,
                 random_state=0).fit_predict(emb)


def _check_cluster_overview(labels: np.ndarray) -> CheckResult:
    """场景域聚类：仅展示簇数与规模分布，不判级。"""
    item = "场景域聚类"
    sizes = np.bincount(labels)
    detail = f"{len(sizes)} 个域簇，规模 {sorted(sizes.tolist())}"
    return make_check(item, LEVEL_NA, detail)


def _check_dominant(labels: np.ndarray, conf: Dict) -> CheckResult:
    """域覆盖单一：单一簇占比超阈值时告警（泛化风险）。"""
    item = "域覆盖单一"
    sizes = np.bincount(labels)
    ratio = float(sizes.max()) / len(labels)
    detail = f"最大簇占比 {ratio:.1%}"
    level = (LEVEL_WARN if ratio > conf["f_domain_dominant_ratio_warn"]
             else LEVEL_PASS)
    return make_check(item, level, detail)


def _check_imbalance(labels: np.ndarray, conf: Dict) -> CheckResult:
    """域簇样本量失衡：最大簇/最小簇超阈值时告警。"""
    item = "域簇样本量失衡"
    sizes = np.bincount(labels)
    sizes = sizes[sizes > 0]
    ratio = float(sizes.max()) / float(sizes.min())
    detail = f"最大簇/最小簇 = {ratio:.1f}"
    level = (LEVEL_WARN
             if ratio > conf["f_domain_imbalance_ratio_warn"]
             else LEVEL_PASS)
    return make_check(item, level, detail)


def _check_cross_split(images, labels: np.ndarray,
                       conf: Dict) -> CheckResult:
    """域簇跨划分一致性：各域簇在各划分的占比分布做 JS 散度。"""
    item = "域簇跨划分一致性"
    splits = sorted(images["split"].unique())
    if len(splits) < 2:
        return make_check(item, LEVEL_NA, "划分不足两个，不适用")
    n_clusters = int(labels.max()) + 1 if len(labels) else 0
    groups: Dict[str, List[float]] = {}
    for split in splits:
        mask = (images["split"] == split).to_numpy()
        hist = np.bincount(labels[mask], minlength=n_clusters)
        groups[split] = hist.astype(float).tolist()
    names = list(groups)
    worst = 0.0
    worst_pair = ""
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            value = js_divergence(groups[names[i]], groups[names[j]])
            if value > worst:
                worst, worst_pair = value, f"{names[i]} vs {names[j]}"
    detail = f"最大 JS 散度 {worst:.3f}（{worst_pair}）"
    if worst > conf["js_fatal_thresh"]:
        return make_check(item, LEVEL_FATAL, detail)
    if worst > conf["js_warn_thresh"]:
        return make_check(item, LEVEL_WARN, detail)
    return make_check(item, LEVEL_PASS, detail)


def _check_reference(emb: np.ndarray, labels: np.ndarray,
                     model_k: int, reference_emb: Optional[np.ndarray],
                     conf: Dict) -> CheckResult:
    """与参考集的域差异：参考集图片分配到已有簇后比较占比分布。"""
    item = "与参考集的域差异"
    if reference_emb is None or len(reference_emb) == 0:
        return make_check(item, LEVEL_NA, "未配置参考集，不适用")
    centers = np.array([
        emb[labels == c].mean(axis=0)
        for c in range(int(labels.max()) + 1)])
    ref_labels = np.array([
        int(np.argmax(centers @ vec
                      / (np.linalg.norm(centers, axis=1)
                         * np.linalg.norm(vec) + 1e-12)))
        for vec in reference_emb])
    dataset_hist = np.bincount(
        labels, minlength=len(centers)).astype(float).tolist()
    ref_hist = np.bincount(
        ref_labels, minlength=len(centers)).astype(float).tolist()
    dist = js_divergence(dataset_hist, ref_hist)
    detail = f"数据集与参考集域分布 JS 散度 {dist:.3f}"
    level = (LEVEL_WARN if dist > conf["f_reference_dist_warn"]
             else LEVEL_PASS)
    return make_check(item, level, detail)


def check_scene_domain(result: ScanResult,
                       thresholds: Optional[Dict] = None,
                       reference_emb: Optional[np.ndarray] = None
                       ) -> DimensionResult:
    """执行 F 维度（场景与域适配性）的全部检查。

    Args:
        result: 扫描结果，须已跑过 core.embedder.extract_embeddings
            才有实质判定；未跑时全部子项为「不适用」。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。
        reference_emb: 用户指定的部署场景参考集整图特征，形状
            (m, 512)；None 表示未配置，对应子项标不适用。

    Returns:
        DimensionResult 实例，固定含 5 个检查项。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)

    images = _valid_images(result)
    if images is None or images.empty:
        checks = [make_check(item, LEVEL_NA, "未提取语义特征，不适用")
                 for item in _ITEMS]
        return DimensionResult("F", checks)

    emb = result.img_emb[images["emb_idx"].to_numpy()]
    labels = _fit_domains(emb, conf["f_domain_k"])

    checks = [
        _check_cluster_overview(labels),
        _check_dominant(labels, conf),
        _check_imbalance(labels, conf),
        _check_cross_split(images, labels, conf),
        _check_reference(emb, labels, conf["f_domain_k"],
                         reference_emb, conf),
    ]
    dim = DimensionResult("F", checks)
    logger.info("F 维度判定完成：得分 %s，严重项 %s",
               dim.score(), dim.fatal_items())
    return dim
```

- [x] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_scene_domain.py -v`
Expected: 全部通过

- [x] **Step 5: Commit**

```bash
git add core/metrics/scene_domain.py tests/test_scene_domain.py
git commit -m "feat: 新增F维度（场景与域适配性）判定"
```

---

## Task 6: `core/pipeline.py` 接入 E/F，新增 `embed` 参数

**Files:**
- Modify: `core/pipeline.py`
- Modify: `tests/test_pipeline.py:58-78`（两个不再成立的测试）

**Interfaces:**
- Consumes: `core.metrics.semantic_consistency.check_semantic_consistency`（Task 4）、`core.metrics.scene_domain.check_scene_domain`（Task 5）、`core.embedder.extract_embeddings`（Task 3）
- Produces: `inspect_one(spec, workers=None, cache_dir=None, on_progress=None, enabled=None, embed: bool = False) -> Tuple[ScanResult, QualityReport]`（新增 `embed` 参数，其余签名不变）

- [x] **Step 1: 写失败测试**

在 `tests/test_pipeline.py` 中，把现有的 `test_run_all_dimensions_returns_five` 与 `test_run_all_dimensions_ignores_unknown_enabled` 两个函数**替换**为（因为 E/F 从「未实现」变为「已实现」，两条测试的前提已不成立，这是随行为变化的必要更新，不是无关重构）：

```python
def test_run_all_dimensions_returns_seven(tmp_path: Path) -> None:
    """维度清单为 A/B/C/D/E/F/I 七项，顺序固定。"""
    result = scan_dataset(_spec(tmp_path), workers=2)
    dims = run_all_dimensions(result)
    assert ([d.dimension for d in dims]
           == ["A", "B", "C", "D", "E", "F", "I"])


def test_run_all_dimensions_ef_na_without_embeddings(
        tmp_path: Path) -> None:
    """E/F 现已实现、会被执行，但未跑特征提取时全部子项不适用。"""
    result = scan_dataset(_spec(tmp_path), workers=2)
    dims = run_all_dimensions(result, enabled=["B", "E", "F"])
    assert [d.dimension for d in dims] == ["B", "E", "F"]
    e_dim = next(d for d in dims if d.dimension == "E")
    f_dim = next(d for d in dims if d.dimension == "F")
    assert e_dim.score() is None   # 全部子项不适用 → 不参与评分
    assert f_dim.score() is None


def test_inspect_one_default_embed_false_no_torch_needed(
        tmp_path: Path) -> None:
    """embed 默认 False：即使 enabled 含 E/F 也不触发特征提取。"""
    result, report = inspect_one(_spec(tmp_path), workers=2,
                                 enabled=["A", "E"])
    assert result.img_emb is None
    assert 0 <= report.total_score <= 100
```

`test_inspect_one_returns_result_and_report`、`test_inspect_one_reports_progress`、`test_inspect_one_writes_cache`、`test_inspect_one_without_cache_writes_nothing` 四个测试**不需要修改**——它们不依赖维度数量，`embed` 默认 `False` 时行为与改动前完全一致。

- [x] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_pipeline.py -v`
Expected: FAIL —— `test_run_all_dimensions_returns_seven` 等新用例失败（`_DIMENSION_CHECKS` 尚无 "E"/"F" 键，`inspect_one` 尚无 `embed` 参数）

- [x] **Step 3: 实现 `core/pipeline.py` 改动**

在 import 区新增：

```python
from core.embedder import extract_embeddings
from core.metrics.scene_domain import check_scene_domain
from core.metrics.semantic_consistency import check_semantic_consistency
```

把 `_DIMENSION_CHECKS` 字典与其上方注释改为：

```python
# 已实现的维度及其判定函数，顺序即输出顺序。E/F 依赖 CLIP 特征
# 提取（core.embedder.extract_embeddings）：未运行该阶段时，
# result.img_emb/box_emb 为 None，两个判定函数会把全部子项标记为
# 「不适用」，不参与评分，而不是报错或误判为通过。
_DIMENSION_CHECKS: Dict[str, Callable[[ScanResult, Optional[Dict]],
                                      DimensionResult]] = {
    "A": lambda result, thresholds: check_image_quality(
        result, thresholds),
    "B": lambda result, thresholds: check_label_validity(result),
    "C": lambda result, thresholds: check_label_geometry(
        result, thresholds),
    "D": lambda result, thresholds: check_distribution(
        result, thresholds),
    "E": lambda result, thresholds: check_semantic_consistency(
        result, thresholds),
    "F": lambda result, thresholds: check_scene_domain(
        result, thresholds),
    "I": lambda result, thresholds: check_exif(result),
}
```

把 `inspect_one` 改为：

```python
def inspect_one(spec: DatasetSpec, workers: Optional[int] = None,
                cache_dir: Optional[Path] = None,
                on_progress: Optional[Callable[[str], None]] = None,
                enabled: Optional[List[str]] = None,
                embed: bool = False
                ) -> Tuple[ScanResult, QualityReport]:
    """扫描并评分单个数据集。

    Args:
        spec: 数据集描述。
        workers: 扫描并发线程数，None 表示按预留 20% 自动计算。
        cache_dir: 缓存目录，None 表示不落盘。
        on_progress: 阶段进度回调，接收一句中文描述；None 表示不回调。
            由调用方决定怎么呈现——命令行打日志，界面推队列。
        enabled: 启用的维度编号列表，None 表示启用全部已实现维度。
        embed: 是否执行 CLIP 特征提取阶段（E/F 维度的判定依据）。
            默认 False——是否需要这一步由调用方按场景显式声明：
            库/测试默认不跑，保持秒级、不依赖 torch 联网下载；CLI
            经 --embed 显式开启；GUI 在用户勾选了 E 或 F 维度时
            自动开启。为 True 但 torch/open_clip_torch 未安装时，
            记录 WARNING 并跳过，E/F 维度会以「不适用」呈现，不
            中断整个流程。

    Returns:
        (扫描结果, 质检报告)。

    Raises:
        ValueError: 数据集不可扫描，或启用维度列表判定后为空。
    """
    if on_progress is not None:
        on_progress(f"正在扫描 {spec.name}")
    result = scan_dataset(spec, workers=workers)
    if cache_dir is not None:
        save_scan(result, cache_dir)

    if embed:
        try:
            result = extract_embeddings(result, on_progress=on_progress)
        except ModuleNotFoundError as exc:
            logger.warning(
                "CLIP 依赖不可用，%s 的 E/F 维度将标记为不适用：%s",
                spec.name, exc)

    if on_progress is not None:
        on_progress(f"正在判定 {spec.name}")
    dimensions = run_all_dimensions(result, enabled=enabled)
    report = score_dataset(spec.name, dimensions)
    logger.info("%s 判定完成：总分 %d", spec.name, report.total_score)
    return result, report
```

- [x] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_pipeline.py -v`
Expected: 全部通过

- [x] **Step 5: 全量回归**

Run: `python -m pytest -q`
Expected: 全部通过——注意其余判定层测试（test_image_quality.py 等）不受影响；`test_defaults.py` 里 `test_normalize_weights_full`/`test_normalize_weights_without_ef` 依旧成立，因为它们直接测 `normalize_weights`，不经过 pipeline

- [x] **Step 6: Commit**

```bash
git add core/pipeline.py tests/test_pipeline.py
git commit -m "feat: pipeline接入E/F维度，新增embed显式开关"
```

---

## Task 7: CLI 与 GUI 接入 `embed` 开关

**Files:**
- Modify: `cli.py`
- Modify: `ui/worker.py:130-167`（`run_scan`）
- Modify: `ui/app.py`（调用 `worker.run_scan` 的位置）

**Interfaces:**
- Consumes: `inspect_one(..., embed: bool)`（Task 6）
- Produces: `cli.py` 新增 `--dims`、`--embed` 参数；`ui.worker.run_scan(specs, workers, cache_dir, enabled, embed, out, cancel)` 新增 `embed` 位置参数（插入在 `enabled` 之后、`out` 之前）

- [x] **Step 1: 写失败测试**

在 `tests/test_worker.py` 末尾追加（文件已存在，只追加，不改动已有用例）：

```python
def test_run_scan_embed_flag_forwarded(tmp_path: Path,
                                       monkeypatch) -> None:
    """embed 参数被原样透传给 inspect_one。"""
    import queue
    import threading

    from core.discovery import discover_datasets
    from ui import worker

    captured = {}
    original = worker.inspect_one

    def _spy(spec, workers, cache_dir, on_progress, enabled,
            embed=False):
        captured["embed"] = embed
        return original(spec, workers, cache_dir, on_progress,
                        enabled, embed)

    monkeypatch.setattr(worker, "inspect_one", _spy)
    specs, _ = discover_datasets(_build_dataset(tmp_path))
    out: "queue.Queue" = queue.Queue()
    worker.run_scan(specs, 2, None, None, True, out,
                    threading.Event())
    assert captured["embed"] is True
```

（`_build_dataset` 沿用 `tests/test_worker.py` 中已有的同名夹具函数；若命名不同，改用该文件里现成的数据集构造辅助函数即可，不要新写一份重复逻辑。）

- [x] **Step 2: 运行测试确认失败**

Run: `python -m pytest tests/test_worker.py::test_run_scan_embed_flag_forwarded -v`
Expected: FAIL —— `TypeError: run_scan() takes ... positional arguments but ... were given`

- [x] **Step 3: 实现改动**

`ui/worker.py` 的 `run_scan` 签名与调用改为：

```python
def run_scan(specs: List[DatasetSpec], workers: Optional[int],
             cache_dir: Optional[Path], enabled: Optional[List[str]],
             embed: bool, out: "queue.Queue",
             cancel: threading.Event) -> None:
    """扫描并评分一批数据集。

    单个数据集失败不中断其余的——一个坏数据集不该让整批白跑。

    Args:
        specs: 待检测的数据集列表。
        workers: 扫描线程数，None 表示自动。
        cache_dir: 缓存目录，None 表示不落盘。
        enabled: 启用的维度编号列表，None 表示启用全部已实现维度。
        embed: 是否执行 CLIP 特征提取阶段，见
            core.pipeline.inspect_one 的同名参数说明。
        out: 事件队列。
        cancel: 取消标志，每个数据集开始前检查一次。
    """
    total = len(specs)
    try:
        for idx, spec in enumerate(specs, start=1):
            if cancel.is_set():
                out.put(_log_event("INFO", "已取消，停止后续数据集"))
                break
            out.put((EV_PROGRESS, spec.name, idx, total))
            try:
                result, report = inspect_one(
                    spec, workers, cache_dir,
                    lambda text: out.put(_log_event("INFO", text)),
                    enabled, embed)
            except ValueError as exc:
                logger.error("跳过数据集 %s：%s", spec.name, exc)
                out.put(_log_event(
                    "ERROR", f"跳过 {spec.name}：{exc}"))
                continue
            out.put((EV_REPORT, spec.name, report, result))
    except OSError as exc:
        logger.error("扫描失败：%s", exc)
        out.put((EV_ERROR, "扫描", str(exc)))
    finally:
        out.put((EV_FINISHED,))
```

在 `ui/app.py` 中找到调用 `worker.start(worker.run_scan, specs, workers, cache_dir, enabled, out, cancel)`（或等价的位置参数调用）的那一行，改为在 `enabled` 之后插入自动推导的 `embed`：

```python
enabled = self._config_tab.enabled_dims()
embed = bool(set(enabled) & {"E", "F"})
worker.start(worker.run_scan, specs, workers, cache_dir, enabled,
            embed, out, cancel)
```

（具体行号以 `grep -n "worker.run_scan" ui/app.py` 现场定位为准；若 `ui/app.py` 里调用点不止一处，每一处都要同步加上 `embed` 参数，保持位置参数顺序与新签名一致。）

`cli.py` 的 `_build_parser` 新增两个参数：

```python
    parser.add_argument("--dims", type=str, default=None,
                        help="启用的检测维度，逗号分隔，默认全部")
    parser.add_argument("--embed", action="store_true",
                        help="启用 CLIP 特征提取阶段（E/F 维度依据），"
                             "默认关闭；首次运行需联网下载约 350MB 权重")
```

`inspect_target` 函数签名与调用改为：

```python
def inspect_target(target: Path, workers: Optional[int] = None,
                   cache_dir: Optional[Path] = None,
                   clean_opts: Optional[Dict] = None,
                   enabled: Optional[List[str]] = None,
                   embed: bool = False) -> List[QualityReport]:
    """..."""  # docstring 补充 enabled/embed 两个参数说明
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
        if embed:
            try:
                result = extract_embeddings(result)
            except ModuleNotFoundError as exc:
                logger.warning(
                    "CLIP 依赖不可用，E/F 维度将标记为不适用：%s", exc)
        report = score_dataset(
            spec.name, run_all_dimensions(result, enabled=enabled))
        reports.append(report)
        if clean_opts is not None:
            _clean_and_recheck(result, report, spec, multi,
                               workers, clean_opts)

    reports.sort(key=lambda r: r.total_score, reverse=True)
    return reports
```

在 `cli.py` 顶部 import 区加入 `from core.embedder import extract_embeddings`，并在 `main()` 里把调用改为：

```python
    reports = inspect_target(
        target, args.workers, cache_dir, clean_opts,
        _split_ids(args.dims), args.embed)
```

- [x] **Step 4: 运行测试确认通过**

Run: `python -m pytest tests/test_worker.py -v`
Expected: 全部通过

- [x] **Step 5: 全量回归**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest -q`
Expected: 全部通过

- [x] **Step 6: Commit**

```bash
git add cli.py ui/worker.py ui/app.py tests/test_worker.py
git commit -m "feat: CLI新增--dims/--embed，GUI按勾选自动开启特征提取"
```

---

## Task 8: GUI 算力区展示 + 特征空间可视化标签页

**Files:**
- Modify: `ui/config_tab.py`
- Create: `ui/plots_tab.py`
- Modify: `ui/app.py`
- Test: `tests/test_config_tab.py`
- Test: `tests/test_plots_tab.py`

**Interfaces:**
- Consumes: `core.embedder.detect_device`（Task 3）、`config.defaults.DEFAULT_THRESHOLDS["clip_sample_per_class"]`（Task 1）、`ScanResult.img_emb`/`box_emb`（Task 1/3）
- Produces: `ConfigTab.device_label_text() -> str`；`ui.plots_tab.PlotsTab`（含 `update_report(result: ScanResult) -> None` 方法）

**范围说明**：本任务实现设计文档要求的两张 PCA 特征空间散点图（E 类别语义分布图、F 场景域分布图），但不实现「点击某一团查看代表样本裁剪图」的交互——那是在此之上的锦上添花，且需要额外的图元拾取与图片预览联动，工作量与本计划核心目标（E/F 判定能跑起来、能看到依据）不成比例，留作后续独立任务。当前实现让用户能直观看到「一个类别裂成两团」「某个域簇几乎全是同一划分」这两条设计文档强调的可视化证据，达成了它们的核验目的。

- [x] **Step 1: 写失败测试**

在 `tests/test_config_tab.py` 末尾追加：

```python
def test_device_label_reports_cpu_or_cuda(qtbot) -> None:
    """算力区展示的设备文案是 CPU 或 CUDA 之一。"""
    tab = ConfigTab(on_start=lambda: None)
    text = tab.device_label_text()
    assert "CPU" in text or "CUDA" in text
```

（若 `tests/test_config_tab.py` 现有用例未使用 `qtbot` fixture 而是别的 PySide6 测试夹具约定，改用该文件里现成的构造方式，不引入新的测试基础设施。）

创建 `tests/test_plots_tab.py`：

```python
# -*- coding: utf-8 -*-
"""特征空间可视化标签页测试。

运行方式：
    QT_QPA_PLATFORM=offscreen python -m pytest tests/test_plots_tab.py -v
"""
from pathlib import Path

import numpy as np
import pandas as pd

from core.discovery import DatasetSpec
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult
from ui.plots_tab import PlotsTab


def _result_with_embeddings() -> ScanResult:
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={"all": (Path("."), Path("."))},
                       class_names=["a", "b"], nc=2,
                       nc_source="data.yaml")
    images = pd.DataFrame([{
        "img_id": i, "dataset": "ds", "split": "train",
        "img_path": f"{i}.jpg", "label_path": f"{i}.txt",
        "width": 640, "height": 480, "channels": 3, "file_size": 1,
        "md5": f"m{i}", "phash": 0, "gray_mean": 128.0,
        "lap_var": 300.0, "entropy": 7.0, "is_gray": False,
        "is_corrupt": False, "has_label_file": True, "box_count": 1,
        "exif_orientation": 0, "exif_size_mismatch": False,
        "emb_idx": i, "scan_error": "",
    } for i in range(10)], columns=list(IMAGES_COLUMNS))
    boxes = pd.DataFrame([{
        "box_id": i, "img_id": i, "dataset": "ds", "split": "train",
        "cls": i % 2, "x_c": 0.5, "y_c": 0.5, "w": 0.1, "h": 0.1,
        "px_area": 1000.0, "wh_ratio": 1.0, "is_out_of_bound": False,
        "is_touch_edge": False, "shape_type": "bbox", "n_vertices": 0,
        "poly_area": 0.0, "poly_self_intersect": False, "line_no": 1,
        "emb_idx": i, "error": "", "error_code": "",
    } for i in range(10)], columns=list(BOXES_COLUMNS))
    rng = np.random.RandomState(0)
    return ScanResult(images_df=images, boxes_df=boxes,
                      task_type="detect", spec=spec,
                      img_emb=rng.normal(size=(10, 512)),
                      box_emb=rng.normal(size=(10, 512)))


def test_update_report_no_crash_with_embeddings() -> None:
    """有特征时刷新不抛异常。"""
    tab = PlotsTab()
    tab.update_report(_result_with_embeddings())


def test_update_report_no_crash_without_embeddings() -> None:
    """无特征（img_emb 为 None）时刷新不抛异常，只是不画图。"""
    spec = DatasetSpec(root=Path("."), name="ds", layout="flat",
                       splits={}, class_names=[], nc=0,
                       nc_source="inferred")
    result = ScanResult(
        images_df=pd.DataFrame(columns=list(IMAGES_COLUMNS)),
        boxes_df=pd.DataFrame(columns=list(BOXES_COLUMNS)),
        task_type="detect", spec=spec)
    tab = PlotsTab()
    tab.update_report(result)
```

- [x] **Step 2: 运行测试确认失败**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_plots_tab.py tests/test_config_tab.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'ui.plots_tab'`；`AttributeError: 'ConfigTab' object has no attribute 'device_label_text'`

- [x] **Step 3: 实现 `ui/config_tab.py` 改动**

在 `ConfigTab.__init__` 里，`resource_group`（算力与缓存卡片）构造之前新增一个只读设备标签：

```python
        from core.embedder import detect_device
        from config.defaults import DEFAULT_THRESHOLDS

        device = detect_device() if _torch_available() else "cpu"
        sample_cap = DEFAULT_THRESHOLDS["clip_sample_per_class"]
        self._device_label = QtWidgets.QLabel(
            self._format_device_text(device, sample_cap))
```

在文件顶部（`CHIP_STYLE` 常量之后）新增一个独立的小工具函数与格式化方法，避免在 `__init__` 里堆过多逻辑：

```python
def _torch_available() -> bool:
    """探测 torch 是否已安装，不安装时算力区退化展示为 CPU。"""
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True
```

在 `ConfigTab` 类内新增方法（放在 `workers` 方法附近）：

```python
    @staticmethod
    def _format_device_text(device: str, sample_cap: int) -> str:
        """格式化算力区的设备展示文案。

        Args:
            device: "cuda" 或 "cpu"。
            sample_cap: 无 GPU 时 E 维度每类采样上限。

        Returns:
            界面展示文案。
        """
        if device == "cuda":
            return "特征提取设备：CUDA ✓ 已检测到 GPU"
        return (f"特征提取设备：CPU（无 GPU，E 维度将按每类 "
               f"≤{sample_cap} 框采样）")

    def device_label_text(self) -> str:
        """取当前算力区展示的设备文案，供测试断言。

        Returns:
            设备展示文案。
        """
        return self._device_label.text()
```

在 `_build` 方法的 `resource_layout` 里追加这个标签（跟在 `cache_browse_btn` 之后、`_start_btn` 之前）：

```python
        resource_layout.addWidget(self._device_label)
```

- [x] **Step 4: 实现 `ui/plots_tab.py`**

```python
# -*- coding: utf-8 -*-
"""页④ 特征空间：E/F 维度判定依据的 PCA 散点图（PySide6 + matplotlib）。

使用方法：
    from ui.plots_tab import PlotsTab
    tab = PlotsTab()
    some_layout.addWidget(tab.content)
    tab.update_report(scan_result)

设计说明：语义类判定不能只给一个分数，必须让人看到「它凭什么这么
判」——E 图按类别给 box_emb 散点着色，一个类别裂成两团即为「类内
语义分裂」的直观证据；F 图按域簇给 img_emb 散点着色并用形状区分
train/val/test，若某簇几乎全是同一形状即为「域跨划分不一致」的
直观证据。特征经 PCA 降到 2 维展示，不引入 t-SNE/UMAP 依赖。
"""
import logging
from typing import Optional

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6 import QtWidgets
from sklearn.decomposition import PCA

from core.scanner import ScanResult

logger = logging.getLogger(__name__)

_SPLIT_MARKERS = {"train": "o", "val": "^", "test": "s"}


def _pca_2d(emb: np.ndarray) -> np.ndarray:
    """把特征矩阵降到 2 维，用于散点图展示。

    Args:
        emb: 形状 (n, d) 的特征矩阵。

    Returns:
        形状 (n, 2) 的二维坐标；n 小于 2 时返回全零坐标（不足以
        做 PCA，避免抛异常打断界面刷新）。
    """
    if len(emb) < 2:
        return np.zeros((len(emb), 2))
    n_components = min(2, emb.shape[1])
    return PCA(n_components=n_components,
              random_state=0).fit_transform(emb)


class PlotsTab:
    """特征空间可视化页。"""

    def __init__(self) -> None:
        """构造特征空间页，初始为两张空图。"""
        self._e_figure = Figure(figsize=(5, 4))
        self._e_canvas = FigureCanvasQTAgg(self._e_figure)
        self._f_figure = Figure(figsize=(5, 4))
        self._f_canvas = FigureCanvasQTAgg(self._f_figure)
        self.content = self._build()

    def _build(self) -> QtWidgets.QWidget:
        """搭建左右两张图的布局。

        Returns:
            装进 QTabWidget 的根控件。
        """
        root = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(root)
        e_group = QtWidgets.QGroupBox("E 类别语义分布（box_emb）")
        e_layout = QtWidgets.QVBoxLayout(e_group)
        e_layout.addWidget(self._e_canvas)
        f_group = QtWidgets.QGroupBox("F 场景域分布（img_emb）")
        f_layout = QtWidgets.QVBoxLayout(f_group)
        f_layout.addWidget(self._f_canvas)
        layout.addWidget(e_group)
        layout.addWidget(f_group)
        return root

    def _draw_e_plot(self, result: ScanResult) -> None:
        """按类别着色绘制 box_emb 的 PCA 散点图。"""
        self._e_figure.clear()
        axis = self._e_figure.add_subplot(111)
        if result.box_emb is None:
            axis.set_title("未提取语义特征")
            self._e_canvas.draw()
            return
        boxes = result.boxes_df
        valid = boxes[boxes["emb_idx"] >= 0]
        coords = _pca_2d(result.box_emb)
        for cls_id, group in valid.groupby("cls"):
            idx = group["emb_idx"].to_numpy()
            axis.scatter(coords[idx, 0], coords[idx, 1],
                        label=f"类别 {cls_id}", s=12)
        axis.legend(fontsize=8)
        axis.set_title("box_emb PCA 散点（按类别着色）")
        self._e_canvas.draw()

    def _draw_f_plot(self, result: ScanResult) -> None:
        """按域簇着色、按划分区分形状绘制 img_emb 的 PCA 散点图。"""
        self._f_figure.clear()
        axis = self._f_figure.add_subplot(111)
        if result.img_emb is None:
            axis.set_title("未提取语义特征")
            self._f_canvas.draw()
            return
        from sklearn.cluster import KMeans

        images = result.images_df
        valid = images[images["emb_idx"] >= 0]
        if valid.empty:
            axis.set_title("无有效整图特征")
            self._f_canvas.draw()
            return
        emb = result.img_emb[valid["emb_idx"].to_numpy()]
        k = max(1, min(8, len(emb)))
        labels = (KMeans(n_clusters=k, n_init=10,
                         random_state=0).fit_predict(emb)
                 if k > 1 else np.zeros(len(emb), dtype=int))
        coords = _pca_2d(emb)
        for split, marker in _SPLIT_MARKERS.items():
            mask = (valid["split"] == split).to_numpy()
            if not mask.any():
                continue
            axis.scatter(coords[mask, 0], coords[mask, 1],
                        c=labels[mask], marker=marker,
                        label=split, s=12, cmap="tab10")
        axis.legend(fontsize=8)
        axis.set_title("img_emb PCA 散点（颜色=域簇，形状=划分）")
        self._f_canvas.draw()

    def update_report(self, result: ScanResult) -> None:
        """按最新扫描结果刷新两张特征空间图。

        Args:
            result: 扫描结果，img_emb/box_emb 为 None 时对应图只
                展示提示文案，不抛异常。
        """
        self._draw_e_plot(result)
        self._draw_f_plot(result)
```

- [x] **Step 5: 装配到主窗口**

在 `ui/app.py` 中找到装配 `ConfigTab`/`ResultTab`/`CleanTab` 三个标签页的位置（`self._tabs.addTab(...)` 调用处），新增第四个标签页：

```python
from ui.plots_tab import PlotsTab
```

```python
        self._plots_tab = PlotsTab()
        self._tabs.addTab(self._plots_tab.content, "④ 特征空间")
```

在处理 `EV_REPORT` 事件的回调里（原本调用 `self._result_tab.update_report(...)` 的位置），追加一行：

```python
        self._plots_tab.update_report(result)
```

（`result` 变量名以该回调函数里 `EV_REPORT` 四元组解包出的实际命名为准，`grep -n "EV_REPORT" ui/app.py` 现场确认。）

- [x] **Step 6: 运行测试确认通过**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_plots_tab.py tests/test_config_tab.py -v`
Expected: 全部通过

- [x] **Step 7: 全量回归**

Run: `QT_QPA_PLATFORM=offscreen python -m pytest -q`
Expected: 全部通过

- [x] **Step 8: Commit**

```bash
git add ui/config_tab.py ui/plots_tab.py ui/app.py \
        tests/test_config_tab.py tests/test_plots_tab.py
git commit -m "feat: GUI新增算力设备展示与E/F特征空间可视化页"
```

---

## Task 9：人工冒烟验证（真实 CLIP 权重）

**Files:** 无代码改动，仅验证

**说明：** 前 8 个任务的自动化测试全部通过假模型/合成特征验证判定逻辑正确，从未真正加载过 CLIP 权重。本任务是**唯一**需要联网、需要真实下载 350MB 权重、需要人工确认的一步，脱离 pytest。

- [x] **Step 1: 用真实小数据集跑一次完整流程**

```bash
python cli.py /path/to/一个真实的小数据集 --dims A,B,C,D,E,F,I --embed \
    --log-level INFO
```

首次运行会自动下载 CLIP ViT-B/32 权重（约 350MB），需要联网；此后复用本地缓存（`~/.cache/clip/` 或 `open_clip` 默认缓存目录），不再重复下载。

- [x] **Step 2: 核对输出**

确认：
1. 日志出现「正在提取整图语义特征」「正在提取标注框语义特征」两条进度信息
2. 最终报告里 E、F 两个维度给出了非「不适用」的具体分数（除非数据集本身极小、类别数不足以聚类）
3. 无 GPU 环境下日志能看到按类采样的效果（可对照 `--embed` 前后的运行耗时，验证採样确实生效、耗时可控）

- [x] **Step 3: 用 GUI 跑一次，核对可视化**

```bash
python main.py
```

选一个真实数据集，勾选全部维度（E/F 默认已勾选），点「开始检测」，检测完成后切到「④ 特征空间」标签页，确认两张散点图正常渲染、无报错弹窗。

- [x] **Step 4: 记录结果**

把本次人工验证的数据集名称、CLI 输出摘要、GUI 截图（若方便）附在 SDD 工作区的验证记录里，供最终评审参考。本任务没有可自动跑的 pytest 用例，**不要**为了凑测试而编造依赖真实网络下载的自动化用例——那会让 CI 变得不可靠。

---

## 自检清单（写完计划后的自我审查）

- **spec 覆盖**：第 5.5 节 E 维度 5 项子检查 → Task 4；第 5.6 节 F 维度 5 项子检查（含可选参考集）→ Task 5；第 8.3b 节并发策略（GPU/CPU 分支、采样降级）→ Task 3；第九节 GUI 规格的算力展示 → Task 8；页④特征空间图 → Task 8；权重归一化 → 已在计划 1 实现，本计划只需确认 `test_normalize_weights_full`/`without_ef` 依旧成立（Task 6 验证）。
- **未覆盖、明确留白的部分**：`compare.py`（第七节对比模块）与「点击特征空间图代表样本查看裁剪图」的交互，均超出计划 3 范围，留作独立后续计划。
- **类型一致性**：`extract_embeddings`（Task 3）产出的 `ScanResult.img_emb`/`box_emb` 字段名、`emb_idx` 语义，与 `check_semantic_consistency`/`check_scene_domain`（Task 4/5）消费的字段名完全一致；`inspect_one`/`run_scan`/`inspect_target` 三处 `embed` 参数语义与默认值在 Task 6/7 中保持一致（均默认 `False`，由调用方显式开启）。
