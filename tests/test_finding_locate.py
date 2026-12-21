# -*- coding: utf-8 -*-
"""判定层定位字段测试：findings 必须能定位到具体图片。

运行方式：
    python3 -m pytest tests/test_finding_locate.py -v
"""
from pathlib import Path
from typing import List

import cv2
import numpy as np

from core.discovery import discover_datasets
from core.pipeline import run_all_dimensions
from core.scanner import scan_dataset
from core.verdict import Finding

# 这些检查项本就不指向某一张图，img_id 允许留空。
_DATASET_LEVEL_ITEMS = ("类别缺失", "有标注无图片")


def _build_dirty(root: Path) -> Path:
    """构造一个含多种问题的小数据集。

    注入：坐标越界、零宽高、极小目标、同类重复框、孤儿标注、未标注图。

    Args:
        root: 父目录。

    Returns:
        数据集根目录。
    """
    target = root / "dirty"
    rng = np.random.RandomState(0)
    img_dir = target / "train" / "images"
    lbl_dir = target / "train" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for i in range(5):
        cv2.imwrite(
            str(img_dir / f"{i}.jpg"),
            rng.randint(0, 255, (200, 200, 3)).astype(np.uint8))
    (lbl_dir / "0.txt").write_text(
        "0 1.80 0.5 0.30 0.4\n", encoding="utf-8")   # 坐标越界
    (lbl_dir / "1.txt").write_text(
        "0 0.5 0.5 0.0 0.2\n", encoding="utf-8")     # 零宽高
    (lbl_dir / "2.txt").write_text(
        "0 0.5 0.5 0.01 0.01\n", encoding="utf-8")   # 极小目标
    (lbl_dir / "3.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8")                            # 同类重复框
    # 4.jpg 无标注文件；ghost.txt 是孤儿标注
    (lbl_dir / "ghost.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (target / "data.yaml").write_text(
        "nc: 2\nnames: ['a', 'b']\n", encoding="utf-8")
    return target


def _all_findings(tmp_path: Path) -> List[Finding]:
    """跑完整判定并收集全部 findings。

    Args:
        tmp_path: pytest 临时目录。

    Returns:
        Finding 列表。
    """
    spec = discover_datasets(_build_dirty(tmp_path))[0][0]
    result = scan_dataset(spec, workers=2)
    out: List[Finding] = []
    for dim in run_all_dimensions(result):
        for check in dim.checks:
            out.extend(check.findings)
    return out


def test_finding_has_img_id_field() -> None:
    """Finding 具备 img_id 字段，默认哨兵为 -1。

    不能用 0 当哨兵：img_id 由 scanner 的 enumerate 生成，从 0 开始，
    0 是合法的第一张图。
    """
    assert Finding(item="x", level="warn").img_id == -1


def test_box_level_findings_carry_img_id(tmp_path: Path) -> None:
    """框级与图级 findings 必须带 img_id，否则界面无法定位。"""
    findings = _all_findings(tmp_path)
    locatable = [f for f in findings
                 if f.item not in _DATASET_LEVEL_ITEMS]
    assert locatable, "测试数据集没触发任何可定位的问题"
    missing = [f"{f.item}: {f.detail}" for f in locatable
               if f.img_id < 0]
    assert not missing, f"以下 finding 缺 img_id：{missing}"


def test_file_field_is_never_a_dataset_name(tmp_path: Path) -> None:
    """file 要么是真实路径要么为空，绝不能是数据集名。"""
    for finding in _all_findings(tmp_path):
        assert finding.file != "dirty"
