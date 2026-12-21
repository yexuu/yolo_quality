# -*- coding: utf-8 -*-
"""页② 的纯函数测试：问题清单行的收集与筛选。

运行方式：
    python3 -m pytest tests/test_result_rows.py -v

不实例化任何控件——控件需要 X display，本环境不具备。
"""
from pathlib import Path
from typing import Dict, List

import pandas as pd

from core.scoring import QualityReport
from core.verdict import (
    LEVEL_FATAL,
    LEVEL_WARN,
    CheckResult,
    DimensionResult,
    Finding,
)
from ui.result_tab import ALL, collect_finding_rows, filter_rows


class _Result:
    """最小 ScanResult 替身，只提供 images_df 与 spec.root。"""

    def __init__(self, images: pd.DataFrame) -> None:
        self.images_df = images

        class _Spec:
            root = Path("/abs")
        self.spec = _Spec()


def _report() -> QualityReport:
    """构造一份含两条 finding 的报告。

    Returns:
        QualityReport 实例。
    """
    dims = [
        DimensionResult("B", [CheckResult(
            "坐标越界", LEVEL_FATAL, "1 处",
            [Finding(item="坐标越界", level=LEVEL_FATAL,
                     detail="x=1.3", line_no=2, img_id=0)])]),
        DimensionResult("C", [CheckResult(
            "极小目标", LEVEL_WARN, "1 处",
            [Finding(item="极小目标", level=LEVEL_WARN,
                     detail="12px", file="/abs/b.txt",
                     line_no=7, img_id=1)])]),
    ]
    return QualityReport("ds", dims, 78.4, 59, True, "fail")


def _images() -> pd.DataFrame:
    """构造两行 images_df，img_id 从 0 起编（与 scanner 一致）。

    Returns:
        images_df。
    """
    return pd.DataFrame([
        {"img_id": 0, "img_path": "/abs/a.jpg"},
        {"img_id": 1, "img_path": "/abs/b.jpg"},
    ])


def _rows() -> List[Dict[str, str]]:
    """收集问题清单行。

    Returns:
        行字典列表。
    """
    return collect_finding_rows(_report(), _Result(_images()))


def test_rows_cover_all_findings() -> None:
    """每条 finding 都产出一行。"""
    assert len(_rows()) == 2


def test_row_carries_dimension_and_level() -> None:
    """行携带维度与级别，供筛选使用。"""
    row = _rows()[0]
    assert row["dim"] == "B"
    assert row["level"] == LEVEL_FATAL


def test_file_falls_back_to_img_path() -> None:
    """finding 没填 file 时按 img_id 反查图片路径。

    这里的 img_id 恰好是 0——它是合法的第一张图，反查必须成功。
    """
    assert _rows()[0]["file"] == "/abs/a.jpg"


def test_explicit_file_wins() -> None:
    """finding 填了 file 就直接用，不做反查。"""
    assert _rows()[1]["file"] == "/abs/b.txt"


def test_unlocatable_finding_has_empty_file() -> None:
    """img_id 为 -1 且没填 file 时，文件列留空而不是乱填。"""
    dims = [DimensionResult("D", [CheckResult(
        "类别缺失", LEVEL_WARN, "1 处",
        [Finding(item="类别缺失", level=LEVEL_WARN,
                 detail="类别 1 无实例")])])]
    report = QualityReport("ds", dims, 90.0, 90, False, "pass")
    rows = collect_finding_rows(report, _Result(_images()))
    assert rows[0]["file"] == ""
    assert rows[0]["img_id"] == "-1"


def test_filter_by_dimension() -> None:
    """按维度筛选。"""
    kept = filter_rows(_rows(), "B", ALL)
    assert [r["dim"] for r in kept] == ["B"]


def test_filter_by_level() -> None:
    """按级别筛选。"""
    kept = filter_rows(_rows(), ALL, LEVEL_WARN)
    assert [r["level"] for r in kept] == [LEVEL_WARN]


def test_filter_all_keeps_everything() -> None:
    """两个筛选都为「全部」时不过滤。"""
    assert len(filter_rows(_rows(), ALL, ALL)) == 2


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
