# -*- coding: utf-8 -*-
"""页② 的控件树测试：ResultTab 在收到报告后的状态变化（PySide6 版）。

PySide6 控件需要一个存活的 QApplication 才能构造，qapp fixture
（tests/conftest.py）用 QT_QPA_PLATFORM=offscreen 提供无头环境。
问题清单的收集/筛选纯函数测试见 tests/test_result_rows.py，不重复。

熔断标签的可见性用 isHidden() 而非 isVisible() 断言：isVisible()
要求整条父级链都已 show()，无头单测里顶层窗口从未显示会恒为
False；isHidden() 只反映控件自身被显式 setVisible() 过的状态，不受
未显示父级的影响，因此才是这里该测的语义。

运行方式：
    python3 -m pytest tests/test_result_tab.py -v
"""
from pathlib import Path

import pandas as pd

from core.scoring import QualityReport
from core.verdict import LEVEL_FATAL, CheckResult, DimensionResult, \
    Finding
from ui.result_tab import ResultTab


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


def _report(fused: bool = False) -> QualityReport:
    """构造一份含一条 finding 的报告。

    Args:
        fused: 是否触发熔断。

    Returns:
        QualityReport 实例。
    """
    dims = [DimensionResult("B", [CheckResult(
        "坐标越界", LEVEL_FATAL, "1 处",
        [Finding(item="坐标越界", level=LEVEL_FATAL,
                detail="x=1.3", line_no=2, img_id=0)])])]
    reasons = ["坐标越界"] if fused else []
    return QualityReport("ds", dims, 40.0, 40, fused,
                         "fail" if fused else "pass", reasons)


def _images() -> pd.DataFrame:
    """构造一行 images_df。

    Returns:
        images_df。
    """
    return pd.DataFrame([{"img_id": 0, "img_path": "/abs/a.jpg"}])


def test_add_report_populates_dropdown_and_score(qapp) -> None:
    """加入报告后，数据集下拉与总分文案立即刷新。"""
    tab = ResultTab()
    tab.add_report("ds", _report(), _Result(_images()))
    assert tab._ds_dropdown.currentText() == "ds"
    assert "40" in tab._score_text.text()
    assert tab._table.rowCount() == 1


def test_add_report_shows_fuse_badge_when_fused(qapp) -> None:
    """熔断时红色标签可见，未熔断时隐藏。"""
    tab = ResultTab()
    tab.add_report("ds", _report(fused=True), _Result(_images()))
    assert tab._fuse_text.isHidden() is False
    assert "坐标越界" in tab._fuse_text.text()


def test_add_report_without_fuse_hides_badge(qapp) -> None:
    """未熔断时红色标签不可见。"""
    tab = ResultTab()
    tab.add_report("ds", _report(fused=False), _Result(_images()))
    assert tab._fuse_text.isHidden() is True


def test_clear_resets_dropdown_and_table(qapp) -> None:
    """clear 后下拉与表格都清空。"""
    tab = ResultTab()
    tab.add_report("ds", _report(), _Result(_images()))
    tab.clear()
    assert tab._ds_dropdown.count() == 0
    assert tab._table.rowCount() == 0


def test_render_marks_unlocatable_finding(qapp) -> None:
    """img_id 为负的问题不针对具体图片，预览提示对应文案。"""
    tab = ResultTab()
    tab.add_report("ds", _report(), _Result(_images()))
    tab._render({"img_id": "-1", "line_no": "0"})
    assert tab._preview_hint.text() == "该问题不针对具体图片"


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
