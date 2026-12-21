# -*- coding: utf-8 -*-
"""页③ 的测试：纯函数 + CleanTab 控件树（PySide6 版）。

PySide6 控件需要一个存活的 QApplication 才能构造，qapp fixture
（tests/conftest.py）用 QT_QPA_PLATFORM=offscreen 提供无头环境；
依赖真实用户交互的输出目录选择回调不做单测（原因同
test_config_tab.py）。

运行方式：
    python3 -m pytest tests/test_clean_tab.py -v
"""
from pathlib import Path

from core.cleaning.rules import CLEAN_RULES
from ui.clean_tab import CleanTab, default_rule_states, format_summary


def test_states_cover_every_rule() -> None:
    """每条规则都有默认状态，界面不写死规则清单。"""
    states = default_rule_states()
    assert set(states) == {r.rule_id for r in CLEAN_RULES}


def test_states_follow_rule_defaults() -> None:
    """默认勾选状态取自规则表的 default_on。"""
    states = default_rule_states()
    for rule in CLEAN_RULES:
        assert states[rule.rule_id] == rule.default_on


def test_summary_mentions_every_number() -> None:
    """统计文案含全部四个数字。"""
    text = format_summary({"file_total": 50, "skipped": 3,
                           "rewritten": 7, "lines_dropped": 12})
    for value in ("50", "3", "7", "12"):
        assert value in text


def test_rule_chips_default_from_rules_table(qapp) -> None:
    """规则 Chip 默认勾选状态取自 CLEAN_RULES.default_on。"""
    tab = CleanTab(on_preview=lambda: None, on_apply=lambda: None)
    states = default_rule_states()
    for rule_id, chip in tab._rule_chips.items():
        assert chip.isChecked() == states[rule_id]


def test_selecting_rule_invalidates_existing_plan(qapp) -> None:
    """规则一变，已有预览立刻作废、执行按钮重新禁用。"""
    tab = CleanTab(on_preview=lambda: None, on_apply=lambda: None)
    tab._plan = object()
    tab._apply_btn.setEnabled(True)
    tab._invalidate_plan()
    assert tab._plan is None
    assert tab._apply_btn.isEnabled() is False


def test_enabled_rules_reflects_chip_selection(qapp) -> None:
    """enabled_rules 只返回勾选中的规则。"""
    tab = CleanTab(on_preview=lambda: None, on_apply=lambda: None)
    first_rule = CLEAN_RULES[0].rule_id
    tab._rule_chips[first_rule].setChecked(False)
    assert first_rule not in tab.enabled_rules()


def test_out_dir_strips_whitespace(qapp) -> None:
    """输出目录去除首尾空白。"""
    tab = CleanTab(on_preview=lambda: None, on_apply=lambda: None)
    tab._out_field.setText("  /tmp/out  ")
    assert tab.out_dir() == Path("/tmp/out")


def test_dataset_name_tracks_set_dataset(qapp, tmp_path: Path) -> None:
    """set_dataset 后 dataset_name 返回该名字，未设置时为 None。"""
    from core.discovery import discover_datasets
    from core.pipeline import inspect_one
    from tests.test_worker import _build

    tab = CleanTab(on_preview=lambda: None, on_apply=lambda: None)
    assert tab.dataset_name() is None
    specs, _ = discover_datasets(_build(tmp_path))
    result, report = inspect_one(specs[0], workers=2)
    tab.set_dataset("ds", result, report)
    assert tab.dataset_name() == "ds"
