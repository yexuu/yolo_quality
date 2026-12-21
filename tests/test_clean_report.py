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
