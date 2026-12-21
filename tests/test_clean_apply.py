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


def test_moved_image_lands_at_dst_rel(tmp_path):
    """带 dst_rel 的 link 动作只在新路径产生文件，并留下 move 审计。"""
    src = _src_file(tmp_path, "images/val/a.jpg", "IMG")
    plan = _plan(tmp_path, [FileAction(
        src=src, rel_path=Path("images/val/a.jpg"), kind=KIND_LINK,
        rule_ids=["scene_resplit"],
        dst_rel=Path("images/train/a.jpg"))])
    stats, rows = apply_plan(plan)
    dst = tmp_path / "dst"
    assert (dst / "images/train/a.jpg").read_text() == "IMG"
    assert not (dst / "images/val/a.jpg").exists()
    assert rows == [{"rule_id": "scene_resplit", "kind": "move",
                     "rel_path": "images/val/a.jpg", "line_no": "0",
                     "old_text": "",
                     "new_text": "images/train/a.jpg"}]
    assert stats.by_rule["scene_resplit"]["moved_files"] == 1
    assert stats.images_kept == 1


def test_moved_label_rewrite_lands_at_dst_rel(tmp_path):
    """带 dst_rel 的 rewrite 动作把改写后的内容写到新路径。"""
    src = _src_file(tmp_path, "labels/val/a.txt",
                    "0 0.5 0.5 0.2 0.2\n1 0.5 0.5 0.0 0.2\n")
    plan = _plan(tmp_path, [FileAction(
        src=src, rel_path=Path("labels/val/a.txt"),
        kind=KIND_REWRITE, rule_ids=["scene_resplit", "zero_wh"],
        line_actions=[LineAction(line_no=2, rule_id="zero_wh",
                                 kind=KIND_DROP)],
        dst_rel=Path("labels/train/a.txt"))])
    _, rows = apply_plan(plan)
    dst = tmp_path / "dst"
    assert (dst / "labels/train/a.txt").read_text(
        encoding="utf-8") == "0 0.5 0.5 0.2 0.2\n"
    assert not (dst / "labels/val/a.txt").exists()
    kinds = [(r["kind"], r["rel_path"]) for r in rows]
    assert (KIND_DROP, "labels/val/a.txt") in kinds
    assert ("move", "labels/val/a.txt") in kinds


def test_no_dst_rel_no_move_row(tmp_path):
    """没有 dst_rel 的动作不产生 move 审计行。"""
    src = _src_file(tmp_path, "images/train/a.jpg", "IMG")
    plan = _plan(tmp_path, [FileAction(
        src=src, rel_path=Path("images/train/a.jpg"),
        kind=KIND_LINK)])
    stats, rows = apply_plan(plan)
    assert rows == []
    assert "scene_resplit" not in stats.by_rule


def test_rewrite_transcodes_gbk_to_utf8(tmp_path):
    """encoding 规则的重写必须真正转码，而不是替换成 U+FFFD。

    rewrite 用 utf-8 硬读会把 GBK 字节变成替换字符，等于把「修
    编码」做成了「毁内容」，且测试若只看行数完全发现不了。
    """
    src = tmp_path / "src" / "train" / "labels" / "1.txt"
    src.parent.mkdir(parents=True)
    src.write_bytes("0 0.1 0.1 0.1 0.1  # 中文注释\n".encode("gbk"))
    plan = _plan(tmp_path, [FileAction(
        src=src, rel_path=Path("train/labels/1.txt"),
        kind=KIND_REWRITE, rule_ids=["encoding"])])
    apply_plan(plan)
    out = tmp_path / "dst" / "train/labels/1.txt"
    assert out.read_text(encoding="utf-8") == \
        "0 0.1 0.1 0.1 0.1  # 中文注释\n"


def test_rewrite_strips_utf8_bom(tmp_path):
    """带 BOM 的 UTF-8 文件重写后不再带 BOM。"""
    src = tmp_path / "src" / "train" / "labels" / "2.txt"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"\xef\xbb\xbf0 0.1 0.1 0.1 0.1\n")
    plan = _plan(tmp_path, [FileAction(
        src=src, rel_path=Path("train/labels/2.txt"),
        kind=KIND_REWRITE, rule_ids=["encoding"])])
    apply_plan(plan)
    out = tmp_path / "dst" / "train/labels/2.txt"
    assert out.read_bytes() == b"0 0.1 0.1 0.1 0.1\n"
