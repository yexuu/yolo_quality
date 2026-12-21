# -*- coding: utf-8 -*-
"""安全加固测试：处理来源不可信的数据集时不崩溃、不越界读写。"""
import csv
import logging

import cv2
import numpy as np

from cli import main
from config.defaults import MAX_CLASS_ID
from core.cleaning.apply import write_actions_csv
from core.csv_safe import escape_cell, unescape_cell
from core.discovery import discover_datasets, parse_data_yaml
from core.labels import parse_label_file
from core.review import REVIEW_FILE_NAME, ReviewKey, ReviewStore
from core.scanner import collect_pairs, scan_dataset


def _write_image(path, seed):
    """写一张带随机纹理的 JPEG。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.random.RandomState(seed).randint(
        0, 256, (64 + seed, 64 + seed, 3)).astype(np.uint8)
    cv2.imwrite(str(path), img)


def _make_dataset(root, with_yaml=True):
    """构造 4 图的最小数据集。"""
    root.mkdir(parents=True, exist_ok=True)
    if with_yaml:
        (root / "data.yaml").write_text(
            "nc: 2\nnames: ['a', 'b']\n", encoding="utf-8")
    for idx in range(1, 5):
        _write_image(root / "train" / "images" / f"{idx}.jpg", idx)
        label = root / "train" / "labels" / f"{idx}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return root


def _add_external_image(root, outside):
    """在数据集里放一个指向数据集目录之外的图片符号链接。"""
    _write_image(outside / "secret.jpg", 9)
    link = root / "train" / "images" / "ext.jpg"
    link.symlink_to(outside / "secret.jpg")
    (root / "train" / "labels" / "ext.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return link


# ===== 标注中的非有限数值 =====

def test_nonfinite_label_values_become_errors(tmp_path):
    """inf / nan / 溢出为 inf 的数值记为行错误，不抛异常。"""
    label = tmp_path / "a.txt"
    label.write_text(
        "inf 0.5 0.5 0.2 0.2\n"
        "nan 0.5 0.5 0.2 0.2\n"
        "1e400 0.5 0.5 0.2 0.2\n"
        "0 nan 0.5 0.2 0.2\n"
        "0 0.5 inf 0.2 0.2\n"
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    raws, _ = parse_label_file(label)
    assert [bool(r.error) for r in raws] == [True] * 5 + [False]


def test_scan_survives_nonfinite_labels(tmp_path):
    """含非有限数值的标注不会中断整次质检。"""
    root = _make_dataset(tmp_path / "ds")
    (root / "train" / "labels" / "1.txt").write_text(
        "inf 0.5 0.5 0.2 0.2\n0 nan 0.5 0.2 0.2\n", encoding="utf-8")
    assert main([str(root), "--workers", "2"]) == 0


# ===== 类别数上限 =====

def test_huge_class_id_is_a_line_error(tmp_path):
    """类别号超过上限记为行错误，不进入类别数推断。"""
    label = tmp_path / "a.txt"
    label.write_text(
        f"{MAX_CLASS_ID + 1} 0.5 0.5 0.2 0.2\n"
        f"{MAX_CLASS_ID} 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    raws, _ = parse_label_file(label)
    assert "上限" in raws[0].error
    assert raws[1].error == ""


def test_inferred_nc_is_bounded(tmp_path):
    """无 data.yaml 时，推断出的类别数不会被巨大类别号撑爆。"""
    root = _make_dataset(tmp_path / "ds", with_yaml=False)
    (root / "train" / "labels" / "1.txt").write_text(
        "999999999999 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    spec = discover_datasets(root)[0][0]
    result = scan_dataset(spec, workers=2)
    assert result.spec.nc == 1
    assert len(result.spec.class_names) == 1


def test_data_yaml_huge_nc_falls_back_to_names(tmp_path):
    """data.yaml 的 nc 超过上限时改用 names 的个数。"""
    (tmp_path / "data.yaml").write_text(
        "nc: 1000000000000\nnames: ['a', 'b']\n", encoding="utf-8")
    assert parse_data_yaml(tmp_path) == (["a", "b"], 2, "data.yaml")


# ===== CSV 公式注入 =====

def test_escape_cell_neutralises_formula_prefixes():
    """以公式触发字符开头的单元格加单引号前缀，其余原样。"""
    for text in ("=1+1", "+cmd", "-1 0.5", "@SUM(A1)", "\tx", "\rx"):
        assert escape_cell(text) == "'" + text
    assert escape_cell("0 0.5 0.5") == "0 0.5 0.5"
    assert escape_cell("-3.5") == "-3.5"
    assert escape_cell(7) == 7


def test_escape_cell_roundtrip():
    """转义可逆，本身以单引号开头的内容也不会被还原错。"""
    for text in ("=1+1", "'=1+1", "'abc", "abc", "", "-x", "-3.5"):
        assert unescape_cell(escape_cell(text)) == text


def test_actions_csv_escapes_label_text(tmp_path):
    """清洗明细里的标注原文不会被表格软件当成公式。"""
    out = tmp_path / "_clean_actions.csv"
    write_actions_csv(out, [{
        "rule_id": "bad_format", "kind": "drop",
        "rel_path": "=HYPERLINK(1).txt", "line_no": "1",
        "old_text": "=cmd|' /C calc'!A0", "new_text": ""}])
    with open(out, encoding="utf-8", newline="") as fh:
        row = next(csv.DictReader(fh))
    assert row["old_text"].startswith("'=")
    assert row["rel_path"].startswith("'=")


def test_review_file_escapes_and_restores_keys(tmp_path):
    """复核文件落盘时转义，加载时还原，键保持不变。"""
    key = ReviewKey("=evil.jpg", "模糊", 0)
    store = ReviewStore.load(tmp_path)
    store.set_dismissed(key, True)
    store.save()
    text = (tmp_path / REVIEW_FILE_NAME).read_text(encoding="utf-8-sig")
    assert "'=evil.jpg" in text
    assert ReviewStore.load(tmp_path).is_dismissed(key) is True


# ===== 复核文件的临时文件 =====

def test_review_save_does_not_follow_planted_symlink(tmp_path):
    """数据集里预埋的 .tmp 符号链接不会让保存覆盖别处的文件。"""
    root = tmp_path / "ds"
    root.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me", encoding="utf-8")
    (root / "quality_review.csv.tmp").symlink_to(victim)
    store = ReviewStore.load(root)
    store.set_dismissed(ReviewKey("images/a.jpg", "模糊", 0), True)
    store.save()
    assert victim.read_text(encoding="utf-8") == "keep me"
    saved = root / REVIEW_FILE_NAME
    assert saved.is_file() and not saved.is_symlink()
    assert saved.stat().st_mode & 0o044 == 0o044
    assert sorted(p.name for p in root.iterdir()) == [
        REVIEW_FILE_NAME, "quality_review.csv.tmp"]


# ===== 指向数据集目录之外的符号链接 =====

def test_external_link_allowed_by_default_with_warning(
        tmp_path, caplog):
    """默认行为不变：目录外的链接照常扫描，但日志给出告警。"""
    root = _make_dataset(tmp_path / "ds")
    link = _add_external_image(root, tmp_path / "outside")
    spec = discover_datasets(root)[0][0]
    with caplog.at_level(logging.WARNING):
        pairs = collect_pairs(spec)
    assert link in [p[1] for p in pairs]
    assert "--no-external-links" in caplog.text


def test_external_link_skipped_when_disallowed(tmp_path):
    """关闭后，图或标注指向目录外的一律跳过。"""
    root = _make_dataset(tmp_path / "ds")
    link = _add_external_image(root, tmp_path / "outside")
    outside_label = tmp_path / "outside" / "2.txt"
    outside_label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    inner_label = root / "train" / "labels" / "2.txt"
    inner_label.unlink()
    inner_label.symlink_to(outside_label)
    spec = discover_datasets(root)[0][0]
    spec.allow_external_links = False
    names = sorted(p[1].name for p in collect_pairs(spec))
    assert link.name not in names
    assert names == ["1.jpg", "3.jpg", "4.jpg"]


def test_internal_link_kept_when_disallowed(tmp_path):
    """指向数据集目录之内的链接不受影响。"""
    root = _make_dataset(tmp_path / "ds")
    (root / "train" / "images" / "alias.jpg").symlink_to(
        root / "train" / "images" / "1.jpg")
    spec = discover_datasets(root)[0][0]
    spec.allow_external_links = False
    assert "alias.jpg" in [p[1].name for p in collect_pairs(spec)]


def test_cli_no_external_links_keeps_them_out_of_product(tmp_path):
    """--no-external-links：目录外的图与 data.yaml 都不进产物。"""
    root = _make_dataset(tmp_path / "ds", with_yaml=False)
    _add_external_image(root, tmp_path / "outside")
    outside_yaml = tmp_path / "outside" / "data.yaml"
    outside_yaml.write_text(
        "nc: 2\nnames: ['a', 'b']\n", encoding="utf-8")
    (root / "data.yaml").symlink_to(outside_yaml)
    out = tmp_path / "out"
    assert main([str(root), "--clean", "--no-external-links",
                 "--clean-out", str(out)]) == 0
    files = sorted(p.name for p in out.rglob("*") if p.is_file())
    assert "ext.jpg" not in files and "ext.txt" not in files
    assert "data.yaml" not in files
    assert "1.jpg" in files


def test_cli_default_still_cleans_external_links(tmp_path):
    """不加参数时，用符号链接组织的数据集照常清洗。"""
    root = _make_dataset(tmp_path / "ds")
    _add_external_image(root, tmp_path / "outside")
    out = tmp_path / "out"
    assert main([str(root), "--clean",
                 "--clean-out", str(out)]) == 0
    assert (out / "train" / "images" / "ext.jpg").is_file()


# ===== 第二轮：发现阶段与复核时间戳 =====

def test_batch_mode_skips_externally_linked_dataset(tmp_path):
    """批量模式下，本身是目录外链接的子数据集在关闭外链时被跳过。"""
    parent = tmp_path / "parent"
    _make_dataset(parent / "ds_ok")
    _make_dataset(tmp_path / "outside_ds")
    (parent / "ds_link").symlink_to(
        tmp_path / "outside_ds", target_is_directory=True)
    specs, skipped = discover_datasets(
        parent, allow_external_links=False)
    assert [s.name for s in specs] == ["ds_ok"]
    assert parent / "ds_link" in skipped
    assert all(s.allow_external_links is False for s in specs)
    both, _ = discover_datasets(parent)
    assert [s.name for s in both] == ["ds_link", "ds_ok"]


def test_external_data_yaml_not_read_when_disallowed(tmp_path):
    """关闭外链时，指向目录外的 data.yaml 在发现阶段就不读取。"""
    root = _make_dataset(tmp_path / "ds", with_yaml=False)
    outside = tmp_path / "outside.yaml"
    outside.write_text(
        "nc: 2\nnames: ['secret1', 'secret2']\n", encoding="utf-8")
    (root / "data.yaml").symlink_to(outside)
    spec = discover_datasets(root, allow_external_links=False)[0][0]
    assert spec.class_names == []
    assert spec.nc_source == "inferred"
    assert discover_datasets(root)[0][0].class_names == [
        "secret1", "secret2"]


def test_review_timestamp_is_escaped_on_rewrite(tmp_path):
    """数据集自带的复核文件里，时间戳列的公式不会被原样写回。"""
    (tmp_path / REVIEW_FILE_NAME).write_text(
        "file,item,line_no,verdict,reviewed_at\n"
        "images/a.jpg,模糊,0,not_issue,=cmd()\n", encoding="utf-8")
    store = ReviewStore.load(tmp_path)
    store.save()
    text = (tmp_path / REVIEW_FILE_NAME).read_text(encoding="utf-8-sig")
    assert ",'=cmd()" in text
    again = ReviewStore.load(tmp_path)
    again.save()
    assert (tmp_path / REVIEW_FILE_NAME).read_text(
        encoding="utf-8-sig") == text
