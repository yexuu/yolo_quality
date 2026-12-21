# -*- coding: utf-8 -*-
"""按场景分组重划分测试：划分分配、输出路径、计划组装。

运行方式：
    python -m pytest tests/test_clean_resplit.py -v
"""
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from core.cleaning.plan import KIND_SKIP, build_plan
from core.cleaning.resplit import assign_splits, plan_resplit
from core.discovery import DatasetSpec, discover_datasets

_HASH = 0x0F0F0F0F0F0F0F0F


class _Result:
    """最小 ScanResult 替身，spec 用真实的 DatasetSpec。"""

    def __init__(self, spec: DatasetSpec, images: pd.DataFrame) -> None:
        self.images_df = images
        self.boxes_df = pd.DataFrame()
        self.orphan_labels: List[Path] = []
        self.task_type = "detect"
        self.spec = spec
        self.px_samples = None


def _build(root: Path, files: List[Tuple[str, str]],
           with_label: bool = True) -> _Result:
    """按 (图片相对路径, 标注相对路径) 列表摆出数据集并组装替身。

    每张图的 pHash 互不相近（各差 20 位以上），因此只有文件名里的
    视频来源会把图绑在一起。
    """
    rows = []
    for img_id, (img_rel, lbl_rel) in enumerate(files):
        img, lbl = root / img_rel, root / lbl_rel
        img.parent.mkdir(parents=True, exist_ok=True)
        lbl.parent.mkdir(parents=True, exist_ok=True)
        img.write_bytes(b"\xff\xd8\xff" + bytes([img_id]))
        if with_label:
            lbl.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        rows.append({"img_path": str(img), "label_path": str(lbl)})
    specs, _ = discover_datasets(root)
    spec = specs[0]
    by_dir = {images_dir: split
              for split, (images_dir, _) in spec.splits.items()}
    for img_id, row in enumerate(rows):
        path = Path(row["img_path"])
        split = next(s for d, s in by_dir.items()
                     if d in path.parents)
        row.update({
            "img_id": img_id, "split": split, "md5": f"m{img_id}",
            "phash": _HASH ^ (((1 << 20) - 1) << (img_id * 20 % 44)),
            "entropy": 7.0, "is_corrupt": False,
            "has_label_file": with_label, "box_count": 1})
    return _Result(spec, pd.DataFrame(rows))


def _inner(split: str, name: str) -> Tuple[str, str]:
    """images/<划分>/ 布局下的一对路径。"""
    return (f"images/{split}/{name}.jpg", f"labels/{split}/{name}.txt")


def _moves(result: _Result) -> Dict[int, Tuple[Path, object]]:
    """对全部图做重划分。"""
    kept = {int(v) for v in result.images_df["img_id"]}
    return plan_resplit(result, kept, {})


# ---------- 划分分配 ----------

def test_assign_keeps_group_together_and_hits_ratio() -> None:
    """每组整体进同一划分，占比接近 8:1:1。"""
    groups = [list(range(g * 10, g * 10 + 10)) for g in range(100)]
    got = assign_splits(groups)
    for group in groups:
        assert len({got[i] for i in group}) == 1
    counts = {s: sum(v == s for v in got.values())
              for s in ("train", "val", "test")}
    assert 780 <= counts["train"] <= 820
    assert 80 <= counts["val"] <= 120
    assert 80 <= counts["test"] <= 120


def test_assign_is_deterministic() -> None:
    """同一输入每次结果相同，与组的传入顺序无关。"""
    groups = [[i, i + 100] for i in range(50)]
    assert assign_splits(groups) == assign_splits(groups[::-1])


def test_assign_single_giant_group() -> None:
    """只有一个组时全部进 train，不报错。"""
    got = assign_splits([list(range(50))])
    assert set(got.values()) == {"train"}


def test_assign_empty() -> None:
    """没有组时返回空映射。"""
    assert assign_splits([]) == {}


# ---------- 输出路径 ----------

def test_paths_split_inner(tmp_path: Path) -> None:
    """images/<划分>/ 布局：同视频的帧连同标注落到同一划分目录。"""
    result = _build(tmp_path, [_inner("train", "v_frame1"),
                               _inner("val", "v_frame2")])
    moves = _moves(result)
    assert moves[0] == (Path("images/train/v_frame1.jpg"),
                        Path("labels/train/v_frame1.txt"))
    assert moves[1] == (Path("images/train/v_frame2.jpg"),
                        Path("labels/train/v_frame2.txt"))


def test_paths_split_outer(tmp_path: Path) -> None:
    """<划分>/images/ 布局保持外层划分的形式。"""
    result = _build(tmp_path, [
        ("train/images/v_frame1.jpg", "train/labels/v_frame1.txt"),
        ("val/images/v_frame2.jpg", "val/labels/v_frame2.txt")])
    moves = _moves(result)
    assert moves[1] == (Path("train/images/v_frame2.jpg"),
                        Path("train/labels/v_frame2.txt"))


def test_paths_flat_layout(tmp_path: Path) -> None:
    """扁平布局重划分后变为 images/<划分>/ 形式。"""
    result = _build(tmp_path, [
        ("images/v_frame1.jpg", "labels/v_frame1.txt"),
        ("images/v_frame2.jpg", "labels/v_frame2.txt")])
    moves = _moves(result)
    assert moves[0] == (Path("images/train/v_frame1.jpg"),
                        Path("labels/train/v_frame1.txt"))
    assert moves[1][0] == Path("images/train/v_frame2.jpg")


def test_paths_keep_existing_alias_dir(tmp_path: Path) -> None:
    """源数据集用 valid 作目录名时，分到 val 的图仍落在 valid 下。"""
    files = [_inner("train", f"solo{i}") for i in range(8)]
    files += [_inner("valid", "x1"), _inner("valid", "x2")]
    moves = _moves(_build(tmp_path, files))
    tops = {m[0].parts[1] for m in moves.values()}
    assert "val" not in tops
    assert "valid" in tops


def test_paths_new_split_uses_canonical_name(tmp_path: Path) -> None:
    """源里没有的划分用规范名 test。"""
    files = [_inner("train", f"solo{i}") for i in range(20)]
    moves = _moves(_build(tmp_path, files))
    tops = {m[0].parts[1] for m in moves.values()}
    assert tops == {"train", "val", "test"}


def test_paths_keep_subdirs(tmp_path: Path) -> None:
    """划分目录下的子目录层级原样保留。"""
    result = _build(tmp_path, [
        ("images/train/cam1/v_frame1.jpg",
         "labels/train/cam1/v_frame1.txt"),
        ("images/val/cam1/v_frame2.jpg",
         "labels/val/cam1/v_frame2.txt")])
    moves = _moves(result)
    assert moves[1] == (Path("images/train/cam1/v_frame2.jpg"),
                        Path("labels/train/cam1/v_frame2.txt"))


def test_same_name_collision_gets_split_suffix(tmp_path: Path) -> None:
    """不同划分的同名文件分到同一划分时改名保留，不互相覆盖。"""
    result = _build(tmp_path, [_inner("train", "v_frame1"),
                               _inner("val", "v_frame1")])
    moves = _moves(result)
    assert moves[0] == (Path("images/train/v_frame1.jpg"),
                        Path("labels/train/v_frame1.txt"))
    assert moves[1] == (Path("images/train/v_frame1__val.jpg"),
                        Path("labels/train/v_frame1__val.txt"))


def test_only_kept_images_are_assigned(tmp_path: Path) -> None:
    """不在保留集合里的图不出现在结果中。"""
    result = _build(tmp_path, [_inner("train", "a"),
                               _inner("val", "b")])
    assert set(plan_resplit(result, {1}, {})) == {1}


# ---------- 计划组装 ----------

def _leaky(tmp_path: Path) -> _Result:
    """同一视频两帧分在 train 与 val，另有 8 张独立图在 train。"""
    files = [_inner("train", "v_frame1"), _inner("val", "v_frame2")]
    files += [_inner("train", f"solo{i}") for i in range(8)]
    return _build(tmp_path / "ds", files)


def test_resplit_off_leaves_dst_rel_none(tmp_path: Path) -> None:
    """不启用规则时没有任何文件改路径。"""
    plan = build_plan(_leaky(tmp_path), tmp_path / "out",
                      ["coord_oob"], {})
    assert all(a.dst_rel is None for a in plan.file_actions)


def test_resplit_on_moves_image_and_label_together(
        tmp_path: Path) -> None:
    """启用后同视频两帧进同一划分，标注跟着图走并标注归因。"""
    plan = build_plan(_leaky(tmp_path), tmp_path / "out",
                      ["scene_resplit"], {})
    by_rel = {a.rel_path.as_posix(): a for a in plan.file_actions}
    img = by_rel["images/val/v_frame2.jpg"]
    lbl = by_rel["labels/val/v_frame2.txt"]
    assert img.dst_rel == Path("images/train/v_frame2.jpg")
    assert lbl.dst_rel == Path("labels/train/v_frame2.txt")
    assert img.rule_ids == ["scene_resplit"]
    assert lbl.rule_ids == ["scene_resplit"]
    stay = by_rel["images/train/v_frame1.jpg"]
    assert stay.dst_rel is None
    assert stay.rule_ids == []


def test_resplit_output_paths_unique(tmp_path: Path) -> None:
    """重划分后全部输出路径互不相同。"""
    plan = build_plan(_leaky(tmp_path), tmp_path / "out",
                      ["scene_resplit"], {})
    outs = [(a.dst_rel or a.rel_path) for a in plan.file_actions
            if a.kind != KIND_SKIP]
    assert len(outs) == len(set(outs))


def test_resplit_ignores_dropped_images(tmp_path: Path) -> None:
    """被其他规则删除的图不参与重划分，仍是跳过。"""
    result = _leaky(tmp_path)
    result.images_df.loc[1, "md5"] = "m0"
    plan = build_plan(result, tmp_path / "out",
                      ["split_leak", "scene_resplit"], {})
    by_rel = {a.rel_path.as_posix(): a for a in plan.file_actions}
    dropped = by_rel["images/val/v_frame2.jpg"]
    assert dropped.kind == KIND_SKIP
    assert dropped.dst_rel is None
    assert dropped.rule_ids == ["split_leak"]


def test_resplit_image_without_label_file(tmp_path: Path) -> None:
    """没有标注文件的图只移动图片，不产生标注动作。"""
    result = _build(tmp_path / "ds",
                    [_inner("train", "v_frame1"),
                     _inner("val", "v_frame2")], with_label=False)
    result.images_df["label_path"] = ""
    plan = build_plan(result, tmp_path / "out", ["scene_resplit"], {})
    assert all(a.rel_path.suffix == ".jpg" for a in plan.file_actions)
