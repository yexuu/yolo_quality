# -*- coding: utf-8 -*-
"""按场景分组重划分：决定每张保留图的新划分与输出路径。

使用方法：
    from core.cleaning.resplit import plan_resplit
    moves = plan_resplit(result, kept_ids, thresholds)
    img_rel, label_rel = moves[img_id]

设计说明：本模块只算路径，不碰磁盘。分组来自 core/scenes.py，与
质检项「跨划分场景泄漏」是同一份逻辑，因此重划分之后该项必然归零。
同一场景组整体进同一个划分；比例与随机种子固定，使同一输入每次
得到相同结果，清洗因此可重现。
"""
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from config.defaults import RESPLIT_RATIOS, RESPLIT_SEED
from core.scenes import build_scene_groups

logger = logging.getLogger(__name__)

SPLIT_NAMES: Tuple[str, ...] = ("train", "val", "test")

Move = Tuple[Path, Optional[Path]]


def assign_splits(groups: List[List[int]]) -> Dict[int, str]:
    """把场景组分配到 train / val / test。

    大组优先，每次放入「目标占比 − 当前占比」最大的划分：先放大组
    能让小组去填补剩余缺口，最终占比最接近目标。

    Args:
        groups: 场景组列表，每组为 img_id 列表。

    Returns:
        img_id 到划分名的映射。
    """
    ordered = sorted((sorted(g) for g in groups if g),
                     key=lambda g: g[0])
    random.Random(RESPLIT_SEED).shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    total = sum(len(g) for g in ordered)
    counts = [0] * len(SPLIT_NAMES)
    assignment: Dict[int, str] = {}
    for group in ordered:
        gaps = [RESPLIT_RATIOS[k] - counts[k] / total
                for k in range(len(SPLIT_NAMES))]
        target = gaps.index(max(gaps))
        counts[target] += len(group)
        for img_id in group:
            assignment[img_id] = SPLIT_NAMES[target]
    return assignment


def _split_dirs(spec: object, split: str) -> Tuple[Path, Path]:
    """取某个划分的图片目录与标注目录（相对数据集根）。

    源数据集已有该划分时沿用其实际目录（如 valid）；没有时按布局
    生成规范名目录。扁平布局重划分后变为 images/<划分>/ 形式。

    Args:
        spec: DatasetSpec 实例。
        split: 规范划分名。

    Returns:
        (图片目录, 标注目录)，均为相对路径。
    """
    root = Path(spec.root)
    if split in spec.splits:
        images_dir, labels_dir = spec.splits[split]
        return (Path(images_dir).relative_to(root),
                Path(labels_dir).relative_to(root))
    if spec.layout == "split_outer":
        return Path(split) / "images", Path(split) / "labels"
    return Path("images") / split, Path("labels") / split


def _free_name(inner: Path, old_split: str, img_id: int,
               dirs: Tuple[Path, Path], taken: Set[Path]) -> Path:
    """为一张图挑一个在目标划分里不冲突的相对文件名。

    不同划分里的同名文件被分到同一划分时，后到者的主干加上
    「__原划分」；仍冲突再加 img_id。图片与标注路径任一被占都算
    冲突，保证两者始终同名。

    Args:
        inner: 图片在原划分图片目录下的相对路径。
        old_split: 原划分名。
        img_id: 图片编号。
        dirs: 目标划分的 (图片目录, 标注目录)。
        taken: 已占用的输出相对路径集合。

    Returns:
        不冲突的图片相对路径（相对目标图片目录）。
    """
    candidates = (
        inner,
        inner.with_name(f"{inner.stem}__{old_split}{inner.suffix}"),
        inner.with_name(
            f"{inner.stem}__{old_split}_{img_id}{inner.suffix}"),
    )
    for candidate in candidates:
        if (dirs[0] / candidate not in taken and
                dirs[1] / candidate.with_suffix(".txt") not in taken):
            return candidate
    return candidates[-1]


def plan_resplit(result: object, kept_ids: Set[int],
                 thresholds: Dict) -> Dict[int, Move]:
    """为保留下来的图计算重划分后的输出路径。

    Args:
        result: ScanResult 实例。
        kept_ids: 未被其他规则删除的 img_id 集合。
        thresholds: 阈值字典，须与质检时用的是同一份。

    Returns:
        img_id 到 (图片输出相对路径, 标注输出相对路径) 的映射；
        该图没有标注路径时第二项为 None。

    Raises:
        ValueError: 自定义来源正则非法。
    """
    spec = result.spec
    images = result.images_df
    kept = images[images["img_id"].isin(kept_ids)]
    groups = build_scene_groups(
        kept, getattr(result, "px_samples", None), thresholds)
    members: Dict[int, List[int]] = {}
    for img_id, gid in groups.group_of.items():
        members.setdefault(gid, []).append(img_id)
    assignment = assign_splits(list(members.values()))

    moves: Dict[int, Move] = {}
    taken: Set[Path] = set()
    rows = kept.sort_values("img_id")
    for img_id, old_split, img_path, label_path in zip(
            rows["img_id"], rows["split"], rows["img_path"],
            rows["label_path"]):
        img_id = int(img_id)
        dirs = _split_dirs(spec, assignment[img_id])
        inner = Path(str(img_path)).relative_to(
            spec.splits[str(old_split)][0])
        name = _free_name(inner, str(old_split), img_id, dirs, taken)
        img_rel = dirs[0] / name
        label_rel = dirs[1] / name.with_suffix(".txt")
        taken.update((img_rel, label_rel))
        moves[img_id] = (img_rel,
                         label_rel if str(label_path) else None)
    counts = {s: sum(v == s for v in assignment.values())
              for s in SPLIT_NAMES}
    logger.info("按场景重划分：%d 张图 / %d 个场景组，划分 %s",
                len(moves), len(members), counts)
    return moves
