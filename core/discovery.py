# -*- coding: utf-8 -*-
"""数据集目录发现与布局识别。

使用方法：
    from core.discovery import detect_layout
    result = detect_layout(Path("/path/to/dataset"))
    if result is not None:
        layout, splits = result
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from config.defaults import (
    MAX_CLASS_ID,
    SPLIT_ALIASES,
    SUPPORT_IMG_EXTS,
)

logger = logging.getLogger(__name__)

SplitMap = Dict[str, Tuple[Path, Path]]


def _has_image_file(directory: Path) -> bool:
    """判断目录下是否直接含有受支持的图片文件。

    Args:
        directory: 待检查的目录。

    Returns:
        含有至少一个图片文件返回 True。
    """
    if not directory.is_dir():
        return False
    try:
        for entry in directory.iterdir():
            if (entry.is_file()
                    and entry.suffix.lower() in SUPPORT_IMG_EXTS):
                return True
    except OSError as exc:
        logger.warning("读取目录失败 %s：%s", directory, exc)
    return False


def _normalize_split(name: str) -> Optional[str]:
    """把划分目录名归一化为 train / val / test。

    Args:
        name: 原始目录名，大小写不敏感。

    Returns:
        归一化后的划分名；不是已知划分名时返回 None。
    """
    return SPLIT_ALIASES.get(name.strip().lower())


def _detect_flat(root: Path) -> Optional[SplitMap]:
    """识别 L1 扁平布局：images/ 与 labels/ 直接含文件。

    Args:
        root: 数据集根目录。

    Returns:
        识别成功返回 {"all": (图片目录, 标注目录)}，否则 None。
    """
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        return None
    if not _has_image_file(images_dir):
        return None
    return {"all": (images_dir, labels_dir)}


def _detect_split_inner(root: Path) -> Optional[SplitMap]:
    """识别 L2 布局：images/train、labels/train。

    train 划分为必需项，test、val 可缺省；train 缺失时视为不
    匹配该布局。

    Args:
        root: 数据集根目录。

    Returns:
        识别成功返回划分映射，否则 None。
    """
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        return None
    splits: SplitMap = {}
    for entry in sorted(images_dir.iterdir()):
        if not entry.is_dir():
            continue
        split = _normalize_split(entry.name)
        if split is None:
            continue
        label_sub = labels_dir / entry.name
        if label_sub.is_dir():
            splits[split] = (entry, label_sub)
    if "train" not in splits:
        return None
    return splits


def _detect_split_outer(root: Path) -> Optional[SplitMap]:
    """识别 L3 布局：train/images、train/labels。

    train 划分为必需项，test、val 可缺省；train 缺失时视为不
    匹配该布局。

    Args:
        root: 数据集根目录。

    Returns:
        识别成功返回划分映射，否则 None。
    """
    splits: SplitMap = {}
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        split = _normalize_split(entry.name)
        if split is None:
            continue
        images_dir = entry / "images"
        labels_dir = entry / "labels"
        if images_dir.is_dir() and labels_dir.is_dir():
            splits[split] = (images_dir, labels_dir)
    if "train" not in splits:
        return None
    return splits


def detect_layout(root: Path) -> Optional[Tuple[str, SplitMap]]:
    """识别数据集内部布局。

    依次尝试 L2（划分在内）、L3（划分在外）、L1（扁平）。先试
    L2/L3 是因为扁平判据更宽松，放最后可避免误判。L2/L3 均要求
    train 划分必须存在，test、val 可缺省；仅有 test 或仅有 val
    的目录不识别为该布局。

    Args:
        root: 数据集根目录。

    Returns:
        (布局名, 划分映射)。布局名为 "flat" / "split_inner" /
        "split_outer"。无法识别任何布局时返回 None。

    Raises:
        无。目录不可读时记录日志并返回 None，不向上抛出异常。
    """
    if not root.is_dir():
        logger.warning("目录不存在或不可读：%s", root)
        return None
    candidates = (
        ("split_inner", _detect_split_inner),
        ("split_outer", _detect_split_outer),
        ("flat", _detect_flat),
    )
    for layout, detector in candidates:
        try:
            splits = detector(root)
        except OSError as exc:
            logger.warning("读取目录失败 %s：%s", root, exc)
            return None
        if splits:
            logger.info("识别布局 %s：%s（划分 %s）", root.name,
                        layout, sorted(splits.keys()))
            return layout, splits
    logger.info("无法识别布局：%s", root)
    return None


@dataclass
class DatasetSpec:
    """归一化后的数据集描述，下游模块不感知布局差异。

    Attributes:
        root: 数据集根目录。
        name: 显示名，取根目录名。
        layout: "flat" / "split_inner" / "split_outer"。
        splits: 划分名到 (图片目录, 标注目录) 的映射。
        class_names: 类别名列表，data.yaml 缺失时为空。
        nc: 类别总数，缺失时为 0，扫描后由调用方回填。
        nc_source: "data.yaml" 或 "inferred"。
        extra_dirs: 未被识别为划分的其余同级目录。
        allow_external_links: 是否读取经符号链接指向数据集目录之外
            的文件。默认 True（用链接组织数据集是常见做法）；处理
            来源不可信的数据集时置 False，这类文件一律跳过。
    """

    root: Path
    name: str
    layout: str
    splits: SplitMap
    class_names: List[str] = field(default_factory=list)
    nc: int = 0
    nc_source: str = "inferred"
    extra_dirs: List[Path] = field(default_factory=list)
    allow_external_links: bool = True


YAML_NAMES = ("data.yaml", "dataset.yaml", "data.yml")


def is_external(path: Path, root: Path) -> bool:
    """判断文件的真实位置是否经符号链接落在数据集根目录之外。

    Args:
        path: 待判断的文件路径，可以不存在。
        root: 已 resolve() 的数据集根目录。

    Returns:
        真实位置不在 root 之下、或链接成环无法解析时返回 True。
    """
    try:
        path.resolve().relative_to(root)
    except (ValueError, RuntimeError, OSError):
        return True
    return False


def _extract_names(raw: Any) -> List[str]:
    """把 data.yaml 的 names 字段规整为有序列表。

    Args:
        raw: names 字段原始值，可能是 list 或 dict。

    Returns:
        类别名列表；无法解析时返回空列表。
    """
    if isinstance(raw, list):
        return [str(item) for item in raw]
    if isinstance(raw, dict):
        try:
            ordered = sorted(raw.items(), key=lambda kv: int(kv[0]))
        except (TypeError, ValueError):
            return []
        return [str(value) for _, value in ordered]
    return []


def parse_data_yaml(root: Path, allow_external: bool = True
                    ) -> Tuple[List[str], int, str]:
    """解析 data.yaml，仅取 names 与 nc，不读取路径字段。

    路径字段（train/val/test/path）按设计决策一律忽略，划分识别
    完全依赖目录扫描。

    Args:
        root: 数据集根目录。
        allow_external: False 时不读取经符号链接指向数据集目录
            之外的配置文件。

    Returns:
        (类别名列表, 类别总数, 来源标记)。来源标记为 "data.yaml"
        表示取自配置文件，"inferred" 表示需由扫描结果推断。
    """
    for filename in YAML_NAMES:
        path = root / filename
        if not path.is_file():
            continue
        if not allow_external and is_external(path, root.resolve()):
            logger.warning("%s 指向数据集目录之外，未读取", path)
            continue
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("读取 %s 失败：%s", path, exc)
            continue
        except yaml.YAMLError as exc:
            logger.warning("解析 %s 失败：%s", path, exc)
            continue
        if not isinstance(data, dict):
            continue
        names = _extract_names(data.get("names"))
        nc_raw = data.get("nc")
        nc = int(nc_raw) if isinstance(nc_raw, int) else len(names)
        if nc > MAX_CLASS_ID:
            logger.warning("%s 的 nc=%d 超过上限 %d，改用 names 的个数",
                           path, nc, MAX_CLASS_ID)
            nc = len(names)
        if names and nc > 0:
            return names, nc, "data.yaml"
    return [], 0, "inferred"


def _collect_extra_dirs(root: Path, splits: SplitMap) -> List[Path]:
    """收集未被识别为划分的同级目录，供界面手动指定。

    Args:
        root: 数据集根目录。
        splits: 已识别的划分映射。

    Returns:
        其余同级目录列表，按名称排序。
    """
    used = set()
    for images_dir, labels_dir in splits.values():
        for path in (images_dir, labels_dir,
                     images_dir.parent, labels_dir.parent):
            used.add(path.resolve())
    extras = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        if entry.resolve() in used:
            continue
        extras.append(entry)
    return extras


def _build_spec(root: Path, allow_external: bool = True
                ) -> Optional[DatasetSpec]:
    """尝试把一个目录构造成 DatasetSpec。

    Args:
        root: 候选数据集根目录。
        allow_external: 是否读取指向数据集目录之外的符号链接，
            写入 DatasetSpec.allow_external_links。

    Returns:
        识别成功返回 DatasetSpec，否则 None。
    """
    detected = detect_layout(root)
    if detected is None:
        return None
    layout, splits = detected
    names, nc, nc_source = parse_data_yaml(root, allow_external)
    return DatasetSpec(
        root=root,
        name=root.name,
        layout=layout,
        splits=splits,
        class_names=names,
        nc=nc,
        nc_source=nc_source,
        extra_dirs=_collect_extra_dirs(root, splits),
        allow_external_links=allow_external,
    )


def discover_datasets(
    target: Path, allow_external_links: bool = True,
) -> Tuple[List[DatasetSpec], List[Path]]:
    """发现数据集，自动区分单数据集模式与批量模式。

    若 target 自身可识别为数据集，返回单元素列表；否则遍历其直接
    子目录逐个识别（批量模式）。只下探一层，不递归。

    Args:
        target: 用户选中的目录。
        allow_external_links: False 时，本身是目录外链接的子目录
            与指向目录之外的 data.yaml 在发现阶段就跳过。

    Returns:
        (数据集列表, 已跳过目录列表)。已跳过列表用于界面提示，
        避免静默丢弃无法识别的目录。

    Raises:
        ValueError: target 不是一个可读目录。
    """
    if not target.is_dir():
        raise ValueError(f"目录不存在或不可读：{target}")

    single = _build_spec(target, allow_external_links)
    if single is not None:
        logger.info("单数据集模式：%s", target)
        return [single], []

    specs: List[DatasetSpec] = []
    skipped: List[Path] = []
    try:
        children = sorted(p for p in target.iterdir() if p.is_dir())
    except OSError as exc:
        raise ValueError(f"读取目录失败：{target}（{exc}）") from exc

    anchor = target.resolve()
    for child in children:
        if not allow_external_links and is_external(child, anchor):
            logger.warning("%s 指向所选目录之外，已跳过", child)
            skipped.append(child)
            continue
        spec = _build_spec(child, allow_external_links)
        if spec is None:
            skipped.append(child)
        else:
            specs.append(spec)

    logger.info("批量模式：%s，识别 %d 个数据集，跳过 %d 个目录",
                target, len(specs), len(skipped))
    return specs, skipped
