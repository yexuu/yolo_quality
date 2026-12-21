# -*- coding: utf-8 -*-
"""清洗计划生成：纯函数，消费扫描结果产出动作清单。

使用方法：
    from core.cleaning.plan import build_plan
    plan = build_plan(result, dst_root, enabled_rules, thresholds)
    print(len(plan.file_actions))

设计说明：本模块不碰磁盘（rule_encoding 除外，见其 docstring），
因此每条规则都能用构造的 DataFrame 完整单测，不需要在磁盘上摆真
实数据集。LineAction.old_text 一律留空，由 apply.py 读原文件时回填，
仅用于写审计文件。
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

import pandas as pd

from core.cleaning.resplit import Move, plan_resplit
from core.discovery import YAML_NAMES, is_external
from core.imaging import hamming_distance
from core.labels import (
    ERR_POLY_FEW,
    ERR_POLY_ODD,
    ERR_POLY_SELF,
    ERR_POLY_ZERO,
    ERR_LEX,
    ERR_TOKEN,
    ERR_ZERO_WH,
)

logger = logging.getLogger(__name__)

# 错误码分组。引用 core/labels.py 的常量而非字符串字面量——
# 常量值一旦改动，字面量会让清洗静默失效（不报错、也不再命中）。
_FORMAT_ERROR_CODES = (ERR_LEX, ERR_TOKEN, ERR_POLY_ODD)
_POLY_BROKEN_CODES = (ERR_POLY_FEW, ERR_POLY_SELF, ERR_POLY_ZERO)

# ===== 行级动作类型 =====
KIND_MODIFY = "modify"    # 改写本行
KIND_DROP = "drop"        # 删除本行

# ===== 文件级动作类型 =====
KIND_LINK = "link"        # 硬链接原样搬运
KIND_REWRITE = "rewrite"  # 写入新内容
KIND_SKIP = "skip"        # 不拷贝
# 仅用于审计行：文件内容不变，输出到了另一个划分目录
KIND_MOVE = "move"

# 裁剪后与原框的 IoU 不低于此值则裁剪保留，否则删行。
# 低于该值说明框已严重错位，裁剪出来的框位置是错的，
# 留下它比删掉更有害——等于亲手制造一个错误标注。
COORD_CLIP_MIN_IOU = 0.7

# 标注行浮点数保留位数。YOLO 生态通用 6 位，足以表达 4K 图像上
# 的亚像素精度，同时避免科学计数法混进标注文件。
_COORD_PRECISION = 6

# 跨划分泄漏时保留哪一侧：数值小者保留。
# 保 train 删 val/test，因为泄漏的危害是验证指标虚高，
# 删掉验证侧的重复图即可解除，而删训练侧会白白损失训练数据。
SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}
_SPLIT_FALLBACK = 99


@dataclass(frozen=True)
class LineAction:
    """标注文件中某一行的动作。

    Attributes:
        line_no: 原文件中的行号，从 1 开始。
        rule_id: 触发该动作的规则 id。
        kind: KIND_MODIFY 或 KIND_DROP。
        old_text: 原始行内容。plan 阶段留空，由 apply 阶段回填。
        new_text: 新行内容，kind 为 KIND_DROP 时为空串。
    """

    line_no: int
    rule_id: str
    kind: str
    old_text: str = ""
    new_text: str = ""


@dataclass
class FileAction:
    """单个文件的动作。

    Attributes:
        src: 源文件绝对路径。
        rel_path: 相对数据集根的路径，决定输出位置。
        kind: KIND_LINK / KIND_REWRITE / KIND_SKIP 之一。
        rule_ids: 触发该动作的规则 id 列表，KIND_LINK 时为空。
        line_actions: 行级动作列表，仅 KIND_REWRITE 时非空。
        dst_rel: 输出位置相对产物根的路径；None 表示与 rel_path
            相同。仅按场景重划分把文件移到另一划分时非空。
    """

    src: Path
    rel_path: Path
    kind: str
    rule_ids: List[str] = field(default_factory=list)
    line_actions: List[LineAction] = field(default_factory=list)
    dst_rel: Optional[Path] = None


@dataclass
class CleanPlan:
    """一次清洗的完整动作清单，纯数据，不碰磁盘。

    Attributes:
        dataset_name: 数据集显示名。
        src_root: 源数据集根目录。
        dst_root: 输出根目录。
        enabled_rules: 本次启用的规则 id 列表。
        file_actions: 覆盖全部图片、标注与辅助文件的动作列表。
    """

    dataset_name: str
    src_root: Path
    dst_root: Path
    enabled_rules: List[str] = field(default_factory=list)
    file_actions: List[FileAction] = field(default_factory=list)


BoxAction = Tuple[int, LineAction]


def clip_box(x_c: float, y_c: float, w: float, h: float
             ) -> Optional[Tuple[float, float, float, float]]:
    """把归一化框裁剪到 [0, 1] 区间。

    Args:
        x_c: 中心点 x，归一化。
        y_c: 中心点 y，归一化。
        w: 框宽，归一化。
        h: 框高，归一化。

    Returns:
        裁剪后的 (x_c, y_c, w, h)；框与 [0, 1] 无交集时返回 None。
    """
    x_1, y_1 = x_c - w / 2.0, y_c - h / 2.0
    x_2, y_2 = x_c + w / 2.0, y_c + h / 2.0
    c_x1, c_y1 = max(0.0, x_1), max(0.0, y_1)
    c_x2, c_y2 = min(1.0, x_2), min(1.0, y_2)
    if c_x2 <= c_x1 or c_y2 <= c_y1:
        return None
    new_w, new_h = c_x2 - c_x1, c_y2 - c_y1
    return (c_x1 + new_w / 2.0, c_y1 + new_h / 2.0, new_w, new_h)


def clip_iou(x_c: float, y_c: float, w: float, h: float) -> float:
    """计算裁剪后的框与原框的 IoU。

    裁剪框必定是原框的子集，因此交集即裁剪框面积，并集即原框面积，
    无需一般化的 IoU 公式。

    Args:
        x_c: 中心点 x，归一化。
        y_c: 中心点 y，归一化。
        w: 框宽，归一化。
        h: 框高，归一化。

    Returns:
        [0, 1] 区间的 IoU；原框面积非正时返回 0.0。
    """
    origin = w * h
    if origin <= 0:
        return 0.0
    clipped = clip_box(x_c, y_c, w, h)
    if clipped is None:
        return 0.0
    return (clipped[2] * clipped[3]) / origin


def format_bbox_line(cls: int, x_c: float, y_c: float,
                     w: float, h: float) -> str:
    """把检测框格式化为一行 YOLO 标注文本。

    Args:
        cls: 类别号。
        x_c: 中心点 x，归一化。
        y_c: 中心点 y，归一化。
        w: 框宽，归一化。
        h: 框高，归一化。

    Returns:
        形如 "0 0.975000 0.500000 0.050000 0.200000" 的字符串。
    """
    nums = " ".join(f"{v:.{_COORD_PRECISION}f}"
                    for v in (x_c, y_c, w, h))
    return f"{int(cls)} {nums}"


def rule_coord_oob(boxes: pd.DataFrame) -> List[BoxAction]:
    """坐标越界规则：按损伤程度分流为裁剪或删行。

    裁剪后 IoU >= COORD_CLIP_MIN_IOU 说明只是贴边溢出，裁剪保留；
    低于该值说明框已严重错位，裁剪出来的位置是错的，删行处理。
    多边形行不参与，由 poly_broken 规则覆盖。

    Args:
        boxes: boxes_df，需含 is_out_of_bound / shape_type /
            cls / x_c / y_c / w / h / img_id / line_no 列。

    Returns:
        (img_id, LineAction) 列表，按 img_id 与 line_no 升序。
    """
    if boxes.empty:
        return []
    hit = boxes[boxes["is_out_of_bound"].astype(bool)
                & (boxes["shape_type"].astype(str) == "bbox")]
    actions: List[BoxAction] = []
    for _, row in hit.iterrows():
        x_c, y_c = float(row["x_c"]), float(row["y_c"])
        w, h = float(row["w"]), float(row["h"])
        line_no = int(row["line_no"])
        if clip_iou(x_c, y_c, w, h) >= COORD_CLIP_MIN_IOU:
            new_box = clip_box(x_c, y_c, w, h)
            action = LineAction(
                line_no=line_no, rule_id="coord_oob",
                kind=KIND_MODIFY,
                new_text=format_bbox_line(int(row["cls"]),
                                          *new_box))
        else:
            action = LineAction(line_no=line_no,
                                rule_id="coord_oob",
                                kind=KIND_DROP)
        actions.append((int(row["img_id"]), action))
    actions.sort(key=lambda pair: (pair[0], pair[1].line_no))
    return actions


def rule_by_error_code(boxes: pd.DataFrame, rule_id: str,
                       codes: Tuple[str, ...]) -> List[BoxAction]:
    """按错误码集合删除标注行的通用规则。

    bad_format / zero_wh / poly_broken 三条规则共用本函数，只是
    错误码集合与 rule_id 不同。rule_id 分开传入使审计文件能归因
    到具体规则，而不是笼统的「格式错误」。

    Args:
        boxes: boxes_df，需含 error_code / img_id / line_no 列。
        rule_id: 归因用的规则 id。
        codes: 命中的错误码元组。

    Returns:
        (img_id, LineAction) 列表，按 img_id 与 line_no 升序。
    """
    if boxes.empty:
        return []
    hit = boxes[boxes["error_code"].astype(str).isin(codes)]
    actions = [
        (int(row["img_id"]),
         LineAction(line_no=int(row["line_no"]), rule_id=rule_id,
                    kind=KIND_DROP))
        for _, row in hit.iterrows()
    ]
    actions.sort(key=lambda pair: (pair[0], pair[1].line_no))
    return actions


def rule_class_oob(boxes: pd.DataFrame, nc: int,
                   nc_source: str) -> List[BoxAction]:
    """类别号越界规则：删除超出 [0, nc) 的标注行。

    nc_source 不是 "data.yaml" 时整条规则跳过。没有权威类别数时
    按推断值删框会误删合法标注——质检层在同样条件下判「不适用」
    （core/metrics/label_validity.py:107），清洗必须跟随。

    Args:
        boxes: boxes_df，需含 cls / img_id / line_no 列。
        nc: 权威类别总数。
        nc_source: 类别数来源，"data.yaml" 或 "inferred"。

    Returns:
        (img_id, LineAction) 列表；跳过时为空列表。
    """
    if boxes.empty:
        return []
    if nc_source != "data.yaml":
        logger.info("class_oob 跳过：nc 来源为 %s，无权威类别数",
                    nc_source)
        return []
    cls_col = boxes["cls"].astype(int)
    hit = boxes[(cls_col >= int(nc)) | (cls_col < 0)]
    actions = [
        (int(row["img_id"]),
         LineAction(line_no=int(row["line_no"]),
                    rule_id="class_oob", kind=KIND_DROP))
        for _, row in hit.iterrows()
    ]
    actions.sort(key=lambda pair: (pair[0], pair[1].line_no))
    return actions


def rule_tiny_box(boxes: pd.DataFrame,
                  min_pixel: int) -> List[BoxAction]:
    """极小目标规则：删除像素面积低于阈值的标注行。

    Args:
        boxes: boxes_df，需含 px_area / img_id / line_no 列。
        min_pixel: 面积下限，取自 DEFAULT_THRESHOLDS。

    Returns:
        (img_id, LineAction) 列表，按 img_id 与 line_no 升序。
    """
    if boxes.empty:
        return []
    hit = boxes[boxes["px_area"].astype(float) < float(min_pixel)]
    actions = [
        (int(row["img_id"]),
         LineAction(line_no=int(row["line_no"]),
                    rule_id="tiny_box", kind=KIND_DROP))
        for _, row in hit.iterrows()
    ]
    actions.sort(key=lambda pair: (pair[0], pair[1].line_no))
    return actions


def bbox_iou(box_a: Tuple[float, float, float, float],
             box_b: Tuple[float, float, float, float]) -> float:
    """计算两个归一化中心点格式框的 IoU。

    Args:
        box_a: (x_c, y_c, w, h)。
        box_b: (x_c, y_c, w, h)。

    Returns:
        [0, 1] 区间的 IoU；并集面积非正时返回 0.0。
    """
    a_x1, a_y1 = box_a[0] - box_a[2] / 2, box_a[1] - box_a[3] / 2
    a_x2, a_y2 = box_a[0] + box_a[2] / 2, box_a[1] + box_a[3] / 2
    b_x1, b_y1 = box_b[0] - box_b[2] / 2, box_b[1] - box_b[3] / 2
    b_x2, b_y2 = box_b[0] + box_b[2] / 2, box_b[1] + box_b[3] / 2

    i_x1, i_y1 = max(a_x1, b_x1), max(a_y1, b_y1)
    i_x2, i_y2 = min(a_x2, b_x2), min(a_y2, b_y2)
    if i_x2 <= i_x1 or i_y2 <= i_y1:
        return 0.0
    inter = (i_x2 - i_x1) * (i_y2 - i_y1)
    union = box_a[2] * box_a[3] + box_b[2] * box_b[3] - inter
    return inter / union if union > 0 else 0.0


def rule_dup_box(boxes: pd.DataFrame,
                 iou_thresh: float) -> List[BoxAction]:
    """同类重复框规则：同图同类高 IoU 的框只保留行号最小的一个。

    保留行号最小者而非任意一个，使同一输入每次得到相同结果，
    清洗因此可重现，幂等测试也才有意义。

    Args:
        boxes: boxes_df，需含 img_id / cls / x_c / y_c / w / h /
            line_no 列。
        iou_thresh: 判定重复的 IoU 下限，取自 DEFAULT_THRESHOLDS。

    Returns:
        (img_id, LineAction) 列表，按 img_id 与 line_no 升序。
    """
    if boxes.empty:
        return []
    actions: List[BoxAction] = []
    for (img_id, _cls), group in boxes.groupby(["img_id", "cls"]):
        if len(group) < 2:
            continue
        rows = group.sort_values("line_no")[
            ["line_no", "x_c", "y_c", "w", "h"]].values.tolist()
        kept: List[Tuple[float, float, float, float]] = []
        for line_no, x_c, y_c, w, h in rows:
            box = (float(x_c), float(y_c), float(w), float(h))
            if any(bbox_iou(box, k) > iou_thresh for k in kept):
                actions.append((
                    int(img_id),
                    LineAction(line_no=int(line_no),
                               rule_id="dup_box", kind=KIND_DROP)))
            else:
                kept.append(box)
    actions.sort(key=lambda pair: (pair[0], pair[1].line_no))
    return actions


def rule_orphan_label(orphan_labels: List[Path]) -> Set[Path]:
    """孤儿标注规则：没有同名图片的标注文件一律不拷贝。

    Args:
        orphan_labels: ScanResult.orphan_labels。

    Returns:
        不拷贝的标注文件路径集合。
    """
    return set(orphan_labels)


def _keep_one_per_group(images: pd.DataFrame, key: str) -> Set[int]:
    """按分组键保留 img_id 最小的一张，返回其余的 img_id。

    Args:
        images: 已过滤掉无效键的图片子表。
        key: 分组列名。

    Returns:
        应被删除的 img_id 集合。
    """
    drops: Set[int] = set()
    for _, group in images.groupby(key):
        ids = sorted(int(v) for v in group["img_id"])
        drops.update(ids[1:])
    return drops


def rule_exact_dup(images: pd.DataFrame) -> Set[int]:
    """精确重复规则：md5 相同的图只保留一张。

    md5 相同意味着文件字节完全一致，删掉不丢失任何信息。
    保留 img_id 最小者，使结果可重现。

    Args:
        images: images_df，需含 img_id / md5 列。

    Returns:
        应被删除的 img_id 集合。
    """
    if images.empty:
        return set()
    valid = images[images["md5"].astype(str) != ""]
    if valid.empty:
        return set()
    return _keep_one_per_group(valid, "md5")


def rule_split_leak(images: pd.DataFrame) -> Set[int]:
    """跨划分泄漏规则：一图多划分时只保留优先级最高的那份。

    优先级为 train > val > test（见 SPLIT_PRIORITY）。同优先级时
    保留 img_id 最小者。

    Args:
        images: images_df，需含 img_id / md5 / split 列。

    Returns:
        应被删除的 img_id 集合。
    """
    if images.empty:
        return set()
    valid = images[images["md5"].astype(str) != ""]
    if valid.empty:
        return set()
    drops: Set[int] = set()
    for _, group in valid.groupby("md5"):
        if group["split"].nunique() < 2:
            continue
        ranked = sorted(
            (SPLIT_PRIORITY.get(str(row["split"]),
                                _SPLIT_FALLBACK),
             int(row["img_id"]))
            for _, row in group.iterrows())
        drops.update(img_id for _, img_id in ranked[1:])
    return drops


def rule_near_dup(images: pd.DataFrame, hamming: int,
                  max_images: int) -> Set[int]:
    """近似重复规则：pHash 汉明距离在阈值内的图只保留一张。

    图像数超过 max_images 时整条规则跳过——质检层在同样条件下
    跳过该项（core/metrics/image_quality.py:124），清洗必须跟随，
    否则会出现「质检说没问题、清洗却删了图」。

    phash 为 int（core/imaging.py），失败哨兵为 0；扫描失败的图
    不参与比较，避免因哈希算失败而误删——清洗是删文件，动作不可
    逆，比质检层（只报占比）更需要保守。

    Args:
        images: images_df，需含 img_id / phash 列。
        hamming: 汉明距离阈值。
        max_images: 图像数上限，超过则跳过。

    Returns:
        应被删除的 img_id 集合。
    """
    if images.empty:
        return set()
    if len(images) > max_images:
        logger.info("near_dup 跳过：图像数 %d 超过上限 %d",
                    len(images), max_images)
        return set()
    valid = images[images["phash"].astype(int) != 0]
    rows = sorted(
        (int(r["img_id"]), int(r["phash"]))
        for _, r in valid.iterrows())
    kept: List[int] = []
    drops: Set[int] = set()
    for img_id, phash in rows:
        if any(hamming_distance(phash, k) <= hamming for k in kept):
            drops.add(img_id)
        else:
            kept.append(phash)
    return drops


def rule_unlabeled_image(images: pd.DataFrame) -> Set[int]:
    """未标注图规则：无标注文件或标注为空的图一并不拷贝。

    该规则默认关闭。负样本是合理的训练素材设计
    （core/metrics/label_validity.py:171），默认删除会破坏数据集。

    Args:
        images: images_df，需含 img_id / has_label_file /
            box_count 列。

    Returns:
        应被删除的 img_id 集合。
    """
    if images.empty:
        return set()
    hit = images[(~images["has_label_file"].astype(bool))
                 | (images["box_count"].astype(int) == 0)]
    return {int(v) for v in hit["img_id"]}


def _valid_images(images: pd.DataFrame) -> pd.DataFrame:
    """剔除损坏图：损坏图的亮度/模糊/熵全为 0，会被图质规则误删。

    Args:
        images: images_df。

    Returns:
        is_corrupt 为 False 的子表；无该列时原样返回。
    """
    if images.empty or "is_corrupt" not in images.columns:
        return images
    return images[~images["is_corrupt"].astype(bool)]


def rule_blur(images: pd.DataFrame, thresh: float) -> Set[int]:
    """整图删除规则：拉普拉斯方差低于阈值判为模糊。

    Args:
        images: images_df。
        thresh: blur_lap_var_thresh。

    Returns:
        命中的 img_id 集合。
    """
    valid = _valid_images(images)
    if valid.empty:
        return set()
    return set(valid.loc[valid["lap_var"] < thresh, "img_id"]
               .astype(int))


def rule_dark(images: pd.DataFrame, thresh: float) -> Set[int]:
    """整图删除规则：灰度均值低于阈值判为过暗。

    Args:
        images: images_df。
        thresh: dark_mean_thresh。

    Returns:
        命中的 img_id 集合。
    """
    valid = _valid_images(images)
    if valid.empty:
        return set()
    return set(valid.loc[valid["gray_mean"] < thresh, "img_id"]
               .astype(int))


def rule_overexposed(images: pd.DataFrame, thresh: float
                     ) -> Set[int]:
    """整图删除规则：灰度均值高于阈值判为过曝。

    Args:
        images: images_df。
        thresh: bright_mean_thresh。

    Returns:
        命中的 img_id 集合。
    """
    valid = _valid_images(images)
    if valid.empty:
        return set()
    return set(valid.loc[valid["gray_mean"] > thresh, "img_id"]
               .astype(int))


def rule_low_entropy(images: pd.DataFrame, thresh: float
                     ) -> Set[int]:
    """整图删除规则：直方图熵低于阈值判为低信息量。

    Args:
        images: images_df。
        thresh: low_entropy_thresh。

    Returns:
        命中的 img_id 集合。
    """
    valid = _valid_images(images)
    if valid.empty:
        return set()
    return set(valid.loc[valid["entropy"] < thresh, "img_id"]
               .astype(int))


@dataclass
class CleanOverrides:
    """人工复核产生的清洗豁免键。

    Attributes:
        files: (img_id, rule_id)，该图在该规则下不删除。
        lines: (img_id, line_no, rule_id)，该行在该规则下不改不删。
        label_paths: 标注文件路径，孤儿标注不删、编码异常不改写。
    """

    files: Set[Tuple[int, str]] = field(default_factory=set)
    lines: Set[Tuple[int, int, str]] = field(default_factory=set)
    label_paths: Set[Path] = field(default_factory=set)


@dataclass
class FileDrops:
    """文件级删除决策的汇总。

    Attributes:
        img_ids: 应被删除的图片 img_id 集合（图与其标注一并删除）。
        orphan_labels: 应被删除的孤儿标注文件路径集合。
        reason_by_img: img_id 到触发规则 id 的映射，用于审计归因。
    """

    img_ids: Set[int] = field(default_factory=set)
    orphan_labels: Set[Path] = field(default_factory=set)
    reason_by_img: Dict[int, str] = field(default_factory=dict)


# 文件级规则的仲裁优先级：靠前者归因优先。
# split_leak 排在 exact_dup 之前，因为它明确指定删 val/test 侧，
# 语义比 exact_dup 的「随便留一张」更强。
_FILE_RULE_ORDER = ("split_leak", "exact_dup", "near_dup",
                    "unlabeled_image", "blur", "dark",
                    "overexposed", "low_entropy")


def collect_file_drops(result: object, enabled: List[str],
                       thresholds: Dict,
                       overrides: Optional[CleanOverrides] = None
                       ) -> FileDrops:
    """汇总全部文件级规则的删除决策并完成冲突仲裁。

    同一张图被多条规则命中时，按 _FILE_RULE_ORDER 取靠前的规则
    作为归因，删除行为本身相同。人工豁免在各规则产出命中集之后、
    仲裁之前按 (img_id, rule_id) 剔除。

    Args:
        result: ScanResult 实例。
        enabled: 启用的 rule_id 列表。
        thresholds: 阈值字典。
        overrides: 人工豁免键，None 表示无。

    Returns:
        FileDrops 实例。
    """
    images = result.images_df
    active = set(enabled)
    hits: Dict[str, Set[int]] = {}
    if "split_leak" in active:
        hits["split_leak"] = rule_split_leak(images)
    if "exact_dup" in active:
        hits["exact_dup"] = rule_exact_dup(images)
    if "near_dup" in active:
        hits["near_dup"] = rule_near_dup(
            images, thresholds["phash_hamming_thresh"],
            thresholds["near_dup_max_images"])
    if "unlabeled_image" in active:
        hits["unlabeled_image"] = rule_unlabeled_image(images)
    if "blur" in active:
        hits["blur"] = rule_blur(images,
                                 thresholds["blur_lap_var_thresh"])
    if "dark" in active:
        hits["dark"] = rule_dark(images, thresholds["dark_mean_thresh"])
    if "overexposed" in active:
        hits["overexposed"] = rule_overexposed(
            images, thresholds["bright_mean_thresh"])
    if "low_entropy" in active:
        hits["low_entropy"] = rule_low_entropy(
            images, thresholds["low_entropy_thresh"])

    ov = overrides or CleanOverrides()
    for rule_id, ids in hits.items():
        hits[rule_id] = {i for i in ids if (i, rule_id) not in ov.files}
    drops = FileDrops()
    for rule_id in _FILE_RULE_ORDER:
        for img_id in sorted(hits.get(rule_id, set())):
            drops.img_ids.add(img_id)
            drops.reason_by_img.setdefault(img_id, rule_id)

    if "orphan_label" in active:
        drops.orphan_labels = rule_orphan_label(
            [p for p in result.orphan_labels
             if p not in ov.label_paths])
    logger.info("文件级删除：图片 %d 张，孤儿标注 %d 个",
                len(drops.img_ids), len(drops.orphan_labels))
    return drops


_BOM = b"\xef\xbb\xbf"

# 解码回退链。Latin-1 放最后是因为它对任意字节都不会抛异常，
# 作为兜底能保证文件至少可读，不至于整份标注丢失。
_DECODE_CHAIN = ("utf-8", "gbk", "latin-1")


def decode_label_bytes(data: bytes) -> Optional[str]:
    """剥除 BOM 并按回退链解码标注文件字节。

    Args:
        data: 标注文件的原始字节。

    Returns:
        解码后的文本；全部编码均失败时返回 None。
    """
    if data.startswith(_BOM):
        data = data[len(_BOM):]
    for codec in _DECODE_CHAIN:
        try:
            return data.decode(codec)
        except UnicodeDecodeError:
            continue
    return None


def rule_encoding(label_paths: List[Path]) -> Dict[Path, str]:
    """编码异常规则：回读原文件，产出需重写为 UTF-8 的内容。

    这是 plan.py 唯一会碰磁盘的函数。非 UTF-8 文件解码失败时
    core/labels.py:129 直接返回空行列表，该文件的所有行都不会
    出现在 boxes_df 中，因此无法从表驱动，必须回读。

    Args:
        label_paths: 待检查的标注文件路径列表。

    Returns:
        需重写的文件路径到转码后完整文本的映射。已是干净 UTF-8
        的文件不出现在结果中，避免无谓重写。
    """
    out: Dict[Path, str] = {}
    for path in label_paths:
        if not path.is_file():
            continue
        try:
            data = path.read_bytes()
        except OSError as exc:
            logger.warning("encoding 跳过不可读文件 %s：%s",
                           path, exc)
            continue
        if not data.startswith(_BOM):
            try:
                data.decode("utf-8")
                continue
            except UnicodeDecodeError:
                pass
        text = decode_label_bytes(data)
        if text is None:
            logger.warning("encoding 无法解码 %s，已跳过", path)
            continue
        out[path] = text
    if out:
        logger.info("encoding 需重写 %d 个标注文件", len(out))
    return out


def _collect_line_actions(result: object, enabled: List[str],
                          thresholds: Dict,
                          overrides: Optional[CleanOverrides] = None
                          ) -> Dict[int, List[LineAction]]:
    """汇总全部行级规则的动作，按 img_id 归组。

    同一行被多条规则命中时，删除优先于修复——删了就不必再修，
    反之先修再删是白做功。人工豁免按 (img_id, line_no, rule_id)
    在合并前剔除。

    Args:
        result: ScanResult 实例。
        enabled: 启用的 rule_id 列表。
        thresholds: 阈值字典。
        overrides: 人工豁免键，None 表示无。

    Returns:
        img_id 到行级动作列表的映射，动作按 line_no 升序。
    """
    boxes = result.boxes_df
    active = set(enabled)
    pairs: List[BoxAction] = []
    if "coord_oob" in active:
        pairs += rule_coord_oob(boxes)
    if "class_oob" in active:
        pairs += rule_class_oob(boxes, result.spec.nc,
                                result.spec.nc_source)
    if "bad_format" in active:
        pairs += rule_by_error_code(boxes, "bad_format",
                                    _FORMAT_ERROR_CODES)
    if "zero_wh" in active:
        pairs += rule_by_error_code(boxes, "zero_wh",
                                    (ERR_ZERO_WH,))
    if "poly_broken" in active:
        pairs += rule_by_error_code(boxes, "poly_broken",
                                    _POLY_BROKEN_CODES)
    if "dup_box" in active:
        pairs += rule_dup_box(boxes,
                              thresholds["dup_box_iou_thresh"])
    if "tiny_box" in active:
        pairs += rule_tiny_box(boxes,
                               thresholds["anno_min_pixel"])

    ov = overrides or CleanOverrides()
    pairs = [(img_id, action) for img_id, action in pairs
             if (img_id, action.line_no, action.rule_id)
             not in ov.lines]
    grouped: Dict[int, Dict[int, LineAction]] = {}
    for img_id, action in pairs:
        slot = grouped.setdefault(img_id, {})
        exist = slot.get(action.line_no)
        if exist is None or (exist.kind == KIND_MODIFY
                             and action.kind == KIND_DROP):
            slot[action.line_no] = action
    return {img: [slot[n] for n in sorted(slot)]
            for img, slot in grouped.items()}


def _iter_extra_files(root: Path, allow_external: bool = True
                      ) -> Iterator[Path]:
    """遍历图片与标注之外仍需进入产物的文件：仅根目录的 data.yaml。

    产物必须是纯净的 YOLO 训练集，可视化图、labels.cache、
    quality_review.csv、README 等一律不拷。data.yaml 是唯一例外：
    它不拷贝会让复检时 nc_source 变成 inferred，「类别号越界」判
    NA 不计入分母，分数虚高且是白捡的。

    Args:
        root: 数据集根目录。
        allow_external: False 时跳过经符号链接指向数据集目录之外
            的文件。

    Yields:
        需原样拷贝的文件绝对路径。
    """
    resolved = root.resolve()
    for name in YAML_NAMES:
        path = root / name
        if not path.is_file():
            continue
        if not allow_external and is_external(path, resolved):
            logger.warning("%s 指向数据集目录之外，未拷贝", path)
            continue
        yield path


def _label_action(label_path: Path, root: Path,
                  line_actions: List[LineAction],
                  needs_recode: bool) -> FileAction:
    """为一个保留下来的标注文件生成对应的文件动作。

    Args:
        label_path: 标注文件绝对路径。
        root: 数据集根目录。
        line_actions: 该文件的行级动作列表，可能为空。
        needs_recode: 该文件是否需要转码重写。

    Returns:
        FileAction 实例。
    """
    rel = label_path.relative_to(root)
    if not line_actions and not needs_recode:
        return FileAction(src=label_path, rel_path=rel,
                          kind=KIND_LINK)
    rule_ids = {a.rule_id for a in line_actions}
    if needs_recode:
        rule_ids.add("encoding")
    return FileAction(src=label_path, rel_path=rel,
                      kind=KIND_REWRITE,
                      rule_ids=sorted(rule_ids),
                      line_actions=line_actions)


def _mark_moved(action: FileAction,
                dst_rel: Optional[Path]) -> FileAction:
    """给被重划分到另一目录的文件动作记上输出路径与归因。

    输出路径与原路径相同时不做任何标记，使未启用重划分、或该文件
    恰好留在原划分时，动作与改动前完全一致。

    Args:
        action: 保留下来的图片或标注的文件动作，就地修改。
        dst_rel: 重划分后的输出相对路径，None 表示不移动。

    Returns:
        同一个 FileAction。
    """
    if dst_rel is not None and dst_rel != action.rel_path:
        action.dst_rel = dst_rel
        action.rule_ids = sorted(
            set(action.rule_ids) | {"scene_resplit"})
    return action


def build_plan(result: object, dst_root: Path,
               enabled: List[str], thresholds: Dict,
               overrides: Optional[CleanOverrides] = None
               ) -> CleanPlan:
    """把扫描结果与启用规则组装成完整的清洗动作清单。

    保证三条不变量：删图必删其标注；标注被删空时保留图片（该图
    降级为负样本）；图片与标注之外只拷根目录的 data.yaml。启用
    scene_resplit 时，保留下来的图与其标注一起改到新划分目录，
    孤儿标注与 data.yaml 不动。

    Args:
        result: ScanResult 实例。
        dst_root: 输出根目录。
        enabled: 启用的 rule_id 列表。
        thresholds: 阈值字典。
        overrides: 人工复核产生的豁免键，None 表示无。

    Returns:
        CleanPlan 实例。
    """
    root = Path(result.spec.root)
    images = result.images_df
    ov = overrides or CleanOverrides()
    drops = collect_file_drops(result, enabled, thresholds, ov)
    line_map = _collect_line_actions(result, enabled, thresholds, ov)

    rewrites: Dict[Path, str] = {}
    if "encoding" in enabled and not images.empty:
        rewrites = rule_encoding(
            [Path(p) for p in images["label_path"]
             if str(p) and Path(p) not in ov.label_paths])

    moves: Dict[int, Move] = {}
    if "scene_resplit" in enabled and not images.empty:
        kept_ids = {int(v) for v in images["img_id"]} - drops.img_ids
        moves = plan_resplit(result, kept_ids, thresholds)

    actions: List[FileAction] = []
    for _, row in images.iterrows():
        img_id = int(row["img_id"])
        img_path = Path(str(row["img_path"]))
        dropped = img_id in drops.img_ids
        reason = drops.reason_by_img.get(img_id, "")
        img_dst, label_dst = moves.get(img_id, (None, None))
        actions.append(_mark_moved(FileAction(
            src=img_path, rel_path=img_path.relative_to(root),
            kind=KIND_SKIP if dropped else KIND_LINK,
            rule_ids=[reason] if dropped else []), img_dst))

        # label_path 是「应有的」标注路径，文件不存在时也非空；
        # 没有标注文件的图只搬图，作为负样本保留
        if not str(row["label_path"]) or not bool(
                row.get("has_label_file", True)):
            continue
        label_path = Path(str(row["label_path"]))
        if dropped:
            # 不变量：删图必删其标注，否则留下孤儿标注
            actions.append(FileAction(
                src=label_path,
                rel_path=label_path.relative_to(root),
                kind=KIND_SKIP, rule_ids=[reason]))
            continue
        actions.append(_mark_moved(_label_action(
            label_path, root, line_map.get(img_id, []),
            label_path in rewrites), label_dst))

    for orphan in sorted(drops.orphan_labels):
        actions.append(FileAction(
            src=Path(orphan),
            rel_path=Path(orphan).relative_to(root),
            kind=KIND_SKIP, rule_ids=["orphan_label"]))

    for extra in _iter_extra_files(root, getattr(
            result.spec, "allow_external_links", True)):
        actions.append(FileAction(
            src=extra, rel_path=extra.relative_to(root),
            kind=KIND_LINK))

    plan = CleanPlan(dataset_name=str(result.spec.name),
                     src_root=root, dst_root=Path(dst_root),
                     enabled_rules=list(enabled),
                     file_actions=actions)
    logger.info("清洗计划：文件 %d 个，其中重写 %d、跳过 %d",
                len(actions),
                sum(1 for a in actions if a.kind == KIND_REWRITE),
                sum(1 for a in actions if a.kind == KIND_SKIP))
    return plan
