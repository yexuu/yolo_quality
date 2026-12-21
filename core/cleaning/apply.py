# -*- coding: utf-8 -*-
"""清洗计划落盘：唯一有副作用的模块。

使用方法：
    from core.cleaning.apply import apply_plan
    stats, audit_rows = apply_plan(plan, use_copy=False)

设计说明：先写 <dst>.partial 目录，全部动作成功后再 os.replace()
改名为 <dst>。中途失败删除 .partial 并抛异常——半成品数据集比没
有更危险，用户可能拿它去训练而不自知。

图片用硬链接搬运（从不修改，要么原样要么不拷），标注永远写真实
新文件（可能被改写，绝不能链接）。硬链接使新旧目录共享 inode，
若后续要对结果做原地图像处理，须用 use_copy=True。
"""
import csv
import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from config.defaults import PARTIAL_SUFFIX
from config.version import VERSION
from core.cleaning.rules import CLEAN_RULES
from core.csv_safe import escape_cell
from core.cleaning.plan import (
    KIND_DROP,
    KIND_MODIFY,
    KIND_MOVE,
    KIND_REWRITE,
    KIND_SKIP,
    CleanPlan,
    FileAction,
    decode_label_bytes,
)

logger = logging.getLogger(__name__)

_LABEL_SUFFIX = ".txt"


@dataclass
class CleanStats:
    """一次清洗的统计计数。

    Attributes:
        images_total: 源数据集非标注文件总数。
        images_kept: 保留的非标注文件数。
        images_removed: 未拷贝的非标注文件数。
        labels_total: 源数据集标注文件总数。
        labels_rewritten: 被改写的标注文件数。
        labels_removed: 未拷贝的标注文件数。
        boxes_modified: 被改写的标注行数。
        boxes_dropped: 被删除的标注行数。
        emptied_labels: 因删行而变空的标注文件数。
        by_rule: rule_id 到各类计数的映射。
    """

    images_total: int = 0
    images_kept: int = 0
    images_removed: int = 0
    labels_total: int = 0
    labels_rewritten: int = 0
    labels_removed: int = 0
    boxes_modified: int = 0
    boxes_dropped: int = 0
    emptied_labels: int = 0
    by_rule: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def bump(self, rule_id: str, field_name: str) -> None:
        """为指定规则的指定计数项加一。

        Args:
            rule_id: 规则 id，空串时不计数。
            field_name: 计数项名称，如 "dropped"。
        """
        if not rule_id:
            return
        slot = self.by_rule.setdefault(rule_id, {})
        slot[field_name] = slot.get(field_name, 0) + 1


def _is_label(action: FileAction) -> bool:
    """判断该动作对应的是不是标注文件。

    Args:
        action: 文件动作。

    Returns:
        后缀为 .txt 则返回 True。
    """
    return action.rel_path.suffix.lower() == _LABEL_SUFFIX


def _place_file(src: Path, dst: Path, use_copy: bool) -> None:
    """把源文件搬到目标位置，硬链接失败时回退真实拷贝。

    跨盘、跨文件系统、Windows 跨卷时 os.link 会抛 OSError，
    此时回退 shutil.copy2 并记 WARNING，不中断整次清洗。
    源文件不存在时显式抛 OSError，由上层清理 .partial。

    Args:
        src: 源文件路径。
        dst: 目标文件路径。
        use_copy: True 时直接真实拷贝，不尝试硬链接。

    Raises:
        OSError: 源文件不存在或拷贝失败。
    """
    if not src.is_file():
        raise OSError(f"源文件不存在：{src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if use_copy:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError as exc:
        logger.warning("硬链接失败已回退拷贝：%s（%s）", src, exc)
        shutil.copy2(src, dst)


def _read_label_text(path: Path) -> str:
    """按 plan 层的解码回退链读出标注文本，剥除 BOM。

    与 core/cleaning/plan.py 的 decode_label_bytes 同源：encoding
    规则判定「该转码」的依据就是它，落盘若改用 utf-8 硬读，GBK
    字节会变成替换字符、BOM 会原样写回，等于把「修编码」做成了
    「毁内容」。

    Args:
        path: 标注文件路径。

    Returns:
        解码后的文本；回退链全部失败时用替换字符兜底。

    Raises:
        OSError: 文件不可读。
    """
    text = decode_label_bytes(path.read_bytes())
    if text is None:
        logger.warning("标注文件无法解码，已用替换字符兜底：%s",
                       path)
        return path.read_text(encoding="utf-8", errors="replace")
    return text


def _rewrite_label(action: FileAction, dst: Path,
                   stats: CleanStats) -> List[Dict[str, str]]:
    """按行级动作改写标注文件并产出审计行。

    plan 阶段的 LineAction.old_text 为空，此处按行号从原文件回填，
    使审计文件能完整记录改动前后的内容。

    Args:
        action: kind 为 KIND_REWRITE 的文件动作。
        dst: 目标文件路径。
        stats: 统计对象，就地累加。

    Returns:
        审计行字典列表。

    Raises:
        OSError: 原文件不可读或目标不可写。
    """
    raw = _read_label_text(action.src)
    by_line = {a.line_no: a for a in action.line_actions}

    kept: List[str] = []
    rows: List[Dict[str, str]] = []
    for idx, text in enumerate(raw.splitlines(), start=1):
        act = by_line.get(idx)
        if act is None:
            kept.append(text)
            continue
        rows.append({"rule_id": act.rule_id, "kind": act.kind,
                     "rel_path": action.rel_path.as_posix(),
                     "line_no": str(idx), "old_text": text,
                     "new_text": act.new_text})
        if act.kind == KIND_DROP:
            stats.boxes_dropped += 1
            stats.bump(act.rule_id, "dropped")
        elif act.kind == KIND_MODIFY:
            stats.boxes_modified += 1
            stats.bump(act.rule_id, "modified")
            kept.append(act.new_text)

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(kept) + ("\n" if kept else ""),
                   encoding="utf-8")
    stats.labels_rewritten += 1
    if not kept:
        stats.emptied_labels += 1
    return rows


def _move_rows(action: FileAction,
               stats: CleanStats) -> List[Dict[str, str]]:
    """为被重划分到另一目录的文件产出审计行并计数。

    Args:
        action: 文件动作。
        stats: 统计对象，就地累加。

    Returns:
        dst_rel 非空时为单元素列表，记录原路径与新路径；否则为空。
    """
    if action.dst_rel is None:
        return []
    stats.bump("scene_resplit", "moved_files")
    return [{"rule_id": "scene_resplit", "kind": KIND_MOVE,
             "rel_path": action.rel_path.as_posix(),
             "line_no": "0", "old_text": "",
             "new_text": action.dst_rel.as_posix()}]


def _run_one(action: FileAction, partial: Path, use_copy: bool,
             stats: CleanStats) -> List[Dict[str, str]]:
    """执行单个文件动作并累加统计。

    Args:
        action: 文件动作。
        partial: .partial 输出根目录。
        use_copy: 是否强制真实拷贝。
        stats: 统计对象，就地累加。

    Returns:
        审计行字典列表。

    Raises:
        OSError: 文件操作失败。
    """
    is_label = _is_label(action)
    if is_label:
        stats.labels_total += 1
    else:
        stats.images_total += 1

    if action.kind == KIND_SKIP:
        if is_label:
            stats.labels_removed += 1
        else:
            stats.images_removed += 1
        for rule_id in action.rule_ids:
            stats.bump(rule_id, "removed_files")
        return [{"rule_id": ";".join(action.rule_ids),
                 "kind": KIND_SKIP,
                 "rel_path": action.rel_path.as_posix(),
                 "line_no": "0", "old_text": "", "new_text": ""}]

    dst = partial / (action.dst_rel or action.rel_path)
    moved = _move_rows(action, stats)
    if action.kind == KIND_REWRITE:
        return _rewrite_label(action, dst, stats) + moved

    _place_file(action.src, dst, use_copy)
    if not is_label:
        stats.images_kept += 1
    return moved


def apply_plan(plan: CleanPlan, use_copy: bool = False
               ) -> Tuple[CleanStats, List[Dict[str, str]]]:
    """执行清洗计划，把结果写入输出目录。

    Args:
        plan: 清洗动作清单。
        use_copy: True 时全量真实拷贝，不使用硬链接。

    Returns:
        (统计对象, 审计行列表)。

    Raises:
        FileExistsError: 输出目录已存在。重跑前需手动删除，
            静默覆盖会让上一次的审计记录消失。
        OSError: 写盘失败，此时 .partial 目录已被清理。
    """
    dst_root = Path(plan.dst_root)
    if dst_root.exists():
        raise FileExistsError(
            f"输出目录已存在：{dst_root}；"
            f"请先删除或改用 --clean-out 指定其他位置")

    partial = dst_root.with_name(dst_root.name + PARTIAL_SUFFIX)
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)

    stats = CleanStats()
    rows: List[Dict[str, str]] = []
    try:
        for action in plan.file_actions:
            rows.extend(_run_one(action, partial, use_copy, stats))
    except OSError:
        shutil.rmtree(partial, ignore_errors=True)
        logger.error("清洗写盘失败，已清理半成品目录 %s", partial)
        raise

    os.replace(partial, dst_root)
    logger.info("清洗落盘完成：文件保留 %d/%d，标注重写 %d",
                stats.images_kept, stats.images_total,
                stats.labels_rewritten)
    return stats, rows


_ACTION_FIELDS = ("rule_id", "kind", "rel_path", "line_no",
                  "old_text", "new_text")

# 列表值的分隔符。不用逗号是因为它会与 CSV 分隔符打架，
# 逼出引号转义，让文件难以用 grep/awk 直接处理。
_LIST_SEP = "|"


def clean_logs_dir(dst: Path) -> Path:
    """清洗报告目录：与产物并列的 <名字>_clean_logs/。

    报告不放进产物目录，产物才是纯净的 YOLO 训练集。

    Args:
        dst: 清洗产物根目录。

    Returns:
        报告目录路径（不创建）。
    """
    dst = Path(dst)
    return dst.parent / f"{dst.name}_clean_logs"


def _write_fresh(path: Path) -> None:
    """写文件前断开可能存在的硬链接。

    清洗产物目录里的辅助文件是硬链接搬运的。若源数据集本身就是
    上一次的清洗产物，它根下的报告文件会被链接过来，此时直接以
    "w" 打开会连着 inode 把上一次的审计记录一并截断——
    「原目录一个字节都不动」在第二次清洗时静默失效。

    Args:
        path: 即将写入的文件路径。

    Raises:
        OSError: 目录创建或删除失败。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()


def write_actions_csv(path: Path,
                      rows: List[Dict[str, str]]) -> None:
    """流式写出清洗动作明细。

    行数无上限——5 万张图的数据集动作数轻松几十万条，因此按行
    流式写出而非先在内存里拼成一个大对象。

    Args:
        path: 输出文件路径。
        rows: 审计行字典列表。

    Raises:
        OSError: 写入失败。
    """
    _write_fresh(path)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_ACTION_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: escape_cell(row.get(k, ""))
                             for k in _ACTION_FIELDS})
    logger.info("已写出清洗明细 %s（%d 行）", path, len(rows))


def _score_rows(tag: str,
                report: object) -> List[Tuple[str, str, str]]:
    """把一份质检报告展开为 score 区段的行。

    Args:
        tag: "before" 或 "after"。
        report: QualityReport 实例。

    Returns:
        (section, key, value) 三元组列表。
    """
    return [
        ("score", f"{tag}_total", str(report.total_score)),
        ("score", f"{tag}_weighted",
         f"{report.weighted_score:.1f}"),
        ("score", f"{tag}_fused",
         "true" if report.fused else "false"),
        ("score", f"{tag}_fuse_reasons",
         _LIST_SEP.join(report.fuse_reasons)),
    ]


def _summary_rows(stats: CleanStats
                  ) -> List[Tuple[str, str, str]]:
    """把统计对象展开为 summary 区段的行。

    Args:
        stats: 统计对象。

    Returns:
        (section, key, value) 三元组列表。
    """
    names = ("images_total", "images_kept", "images_removed",
             "labels_total", "labels_rewritten", "labels_removed",
             "boxes_modified", "boxes_dropped", "emptied_labels")
    return [("summary", n, str(getattr(stats, n))) for n in names]


def write_report_csv(path: Path, plan: CleanPlan,
                     stats: CleanStats, before: object,
                     after: object, cleaned_at: str) -> None:
    """写出清洗汇总报告。

    采用 section,key,value 三列长表而非宽表：by_rule 的键随启用
    规则数变化，宽表会导致列数不固定，下游读取困难。

    Args:
        path: 输出文件路径。
        plan: 清洗动作清单。
        stats: 统计对象。
        before: 清洗前的 QualityReport。
        after: 清洗后的 QualityReport。
        cleaned_at: ISO 8601 时间字符串，形如
            "2026-08-17T10:15:30"。

    Raises:
        OSError: 写入失败。
    """
    enabled = list(plan.enabled_rules)
    disabled = [r.rule_id for r in CLEAN_RULES
                if r.rule_id not in set(enabled)]
    rows: List[Tuple[str, str, str]] = [
        ("meta", "tool_version", VERSION),
        ("meta", "dataset", plan.dataset_name),
        ("meta", "src_root", str(plan.src_root)),
        ("meta", "dst_root", str(plan.dst_root)),
        ("meta", "cleaned_at", cleaned_at),
        ("rules", "enabled", _LIST_SEP.join(enabled)),
        ("rules", "disabled", _LIST_SEP.join(disabled)),
    ]
    rows.extend(_summary_rows(stats))
    for rule_id in sorted(stats.by_rule):
        for name in sorted(stats.by_rule[rule_id]):
            rows.append(("by_rule", f"{rule_id}.{name}",
                         str(stats.by_rule[rule_id][name])))
    rows.extend(_score_rows("before", before))
    rows.extend(_score_rows("after", after))

    _write_fresh(path)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("section", "key", "value"))
        writer.writerows(
            [escape_cell(cell) for cell in row] for row in rows)
    logger.info("已写出清洗汇总 %s", path)
