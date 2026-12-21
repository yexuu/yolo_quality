# -*- coding: utf-8 -*-
"""人工复核存储：把「程序判定有问题、人工判定不是问题」的记录落到
数据集根目录的 CSV，并转换为清洗豁免键。

使用方法：
    from core.review import ReviewStore, make_key
    store = ReviewStore.load(dataset_root)
    key = make_key(dataset_root, "/abs/images/a.jpg", "模糊", 0)
    store.set_dismissed(key, True)
    store.save()
    overrides = store.to_overrides(scan_result)

设计说明：键用相对路径而非绝对路径，数据集挪目录、换机器重新检测
后仍能对上。文件存数据集根目录而非程序缓存目录，标注团队能直接
打开，也随数据集一起流转。每次勾选变更立即原子写盘：文件很小，
延迟合并省不下什么，却会在崩溃时丢记录。
"""
import csv
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, TextIO

from core.cleaning.plan import CleanOverrides
from core.cleaning.rules import ITEM_TO_RULE
from core.csv_safe import escape_cell, unescape_cell

logger = logging.getLogger(__name__)

REVIEW_FILE_NAME = "quality_review.csv"
VERDICT_NOT_ISSUE = "not_issue"

_COLUMNS = ("file", "item", "line_no", "verdict", "reviewed_at")

# 按路径豁免的规则：孤儿标注与编码异常在清洗层没有 img_id 可对应，
# 只能按标注文件路径匹配。
_PATH_RULES = ("orphan_label", "encoding")


@dataclass(frozen=True)
class ReviewKey:
    """一条复核记录的键。

    Attributes:
        file: 相对数据集根目录的路径，正斜杠分隔。
        item: 检查项名称。
        line_no: 标注行号，图像级问题为 0。
    """

    file: str
    item: str
    line_no: int


def to_relative(root: Path, file: str) -> str:
    """把路径转为相对 root 的正斜杠形式；不在 root 下则原样返回。

    Args:
        root: 数据集根目录。
        file: 绝对或相对路径字符串。

    Returns:
        相对路径（POSIX 分隔符）或原字符串。
    """
    try:
        return Path(file).resolve().relative_to(
            root.resolve()).as_posix()
    except ValueError:
        return file


def make_key(root: Path, file: str, item: str,
             line_no: int) -> ReviewKey:
    """由界面行信息构造复核键。

    Args:
        root: 数据集根目录。
        file: 问题清单里的文件路径（通常为绝对路径）。
        item: 检查项名称。
        line_no: 标注行号，图像级为 0。

    Returns:
        ReviewKey 实例。
    """
    return ReviewKey(to_relative(root, file), item, int(line_no))


class ReviewStore:
    """单个数据集的人工复核记录。"""

    def __init__(self, root: Path) -> None:
        """构造空存储。

        Args:
            root: 数据集根目录，复核文件写在其下。
        """
        self._root = Path(root)
        self._rows: Dict[ReviewKey, str] = {}

    @property
    def path(self) -> Path:
        """复核文件完整路径。"""
        return self._root / REVIEW_FILE_NAME

    @classmethod
    def load(cls, root: Path) -> "ReviewStore":
        """从数据集根目录加载；文件不存在返回空存储。

        损坏行（缺列、行号非整数）记 WARNING 后跳过，不中断加载。

        Args:
            root: 数据集根目录。

        Returns:
            ReviewStore 实例。
        """
        store = cls(root)
        if not store.path.is_file():
            return store
        try:
            with open(store.path, encoding="utf-8-sig",
                      newline="") as fh:
                for idx, row in enumerate(csv.DictReader(fh), 2):
                    store._absorb_row(row, idx)
        except OSError as exc:
            logger.warning("读取复核文件失败 %s：%s", store.path, exc)
        logger.info("复核文件加载：%s，%d 条", store.path,
                    len(store._rows))
        return store

    def _absorb_row(self, row: Dict[str, str], line_idx: int) -> None:
        """解析一行 CSV 记录并写入内存。

        Args:
            row: DictReader 产出的行。
            line_idx: 行号（含表头），用于日志定位。
        """
        try:
            file = unescape_cell((row.get("file") or "").strip())
            item = unescape_cell((row.get("item") or "").strip())
            line_no = int((row.get("line_no") or "").strip())
            stamp = unescape_cell(
                (row.get("reviewed_at") or "").strip())
        except ValueError:
            logger.warning("复核文件第 %d 行行号非整数，已跳过",
                           line_idx)
            return
        if not file or not item:
            logger.warning("复核文件第 %d 行缺少 file/item，已跳过",
                           line_idx)
            return
        self._rows[ReviewKey(file, item, line_no)] = stamp

    def is_dismissed(self, key: ReviewKey) -> bool:
        """查询某条问题是否已被人工判定为「不是问题」。

        Args:
            key: 复核键。

        Returns:
            已否决返回 True。
        """
        return key in self._rows

    def set_dismissed(self, key: ReviewKey, dismissed: bool) -> None:
        """勾选或取消勾选一条问题（仅内存，需调用 save 落盘）。

        Args:
            key: 复核键。
            dismissed: True 记录为不是问题，False 移除记录。
        """
        if dismissed:
            self._rows[key] = datetime.now().isoformat(
                timespec="seconds")
        else:
            self._rows.pop(key, None)

    def _write_rows(self, handle: TextIO) -> None:
        """把全部复核记录按固定顺序写成 CSV。

        Args:
            handle: 已打开的文本文件句柄。
        """
        writer = csv.writer(handle)
        writer.writerow(_COLUMNS)
        for key in sorted(self._rows,
                          key=lambda k: (k.file, k.item, k.line_no)):
            writer.writerow([escape_cell(key.file),
                             escape_cell(key.item), key.line_no,
                             VERDICT_NOT_ISSUE,
                             escape_cell(self._rows[key])])

    def save(self) -> None:
        """原子写盘：先写同目录临时文件再替换，写后校验行数。

        临时文件用 mkstemp 以随机名独占创建：固定名字的临时文件
        可以被数据集里预埋的同名符号链接引到别处，覆盖无关文件。

        Raises:
            OSError: 目录不可写或替换失败。
        """
        os.makedirs(self._root, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=self._root, prefix=".quality_review.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8-sig",
                           newline="") as fh:
                self._write_rows(fh)
            # mkstemp 建出的文件只有属主可读，复核文件要给团队看
            os.chmod(tmp, 0o644)
            os.replace(tmp, self.path)
        except OSError:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        with open(self.path, encoding="utf-8-sig", newline="") as fh:
            written = sum(1 for _ in csv.DictReader(fh))
        if written != len(self._rows):
            raise OSError(
                f"复核文件写入校验失败：期望 {len(self._rows)} 行，"
                f"实际 {written} 行（{self.path}）")
        logger.info("复核文件已保存：%s，%d 条", self.path,
                    len(self._rows))

    def to_overrides(self, result: object) -> CleanOverrides:
        """把复核记录转为清洗豁免键。

        Args:
            result: ScanResult，用 images_df 把相对路径映射到 img_id。

        Returns:
            CleanOverrides 实例；无映射规则的检查项被忽略。
        """
        root = Path(result.spec.root)
        img_by_rel: Dict[str, int] = {}
        images = result.images_df
        if not images.empty:
            for img_id, img_path, label_path in zip(
                    images["img_id"], images["img_path"],
                    images["label_path"]):
                img_by_rel[to_relative(root, str(img_path))] = int(img_id)
                if str(label_path):
                    img_by_rel[to_relative(root, str(label_path))] = \
                        int(img_id)
        ov = CleanOverrides()
        for key in self._rows:
            rule_id = ITEM_TO_RULE.get(key.item)
            if rule_id is None:
                continue
            if rule_id in _PATH_RULES:
                ov.label_paths.add(root / key.file)
                continue
            img_id = img_by_rel.get(key.file)
            if img_id is None:
                continue
            if key.line_no > 0:
                ov.lines.add((img_id, key.line_no, rule_id))
            else:
                ov.files.add((img_id, rule_id))
        return ov
