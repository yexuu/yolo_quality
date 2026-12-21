# -*- coding: utf-8 -*-
"""导出问题清单明细，供人工抽查核对。

cli.py 只打印每个检查项的数量与占比，不列出具体是哪些文件。本脚本
把 Finding 里的文件路径与行号导出为 CSV，用于逐条抽查报告是否属实。

使用方法：
    python cli.py /path/to/dataset            # 先看汇总
    python dump_findings.py /path/to/dataset findings.csv
    # 然后打开 CSV，挑几行去原始标注文件里核对

注意：每个检查项最多保留 500 条问题记录（_MAX_FINDINGS），数量超过
时 CSV 里是抽样，不是全量；总数以 cli.py 报告的 detail 为准。
"""
import csv
import logging
import sys
from pathlib import Path
from typing import List

from core.csv_safe import escape_cell
from core.pipeline import run_all_dimensions
from core.discovery import discover_datasets
from core.scanner import scan_dataset

logger = logging.getLogger(__name__)

_CSV_HEADER = ("dataset", "dimension", "item", "level", "detail",
               "file", "line_no")


def dump(target: Path, out_csv: Path) -> int:
    """扫描目标目录并把全部问题记录写入 CSV。

    Args:
        target: 数据集目录，或含多个数据集的父目录。
        out_csv: 输出的 CSV 路径，父目录会自动创建。

    Returns:
        写出的问题记录条数。

    Raises:
        ValueError: 目标目录不存在或不可读。
    """
    specs, _ = discover_datasets(target)
    rows: List[tuple] = []
    for spec in specs:
        result = scan_dataset(spec)
        for dim in run_all_dimensions(result):
            for check in dim.checks:
                for finding in check.findings:
                    rows.append((spec.name, dim.dimension,
                                 check.item, finding.level,
                                 finding.detail, finding.file,
                                 finding.line_no))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8-sig",
              newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_CSV_HEADER)
        writer.writerows(
            [escape_cell(cell) for cell in row] for row in rows)
    logger.info("已写出 %d 条问题记录到 %s", len(rows), out_csv)
    return len(rows)


def main(argv: List[str]) -> int:
    """脚本入口。

    Args:
        argv: 命令行参数，需为 [目标目录, 输出 CSV 路径]。

    Returns:
        退出码：0 成功，1 参数不足，2 目标目录不可用。
    """
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s: %(message)s")
    if len(argv) != 2:
        logger.error("用法：python dump_findings.py <目标目录> "
                     "<输出CSV>")
        return 1
    try:
        count = dump(Path(argv[0]), Path(argv[1]))
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    logger.warning("完成：%d 条问题记录 -> %s", count, argv[1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
