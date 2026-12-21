# -*- coding: utf-8 -*-
"""YOLO 数据集质量检测工具 · 命令行入口。

使用方法：
    # 检测单个数据集
    python cli.py /path/to/dataset

    # 批量检测父目录下的全部数据集
    python cli.py /path/to/datasets_parent

    # 指定线程数与缓存目录
    python cli.py /path/to/dataset --workers 8 --cache .cache

    # 调整日志级别
    python cli.py /path/to/dataset --log-level DEBUG

    # 清洗并输出到新目录（原数据集一个字节都不动）
    python cli.py /path/to/dataset --clean

    # 查看全部清洗规则
    python cli.py --clean-list-rules

    # 额外开启删除未标注图，关闭去重
    python cli.py /path/to/dataset --clean \
        --clean-on unlabeled_image --clean-off exact_dup

    # 按场景分组重划分，修复同一视频的帧横跨划分造成的泄漏
    python cli.py /path/to/dataset --clean --clean-on scene_resplit

    # 文件名的帧号后缀不是 _frame数字 / _秒数s 时，自定义来源正则
    # （正则以 - 开头时必须用等号连接，否则会被当成另一个参数）
    python cli.py /path/to/dataset --scene-regex='-[0-9]+$'

    # 数据集来源不可信时，跳过经符号链接指向数据集目录之外的文件
    python cli.py /path/to/dataset --clean --no-external-links

本入口用于核心引擎的端到端验证。图形界面见计划 2。
"""
import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from config.defaults import (
    CLEAN_ACTIONS_NAME,
    CLEAN_REPORT_NAME,
    DEFAULT_THRESHOLDS,
)
from core.cache import save_scan
from core.cleaning.apply import (
    apply_plan,
    clean_logs_dir,
    write_actions_csv,
    write_report_csv,
)
from core.cleaning.plan import build_plan
from core.cleaning.rules import (
    format_rules_table,
    resolve_enabled_rules,
)
from core.discovery import DatasetSpec, discover_datasets
from core.embedder import extract_embeddings
from core.pipeline import run_all_dimensions
from core.scanner import ScanResult, scan_dataset
from core.scenes import compile_source_regex
from core.scoring import QualityReport, score_dataset

logger = logging.getLogger(__name__)

_GRADE_MARK = {"pass": "[通过]", "warn": "[告警]", "fail": "[不及格]"}


def inspect_target(target: Path, workers: Optional[int] = None,
                   cache_dir: Optional[Path] = None,
                   clean_opts: Optional[Dict] = None,
                   enabled: Optional[List[str]] = None,
                   embed: bool = False,
                   thresholds: Optional[Dict] = None,
                   external_links: bool = True
                   ) -> List[QualityReport]:
    """对目标目录执行完整质检，自动区分单数据集与批量模式。

    Args:
        target: 用户指定的目录。
        workers: 扫描并发线程数，None 表示按预留 20% 自动计算。
        cache_dir: 缓存目录，None 表示不落盘。
        clean_opts: 清洗选项字典，含 out_root / enabled /
            use_copy 三个键；None 表示不清洗。
        enabled: 启用的维度编号列表，None 表示启用全部已实现维度。
        embed: 是否执行 CLIP 特征提取阶段（E/F 维度的判定依据）。
            默认 False，需 --embed 显式开启。权重只从本地
            models/clip/open_clip_pytorch_model.bin 加载、不联网，
            需提前下载（约 577MB，地址见 README）；权重文件缺失
            时抛 RuntimeError。为 True 但依赖未安装时记录 WARNING
            并跳过，E/F 维度以「不适用」呈现，不中断整个流程。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。同一份
            阈值用于清洗前质检、清洗计划与清洗后复检。
        external_links: 是否读取经符号链接指向数据集目录之外的
            文件。默认 True 并在日志里告警；False 时一律跳过。

    Returns:
        QualityReport 列表，按总分降序排列。未发现任何数据集时
        返回空列表。

    Raises:
        ValueError: 目标目录不存在或不可读。
        FileExistsError: 清洗输出目录已存在。
        OSError: 清洗写盘失败。
    """
    specs, skipped = discover_datasets(target, external_links)
    for path in skipped:
        logger.warning("已跳过无法识别的目录：%s", path)
    if not specs:
        logger.error("未发现任何可识别的数据集：%s", target)
        return []

    multi = len(specs) > 1
    reports: List[QualityReport] = []
    for spec in specs:
        try:
            result = scan_dataset(spec, workers=workers)
        except ValueError as exc:
            logger.error("跳过数据集 %s：%s", spec.name, exc)
            continue
        if cache_dir is not None:
            save_scan(result, cache_dir)
        if embed:
            try:
                result = extract_embeddings(result)
            except ModuleNotFoundError as exc:
                logger.warning(
                    "CLIP 依赖不可用，E/F 维度将标记为不适用：%s",
                    exc)
        report = score_dataset(
            spec.name, run_all_dimensions(result, thresholds,
                                          enabled=enabled))
        reports.append(report)
        if clean_opts is not None:
            _clean_and_recheck(result, report, spec, multi,
                               workers, clean_opts, thresholds)

    reports.sort(key=lambda r: r.total_score, reverse=True)
    return reports


def _print_report(report: QualityReport) -> None:
    """把一份报告输出到日志。

    Args:
        report: 质检报告。
    """
    mark = _GRADE_MARK[report.grade]
    header = f"{report.dataset_name}：总分 {report.total_score} {mark}"
    if report.fused:
        header += f"（加权分 {report.weighted_score:.1f}，已熔断）"
    logger.info(header)

    for dim in report.dimensions:
        value = dim.score()
        shown = "不适用" if value is None else f"{value * 100:.0f}"
        logger.info("  维度 %s：%s", dim.dimension, shown)
        for check in dim.checks:
            if check.level in ("warn", "fatal"):
                logger.info("    [%s] %s —— %s", check.level,
                            check.item, check.detail)
    if report.fuse_reasons:
        logger.info("  熔断原因：%s", "；".join(report.fuse_reasons))


def _split_ids(raw: Optional[str]) -> Optional[List[str]]:
    """把逗号分隔的规则 id 串拆成列表。

    Args:
        raw: 原始字符串，None 表示未提供。

    Returns:
        去空白后的 id 列表；raw 为 None 时返回 None。
    """
    if raw is None:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def _recheck(dst_root: Path, workers: Optional[int],
             thresholds: Optional[Dict] = None
             ) -> Optional[QualityReport]:
    """对清洗产物重新扫描评分，得到真实的清洗后分数。

    分数不估算——「提高了多少分」必须由真实扫描得出，否则这个
    承诺无法验证。

    Args:
        dst_root: 清洗输出根目录。
        workers: 扫描线程数。
        thresholds: 阈值覆盖字典，须与清洗前质检用的是同一份，
            否则前后分数不可比。

    Returns:
        清洗后的质检报告；产物无法识别为数据集时返回 None。
    """
    specs, _ = discover_datasets(dst_root)
    if not specs:
        logger.error("清洗产物无法识别为数据集：%s", dst_root)
        return None
    result = scan_dataset(specs[0], workers=workers)
    return score_dataset(
        specs[0].name, run_all_dimensions(result, thresholds))


def _clean_and_recheck(result: ScanResult, before: QualityReport,
                       spec: DatasetSpec, multi: bool,
                       workers: Optional[int], opts: Dict,
                       thresholds: Optional[Dict] = None) -> None:
    """执行清洗、复检并写出两份报告。

    Args:
        result: 扫描结果。
        before: 清洗前的质检报告。
        spec: 数据集描述。
        multi: 是否批量模式，决定输出目录是否再套一层数据集名。
        workers: 扫描线程数。
        opts: 清洗选项字典，含 out_root / enabled / use_copy。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。

    Raises:
        FileExistsError: 输出目录已存在。
        OSError: 写盘失败。
    """
    out_root = Path(opts["out_root"])
    dst = out_root / spec.name if multi else out_root
    plan = build_plan(result, dst, opts["enabled"],
                      dict(DEFAULT_THRESHOLDS, **(thresholds or {})))
    stats, rows = apply_plan(plan, use_copy=opts["use_copy"])
    logs = clean_logs_dir(dst)
    write_actions_csv(logs / CLEAN_ACTIONS_NAME, rows)
    logger.info("清洗报告写入 %s", logs)

    after = _recheck(dst, workers, thresholds)
    if after is None:
        return
    stamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    write_report_csv(logs / CLEAN_REPORT_NAME, plan, stats,
                     before, after, stamp)
    logger.info("%s 清洗完成：总分 %d → %d（加权 %.1f → %.1f）",
                spec.name, before.total_score, after.total_score,
                before.weighted_score, after.weighted_score)


def _build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。

    Returns:
        已配置好全部参数的 ArgumentParser 实例。
    """
    parser = argparse.ArgumentParser(
        description="YOLO 数据集质量检测工具（核心引擎 CLI）")
    parser.add_argument("target", type=str, nargs="?",
                        default=None,
                        help="数据集目录，或含多个数据集的父目录")
    # help 文本里的 % 需转义，否则 argparse 会当作格式化占位符
    parser.add_argument("--workers", type=int, default=None,
                        help="扫描线程数，默认按预留 20%% 自动计算")
    parser.add_argument("--cache", type=str, default=None,
                        help="扫描结果缓存目录，默认不落盘")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING",
                                 "ERROR"],
                        help="日志级别，默认 INFO")
    parser.add_argument("--clean", action="store_true",
                        help="启用清洗，输出到新目录，原数据集不动")
    parser.add_argument("--clean-on", type=str, default=None,
                        help="额外启用的清洗规则，逗号分隔")
    parser.add_argument("--clean-off", type=str, default=None,
                        help="关闭的清洗规则，逗号分隔")
    parser.add_argument("--clean-out", type=str, default=None,
                        help="清洗输出根目录，默认 <TARGET>_cleaned")
    parser.add_argument("--clean-copy", action="store_true",
                        help="强制真实拷贝，不使用硬链接")
    parser.add_argument("--clean-list-rules", action="store_true",
                        help="打印全部清洗规则后退出，不扫描")
    parser.add_argument("--scene-regex", type=str, default="",
                        help="识别视频帧号后缀的正则，去掉匹配部分后"
                             "文件名相同即视为同一视频；默认识别 "
                             "_frame数字 与 _秒数s。正则以 - 开头时"
                             "写成 --scene-regex=正则")
    parser.add_argument("--no-external-links", action="store_true",
                        help="跳过经符号链接指向数据集目录之外的文件；"
                             "数据集来源不可信时使用。默认读取并告警")
    parser.add_argument("--dims", type=str, default=None,
                        help="启用的检测维度，逗号分隔，默认全部")
    parser.add_argument("--embed", action="store_true",
                        help="启用 CLIP 特征提取阶段（E/F 维度依据），"
                             "默认关闭。权重只从本地 models/clip/"
                             "open_clip_pytorch_model.bin 加载、不联网，"
                             "需提前下载（约 577MB，地址见 README），"
                             "文件缺失时报错")
    return parser


def _build_clean_opts(args: argparse.Namespace) -> Dict:
    """从命令行参数构造清洗选项字典。

    Args:
        args: 已解析的命令行参数。

    Returns:
        含 out_root / enabled / use_copy 三个键的字典。

    Raises:
        ValueError: 规则 id 未知或 on/off 冲突。
    """
    enabled = resolve_enabled_rules(_split_ids(args.clean_on),
                                    _split_ids(args.clean_off))
    out = (Path(args.clean_out) if args.clean_out
           else Path(str(args.target).rstrip("/\\") + "_cleaned"))
    logger.info("清洗已启用，输出到 %s，规则 %d 条",
                out, len(enabled))
    return {"out_root": out, "enabled": enabled,
            "use_copy": args.clean_copy}


def main(argv: Optional[List[str]] = None) -> int:
    """命令行入口。

    Args:
        argv: 参数列表，None 表示取 sys.argv[1:]。

    Returns:
        退出码：0 成功，2 目标目录不可用，3 未发现数据集，
        4 清洗失败。
    """
    args = _build_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s")

    if args.clean_list_rules:
        sys.stdout.write(format_rules_table() + "\n")
        return 0

    if args.target is None:
        logger.error("缺少目标目录。用法：python cli.py TARGET")
        return 2

    try:
        compile_source_regex(args.scene_regex)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    thresholds = ({"scene_source_regex": args.scene_regex}
                  if args.scene_regex else None)

    clean_opts = None
    if args.clean:
        try:
            clean_opts = _build_clean_opts(args)
        except ValueError as exc:
            logger.error("%s", exc)
            return 4
    elif args.clean_on or args.clean_off:
        logger.error(
            "指定了 --clean-on/--clean-off 但未指定 --clean，"
            "清洗不会执行；请补上 --clean 或删除这些参数")
        return 4

    target = Path(args.target)
    cache_dir = Path(args.cache) if args.cache else None
    try:
        reports = inspect_target(
            target, args.workers, cache_dir, clean_opts,
            _split_ids(args.dims), args.embed, thresholds,
            not args.no_external_links)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    except FileExistsError as exc:
        logger.error("%s", exc)
        return 4
    except OSError as exc:
        logger.error("清洗写盘失败：%s", exc)
        return 4

    if not reports:
        return 3

    logger.info("=" * 60)
    logger.info("质检完成，共 %d 个数据集（按总分降序）",
                len(reports))
    logger.info("=" * 60)
    for report in reports:
        _print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
