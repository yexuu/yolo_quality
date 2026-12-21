# -*- coding: utf-8 -*-
"""后台任务：跑在工作线程，经队列把进度与结果回传给界面。

使用方法：
    import queue, threading
    from ui import worker
    out = queue.Queue()
    worker.start(worker.run_scan, specs, 8, None, out,
                 threading.Event())

设计说明：本模块**绝不触碰任何 tkinter 控件**（tkinter 非线程安全），
与界面之间唯一的通道是 queue.Queue。每个 run_* 无论成功失败，最后
必定放一个 EV_FINISHED——漏放会让界面按钮永久禁用，变成半死状态。

取消的粒度是数据集：scan_dataset 内部不支持中途停止，因此只在每个
数据集开始前检查取消标志。界面文案要如实说明这一点。
"""
import logging
import queue
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

from config.defaults import (
    CLEAN_ACTIONS_NAME,
    CLEAN_REPORT_NAME,
    DEFAULT_THRESHOLDS,
)
from core.cleaning.apply import (
    apply_plan,
    clean_logs_dir,
    write_actions_csv,
    write_report_csv,
)
from core.cleaning.plan import (
    KIND_REWRITE,
    KIND_SKIP,
    CleanOverrides,
    CleanPlan,
    build_plan,
)
from core.discovery import DatasetSpec, discover_datasets
from core.pipeline import inspect_one
from core.scanner import ScanResult
from core.scoring import QualityReport

logger = logging.getLogger(__name__)

# ===== 事件类型 =====
EV_PROGRESS = "progress"        # (名称, 序号, 总数)
EV_REPORT = "report"            # (数据集名, QualityReport, ScanResult)
EV_PLAN = "plan"                # (CleanPlan, 统计 dict, 按规则计数)
EV_CLEAN_DONE = "clean_done"    # (CleanStats, 复检后的 QualityReport)
EV_LOG = "log"                  # (时间, 级别, 文本)
EV_ERROR = "error"              # (阶段名, 错误文本)
EV_FINISHED = "finished"        # ()


def _log_event(level: str, text: str) -> tuple:
    """构造带时间戳的 EV_LOG 事件元组。

    界面日志弹窗要按时间列展示，时间戳统一在事件产生处打，不用
    界面收到事件的时刻——两者可能因队列积压而错开。

    Args:
        level: 日志级别文本，如 "INFO" / "ERROR"。
        text: 日志正文。

    Returns:
        (EV_LOG, 时间字符串, 级别, 正文) 四元组。
    """
    stamp = datetime.now().strftime("%H:%M:%S")
    return (EV_LOG, stamp, level, text)


def start(fn: Callable[..., None], *args: object
          ) -> threading.Thread:
    """在后台线程中执行一个任务函数。

    用守护线程：用户直接关窗口时不应被未结束的扫描卡住不退出。

    Args:
        fn: 要执行的函数，通常是本模块的某个 run_*。
        *args: 传给 fn 的位置参数。

    Returns:
        已启动的线程对象。
    """
    thread = threading.Thread(target=fn, args=args, daemon=True)
    thread.start()
    return thread


def summarize_plan(plan: CleanPlan) -> Dict[str, int]:
    """统计清洗计划的规模，供界面预览区显示。

    Args:
        plan: 清洗计划。

    Returns:
        含 file_total / skipped / rewritten / lines_dropped 的字典。
    """
    skipped = sum(1 for a in plan.file_actions
                  if a.kind == KIND_SKIP)
    rewritten = sum(1 for a in plan.file_actions
                    if a.kind == KIND_REWRITE)
    lines = sum(len(a.line_actions) for a in plan.file_actions)
    return {"file_total": len(plan.file_actions),
            "skipped": skipped, "rewritten": rewritten,
            "lines_dropped": lines}


def count_by_rule(plan: CleanPlan) -> Dict[str, int]:
    """按规则 id 统计命中的动作数，供界面分类列出。

    Args:
        plan: 清洗计划。

    Returns:
        rule_id 到命中次数的映射。
    """
    counts: Dict[str, int] = {}
    for action in plan.file_actions:
        for rule_id in action.rule_ids:
            counts[rule_id] = counts.get(rule_id, 0) + 1
        for line in action.line_actions:
            counts[line.rule_id] = counts.get(line.rule_id, 0) + 1
    return counts


def run_scan(specs: List[DatasetSpec], workers: Optional[int],
             cache_dir: Optional[Path], enabled: Optional[List[str]],
             embed: bool, out: "queue.Queue",
             cancel: threading.Event,
             thresholds: Optional[Dict] = None) -> None:
    """扫描并评分一批数据集。

    单个数据集失败不中断其余的——一个坏数据集不该让整批白跑。

    Args:
        specs: 待检测的数据集列表。
        workers: 扫描线程数，None 表示自动。
        cache_dir: 缓存目录，None 表示不落盘。
        enabled: 启用的维度编号列表，None 表示启用全部已实现维度。
        embed: 是否执行 CLIP 特征提取阶段，见
            core.pipeline.inspect_one 的同名参数说明。
        out: 事件队列。
        cancel: 取消标志，每个数据集开始前检查一次。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。
    """
    total = len(specs)
    try:
        for idx, spec in enumerate(specs, start=1):
            if cancel.is_set():
                out.put(_log_event("INFO", "已取消，停止后续数据集"))
                break
            out.put((EV_PROGRESS, spec.name, idx, total))
            try:
                result, report = inspect_one(
                    spec, workers, cache_dir,
                    lambda text: out.put(_log_event("INFO", text)),
                    enabled, embed, thresholds)
            except ValueError as exc:
                logger.error("跳过数据集 %s：%s", spec.name, exc)
                out.put(_log_event(
                    "ERROR", f"跳过 {spec.name}：{exc}"))
                continue
            out.put((EV_REPORT, spec.name, report, result))
    except OSError as exc:
        logger.error("扫描失败：%s", exc)
        out.put((EV_ERROR, "扫描", str(exc)))
    finally:
        out.put((EV_FINISHED,))


def run_plan(result: ScanResult, dst: Path, enabled: List[str],
             overrides: Optional[CleanOverrides],
             out: "queue.Queue",
             thresholds: Optional[Dict] = None) -> None:
    """构建清洗计划并回传规模统计，不碰磁盘。

    Args:
        result: 扫描结果。
        dst: 输出根目录。
        enabled: 启用的规则 id 列表。
        overrides: 人工复核产生的豁免键，None 表示无。
        out: 事件队列。
        thresholds: 阈值覆盖字典，须与质检时用的是同一份。
    """
    try:
        plan = build_plan(
            result, dst, enabled,
            dict(DEFAULT_THRESHOLDS, **(thresholds or {})),
            overrides)
        out.put((EV_PLAN, plan, summarize_plan(plan),
                 count_by_rule(plan)))
    except (OSError, ValueError) as exc:
        logger.error("生成清洗计划失败：%s", exc)
        out.put((EV_ERROR, "清洗预览", str(exc)))
    finally:
        out.put((EV_FINISHED,))


def run_clean(plan: CleanPlan, before: QualityReport,
              use_copy: bool, workers: Optional[int],
              out: "queue.Queue",
              thresholds: Optional[Dict] = None) -> None:
    """执行清洗、复检产物并写出两份报告。

    分数不估算——「提高了多少分」必须由真实扫描得出，否则这个承诺
    无法验证。产物无法识别为数据集时不写汇总报告，也不编造分数。

    Args:
        plan: 清洗计划。
        before: 清洗前的质检报告。
        use_copy: True 时全量真实拷贝，不使用硬链接。
        workers: 复检扫描线程数。
        out: 事件队列。
        thresholds: 阈值覆盖字典，复检须与清洗前质检用同一份。
    """
    dst = Path(plan.dst_root)
    try:
        out.put(_log_event("INFO", f"正在写出到 {dst}"))
        stats, rows = apply_plan(plan, use_copy=use_copy)
        logs = clean_logs_dir(dst)
        write_actions_csv(logs / CLEAN_ACTIONS_NAME, rows)
        out.put(_log_event("INFO", f"清洗报告写入 {logs}"))

        out.put(_log_event("INFO", "正在复检清洗产物"))
        specs, _ = discover_datasets(dst)
        if not specs:
            out.put((EV_ERROR, "复检",
                     f"清洗产物无法识别为数据集：{dst}"))
            return
        _, after = inspect_one(specs[0], workers,
                               thresholds=thresholds)
        stamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        write_report_csv(logs / CLEAN_REPORT_NAME, plan, stats,
                         before, after, stamp)
        out.put((EV_CLEAN_DONE, stats, after))
    except FileExistsError as exc:
        logger.error("清洗输出目录已存在：%s", exc)
        out.put((EV_ERROR, "清洗", str(exc)))
    except OSError as exc:
        logger.error("清洗写盘失败：%s", exc)
        out.put((EV_ERROR, "清洗", f"写盘失败：{exc}"))
    finally:
        out.put((EV_FINISHED,))
