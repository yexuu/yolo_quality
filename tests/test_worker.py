# -*- coding: utf-8 -*-
"""后台任务事件序列测试：不起 Tk，只验队列里的事件。

运行方式：
    python3 -m pytest tests/test_worker.py -v
"""
import queue
import threading
from pathlib import Path
from typing import List
from unittest.mock import patch

import cv2
import numpy as np

from config.defaults import DEFAULT_THRESHOLDS
from core.cleaning.plan import build_plan
from core.discovery import discover_datasets
from core.pipeline import inspect_one
from ui import worker


def _build(root: Path, name: str = "ds") -> Path:
    """构造一个可用的小数据集。

    Args:
        root: 父目录。
        name: 数据集目录名。

    Returns:
        数据集根目录。
    """
    target = root / name
    rng = np.random.RandomState(0)
    img_dir = target / "train" / "images"
    lbl_dir = target / "train" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        cv2.imwrite(
            str(img_dir / f"{i}.jpg"),
            rng.randint(0, 255, (120, 160, 3)).astype(np.uint8))
        (lbl_dir / f"{i}.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (target / "data.yaml").write_text(
        "nc: 2\nnames: ['a', 'b']\n", encoding="utf-8")
    return target


def _drain(out: "queue.Queue") -> List[tuple]:
    """把队列里的事件全部取出。

    Args:
        out: 事件队列。

    Returns:
        事件元组列表。
    """
    events = []
    while not out.empty():
        events.append(out.get_nowait())
    return events


def _kinds(events: List[tuple]) -> List[str]:
    """取出事件类型序列。

    Args:
        events: 事件元组列表。

    Returns:
        事件类型字符串列表。
    """
    return [e[0] for e in events]


def test_scan_emits_report_then_finished(tmp_path: Path) -> None:
    """扫描产出 report 事件，并以 finished 收尾。"""
    specs, _ = discover_datasets(_build(tmp_path))
    out: "queue.Queue" = queue.Queue()
    worker.run_scan(specs, 2, None, None, False, out,
                    threading.Event())
    kinds = _kinds(_drain(out))
    assert worker.EV_REPORT in kinds
    assert kinds[-1] == worker.EV_FINISHED


def test_scan_reports_progress(tmp_path: Path) -> None:
    """扫描期间有进度事件，界面才有东西可显示。"""
    specs, _ = discover_datasets(_build(tmp_path))
    out: "queue.Queue" = queue.Queue()
    worker.run_scan(specs, 2, None, None, False, out,
                    threading.Event())
    assert worker.EV_PROGRESS in _kinds(_drain(out))


def test_scan_respects_enabled_dims(tmp_path: Path) -> None:
    """enabled 透传到判定层，report 里只含被启用的维度。"""
    specs, _ = discover_datasets(_build(tmp_path))
    out: "queue.Queue" = queue.Queue()
    worker.run_scan(specs, 2, None, ["B"], False, out,
                    threading.Event())
    reports = [e for e in _drain(out) if e[0] == worker.EV_REPORT]
    assert reports
    _, _, report, _ = reports[0]
    assert [d.dimension for d in report.dimensions] == ["B"]


def test_cancel_before_start_skips_scan(tmp_path: Path) -> None:
    """已置位的取消标志让扫描一个数据集都不跑。"""
    specs, _ = discover_datasets(_build(tmp_path))
    cancel = threading.Event()
    cancel.set()
    out: "queue.Queue" = queue.Queue()
    worker.run_scan(specs, 2, None, None, False, out, cancel)
    events = _drain(out)
    kinds = _kinds(events)
    assert worker.EV_REPORT not in kinds
    assert kinds[-1] == worker.EV_FINISHED
    log_events = [e for e in events if e[0] == worker.EV_LOG]
    assert log_events
    _, stamp, level, text = log_events[0]
    assert stamp and level == "INFO" and "已取消" in text


def test_scan_error_still_finishes(tmp_path: Path) -> None:
    """单个数据集失败不影响收尾，界面不会卡在禁用状态。"""
    specs, _ = discover_datasets(_build(tmp_path))
    for split_dirs in specs[0].splits.values():
        for path in split_dirs[0].iterdir():
            path.unlink()          # 删光图片，制造扫描失败
    out: "queue.Queue" = queue.Queue()
    worker.run_scan(specs, 2, None, None, False, out,
                    threading.Event())
    assert _kinds(_drain(out))[-1] == worker.EV_FINISHED


def test_run_scan_embed_flag_forwarded(tmp_path: Path,
                                       monkeypatch) -> None:
    """embed 参数被原样透传给 inspect_one。

    预置一个假模型进 core.embedder._MODEL_CACHE，让 embed=True 时
    真正跑到的特征提取阶段命中缓存分支、不触发真实 CLIP 权重
    下载或推理——这里只验证参数透传链路，不是特征提取本身的
    正确性（那由 tests/test_embedder.py 覆盖）。
    """
    import torch

    from core import embedder

    class _FakeModel:
        def encode_image(self, tensors: torch.Tensor) -> torch.Tensor:
            batch = tensors.shape[0]
            return torch.ones(batch, 512)

        def eval(self) -> "_FakeModel":
            return self

    class _FakePreprocess:
        def __call__(self, image) -> torch.Tensor:
            return torch.zeros(3, 4, 4)

    fake = (_FakeModel(), _FakePreprocess())
    monkeypatch.setitem(embedder._MODEL_CACHE, "cpu", fake)
    monkeypatch.setitem(embedder._MODEL_CACHE, "cuda", fake)

    captured = {}
    original = worker.inspect_one

    def _spy(spec, workers, cache_dir, on_progress, enabled,
            embed=False, thresholds=None):
        captured["embed"] = embed
        return original(spec, workers, cache_dir, on_progress,
                        enabled, embed, thresholds)

    monkeypatch.setattr(worker, "inspect_one", _spy)
    specs, _ = discover_datasets(_build(tmp_path))
    out: "queue.Queue" = queue.Queue()
    worker.run_scan(specs, 2, None, None, True, out,
                    threading.Event())
    assert captured["embed"] is True


def test_plan_emits_plan_and_summary(tmp_path: Path) -> None:
    """预览产出 plan 事件，带统计字典与按规则计数。"""
    specs, _ = discover_datasets(_build(tmp_path))
    result, _ = inspect_one(specs[0], workers=2)
    out: "queue.Queue" = queue.Queue()
    worker.run_plan(result, tmp_path / "out", ["coord_oob"], None,
                    out)
    events = _drain(out)
    plan_ev = [e for e in events if e[0] == worker.EV_PLAN]
    assert len(plan_ev) == 1
    assert len(plan_ev[0]) == 4
    assert "file_total" in plan_ev[0][2]
    assert isinstance(plan_ev[0][3], dict)
    assert _kinds(events)[-1] == worker.EV_FINISHED


def test_clean_emits_done_with_after_report(tmp_path: Path) -> None:
    """清洗产出 clean_done，带统计与复检后的报告。"""
    specs, _ = discover_datasets(_build(tmp_path))
    result, before = inspect_one(specs[0], workers=2)
    plan = build_plan(result, tmp_path / "out", ["coord_oob"],
                      DEFAULT_THRESHOLDS)
    out: "queue.Queue" = queue.Queue()
    worker.run_clean(plan, before, False, 2, out)
    events = _drain(out)
    done = [e for e in events if e[0] == worker.EV_CLEAN_DONE]
    assert len(done) == 1
    assert done[0][2].total_score >= 0
    assert (tmp_path / "out_clean_logs"
            / "_clean_report.csv").is_file()
    assert _kinds(events)[-1] == worker.EV_FINISHED


def test_clean_existing_dir_emits_error(tmp_path: Path) -> None:
    """输出目录已存在时发 error 事件，且仍然收尾。"""
    specs, _ = discover_datasets(_build(tmp_path))
    result, before = inspect_one(specs[0], workers=2)
    (tmp_path / "out").mkdir()
    plan = build_plan(result, tmp_path / "out", ["coord_oob"],
                      DEFAULT_THRESHOLDS)
    out: "queue.Queue" = queue.Queue()
    worker.run_clean(plan, before, False, 2, out)
    kinds = _kinds(_drain(out))
    assert worker.EV_ERROR in kinds
    assert kinds[-1] == worker.EV_FINISHED


def test_start_runs_in_background() -> None:
    """start 返回已启动的线程，join 后任务已完成。"""
    seen: List[int] = []
    thread = worker.start(seen.append, 7)
    thread.join(timeout=5)
    assert seen == [7]


def test_plan_applies_overrides(tmp_path: Path) -> None:
    """传入 overrides 后被豁免的图不再 skip。

    _build 生成的是随机噪声图，天然不模糊；把 0.jpg 换成纯灰图
    （拉普拉斯方差为 0）保证 blur 规则必命中。
    """
    from core.cleaning.plan import KIND_SKIP, CleanOverrides
    root = _build(tmp_path)
    cv2.imwrite(str(root / "train" / "images" / "0.jpg"),
                np.full((120, 160, 3), 128, dtype=np.uint8))
    specs, _ = discover_datasets(root)
    result, _ = inspect_one(specs[0], workers=2)
    images = result.images_df
    target = images[images["img_path"].astype(str).str.endswith("0.jpg")]
    img_id = int(target["img_id"].iloc[0])
    first = str(target["img_path"].iloc[0])
    out: "queue.Queue" = queue.Queue()
    worker.run_plan(result, tmp_path / "out", ["blur"], None, out)
    plain = [e for e in _drain(out) if e[0] == worker.EV_PLAN][0][1]
    assert {str(f.src): f.kind for f in plain.file_actions}[first] \
        == KIND_SKIP
    ov = CleanOverrides(files={(img_id, "blur")})
    out = queue.Queue()
    worker.run_plan(result, tmp_path / "out", ["blur"], ov, out)
    plan = [e for e in _drain(out) if e[0] == worker.EV_PLAN][0][1]
    assert {str(f.src): f.kind for f in plan.file_actions}[first] \
        != KIND_SKIP


def test_run_plan_forwards_thresholds(tmp_path: Path) -> None:
    """清洗预览把自定义阈值传给计划构建。"""
    seen = {}

    def fake_build(result, dst, enabled, thresholds, overrides=None):
        seen.update(thresholds)
        raise ValueError("stop")

    out: "queue.Queue" = queue.Queue()
    with patch("ui.worker.build_plan", fake_build):
        worker.run_plan(None, tmp_path / "out", ["scene_resplit"],
                        None, out, {"scene_source_regex": "x$"})
    assert seen["scene_source_regex"] == "x$"
    assert "phash_hamming_thresh" in seen
