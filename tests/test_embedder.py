# -*- coding: utf-8 -*-
"""CLIP 特征提取阶段测试。

使用假模型加载器注入，不依赖真实 CLIP 权重下载，保持测试秒级、
可离线运行。真实模型加载的正确性由 core/embedder.py 里
load_clip_model 的实现直接对照 open_clip 官方接口保证，不在此处
用真实权重验证（那属于人工冒烟测试的范畴）。
"""
import threading
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

from core.discovery import DatasetSpec
from core.embedder import extract_embeddings
from core.scanner import BOXES_COLUMNS, IMAGES_COLUMNS, ScanResult


class _FakePreprocess:
    """假预处理：把 PIL 图转成固定形状张量，不做真实归一化。"""

    def __call__(self, image) -> torch.Tensor:
        return torch.zeros(3, 4, 4)


class _FakeModel:
    """假 CLIP 模型：用输入张量批内均值生成确定性 512 维向量。"""

    def encode_image(self, tensors: torch.Tensor) -> torch.Tensor:
        batch = tensors.shape[0]
        base = tensors.mean(dim=(1, 2, 3)).reshape(batch, 1)
        return base.expand(batch, 512).clone() + 1.0

    def eval(self) -> "_FakeModel":
        return self


def _fake_loader(device: str) -> Tuple[_FakeModel, _FakePreprocess]:
    return _FakeModel(), _FakePreprocess()


def _write_img(path: Path, color: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((64, 64, 3), color, dtype=np.uint8))


def _build_result(tmp_path: Path) -> ScanResult:
    """构造两张有效图 + 一张损坏图 + 每图一个检测框的扫描结果。"""
    img_dir = tmp_path / "images"
    _write_img(img_dir / "a.jpg", 50)
    _write_img(img_dir / "b.jpg", 200)
    (tmp_path / "images" / "c.jpg").write_bytes(b"broken")

    images = pd.DataFrame([
        {"img_id": 0, "dataset": "ds", "split": "train",
         "img_path": str(img_dir / "a.jpg"), "label_path": "a.txt",
         "width": 64, "height": 64, "channels": 3, "file_size": 1,
         "md5": "m0", "phash": 0, "gray_mean": 50.0, "lap_var": 0.0,
         "entropy": 0.0, "is_gray": False, "is_corrupt": False,
         "has_label_file": True, "box_count": 1,
         "exif_orientation": 0, "exif_size_mismatch": False,
         "emb_idx": -1, "scan_error": ""},
        {"img_id": 1, "dataset": "ds", "split": "train",
         "img_path": str(img_dir / "b.jpg"), "label_path": "b.txt",
         "width": 64, "height": 64, "channels": 3, "file_size": 1,
         "md5": "m1", "phash": 0, "gray_mean": 200.0, "lap_var": 0.0,
         "entropy": 0.0, "is_gray": False, "is_corrupt": False,
         "has_label_file": True, "box_count": 1,
         "exif_orientation": 0, "exif_size_mismatch": False,
         "emb_idx": -1, "scan_error": ""},
        {"img_id": 2, "dataset": "ds", "split": "train",
         "img_path": str(img_dir / "c.jpg"), "label_path": "c.txt",
         "width": 0, "height": 0, "channels": 0, "file_size": 1,
         "md5": "", "phash": 0, "gray_mean": 0.0, "lap_var": 0.0,
         "entropy": 0.0, "is_gray": False, "is_corrupt": True,
         "has_label_file": True, "box_count": 0,
         "exif_orientation": 0, "exif_size_mismatch": False,
         "emb_idx": -1, "scan_error": "解码失败"},
    ], columns=list(IMAGES_COLUMNS))

    boxes = pd.DataFrame([
        {"box_id": 0, "img_id": 0, "dataset": "ds", "split": "train",
         "cls": 0, "x_c": 0.5, "y_c": 0.5, "w": 0.5, "h": 0.5,
         "px_area": 1024.0, "wh_ratio": 1.0, "is_out_of_bound": False,
         "is_touch_edge": False, "shape_type": "bbox", "n_vertices": 0,
         "poly_area": 0.0, "poly_self_intersect": False, "line_no": 1,
         "emb_idx": -1, "error": "", "error_code": ""},
        {"box_id": 1, "img_id": 1, "dataset": "ds", "split": "train",
         "cls": 0, "x_c": 0.5, "y_c": 0.5, "w": 0.01, "h": 0.01,
         "px_area": 0.4, "wh_ratio": 1.0, "is_out_of_bound": False,
         "is_touch_edge": False, "shape_type": "bbox", "n_vertices": 0,
         "poly_area": 0.0, "poly_self_intersect": False, "line_no": 1,
         "emb_idx": -1, "error": "", "error_code": ""},
    ], columns=list(BOXES_COLUMNS))

    spec = DatasetSpec(root=tmp_path, name="ds", layout="flat",
                       splits={"all": (img_dir, img_dir)},
                       class_names=["a"], nc=1,
                       nc_source="data.yaml")
    return ScanResult(images_df=images, boxes_df=boxes,
                      task_type="detect", spec=spec)


def test_extract_embeddings_fills_img_emb(tmp_path: Path) -> None:
    """有效图片都产出特征，损坏图不参与。"""
    result = extract_embeddings(
        _build_result(tmp_path), device="cpu",
        model_loader=_fake_loader)
    assert result.img_emb.shape == (2, 512)
    assert result.images_df.loc[
        result.images_df["img_id"] == 0, "emb_idx"].iloc[0] == 0
    assert result.images_df.loc[
        result.images_df["img_id"] == 1, "emb_idx"].iloc[0] == 1
    assert result.images_df.loc[
        result.images_df["img_id"] == 2, "emb_idx"].iloc[0] == -1


def test_extract_embeddings_skips_tiny_box(tmp_path: Path) -> None:
    """短边小于 8px 的框跳过提特征，emb_idx 保持 -1。"""
    result = extract_embeddings(
        _build_result(tmp_path), device="cpu",
        model_loader=_fake_loader)
    # box_id=0 边长 32px（0.5*64），够大；box_id=1 边长 0.64px，太小
    assert result.boxes_df.loc[
        result.boxes_df["box_id"] == 0, "emb_idx"].iloc[0] == 0
    assert result.boxes_df.loc[
        result.boxes_df["box_id"] == 1, "emb_idx"].iloc[0] == -1
    assert result.box_emb.shape == (1, 512)


def test_extract_embeddings_cpu_samples_per_class(tmp_path: Path
                                                   ) -> None:
    """CPU 设备下按 clip_sample_per_class 对每类框做上限采样。"""
    result = extract_embeddings(
        _build_result(tmp_path), thresholds={
            "clip_sample_per_class": 1},
        device="cpu", model_loader=_fake_loader)
    sampled = (result.boxes_df["emb_idx"] >= 0).sum()
    assert sampled <= 1


def test_extract_embeddings_progress_called(tmp_path: Path) -> None:
    """两个子阶段都回调进度文案。"""
    seen: List[str] = []
    extract_embeddings(_build_result(tmp_path), device="cpu",
                       model_loader=_fake_loader,
                       on_progress=seen.append)
    assert len(seen) >= 2


def test_detect_device_returns_cpu_or_cuda() -> None:
    """设备检测只返回 cpu 或 cuda。"""
    from core.embedder import detect_device

    assert detect_device() in ("cpu", "cuda")


class _ThreadRecordingPreprocess:
    """记录调用线程并按图像均值生成张量，用于验证并行与顺序。"""

    def __init__(self) -> None:
        self.thread_ids: List[int] = []
        self._lock = threading.Lock()

    def __call__(self, image) -> torch.Tensor:
        time.sleep(0.02)
        with self._lock:
            self.thread_ids.append(threading.get_ident())
        value = float(np.asarray(image).mean())
        return torch.full((3, 4, 4), value)


def test_batch_encode_preprocesses_in_parallel_threads() -> None:
    """预处理在多个工作线程中执行，而非主线程串行。"""
    from core.embedder import _batch_encode

    preprocess = _ThreadRecordingPreprocess()
    images = [np.full((16, 16, 3), i, dtype=np.uint8)
              for i in range(16)]
    _batch_encode(images, _FakeModel(), preprocess, "cpu", 8,
                  workers=4)
    assert len(preprocess.thread_ids) == 16
    assert len(set(preprocess.thread_ids)) > 1


class _OrderModel:
    """假模型：输出 (均值, 1, 0, ...)，归一化后第 0/1 维之比仍等于均值。"""

    def encode_image(self, tensors: torch.Tensor) -> torch.Tensor:
        batch = tensors.shape[0]
        out = torch.zeros(batch, 512)
        out[:, 0] = tensors.mean(dim=(1, 2, 3))
        out[:, 1] = 1.0
        return out


def test_batch_encode_keeps_input_order() -> None:
    """并行预处理后特征行顺序与输入图像顺序一致。"""
    from core.embedder import _batch_encode

    images = [np.full((16, 16, 3), i * 10, dtype=np.uint8)
              for i in range(16)]
    emb = _batch_encode(images, _OrderModel(),
                        _ThreadRecordingPreprocess(), "cpu", 8,
                        workers=4)
    recovered = emb[:, 0] / emb[:, 1]
    assert np.allclose(recovered, [i * 10 for i in range(16)],
                       atol=1e-3)


def test_preprocess_workers_cpu_is_sequential() -> None:
    """CPU 推理时预处理不并行，避免与 torch 内部线程争抢。"""
    from core.embedder import _preprocess_workers

    assert _preprocess_workers("cpu") == 1


def test_preprocess_workers_cuda_is_parallel_but_capped() -> None:
    """GPU 推理时预处理并行，线程数不超过 8（实测 4 线程即饱和）。"""
    from core.embedder import _preprocess_workers

    assert 2 <= _preprocess_workers("cuda", cpu_count=64) <= 8
    assert _preprocess_workers("cuda", cpu_count=2) == 1
