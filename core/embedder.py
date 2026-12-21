# -*- coding: utf-8 -*-
"""CLIP 特征提取：阶段二，产出整图与标注框的语义特征，供 E/F 维度
使用。

使用方法：
    from core.embedder import extract_embeddings
    result = extract_embeddings(scan_result)
    print(result.img_emb.shape, result.box_emb.shape)

设计说明：与扫描阶段（线程池、CPU 解码为主）并发策略不同，本阶段
是模型批量推理，走批处理——有 GPU 用大 batch 单进程推理；无 GPU 时
对标注框按类分层采样，控制纯 CPU 环境下的推理耗时（无 GPU 时该
阶段耗时可达全流程十倍以上）。模型只加载一次，跨批复用，避免重复
承担 350MB 权重加载与转移到设备的开销。GPU 路径的瓶颈在 CPU 端
预处理，故 GPU 推理时用线程池并行预处理；CPU 推理时保持串行。
"""
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from config.defaults import (
    CLIP_BATCH_SIZE_CPU,
    CLIP_BATCH_SIZE_GPU,
    CLIP_BOX_CONTEXT_EXPAND,
    CLIP_EMBED_DIM,
    CLIP_MIN_BOX_EDGE_PX,
    CLIP_MODEL_NAME,
    DEFAULT_THRESHOLDS,
)
from core.labels import bbox_pixel_rect
from core.pool import calc_workers
from core.scanner import ScanResult

logger = logging.getLogger(__name__)

ModelLoader = Callable[[str], Tuple[object, object]]

_MODEL_CACHE: Dict[str, Tuple[object, object]] = {}

# CLIP 权重本地路径：只从本地文件加载，不经 HuggingFace Hub，进程内
# 不会发起任何联网请求。权重需提前在可联网环境下载后放到该路径。
_CLIP_LOCAL_WEIGHTS: Path = (
    Path(__file__).resolve().parent.parent
    / "models" / "clip" / "open_clip_pytorch_model.bin"
)


def detect_device() -> str:
    """检测可用推理设备。

    Returns:
        有可用 CUDA 设备时返回 "cuda"，否则 "cpu"。
    """
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_clip_model(device: str) -> Tuple[object, object]:
    """加载 CLIP 模型与预处理变换，同进程内按设备缓存。

    权重只从本地文件（models/clip/open_clip_pytorch_model.bin）加载，
    不经 HuggingFace Hub，不发起任何联网请求；此后同一设备的重复
    调用直接复用缓存，不会重复加载。权重需提前在可联网环境下载后
    放到该路径。

    Args:
        device: "cuda" 或 "cpu"。

    Returns:
        (model, preprocess) 二元组。

    Raises:
        ModuleNotFoundError: torch 或 open_clip_torch 未安装。
        RuntimeError: 本地权重文件不存在。
    """
    if device in _MODEL_CACHE:
        return _MODEL_CACHE[device]
    if not _CLIP_LOCAL_WEIGHTS.is_file():
        raise RuntimeError(
            f"CLIP 权重文件不存在：{_CLIP_LOCAL_WEIGHTS}。请在可联网"
            "机器上执行 `huggingface-cli download "
            "timm/vit_base_patch32_clip_224.openai "
            "open_clip_pytorch_model.bin --local-dir "
            f"{_CLIP_LOCAL_WEIGHTS.parent}` 下载后，把该文件拷贝到"
            "本机同一路径下。"
        )
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=str(_CLIP_LOCAL_WEIGHTS),
        device=device)
    model.eval()
    _MODEL_CACHE[device] = (model, preprocess)
    logger.info("CLIP 模型加载完成：%s（设备 %s，本地权重 %s）",
               CLIP_MODEL_NAME, device, _CLIP_LOCAL_WEIGHTS)
    return model, preprocess


def _crop_context(image: np.ndarray, left: float, top: float,
                  right: float, bottom: float
                  ) -> Optional[np.ndarray]:
    """按外接矩形外扩上下文比例裁剪，短边不足最小像素数时跳过。

    Args:
        image: BGR 图像数组。
        left: 外接矩形左边界（像素，未裁剪到图像范围）。
        top: 外接矩形上边界（像素）。
        right: 外接矩形右边界（像素）。
        bottom: 外接矩形下边界（像素）。

    Returns:
        裁剪出的 BGR 图像数组；短边不足或裁剪区域为空时返回 None。
    """
    img_h, img_w = image.shape[:2]
    box_w, box_h = right - left, bottom - top
    if min(box_w, box_h) < CLIP_MIN_BOX_EDGE_PX:
        return None
    expand_x = box_w * CLIP_BOX_CONTEXT_EXPAND
    expand_y = box_h * CLIP_BOX_CONTEXT_EXPAND
    x1 = max(0, int(left - expand_x))
    y1 = max(0, int(top - expand_y))
    x2 = min(img_w, int(right + expand_x))
    y2 = min(img_h, int(bottom + expand_y))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def _preprocess_workers(device: str,
                        cpu_count: Optional[int] = None) -> int:
    """按推理设备决定预处理线程数。

    实测：GPU 推理时预处理是瓶颈，4 线程即可让吞吐饱和，故并行且
    封顶 8；CPU 推理时 torch 前向已占满内部线程，再并行预处理只会
    互相争抢反而变慢，故保持串行。

    Args:
        device: "cuda" 或 "cpu"。
        cpu_count: CPU 核数，None 表示自动检测。仅测试时显式传入。

    Returns:
        预处理线程数，至少为 1。
    """
    if device != "cuda":
        return 1
    return min(calc_workers(cpu_count=cpu_count), 8)


def _preprocess_images(images: List[np.ndarray], preprocess: object,
                       executor: ThreadPoolExecutor) -> "torch.Tensor":
    """在线程池中并行预处理一批 BGR 图像，按输入顺序堆叠成张量。

    预处理（cvtColor、PIL 缩放、归一化）在 C 层释放 GIL，是 GPU
    路径的主要瓶颈；线程池并行后 GPU 前向不再等待单线程预处理。
    executor.map 保证结果顺序与输入一致。

    Args:
        images: BGR 图像数组列表，不能为空。
        preprocess: 接收 PIL.Image、返回张量的预处理变换。
        executor: 复用的线程池。

    Returns:
        形状 (len(images), C, H, W) 的张量。
    """
    import torch
    from PIL import Image

    def _one(img: np.ndarray) -> "torch.Tensor":
        return preprocess(Image.fromarray(
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))

    return torch.stack(list(executor.map(_one, images)))


def _batch_encode(images: List[np.ndarray], model: object,
                  preprocess: object, device: str,
                  batch_size: int, workers: int = 1) -> np.ndarray:
    """批量推理一组 BGR 图像，返回 L2 归一化特征矩阵。

    预处理由线程池完成，推理按 batch_size 分块，单个线程池跨块
    复用。线程数由调用方按设备用 _preprocess_workers 决定。

    Args:
        images: BGR 图像数组列表。
        model: 提供 encode_image(tensor) 的 CLIP 模型（或兼容假
            模型，供测试注入）。
        preprocess: 接收 PIL.Image、返回张量的预处理变换。
        device: 推理设备。
        batch_size: 批大小。
        workers: 预处理线程数，1 表示串行。

    Returns:
        形状 (len(images), CLIP_EMBED_DIM) 的 float32 特征矩阵；
        images 为空时返回形状 (0, CLIP_EMBED_DIM) 的空数组。
    """
    import torch

    if not images:
        return np.zeros((0, CLIP_EMBED_DIM), dtype=np.float32)
    vectors: List[np.ndarray] = []
    with torch.no_grad(), ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="clip-pre") as executor:
        for start in range(0, len(images), batch_size):
            chunk = images[start:start + batch_size]
            tensors = _preprocess_images(
                chunk, preprocess, executor).to(device)
            features = model.encode_image(tensors)
            norm = features.norm(dim=-1, keepdim=True)
            norm = torch.clamp(norm, min=1e-12)
            features = features / norm
            vectors.append(features.cpu().numpy().astype(np.float32))
    return np.concatenate(vectors, axis=0)


def _sample_boxes_per_class(boxes: pd.DataFrame,
                            per_class: int) -> pd.DataFrame:
    """按类分层采样，控制无 GPU 环境下的推理耗时。

    Args:
        boxes: 候选框子表（已过滤掉错误框与负类别号）。
        per_class: 每类最多采样的框数。

    Returns:
        采样后的子表，按原始索引排序；每类框数不超过 per_class。
    """
    if boxes.empty:
        return boxes
    parts = [group.sample(min(len(group), per_class), random_state=0)
            for _, group in boxes.groupby("cls")]
    return pd.concat(parts).sort_index()


def _extract_image_embeddings(images_df: pd.DataFrame, model: object,
                              preprocess: object, device: str,
                              batch_size: int, workers: int
                              ) -> Tuple[pd.DataFrame, np.ndarray]:
    """提取全部有效图片的整图特征并回填 emb_idx。

    Args:
        images_df: 图片表（将被就地复制修改，不改动传入对象）。
        model: CLIP 模型。
        preprocess: 预处理变换。
        device: 推理设备。
        batch_size: 批大小。
        workers: 预处理线程数。

    Returns:
        (回填 emb_idx 后的图片表副本, 整图特征矩阵)。
    """
    images_df = images_df.copy()
    images_df["emb_idx"] = -1
    valid = images_df[~images_df["is_corrupt"]]
    crops, rows = [], []
    for row_idx, row in valid.iterrows():
        image = cv2.imread(str(row["img_path"]), cv2.IMREAD_COLOR)
        if image is None:
            continue
        crops.append(image)
        rows.append(row_idx)
    emb = _batch_encode(crops, model, preprocess, device, batch_size,
                        workers)
    images_df.loc[rows, "emb_idx"] = list(range(len(rows)))
    return images_df, emb


def _extract_box_embeddings(images_df: pd.DataFrame,
                            boxes_df: pd.DataFrame, model: object,
                            preprocess: object, device: str,
                            batch_size: int, per_class: int,
                            workers: int
                            ) -> Tuple[pd.DataFrame, np.ndarray]:
    """提取标注框裁剪特征并回填 emb_idx。

    Args:
        images_df: 图片表，用于按 img_id 反查路径。
        boxes_df: 标注框表（将被就地复制修改，不改动传入对象）。
        model: CLIP 模型。
        preprocess: 预处理变换。
        device: 推理设备。
        batch_size: 批大小。
        per_class: CPU 设备下每类最多采样的框数。
        workers: 预处理线程数。

    Returns:
        (回填 emb_idx 后的标注框表副本, 标注框特征矩阵)。
    """
    boxes_df = boxes_df.copy()
    boxes_df["emb_idx"] = -1
    candidate = boxes_df[(boxes_df["error_code"] == "")
                         & (boxes_df["cls"] >= 0)]
    if device == "cpu":
        candidate = _sample_boxes_per_class(candidate, per_class)

    path_by_img_id = images_df.set_index("img_id")["img_path"]
    img_cache: Dict[int, Optional[np.ndarray]] = {}
    crops, rows = [], []
    for row_idx, row in candidate.iterrows():
        img_id = int(row["img_id"])
        if img_id not in img_cache:
            path = str(path_by_img_id.get(img_id, ""))
            img_cache[img_id] = (cv2.imread(path, cv2.IMREAD_COLOR)
                                 if path else None)
        image = img_cache[img_id]
        if image is None:
            continue
        img_h, img_w = image.shape[:2]
        left, top, right, bottom = bbox_pixel_rect(
            row["x_c"], row["y_c"], row["w"], row["h"], img_w, img_h)
        crop = _crop_context(image, left, top, right, bottom)
        if crop is None:
            continue
        crops.append(crop)
        rows.append(row_idx)
    emb = _batch_encode(crops, model, preprocess, device, batch_size,
                        workers)
    boxes_df.loc[rows, "emb_idx"] = list(range(len(rows)))
    return boxes_df, emb


def extract_embeddings(result: ScanResult,
                       thresholds: Optional[Dict] = None,
                       device: Optional[str] = None,
                       model_loader: ModelLoader = load_clip_model,
                       on_progress: Optional[
                           Callable[[str], None]] = None
                       ) -> ScanResult:
    """执行 CLIP 特征提取阶段，产出 img_emb/box_emb 并回填 emb_idx。

    Args:
        result: 扫描结果。
        thresholds: 阈值覆盖字典，None 表示全部取默认值。
        device: 推理设备，None 表示自动检测。
        model_loader: 模型加载函数，签名 (device) -> (model,
            preprocess)。测试注入假实现，避免依赖真实权重下载。
        on_progress: 阶段进度回调，接收一句中文描述；None 表示不
            回调。

    Returns:
        新的 ScanResult：img_emb/box_emb 已填充，images_df/
        boxes_df 的 emb_idx 列已回填有效索引（未提特征的行仍为
        -1），原 result 不被修改。

    Raises:
        ModuleNotFoundError: torch 或 open_clip_torch 未安装。
    """
    conf = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        conf.update(thresholds)
    device = device or detect_device()
    model, preprocess = model_loader(device)
    batch_size = (CLIP_BATCH_SIZE_GPU if device == "cuda"
                 else CLIP_BATCH_SIZE_CPU)
    workers = _preprocess_workers(device)
    logger.info("CLIP 预处理线程数 %d（设备 %s）", workers, device)

    if on_progress is not None:
        on_progress("正在提取整图语义特征")
    images_df, img_emb = _extract_image_embeddings(
        result.images_df, model, preprocess, device, batch_size,
        workers)

    if on_progress is not None:
        on_progress("正在提取标注框语义特征")
    boxes_df, box_emb = _extract_box_embeddings(
        images_df, result.boxes_df, model, preprocess, device,
        batch_size, conf["clip_sample_per_class"], workers)

    logger.info("特征提取完成：整图 %d 个，标注框 %d 个（设备 %s）",
               img_emb.shape[0], box_emb.shape[0], device)
    return replace(result, images_df=images_df, boxes_df=boxes_df,
                   img_emb=img_emb, box_emb=box_emb)
