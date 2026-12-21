# -*- coding: utf-8 -*-
"""单图指标计算：亮度、模糊度、熵、灰度判定、MD5、pHash。

使用方法：
    from core.imaging import compute_image_metrics
    metrics = compute_image_metrics(Path("a.jpg"))
    if not metrics.is_corrupt:
        print(metrics.gray_mean, metrics.lap_var)

设计说明：整张图只解码一次，所有指标复用同一份像素数据。这是不
引入 CleanVision 而自研这些指标的直接原因——复用解码结果是零成本
的，二次解码则会让扫描耗时翻倍。
"""
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config.defaults import (
    PIXEL_SAMPLE_COUNT,
    PIXEL_SAMPLE_SEED,
    PIXEL_SAMPLE_SIZE,
)

logger = logging.getLogger(__name__)

_MD5_CHUNK = 1024 * 1024      # MD5 分块读取大小，1MB
_PHASH_SIZE = 32              # DCT 前缩放尺寸
_PHASH_LOW = 8                # 取左上低频区尺寸
_GRAY_TOLERANCE = 2.0         # 三通道差值均值低于此值视为灰度图
# 像素采样点位（缩放后展平图上的下标）。固定种子，全部图共用。
_SAMPLE_POINTS = np.sort(
    np.random.RandomState(PIXEL_SAMPLE_SEED).choice(
        PIXEL_SAMPLE_SIZE * PIXEL_SAMPLE_SIZE, PIXEL_SAMPLE_COUNT,
        replace=False))


@dataclass
class ImageMetrics:
    """单张图像的全部扫描指标。

    Attributes:
        width: 图像宽度，解码失败为 0。
        height: 图像高度，解码失败为 0。
        channels: 通道数，解码失败为 0。
        file_size: 文件字节数，读取失败为 0。
        md5: 文件内容 MD5，失败为空串。
        phash: 64 位感知哈希，失败为 0。
        gray_mean: 灰度均值，用于过暗/过曝判定。
        lap_var: 拉普拉斯方差，用于模糊判定。
        entropy: 灰度直方图熵，用于低信息量判定。
        is_gray: 是否为灰度图（三通道近似相等）。
        is_corrupt: 是否解码失败。
        scan_error: 失败原因，成功为空串。
        px_sample: 固定点位的灰度采样，解码失败为 None。
    """

    width: int = 0
    height: int = 0
    channels: int = 0
    file_size: int = 0
    md5: str = ""
    phash: int = 0
    gray_mean: float = 0.0
    lap_var: float = 0.0
    entropy: float = 0.0
    is_gray: bool = False
    is_corrupt: bool = False
    scan_error: str = ""
    px_sample: Optional[np.ndarray] = None


def compute_md5(path: Path) -> str:
    """分块计算文件内容的 MD5。

    Args:
        path: 文件路径。

    Returns:
        32 位十六进制 MD5 字符串；读取失败返回空串。
    """
    digest = hashlib.md5()
    try:
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(_MD5_CHUNK)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        logger.warning("计算 MD5 失败 %s：%s", path, exc)
        return ""
    return digest.hexdigest()


def compute_phash(gray: np.ndarray) -> int:
    """计算 64 位感知哈希（pHash）。

    流程：缩放至 32x32 → DCT → 取左上 8x8 低频区 → 去掉直流项后
    取中位数 → 逐位与中位数比较得到 64 bit。

    Args:
        gray: 单通道灰度图像数组。

    Returns:
        64 位无符号整数形式的感知哈希。
    """
    resized = cv2.resize(gray, (_PHASH_SIZE, _PHASH_SIZE),
                         interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    low = dct[:_PHASH_LOW, :_PHASH_LOW].flatten()
    median = float(np.median(low[1:]))   # 跳过直流项
    value = 0
    for item in low:
        value = (value << 1) | int(item > median)
    return value


def compute_pixel_sample(gray: np.ndarray) -> np.ndarray:
    """按固定点位取灰度采样，供场景分组做像素比对。

    先缩放再取点：直接在原图上取点对轻微抖动和压缩噪声过于敏感，
    相邻帧会判不出相近；缩放后每个点相当于一小片区域的均值。

    Args:
        gray: 单通道灰度图像数组。

    Returns:
        长度为 PIXEL_SAMPLE_COUNT 的 uint8 数组，点位对所有图相同。
    """
    resized = cv2.resize(gray, (PIXEL_SAMPLE_SIZE, PIXEL_SAMPLE_SIZE),
                         interpolation=cv2.INTER_AREA)
    return resized.reshape(-1)[_SAMPLE_POINTS].astype(np.uint8)


def hamming_distance(left: int, right: int) -> int:
    """计算两个整数的汉明距离。

    Args:
        left: 第一个哈希值。
        right: 第二个哈希值。

    Returns:
        二进制位不同的个数。
    """
    return bin(left ^ right).count("1")


def compute_entropy(gray: np.ndarray) -> float:
    """计算灰度直方图的香农熵。

    Args:
        gray: 单通道灰度图像数组。

    Returns:
        熵值，范围 [0, 8]。纯色图像为 0。
    """
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    total = hist.sum()
    if total <= 0:
        return 0.0
    prob = hist / total
    nonzero = prob[prob > 0]
    return float(-np.sum(nonzero * np.log2(nonzero)))


def _is_grayscale(image: np.ndarray) -> bool:
    """判断三通道图像是否实际为灰度图。

    Args:
        image: BGR 三通道图像数组。

    Returns:
        三通道取值近似相等返回 True。
    """
    if image.ndim != 3 or image.shape[2] < 3:
        return True
    blue = image[:, :, 0].astype(np.int16)
    green = image[:, :, 1].astype(np.int16)
    red = image[:, :, 2].astype(np.int16)
    diff = (np.abs(blue - green).mean() + np.abs(green - red).mean())
    return bool(diff < _GRAY_TOLERANCE)


def compute_image_metrics(path: Path) -> ImageMetrics:
    """解码一张图像并计算全部指标。

    单张图失败不抛异常，而是返回 is_corrupt=True 的结果，由调用方
    汇总为「扫描失败」清单，避免一张坏图中断整次扫描。

    Args:
        path: 图片文件路径。

    Returns:
        ImageMetrics 实例。解码失败时 is_corrupt 为 True 且
        scan_error 记录原因。
    """
    metrics = ImageMetrics()
    try:
        metrics.file_size = path.stat().st_size
    except OSError as exc:
        metrics.is_corrupt = True
        metrics.scan_error = f"读取文件属性失败：{exc}"
        return metrics

    try:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        metrics.is_corrupt = True
        metrics.scan_error = f"OpenCV 解码异常：{exc}"
        return metrics

    if image is None:
        metrics.is_corrupt = True
        metrics.scan_error = "OpenCV 无法解码该文件"
        return metrics

    metrics.height, metrics.width = image.shape[:2]
    metrics.channels = image.shape[2] if image.ndim == 3 else 1
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    metrics.gray_mean = float(gray.mean())
    metrics.lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    metrics.entropy = compute_entropy(gray)
    metrics.is_gray = _is_grayscale(image)
    metrics.phash = compute_phash(gray)
    metrics.px_sample = compute_pixel_sample(gray)
    metrics.md5 = compute_md5(path)
    return metrics
