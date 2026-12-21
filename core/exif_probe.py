# -*- coding: utf-8 -*-
"""EXIF 方向标记采集，供 I 维度判定使用。

使用方法：
    from core.exif_probe import probe_exif
    info = probe_exif(Path("a.jpg"))
    if info.size_mismatch:
        print("该图存在 EXIF 旋转，标注框可能错位")

为什么这是真问题：OpenCV 默认会应用 EXIF 旋转，Pillow 默认不应用，
Ultralytics 走 Pillow 并用 exif_size() 自行修正。三者行为不一致时，
同一张图在标注工具与训练时的宽高互换，标注框必然错位，且训练全程
不报任何错，只表现为 mAP 莫名偏低。
"""
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

_ORIENTATION_TAG = 0x0112     # EXIF Orientation 标准标签号


@dataclass
class ExifInfo:
    """单张图像的 EXIF 方向信息。

    Attributes:
        orientation: EXIF Orientation 取值 1~8；无 EXIF 记为 0。
        size_mismatch: 应用 EXIF 与忽略 EXIF 的解码尺寸是否不同。
    """

    orientation: int = 0
    size_mismatch: bool = False


def _read_orientation(path: Path) -> int:
    """读取 EXIF Orientation 标签。

    Args:
        path: 图片文件路径。

    Returns:
        Orientation 取值 1~8；无 EXIF 或读取失败返回 0。
    """
    try:
        with Image.open(path) as image:
            exif = image.getexif()
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        logger.debug("读取 EXIF 失败 %s：%s", path, exc)
        return 0
    if not exif:
        return 0
    raw = exif.get(_ORIENTATION_TAG)
    if not isinstance(raw, int) or not 1 <= raw <= 8:
        return 0
    return raw


def _read_size_mismatch(path: Path) -> bool:
    """比较应用与忽略 EXIF 两种读法下的解码尺寸。

    Args:
        path: 图片文件路径。

    Returns:
        两种读法尺寸不同返回 True。任一读法失败返回 False。
    """
    try:
        applied = cv2.imread(str(path), cv2.IMREAD_COLOR)
        ignored = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as exc:
        logger.debug("EXIF 尺寸比对解码失败 %s：%s", path, exc)
        return False
    if applied is None or ignored is None:
        return False
    return applied.shape[:2] != ignored.shape[:2]


def probe_exif(path: Path) -> ExifInfo:
    """采集单张图像的 EXIF 方向信息。

    失败不抛异常，返回全默认值，由调用方按「无 EXIF」处理。

    Args:
        path: 图片文件路径。

    Returns:
        ExifInfo 实例。
    """
    if not path.is_file():
        return ExifInfo()
    orientation = _read_orientation(path)
    # Orientation 为 0（无 EXIF）或 1（正向）时不可能改变尺寸，
    # 跳过二次解码以省一次 IO
    if orientation in (0, 1):
        return ExifInfo(orientation=orientation, size_mismatch=False)
    return ExifInfo(orientation=orientation,
                    size_mismatch=_read_size_mismatch(path))
