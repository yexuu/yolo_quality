# -*- coding: utf-8 -*-
"""单图指标计算测试。

运行命令：
    python -m pytest tests/test_imaging.py -v
"""
from pathlib import Path

import cv2
import numpy as np

from core.imaging import (
    compute_entropy,
    compute_image_metrics,
    compute_md5,
    compute_phash,
    compute_pixel_sample,
    hamming_distance,
)


def _write_img(path: Path, array: np.ndarray) -> Path:
    """把 numpy 数组写为图片文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), array)
    return path


def test_md5_same_content_same_hash(tmp_path: Path) -> None:
    """内容相同的两个文件 MD5 相同。"""
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"hello")
    b.write_bytes(b"hello")
    assert compute_md5(a) == compute_md5(b)


def test_md5_differs_on_different_content(tmp_path: Path) -> None:
    """内容不同则 MD5 不同。"""
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"hello")
    b.write_bytes(b"world")
    assert compute_md5(a) != compute_md5(b)


def test_phash_identical_images_same_hash() -> None:
    """相同图像的 pHash 完全一致。"""
    gray = np.random.RandomState(0).randint(
        0, 255, (128, 128), dtype=np.uint8)
    assert compute_phash(gray) == compute_phash(gray.copy())


def test_phash_similar_images_small_distance() -> None:
    """轻微加噪后 pHash 汉明距离应很小。"""
    rng = np.random.RandomState(1)
    gray = rng.randint(0, 255, (128, 128), dtype=np.uint8)
    noise = rng.randint(-3, 4, (128, 128))
    noisy = np.clip(gray.astype(np.int16) + noise, 0, 255)
    distance = hamming_distance(
        compute_phash(gray), compute_phash(noisy.astype(np.uint8)))
    assert distance <= 5


def test_phash_is_64_bit() -> None:
    """pHash 结果必须落在 64 位无符号范围内。"""
    gray = np.random.RandomState(2).randint(
        0, 255, (64, 64), dtype=np.uint8)
    value = compute_phash(gray)
    assert 0 <= value < (1 << 64)


def test_hamming_distance_basic() -> None:
    """汉明距离基本用例。"""
    assert hamming_distance(0b1010, 0b1010) == 0
    assert hamming_distance(0b1010, 0b1011) == 1
    assert hamming_distance(0b0000, 0b1111) == 4


def test_phash_dissimilar_images_large_distance() -> None:
    """明显不同的图像应产生较大的汉明距离（防止哈希退化为常量）。

    阈值 15 的依据：对 20 张互不相同的随机灰度图两两求 pHash 汉明
    距离（共 190 组），实测最小值为 20、最大值为 44、均值约 31.5，
    没有一组低于 20。取 15 作为阈值，相对实测最小值留有 5 的安全
    余量，避免个别种子组合导致偶发失败。
    """
    rng = np.random.RandomState(6)
    a = rng.randint(0, 255, (128, 128), dtype=np.uint8)
    b = rng.randint(0, 255, (128, 128), dtype=np.uint8)
    assert hamming_distance(compute_phash(a), compute_phash(b)) > 15


def test_entropy_uniform_is_high() -> None:
    """均匀分布灰度的熵接近 8。"""
    gray = np.arange(256, dtype=np.uint8).repeat(256).reshape(256, 256)
    assert compute_entropy(gray) > 7.9


def test_entropy_constant_is_zero() -> None:
    """纯色图像的熵为 0。"""
    gray = np.full((64, 64), 128, dtype=np.uint8)
    assert compute_entropy(gray) < 1e-6


def test_metrics_dark_image(tmp_path: Path) -> None:
    """全黑图像的灰度均值接近 0。"""
    path = _write_img(tmp_path / "dark.png",
                      np.zeros((64, 64, 3), dtype=np.uint8))
    metrics = compute_image_metrics(path)
    assert metrics.is_corrupt is False
    assert metrics.gray_mean < 5
    assert metrics.width == 64 and metrics.height == 64


def test_metrics_bright_image(tmp_path: Path) -> None:
    """全白图像的灰度均值接近 255。"""
    path = _write_img(tmp_path / "bright.png",
                      np.full((64, 64, 3), 255, dtype=np.uint8))
    metrics = compute_image_metrics(path)
    assert metrics.gray_mean > 250


def test_metrics_blur_lower_than_sharp(tmp_path: Path) -> None:
    """模糊图像的拉普拉斯方差显著低于清晰图像。"""
    rng = np.random.RandomState(3)
    sharp = rng.randint(0, 255, (128, 128, 3)).astype(np.uint8)
    blurred = cv2.GaussianBlur(sharp, (21, 21), 0)
    sharp_path = _write_img(tmp_path / "sharp.png", sharp)
    blur_path = _write_img(tmp_path / "blur.png", blurred)
    assert (compute_image_metrics(blur_path).lap_var
            < compute_image_metrics(sharp_path).lap_var)


def test_metrics_grayscale_detected(tmp_path: Path) -> None:
    """三通道取值相同的图像被判为灰度图。"""
    base = np.random.RandomState(4).randint(
        0, 255, (64, 64), dtype=np.uint8)
    stacked = cv2.merge([base, base, base])
    path = _write_img(tmp_path / "gray.png", stacked)
    assert compute_image_metrics(path).is_gray is True


def test_metrics_color_not_grayscale(tmp_path: Path) -> None:
    """彩色图像不应被判为灰度图。"""
    rng = np.random.RandomState(5)
    color = rng.randint(0, 255, (64, 64, 3)).astype(np.uint8)
    path = _write_img(tmp_path / "color.png", color)
    assert compute_image_metrics(path).is_gray is False


def test_metrics_corrupt_file(tmp_path: Path) -> None:
    """无法解码的文件标记为损坏且不抛异常。"""
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image at all")
    metrics = compute_image_metrics(path)
    assert metrics.is_corrupt is True
    assert metrics.scan_error != ""
    assert metrics.width == 0 and metrics.height == 0


def test_metrics_missing_file(tmp_path: Path) -> None:
    """文件不存在时标记为损坏，不抛异常。"""
    metrics = compute_image_metrics(tmp_path / "nope.jpg")
    assert metrics.is_corrupt is True
    assert metrics.scan_error != ""


def test_pixel_sample_shape_and_dtype() -> None:
    """像素采样固定为 256 个 uint8 值。"""
    gray = np.random.RandomState(1).randint(
        0, 256, (480, 640)).astype(np.uint8)
    sample = compute_pixel_sample(gray)
    assert sample.shape == (256,)
    assert sample.dtype == np.uint8


def test_pixel_sample_same_points_for_every_image() -> None:
    """所有图用同一批点位：纯色图采样全等于该色，重复计算结果相同。"""
    flat = np.full((100, 200), 77, np.uint8)
    assert (compute_pixel_sample(flat) == 77).all()
    gray = np.random.RandomState(2).randint(
        0, 256, (300, 300)).astype(np.uint8)
    assert (compute_pixel_sample(gray)
            == compute_pixel_sample(gray)).all()


def test_pixel_sample_tolerates_small_shift() -> None:
    """先缩放再取点：平移 2 像素后绝大多数采样点仍在容差内。"""
    noise = np.random.RandomState(3).randint(
        0, 256, (720, 1280)).astype(np.uint8)
    base = cv2.GaussianBlur(noise, (0, 0), 25)
    shifted = np.roll(base, 2, axis=1)
    diff = np.abs(compute_pixel_sample(base).astype(int)
                  - compute_pixel_sample(shifted).astype(int))
    assert (diff <= 16).mean() >= 0.8
