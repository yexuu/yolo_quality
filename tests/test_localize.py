# -*- coding: utf-8 -*-
"""分块定位测试：合成图上验证掩码只落在有问题的一侧。"""
import cv2
import numpy as np
import pytest

from core.localize import LOCALIZABLE_ITEMS, explain, localize


def _textured(h: int = 128, w: int = 128) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (h, w), dtype=np.uint8)


def test_blur_mask_only_on_blurred_half() -> None:
    """右半高斯模糊，命中块全在右半。"""
    gray = _textured()
    gray[:, 64:] = cv2.GaussianBlur(gray[:, 64:], (0, 0), 6)
    loc = localize(gray, "模糊", thresh=15.0)
    assert loc.grid == (8, 8)
    assert loc.mask[:, :4].sum() == 0
    assert loc.mask[:, 4:].all()
    assert loc.hit_ratio == pytest.approx(0.5)


def test_dark_mask_only_on_dark_half() -> None:
    """右半压暗，过暗块全在右半。"""
    gray = np.full((128, 128), 128, dtype=np.uint8)
    gray[:, 64:] = 10
    loc = localize(gray, "过暗", thresh=40)
    assert loc.mask[:, :4].sum() == 0
    assert loc.mask[:, 4:].all()


def test_overexposed_and_low_entropy() -> None:
    """过曝取高于阈值；低信息量取熵低于阈值。"""
    gray = _textured()
    gray[64:, :] = 250
    over = localize(gray, "过曝", thresh=215)
    assert over.mask[:4, :].sum() == 0 and over.mask[4:, :].all()
    low = localize(gray, "低信息量", thresh=4.0)
    assert low.mask[:4, :].sum() == 0 and low.mask[4:, :].all()


def test_small_image_shrinks_grid() -> None:
    """小图按最小块边长缩减网格，至少 1×1。"""
    loc = localize(np.zeros((20, 40), dtype=np.uint8), "过暗", 40)
    assert loc.grid == (1, 2)
    tiny = localize(np.zeros((5, 5), dtype=np.uint8), "过暗", 40)
    assert tiny.grid == (1, 1)


def test_unknown_item_raises() -> None:
    """非四项抛 ValueError。"""
    with pytest.raises(ValueError):
        localize(np.zeros((32, 32), dtype=np.uint8), "精确重复", 1.0)


def test_explain_mentions_value_thresh_and_ratio() -> None:
    """说明文字含整图数值、阈值与命中占比。"""
    gray = np.full((64, 64), 10, dtype=np.uint8)
    loc = localize(gray, "过暗", 40)
    text = explain("过暗", 10.0, 40, loc)
    assert "10.0" in text and "40" in text and "100%" in text


def test_localizable_items() -> None:
    """可定位项固定为图质四项。"""
    assert set(LOCALIZABLE_ITEMS) == {"模糊", "过暗", "过曝", "低信息量"}
