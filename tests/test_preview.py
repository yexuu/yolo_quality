# -*- coding: utf-8 -*-
"""坏样本画框渲染测试：坐标换算与颜色区分。

运行方式：
    python3 -m pytest tests/test_preview.py -v
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ui.preview import fit_scale, norm_box_to_pixels, render_boxes, \
    render_overlay


def test_center_box_maps_to_center() -> None:
    """居中的归一化框换算后仍居中。"""
    left, top, right, bottom = norm_box_to_pixels(
        0.5, 0.5, 0.5, 0.5, 200, 100, 1.0)
    assert (left, top, right, bottom) == (50, 25, 150, 75)


def test_scale_is_applied() -> None:
    """缩放比作用于换算结果。"""
    box = norm_box_to_pixels(0.5, 0.5, 0.5, 0.5, 200, 100, 0.5)
    assert box == (25, 12, 75, 37)


def test_out_of_bound_box_is_clamped() -> None:
    """越界框被夹到画布内，否则画到图外看不见。"""
    left, top, right, bottom = norm_box_to_pixels(
        1.8, 0.5, 0.4, 0.4, 100, 100, 1.0)
    assert left >= 0 and top >= 0
    assert right <= 100 and bottom <= 100


def test_fit_scale_never_enlarges() -> None:
    """小图不放大，避免糊成马赛克。"""
    assert fit_scale(100, 100, 400, 400) == 1.0


def test_fit_scale_shrinks_to_fit() -> None:
    """大图按较小的一边等比缩小。"""
    assert fit_scale(800, 200, 400, 400) == 0.5


def _make_image(path: Path) -> None:
    """写出一张 200x100 的纯色 PNG。

    Args:
        path: 目标路径。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 100), (10, 10, 10)).save(path)


def _boxes() -> pd.DataFrame:
    """构造两行框：第 1 行是问题框，第 2 行正常。

    Returns:
        boxes_df 子表。
    """
    return pd.DataFrame([
        {"line_no": 1, "x_c": 0.25, "y_c": 0.5,
         "w": 0.2, "h": 0.2},
        {"line_no": 2, "x_c": 0.75, "y_c": 0.5,
         "w": 0.2, "h": 0.2},
    ])


def test_render_returns_image(tmp_path: Path) -> None:
    """渲染产出 RGB 图像，尺寸不超过画布。"""
    path = tmp_path / "a.png"
    _make_image(path)
    img = render_boxes(path, _boxes(), 1, 400, 400)
    assert img.mode == "RGB"
    assert img.width <= 400 and img.height <= 400


def test_hit_box_is_red_others_green(tmp_path: Path) -> None:
    """命中行画红框、同图其余框画绿框，颜色都出现在图上。"""
    path = tmp_path / "a.png"
    _make_image(path)
    img = render_boxes(path, _boxes(), 1, 400, 400)
    colors = {c for _, c in img.getcolors(maxcolors=100000)}
    assert (255, 0, 0) in colors
    assert (0, 255, 0) in colors


def test_render_with_empty_boxes(tmp_path: Path) -> None:
    """无框时正常返回原图，不抛异常。"""
    path = tmp_path / "a.png"
    _make_image(path)
    img = render_boxes(path, pd.DataFrame(), 0, 400, 400)
    assert img.width == 200


def test_fully_out_of_bound_box_is_still_drawn(tmp_path: Path) -> None:
    """整框落在图外时仍要画出来——它是最该被看见的问题。

    夹到画布内会让这种框塌成零宽矩形，若因此跳过，用户双击
    「坐标越界」看到的是一张没有任何标记的图。
    """
    path = tmp_path / "a.png"
    _make_image(path)
    boxes = pd.DataFrame([
        {"line_no": 1, "x_c": 1.8, "y_c": 0.5, "w": 0.3, "h": 0.4},
    ])
    img = render_boxes(path, boxes, 1, 400, 400)
    colors = {c for _, c in img.getcolors(maxcolors=100000)}
    assert (255, 0, 0) in colors


def test_zero_size_box_is_still_drawn(tmp_path: Path) -> None:
    """零宽高框也要画出来，它同样是需要人工确认的问题。"""
    path = tmp_path / "a.png"
    _make_image(path)
    boxes = pd.DataFrame([
        {"line_no": 1, "x_c": 0.5, "y_c": 0.5, "w": 0.0, "h": 0.2},
    ])
    img = render_boxes(path, boxes, 1, 400, 400)
    colors = {c for _, c in img.getcolors(maxcolors=100000)}
    assert (255, 0, 0) in colors


def test_hit_box_is_drawn_on_top(tmp_path: Path) -> None:
    """命中框画在最上层，重叠时不会被其余框盖住。

    「同类重复框」的两个框坐标几乎相同，若按行号顺序绘制，
    后画的绿框会把红框整个盖掉——而这恰恰是最需要看到重叠的场景。
    """
    path = tmp_path / "a.png"
    _make_image(path)
    boxes = pd.DataFrame([
        {"line_no": 1, "x_c": 0.5, "y_c": 0.5, "w": 0.4, "h": 0.4},
        {"line_no": 2, "x_c": 0.5, "y_c": 0.5, "w": 0.4, "h": 0.4},
    ])
    img = render_boxes(path, boxes, 1, 400, 400)
    colors = {c for _, c in img.getcolors(maxcolors=100000)}
    assert (255, 0, 0) in colors


def test_overlay_tints_hit_tiles_only() -> None:
    """命中块偏红，非命中块像素不变。"""
    image = Image.new("RGB", (80, 40), (0, 128, 0))
    mask = np.array([[False, True]])
    out = render_overlay(image, mask)
    assert out.mode == "RGB"
    assert out.getpixel((10, 20)) == (0, 128, 0)
    r, g, _b = out.getpixel((60, 20))
    assert r > 60 and g < 128


def test_overlay_all_false_is_identity() -> None:
    """全不命中时图像逐像素不变。"""
    image = Image.new("RGB", (32, 32), (10, 20, 30))
    out = render_overlay(image, np.zeros((2, 2), dtype=bool))
    assert out.tobytes() == image.tobytes()


def _polygon_boxes() -> pd.DataFrame:
    """一行多边形（三角形，外接矩形占图中央）。"""
    return pd.DataFrame([
        {"line_no": 1, "x_c": 0.5, "y_c": 0.5, "w": 0.5, "h": 0.5,
         "shape_type": "polygon"},
    ])


def _write_label(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_polygon_row_is_drawn_along_edges(tmp_path: Path) -> None:
    """多边形行按顶点连线绘制：斜边中点着色，外接矩形角点不着色。

    三角形顶点 (0.25,0.25) (0.75,0.25) (0.25,0.75)，200x100 图上
    斜边中点约 (100,50)，外接矩形右下角 (150,75) 不在任何边上。
    """
    img_path = tmp_path / "a.png"
    _make_image(img_path)
    label_path = tmp_path / "a.txt"
    _write_label(label_path, "0 0.25 0.25 0.75 0.25 0.25 0.75\n")
    img = render_boxes(img_path, _polygon_boxes(), 1, 400, 400,
                       label_path=label_path)
    assert img.getpixel((100, 50)) == (255, 0, 0)
    assert img.getpixel((150, 75)) == (10, 10, 10)


def test_polygon_row_falls_back_to_rect_without_label(
        tmp_path: Path) -> None:
    """未提供标注路径时退回外接矩形，行为与原来一致。"""
    img_path = tmp_path / "a.png"
    _make_image(img_path)
    img = render_boxes(img_path, _polygon_boxes(), 1, 400, 400)
    assert img.getpixel((150, 75)) == (255, 0, 0)


def test_broken_polygon_does_not_crash(tmp_path: Path) -> None:
    """顶点不足 / 坐标奇数的残缺多边形不抛异常，且有可见标记。"""
    img_path = tmp_path / "a.png"
    _make_image(img_path)
    label_path = tmp_path / "a.txt"
    _write_label(label_path, "0 0.25 0.25 0.75 0.25\n0 0.5 0.5 0.6\n")
    boxes = pd.DataFrame([
        {"line_no": 1, "x_c": 0.0, "y_c": 0.0, "w": 0.0, "h": 0.0,
         "shape_type": "polygon"},
        {"line_no": 2, "x_c": 0.0, "y_c": 0.0, "w": 0.0, "h": 0.0,
         "shape_type": "polygon"},
    ])
    img = render_boxes(img_path, boxes, 1, 400, 400,
                       label_path=label_path)
    colors = {c for _, c in img.getcolors(maxcolors=100000)}
    assert (255, 0, 0) in colors
