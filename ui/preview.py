# -*- coding: utf-8 -*-
"""坏样本画框渲染：把归一化标注画到缩放后的图上。

使用方法：
    from ui.preview import render_boxes
    img = render_boxes(img_path, boxes_df_subset, hit_line_no,
                       canvas_w, canvas_h)

设计说明：坐标换算与缩放比是纯函数，与 tkinter 无关，因此可以完整
单测——控件本身没有自动化测试，把能测的部分挖出来测是唯一划算的做法。
渲染画同图的全部框而非只画问题框：只画问题框看不出它与周围正常标注
的差别，而这正是人工判断「这标注到底错没错」的依据。
分割数据集的多边形按真实顶点绘制：boxes_df 只保留外接矩形，顶点在
预览时重新读一次标注文件取得，避免把顶点存进 DataFrame 吃内存。
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from core.labels import parse_label_file

logger = logging.getLogger(__name__)

# 问题框与正常框的颜色。红绿对比在深色与浅色图上都分得清。
COLOR_HIT = (255, 0, 0)
COLOR_OTHER = (0, 255, 0)

# 分块覆盖色：半透明红。alpha 90 在深浅图上都能看出块又不遮住内容。
COLOR_OVERLAY = (255, 0, 0, 90)

_LINE_WIDTH = 2

# 矩形塌陷（越界框被夹到边缘、或零宽高框）后撑到的最小可见边长。
# 不撑就画不出来，而越界与零宽高恰恰是最需要人工看一眼的两类问题。
_MIN_VISIBLE = 3


def fit_scale(img_w: int, img_h: int, box_w: int,
              box_h: int) -> float:
    """计算把图等比放进画布所需的缩放比。

    小图不放大——放大只会糊成马赛克，看不出标注对不对。

    Args:
        img_w: 图像宽。
        img_h: 图像高。
        box_w: 画布宽。
        box_h: 画布高。

    Returns:
        (0, 1] 区间的缩放比；图或画布尺寸非正时返回 1.0。
    """
    if img_w <= 0 or img_h <= 0 or box_w <= 0 or box_h <= 0:
        return 1.0
    return min(1.0, box_w / img_w, box_h / img_h)


def norm_box_to_pixels(x_c: float, y_c: float, w: float, h: float,
                       img_w: int, img_h: int, scale: float
                       ) -> Tuple[int, int, int, int]:
    """把归一化中心点格式框换算为缩放后画布上的像素矩形。

    结果夹到画布范围内：越界框若不夹，会画到图外完全看不见，
    而越界恰恰是最需要看清的问题之一。

    Args:
        x_c: 归一化中心点 x。
        y_c: 归一化中心点 y。
        w: 归一化宽。
        h: 归一化高。
        img_w: 原图宽（像素）。
        img_h: 原图高（像素）。
        scale: 缩放比。

    Returns:
        (左, 上, 右, 下) 像素坐标。
    """
    out_w = max(1, int(img_w * scale))
    out_h = max(1, int(img_h * scale))
    left = int((x_c - w / 2) * img_w * scale)
    top = int((y_c - h / 2) * img_h * scale)
    right = int((x_c + w / 2) * img_w * scale)
    bottom = int((y_c + h / 2) * img_h * scale)
    left = min(max(left, 0), out_w)
    top = min(max(top, 0), out_h)
    right = min(max(right, 0), out_w)
    bottom = min(max(bottom, 0), out_h)
    return left, top, right, bottom


def _inflate_if_flat(rect: Tuple[int, int, int, int],
                     out_w: int, out_h: int
                     ) -> Tuple[int, int, int, int]:
    """把塌成零宽或零高的矩形撑到最小可见尺寸。

    两种框会塌陷：整个落在图外的越界框（夹取后贴在边缘）、
    以及零宽高框。两者都是必须让人看见的问题，若因为画不出来
    而跳过，用户双击「坐标越界」看到的会是一张没有任何标记的图。
    撑开后位置不再精确，但方向仍然正确——贴在哪条边就说明框往
    哪个方向跑出去了。

    Args:
        rect: (左, 上, 右, 下) 像素坐标。
        out_w: 缩放后图像宽。
        out_h: 缩放后图像高。

    Returns:
        撑开后的 (左, 上, 右, 下)，保证在图像范围内。
    """
    left, top, right, bottom = rect
    if right - left < _MIN_VISIBLE:
        if left >= out_w - _MIN_VISIBLE:
            left = max(0, out_w - _MIN_VISIBLE)
            right = out_w
        else:
            right = min(out_w, left + _MIN_VISIBLE)
    if bottom - top < _MIN_VISIBLE:
        if top >= out_h - _MIN_VISIBLE:
            top = max(0, out_h - _MIN_VISIBLE)
            bottom = out_h
        else:
            bottom = min(out_h, top + _MIN_VISIBLE)
    return left, top, right, bottom


def _load_polygons(label_path: Optional[Path]
                   ) -> Dict[int, List[float]]:
    """读标注文件，返回行号到归一化顶点坐标列表的映射。

    Args:
        label_path: 标注 txt 路径；None 或读取失败时返回空字典，
            调用方退回画外接矩形。

    Returns:
        {line_no: [x1, y1, x2, y2, ...]}，奇数个坐标时丢掉末尾值。
    """
    if label_path is None:
        return {}
    raws, file_error = parse_label_file(Path(label_path))
    if file_error:
        logger.warning("预览读取标注失败 %s：%s", label_path, file_error)
    polys: Dict[int, List[float]] = {}
    for raw in raws:
        if raw.error:
            continue
        coords = raw.coords
        if len(coords) % 2:
            coords = coords[:-1]
        polys[raw.line_no] = coords
    return polys


def _polygon_points(coords: List[float], img_w: int, img_h: int,
                    scale: float) -> List[Tuple[int, int]]:
    """把归一化顶点换算为缩放后画布上的像素点。"""
    return [(int(coords[i] * img_w * scale),
             int(coords[i + 1] * img_h * scale))
            for i in range(0, len(coords), 2)]


def _draw_polygon(draw: ImageDraw.ImageDraw,
                  points: List[Tuple[int, int]],
                  color: Tuple[int, int, int]) -> None:
    """画多边形轮廓；顶点不足 3 个的残缺行画折线或点。"""
    if len(points) >= 3:
        draw.line(points + [points[0]], fill=color, width=_LINE_WIDTH)
    elif len(points) == 2:
        draw.line(points, fill=color, width=_LINE_WIDTH)
    elif len(points) == 1:
        x, y = points[0]
        draw.ellipse((x - _MIN_VISIBLE, y - _MIN_VISIBLE,
                      x + _MIN_VISIBLE, y + _MIN_VISIBLE),
                     outline=color, width=_LINE_WIDTH)


def render_boxes(img_path: Path, boxes: pd.DataFrame,
                 hit_line_no: int, canvas_w: int,
                 canvas_h: int, label_path: Optional[Path] = None
                 ) -> Image.Image:
    """渲染一张图并画上它的全部标注框。

    Args:
        img_path: 图片路径。
        boxes: 该图的框子表，需含 line_no / x_c / y_c / w / h 列；
            含 shape_type 列且值为 "polygon" 的行按顶点绘制。
        hit_line_no: 要高亮的行号，画红色；其余画绿色。
        canvas_w: 画布宽。
        canvas_h: 画布高。
        label_path: 标注 txt 路径，用于取多边形顶点；None 时多边形
            退回画外接矩形。

    Returns:
        画好框的 RGB 图像。

    Raises:
        OSError: 图片不存在或无法解码。
    """
    image = Image.open(img_path).convert("RGB")
    img_w, img_h = image.size
    scale = fit_scale(img_w, img_h, canvas_w, canvas_h)
    if scale < 1.0:
        image = image.resize((max(1, int(img_w * scale)),
                              max(1, int(img_h * scale))))
    if boxes.empty:
        return image

    out_w, out_h = image.size
    draw = ImageDraw.Draw(image)
    has_polygon = ("shape_type" in boxes.columns
                   and (boxes["shape_type"] == "polygon").any())
    polys = _load_polygons(label_path) if has_polygon else {}
    # 命中框最后画，保证它在最上层。同类重复框的两个框坐标几乎相同，
    # 若按行号顺序画，后画的绿框会把红框整个盖掉——而重复框恰恰是
    # 最需要看到重叠的场景。
    hit_rects = []
    hit_polys = []
    for _, row in boxes.iterrows():
        line_no = int(row["line_no"])
        is_hit = line_no == hit_line_no
        if row.get("shape_type") == "polygon" and line_no in polys:
            points = _polygon_points(polys[line_no], img_w, img_h,
                                     scale)
            if is_hit:
                hit_polys.append(points)
            else:
                _draw_polygon(draw, points, COLOR_OTHER)
            continue
        rect = _inflate_if_flat(
            norm_box_to_pixels(
                float(row["x_c"]), float(row["y_c"]),
                float(row["w"]), float(row["h"]),
                img_w, img_h, scale),
            out_w, out_h)
        if is_hit:
            hit_rects.append(rect)
        else:
            draw.rectangle(rect, outline=COLOR_OTHER,
                           width=_LINE_WIDTH)
    for rect in hit_rects:
        draw.rectangle(rect, outline=COLOR_HIT, width=_LINE_WIDTH)
    for points in hit_polys:
        _draw_polygon(draw, points, COLOR_HIT)
    return image


def render_overlay(image: Image.Image, mask: np.ndarray
                   ) -> Image.Image:
    """按分块掩码在图上叠加半透明红块。

    掩码 (rows, cols) 按图像宽高等分映射，与 core.localize 的切块
    方式一致（np.linspace 取整边界）。

    Args:
        image: RGB 图像。
        mask: 布尔数组，True 的块被覆盖。

    Returns:
        新的 RGB 图像，原图不修改。
    """
    if mask.size == 0 or not mask.any():
        return image.copy()
    base = image.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    rows, cols = mask.shape
    w, h = base.size
    row_edges = np.linspace(0, h, rows + 1, dtype=int)
    col_edges = np.linspace(0, w, cols + 1, dtype=int)
    for r in range(rows):
        for c in range(cols):
            if mask[r, c]:
                draw.rectangle(
                    (col_edges[c], row_edges[r],
                     col_edges[c + 1] - 1, row_edges[r + 1] - 1),
                    fill=COLOR_OVERLAY)
    return Image.alpha_composite(base, layer).convert("RGB")
