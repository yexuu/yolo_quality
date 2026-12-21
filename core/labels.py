# -*- coding: utf-8 -*-
"""标注文件解析：词法解析、任务类型判定、语义解释、多边形几何。

使用方法：
    from core.labels import (parse_label_file, infer_task_type,
                             interpret_line)
    raws, file_err = parse_label_file(Path("a.txt"))
    task = infer_task_type(all_raws)      # 数据集级判定
    box = interpret_line(raws[0], task, img_w, img_h, edge_px)

设计说明：解析刻意分成词法与语义两步。token 数为 5 的行，在检测
数据集里是合法边界框，在分割数据集里却是「1 类别 + 2 顶点」的残缺
多边形。只有先在数据集级别定下任务类型，才能正确解释这类行，否则
损坏的多边形会被静默当成合法检测框。
"""
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from config.defaults import MAX_CLASS_ID

logger = logging.getLogger(__name__)

_Point = Tuple[float, float]  # 二维点坐标 (x, y)

_DETECT_TOKENS = 5            # 检测框：cls x_c y_c w h
_MIN_SEGMENT_TOKENS = 7       # 分割最少：cls + 3 个顶点
_MIN_POLY_AREA = 1e-6         # 多边形面积下限（归一化坐标系）
_OOB_PIXEL_TOL = 1.0          # 越界容差：超出不足 1 像素不算越界

# ========== 错误码：下游按此精确分类，不匹配 error 文本 ==========
ERR_NONE = ""
ERR_LEX = "lex"                 # 词法错误（非数字、类别号非整数）
ERR_NEG_CLS = "neg_cls"         # 类别号为负
ERR_TOKEN = "token"             # token 数不符规范
ERR_ZERO_WH = "zero_wh"         # 框宽或高小于等于 0
ERR_POLY_ODD = "poly_odd"       # 多边形坐标个数为奇数
ERR_POLY_FEW = "poly_few"       # 多边形顶点数不足 3
ERR_POLY_ZERO = "poly_zero"     # 多边形面积近似为 0
ERR_POLY_SELF = "poly_self"     # 多边形自交叉


@dataclass
class RawLine:
    """标注文件中一行的词法解析结果，不含语义解释。

    Attributes:
        line_no: 行号，从 1 开始。
        cls_raw: 首个 token 解析出的类别号；失败为 -1。
        coords: 其余 token 的浮点数列表。
        token_count: 该行 token 总数（含类别号）。
        error: 词法错误描述，成功为空串。
    """

    line_no: int
    cls_raw: int = -1
    coords: List[float] = field(default_factory=list)
    token_count: int = 0
    error: str = ""


@dataclass
class BoxRecord:
    """单个标注对象的语义解释结果。

    多边形同样占一行，并附外接矩形字段，使 A/B/C/D 维度全部可复用。

    Attributes:
        cls: 类别号。
        x_c, y_c, w, h: 归一化中心宽高；分割时为外接矩形。
        px_area: 像素面积。
        wh_ratio: 像素宽高比。
        is_out_of_bound: 任一坐标是否越界 [0, 1]。
        is_touch_edge: 框边是否紧贴图像边缘。
        shape_type: "bbox" 或 "polygon"。
        n_vertices: 多边形顶点数，bbox 为 0。
        poly_area: 多边形归一化面积，bbox 为 0。
        poly_self_intersect: 多边形是否自交，bbox 为 False。
        line_no: 在 txt 中的行号。
        error: 语义错误的中文描述，仅供界面展示。
        error_code: 错误码，取 ERR_* 常量之一。下游按此分类，
            不得匹配 error 文本内容。
    """

    cls: int = -1
    x_c: float = 0.0
    y_c: float = 0.0
    w: float = 0.0
    h: float = 0.0
    px_area: float = 0.0
    wh_ratio: float = 0.0
    is_out_of_bound: bool = False
    is_touch_edge: bool = False
    shape_type: str = "bbox"
    n_vertices: int = 0
    poly_area: float = 0.0
    poly_self_intersect: bool = False
    line_no: int = 0
    error: str = ""
    error_code: str = ERR_NONE


def parse_label_file(path: Path) -> Tuple[List[RawLine], str]:
    """对标注文件做词法解析，不解释语义。

    Args:
        path: 标注 txt 路径。

    Returns:
        (行解析结果列表, 文件级错误描述)。文件不存在时返回
        ([], "")，属「未标注图」而非错误。文件级错误用于报告
        BOM、编码异常等整文件性质的问题。
    """
    if not path.is_file():
        return [], ""

    try:
        data = path.read_bytes()
    except OSError as exc:
        return [], f"读取失败：{exc}"

    file_error = ""
    if data.startswith(b"\xef\xbb\xbf"):
        file_error = "文件含 UTF-8 BOM"
        data = data[3:]

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [], f"非 UTF-8 编码：{exc}"

    raws: List[RawLine] = []
    for index, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        raws.append(_parse_tokens(stripped, index))
    return raws, file_error


def _parse_tokens(stripped: str, line_no: int) -> RawLine:
    """把一行文本拆成类别号与坐标列表。

    Args:
        stripped: 去除首尾空白后的行文本，非空。
        line_no: 行号，从 1 开始。

    Returns:
        RawLine 实例，解析失败时 error 非空。
    """
    tokens = stripped.split()
    raw = RawLine(line_no=line_no, token_count=len(tokens))
    try:
        values = [float(token) for token in tokens]
    except ValueError:
        raw.error = "含非数字 token"
        return raw
    if not values:
        raw.error = "空行"
        return raw
    # inf / nan 能通过 float()，但 int(inf) 会抛 OverflowError
    if not all(math.isfinite(value) for value in values):
        raw.error = "含非有限数值（inf / nan）"
        return raw
    cls_value = values[0]
    if cls_value != int(cls_value):
        raw.error = "类别号不是整数"
        return raw
    if abs(cls_value) > MAX_CLASS_ID:
        raw.error = f"类别号超出上限 {MAX_CLASS_ID}"
        return raw
    raw.cls_raw = int(cls_value)
    raw.coords = values[1:]
    return raw


def infer_task_type(raws: List[RawLine]) -> str:
    """按多数行的 token 数判定数据集级任务类型。

    Args:
        raws: 该数据集全部标注行的词法解析结果。

    Returns:
        "detect" / "segment" / "unknown"。
    """
    detect_count = 0
    segment_count = 0
    for raw in raws:
        if raw.error:
            continue
        if raw.token_count == _DETECT_TOKENS:
            detect_count += 1
        elif (raw.token_count >= _MIN_SEGMENT_TOKENS
                and raw.token_count % 2 == 1):
            segment_count += 1
    if detect_count == 0 and segment_count == 0:
        return "unknown"
    return "segment" if segment_count > detect_count else "detect"


def polygon_area(coords: List[float]) -> float:
    """用鞋带公式计算多边形面积（归一化坐标系）。

    Args:
        coords: 扁平顶点坐标 [x1, y1, x2, y2, ...]，长度为偶数。

    Returns:
        面积绝对值。顶点数少于 3 时返回 0。
    """
    count = len(coords) // 2
    if count < 3:
        return 0.0
    total = 0.0
    for index in range(count):
        x_1, y_1 = coords[2 * index], coords[2 * index + 1]
        nxt = (index + 1) % count
        x_2, y_2 = coords[2 * nxt], coords[2 * nxt + 1]
        total += x_1 * y_2 - x_2 * y_1
    return abs(total) / 2.0


def _segments_intersect(p_1: _Point, p_2: _Point, p_3: _Point,
                        p_4: _Point) -> bool:
    """判断线段 p1p2 与 p3p4 是否真相交（不含端点接触）。

    Args:
        p_1, p_2: 第一条线段的两个端点，各为 (x, y)。
        p_3, p_4: 第二条线段的两个端点。

    Returns:
        两线段真相交返回 True。
    """
    def cross(o_pt: _Point, a_pt: _Point, b_pt: _Point) -> float:
        """计算叉积，判断转向。"""
        return ((a_pt[0] - o_pt[0]) * (b_pt[1] - o_pt[1])
                - (a_pt[1] - o_pt[1]) * (b_pt[0] - o_pt[0]))

    d_1 = cross(p_3, p_4, p_1)
    d_2 = cross(p_3, p_4, p_2)
    d_3 = cross(p_1, p_2, p_3)
    d_4 = cross(p_1, p_2, p_4)
    return ((d_1 > 0) != (d_2 > 0)) and ((d_3 > 0) != (d_4 > 0))


def polygon_self_intersects(coords: List[float]) -> bool:
    """判断多边形是否自交。

    对非相邻边两两做线段相交判定。顶点数通常小于 50，O(n²) 可接受。

    Args:
        coords: 扁平顶点坐标 [x1, y1, x2, y2, ...]。

    Returns:
        存在自交返回 True。顶点数少于 4 时恒为 False。
    """
    count = len(coords) // 2
    if count < 4:
        return False
    points = [(coords[2 * i], coords[2 * i + 1]) for i in range(count)]
    for i in range(count):
        a_1, a_2 = points[i], points[(i + 1) % count]
        for j in range(i + 1, count):
            # 跳过相邻边与首尾相接的边。j == i 恒为假（内层循环从
            # i + 1 起始，不再判断）。
            if (j + 1) % count == i or (i + 1) % count == j:
                continue
            b_1, b_2 = points[j], points[(j + 1) % count]
            if _segments_intersect(a_1, a_2, b_1, b_2):
                return True
    return False


def bbox_pixel_rect(x_c: float, y_c: float, w: float, h: float,
                    img_w: int, img_h: int
                    ) -> Tuple[float, float, float, float]:
    """按归一化中心宽高换算像素坐标外接矩形。

    Args:
        x_c: 归一化中心点 x 坐标。
        y_c: 归一化中心点 y 坐标。
        w: 归一化宽度。
        h: 归一化高度。
        img_w: 图像宽度（像素）。
        img_h: 图像高度（像素）。

    Returns:
        (left, top, right, bottom) 像素坐标，可能为负或超出图像
        范围（未裁剪到图像边界内），由调用方按需处理。
    """
    left = (x_c - w / 2.0) * img_w
    right = (x_c + w / 2.0) * img_w
    top = (y_c - h / 2.0) * img_h
    bottom = (y_c + h / 2.0) * img_h
    return left, top, right, bottom


def _fill_bbox_geometry(box: BoxRecord, img_w: int, img_h: int,
                        edge_px: int) -> None:
    """按外接矩形填充像素面积、宽高比、越界与贴边标记。

    Args:
        box: 已填好 x_c/y_c/w/h 的记录，就地修改。
        img_w: 图像宽度，须大于 0。
        img_h: 图像高度，须大于 0。
        edge_px: 贴边判定的像素阈值。
    """
    px_w = box.w * img_w
    px_h = box.h * img_h
    box.px_area = px_w * px_h
    box.wh_ratio = px_w / px_h if px_h > 0 else 0.0
    left, top, right, bottom = bbox_pixel_rect(
        box.x_c, box.y_c, box.w, box.h, img_w, img_h)
    # 在像素尺度上判越界，而非直接比较归一化坐标与 0/1。标注导出
    # 工具的浮点舍入常让边界比 1.0 大出 1e-7 量级，换算成像素远不
    # 足 1 个像素，对训练毫无影响；零容差比较会把这类噪声整片判成
    # 致命错误并触发熔断，分数随之失去决策价值。
    box.is_out_of_bound = (
        left < -_OOB_PIXEL_TOL or top < -_OOB_PIXEL_TOL
        or right > img_w + _OOB_PIXEL_TOL
        or bottom > img_h + _OOB_PIXEL_TOL)
    box.is_touch_edge = (
        left <= edge_px or top <= edge_px
        or right >= img_w - edge_px or bottom >= img_h - edge_px)


def _interpret_detect(raw: RawLine, box: BoxRecord, img_w: int,
                      img_h: int, edge_px: int) -> BoxRecord:
    """把一行解释为检测框。

    Args:
        raw: 词法解析结果。
        box: 待填充的记录。
        img_w: 图像宽度。
        img_h: 图像高度。
        edge_px: 贴边判定像素阈值。

    Returns:
        填充完成的 BoxRecord。
    """
    box.shape_type = "bbox"
    if raw.token_count != _DETECT_TOKENS:
        box.error = f"检测框应为 5 个 token，实际 {raw.token_count} 个"
        box.error_code = ERR_TOKEN
        return box
    box.x_c, box.y_c, box.w, box.h = raw.coords
    if box.w <= 0 or box.h <= 0:
        box.error = "框宽或高小于等于 0"
        box.error_code = ERR_ZERO_WH
        return box
    _fill_bbox_geometry(box, img_w, img_h, edge_px)
    return box


def _interpret_segment(raw: RawLine, box: BoxRecord, img_w: int,
                       img_h: int, edge_px: int) -> BoxRecord:
    """把一行解释为分割多边形，并计算外接矩形。

    Args:
        raw: 词法解析结果。
        box: 待填充的记录。
        img_w: 图像宽度。
        img_h: 图像高度。
        edge_px: 贴边判定像素阈值。

    Returns:
        填充完成的 BoxRecord。
    """
    box.shape_type = "polygon"
    coords = raw.coords
    if len(coords) % 2 != 0:
        box.error = "多边形坐标个数为奇数"
        box.error_code = ERR_POLY_ODD
        return box
    box.n_vertices = len(coords) // 2
    if box.n_vertices < 3:
        box.error = f"顶点数不足：仅 {box.n_vertices} 个，至少需要 3 个"
        box.error_code = ERR_POLY_FEW
        return box

    xs = coords[0::2]
    ys = coords[1::2]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    box.x_c = (x_min + x_max) / 2.0
    box.y_c = (y_min + y_max) / 2.0
    box.w = x_max - x_min
    box.h = y_max - y_min
    box.poly_area = polygon_area(coords)
    box.poly_self_intersect = polygon_self_intersects(coords)
    _fill_bbox_geometry(box, img_w, img_h, edge_px)

    # 自交优先于零面积判定：自交多边形（如蝴蝶结）用鞋带公式算出的
    # 面积会因正负三角形抵消而趋近 0，若先判零面积会掩盖真正病因。
    if box.poly_self_intersect:
        box.error = "多边形自交叉"
        box.error_code = ERR_POLY_SELF
    elif box.poly_area < _MIN_POLY_AREA:
        box.error = "多边形面积近似为 0"
        box.error_code = ERR_POLY_ZERO
    return box


def interpret_line(raw: RawLine, task_type: str, img_w: int,
                   img_h: int, edge_px: int) -> BoxRecord:
    """按数据集级任务类型解释一行标注的语义。

    token 数为 5 的行在 detect 数据集里是合法检测框，在 segment
    数据集里则是「1 类别 + 2 顶点」的残缺多边形，须报顶点数不足。

    Args:
        raw: 词法解析结果。
        task_type: 数据集级任务类型，"detect" / "segment" /
            "unknown"。"unknown" 按 detect 处理。
        img_w: 图像宽度，须大于 0。
        img_h: 图像高度，须大于 0。
        edge_px: 贴边判定的像素阈值。

    Returns:
        BoxRecord 实例，语义错误记入 error 字段。

    Raises:
        ValueError: 图像宽或高小于等于 0（会导致除零）。
    """
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"图像尺寸非法：{img_w}x{img_h}")

    box = BoxRecord(line_no=raw.line_no, cls=raw.cls_raw)
    if raw.error:
        box.error = raw.error
        box.error_code = ERR_LEX
        return box
    if raw.cls_raw < 0:
        box.error = f"类别号为负：{raw.cls_raw}"
        box.error_code = ERR_NEG_CLS
        return box

    if task_type == "segment":
        return _interpret_segment(raw, box, img_w, img_h, edge_px)
    return _interpret_detect(raw, box, img_w, img_h, edge_px)
