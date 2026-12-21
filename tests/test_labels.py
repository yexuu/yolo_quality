# -*- coding: utf-8 -*-
"""标注解析与多边形几何测试。

运行命令：
    cd /path/to/yolo_quality
    python -m pytest tests/test_labels.py -v
"""
from pathlib import Path

import pytest

from core.labels import (
    ERR_LEX,
    ERR_NEG_CLS,
    ERR_NONE,
    ERR_POLY_FEW,
    ERR_POLY_SELF,
    ERR_POLY_ZERO,
    ERR_TOKEN,
    ERR_ZERO_WH,
    infer_task_type,
    interpret_line,
    parse_label_file,
    polygon_area,
    polygon_self_intersects,
)


def _write(path: Path, text: str) -> Path:
    """写入标注文本文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ---------- 词法解析 ----------

def test_parse_detect_lines(tmp_path: Path) -> None:
    """标准检测框每行 5 个 token。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.5 0.5 0.2 0.3\n1 0.1 0.2 0.05 0.05\n")
    raws, err = parse_label_file(path)
    assert err == ""
    assert len(raws) == 2
    assert raws[0].cls_raw == 0
    assert raws[0].token_count == 5
    assert raws[0].coords == [0.5, 0.5, 0.2, 0.3]


def test_parse_skips_blank_lines(tmp_path: Path) -> None:
    """空行与纯空白行被跳过，不算错误。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.5 0.5 0.2 0.3\n\n   \n1 0.1 0.2 0.05 0.05\n")
    raws, _ = parse_label_file(path)
    assert len(raws) == 2


def test_parse_non_numeric_marks_error(tmp_path: Path) -> None:
    """含非数字 token 的行记录 error，不抛异常。"""
    path = _write(tmp_path / "a.txt", "0 abc 0.5 0.2 0.3\n")
    raws, _ = parse_label_file(path)
    assert len(raws) == 1
    assert raws[0].error != ""


def test_parse_missing_file(tmp_path: Path) -> None:
    """标注文件不存在时返回空列表且无错误（属未标注图）。"""
    raws, err = parse_label_file(tmp_path / "none.txt")
    assert raws == []
    assert err == ""


def test_parse_bom_reports_error(tmp_path: Path) -> None:
    """带 BOM 的文件被识别并在 err 中报告。"""
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbf0 0.5 0.5 0.2 0.3\n")
    raws, err = parse_label_file(path)
    assert "BOM" in err
    assert len(raws) == 1          # 内容仍应能解析出来
    assert raws[0].cls_raw == 0


def test_parse_line_numbers_are_one_based(tmp_path: Path) -> None:
    """行号从 1 开始，便于定位问题。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.5 0.5 0.2 0.3\n1 0.1 0.2 0.05 0.05\n")
    raws, _ = parse_label_file(path)
    assert [r.line_no for r in raws] == [1, 2]


# ---------- 任务类型判定 ----------

def test_infer_detect(tmp_path: Path) -> None:
    """全部 5 token → detect。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.5 0.5 0.2 0.3\n1 0.1 0.2 0.05 0.05\n")
    raws, _ = parse_label_file(path)
    assert infer_task_type(raws) == "detect"


def test_infer_segment(tmp_path: Path) -> None:
    """出现 7 个及以上奇数 token → segment。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.1 0.1 0.5 0.1 0.3 0.6\n")
    raws, _ = parse_label_file(path)
    assert infer_task_type(raws) == "segment"


def test_infer_majority_wins(tmp_path: Path) -> None:
    """按多数行类型判定数据集级任务类型。"""
    path = _write(
        tmp_path / "a.txt",
        "0 0.1 0.1 0.5 0.1 0.3 0.6\n"
        "0 0.1 0.1 0.5 0.1 0.3 0.6\n"
        "0 0.5 0.5 0.2 0.3\n")
    raws, _ = parse_label_file(path)
    assert infer_task_type(raws) == "segment"


def test_infer_empty_is_unknown() -> None:
    """无有效行时返回 unknown。"""
    assert infer_task_type([]) == "unknown"


# ---------- 多边形几何 ----------

def test_polygon_area_unit_square() -> None:
    """单位正方形面积为 1。"""
    coords = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    assert abs(polygon_area(coords) - 1.0) < 1e-9


def test_polygon_area_is_orientation_independent() -> None:
    """顺时针与逆时针面积相同（取绝对值）。"""
    ccw = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    cw = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    assert abs(polygon_area(ccw) - polygon_area(cw)) < 1e-9


def test_polygon_area_degenerate_is_zero() -> None:
    """共线顶点构成的退化多边形面积为 0。"""
    coords = [0.0, 0.0, 0.5, 0.0, 1.0, 0.0]
    assert polygon_area(coords) < 1e-9


def test_polygon_not_self_intersecting() -> None:
    """凸多边形不自交。"""
    coords = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    assert polygon_self_intersects(coords) is False


def test_polygon_self_intersecting_bowtie() -> None:
    """蝴蝶结形状自交。"""
    coords = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    assert polygon_self_intersects(coords) is True


def test_polygon_triangle_not_intersecting() -> None:
    """三角形不自交。"""
    coords = [0.0, 0.0, 1.0, 0.0, 0.5, 1.0]
    assert polygon_self_intersects(coords) is False


# ---------- 语义解释 ----------

def test_interpret_detect_box(tmp_path: Path) -> None:
    """检测框正常解释，像素面积与宽高比正确。"""
    path = _write(tmp_path / "a.txt", "0 0.5 0.5 0.2 0.1\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 1000, 500, 2)
    assert box.shape_type == "bbox"
    assert box.cls == 0
    assert abs(box.px_area - (0.2 * 1000) * (0.1 * 500)) < 1e-6
    assert abs(box.wh_ratio - (200.0 / 50.0)) < 1e-6
    assert box.is_out_of_bound is False
    assert box.error == ""


def test_interpret_out_of_bound(tmp_path: Path) -> None:
    """坐标越界被标记。"""
    path = _write(tmp_path / "a.txt", "0 1.3 0.5 0.2 0.1\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.is_out_of_bound is True


def test_sub_pixel_overflow_not_out_of_bound(tmp_path: Path) -> None:
    """超出不足 1 像素不判越界。

    标注导出工具的浮点舍入会让边界比 1.0 大出 1e-7 量级，换算成像素
    远不足 1 个像素，对训练没有任何影响。零容差比较会把整个数据集的
    这类噪声全判成致命错误并触发熔断，分数因此失去决策价值。
    """
    # 右边界 = 0.951563 + 0.096875/2 = 1.0000005，在 640 宽图上
    # 仅超出 0.0003 像素
    path = _write(tmp_path / "a.txt",
                  "0 0.951563 0.621094 0.096875 0.229687\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 640, 640, 2)
    assert box.is_out_of_bound is False

    # 左边界超出 0.5 像素，同样不算
    path = _write(tmp_path / "b.txt", "0 0.0999 0.5 0.2 0.2\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 1000, 1000, 2)
    assert box.is_out_of_bound is False


def test_over_one_pixel_is_out_of_bound(tmp_path: Path) -> None:
    """超出超过 1 像素仍判越界。"""
    # 右边界 = 1.05，在 100 宽图上超出 5 像素
    path = _write(tmp_path / "a.txt", "0 0.95 0.5 0.2 0.2\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.is_out_of_bound is True

    # 下边界 = 1.02，在 500 高图上超出 10 像素
    path = _write(tmp_path / "b.txt", "0 0.5 0.92 0.2 0.2\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 500, 500, 2)
    assert box.is_out_of_bound is True


def test_interpret_zero_area_box(tmp_path: Path) -> None:
    """宽或高为 0 的框记录错误。"""
    path = _write(tmp_path / "a.txt", "0 0.5 0.5 0.0 0.1\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.error != ""


def test_interpret_touch_edge(tmp_path: Path) -> None:
    """紧贴图像边缘的框被标记为截断。"""
    path = _write(tmp_path / "a.txt", "0 0.05 0.5 0.1 0.1\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.is_touch_edge is True


def test_interpret_polygon_to_bbox(tmp_path: Path) -> None:
    """多边形转外接矩形，A/B/C/D 维度得以复用。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.2 0.2 0.6 0.2 0.6 0.8 0.2 0.8\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "segment", 100, 100, 2)
    assert box.shape_type == "polygon"
    assert box.n_vertices == 4
    assert abs(box.x_c - 0.4) < 1e-6
    assert abs(box.w - 0.4) < 1e-6
    assert abs(box.h - 0.6) < 1e-6


def test_interpret_polygon_too_few_vertices(tmp_path: Path) -> None:
    """segment 数据集中 5 token 的行判为顶点数不足，而非检测框。

    这是设计文档 §4.3 的歧义消解：1 类别 + 2 顶点 = 5 token，
    与检测框的 token 数相同，不能静默当作合法检测框。
    """
    path = _write(tmp_path / "a.txt", "0 0.1 0.1 0.5 0.5\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "segment", 100, 100, 2)
    assert box.shape_type == "polygon"
    assert box.n_vertices == 2
    assert box.error_code == ERR_POLY_FEW
    assert box.error != ""


def test_error_codes_are_distinct(tmp_path: Path) -> None:
    """各类错误产出各自的错误码，下游据此精确分类。

    下游维度判定必须依赖 error_code 而非匹配 error 文本——文本匹配
    改一个字就失效，且会让同一个框被多个检查项重复计数。
    """
    cases = [
        ("0 abc 0.5 0.2 0.3\n", "detect", ERR_LEX),
        ("-1 0.5 0.5 0.2 0.1\n", "detect", ERR_NEG_CLS),
        ("0 0.5 0.5 0.2\n", "detect", ERR_TOKEN),
        ("0 0.5 0.5 0.0 0.1\n", "detect", ERR_ZERO_WH),
        ("0 0.1 0.1 0.5 0.5\n", "segment", ERR_POLY_FEW),
        ("0 0.0 0.0 0.5 0.0 1.0 0.0\n", "segment", ERR_POLY_ZERO),
        ("0 0.0 0.0 1.0 1.0 1.0 0.0 0.0 1.0\n", "segment",
         ERR_POLY_SELF),
    ]
    for index, (text, task, expected) in enumerate(cases):
        path = _write(tmp_path / f"case_{index}.txt", text)
        raws, _ = parse_label_file(path)
        box = interpret_line(raws[0], task, 100, 100, 2)
        assert box.error_code == expected, f"用例 {index}：{text!r}"


def test_valid_box_has_empty_error_code(tmp_path: Path) -> None:
    """合法框的错误码为空。"""
    path = _write(tmp_path / "ok.txt", "0 0.5 0.5 0.2 0.1\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.error_code == ERR_NONE


def test_interpret_same_line_detect_is_valid(tmp_path: Path) -> None:
    """同样 5 token 的行在 detect 数据集里是合法检测框。"""
    path = _write(tmp_path / "a.txt", "0 0.1 0.1 0.5 0.5\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.shape_type == "bbox"
    assert box.error == ""


def test_interpret_polygon_self_intersect_flagged(tmp_path: Path) -> None:
    """自交多边形被标记。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.0 0.0 1.0 1.0 1.0 0.0 0.0 1.0\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "segment", 100, 100, 2)
    assert box.poly_self_intersect is True


def test_interpret_polygon_zero_area(tmp_path: Path) -> None:
    """零面积多边形记录错误。"""
    path = _write(tmp_path / "a.txt",
                  "0 0.0 0.0 0.5 0.0 1.0 0.0\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "segment", 100, 100, 2)
    assert box.error != ""


def test_interpret_bad_token_count(tmp_path: Path) -> None:
    """token 数既非 5 也非合法奇数 → 格式错误。"""
    path = _write(tmp_path / "a.txt", "0 0.5 0.5 0.2\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.error != ""


def test_interpret_negative_class(tmp_path: Path) -> None:
    """负类别号记录错误。"""
    path = _write(tmp_path / "a.txt", "-1 0.5 0.5 0.2 0.1\n")
    raws, _ = parse_label_file(path)
    box = interpret_line(raws[0], "detect", 100, 100, 2)
    assert box.error != ""


def test_interpret_zero_image_size_raises(tmp_path: Path) -> None:
    """图像尺寸为 0 时报错，避免除零产生脏数据。"""
    path = _write(tmp_path / "a.txt", "0 0.5 0.5 0.2 0.1\n")
    raws, _ = parse_label_file(path)
    with pytest.raises(ValueError):
        interpret_line(raws[0], "detect", 0, 100, 2)


def test_bbox_pixel_rect_center_box():
    """归一化中心宽高换算为像素外接矩形。"""
    from core.labels import bbox_pixel_rect

    left, top, right, bottom = bbox_pixel_rect(
        0.5, 0.5, 0.2, 0.4, 100, 200)
    assert left == pytest.approx(40.0)
    assert right == pytest.approx(60.0)
    assert top == pytest.approx(60.0)
    assert bottom == pytest.approx(140.0)
