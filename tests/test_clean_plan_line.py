# -*- coding: utf-8 -*-
"""行级清洗规则测试：坐标越界分流。"""
import pandas as pd
import pytest

from core.cleaning.plan import (
    CleanOverrides,
    KIND_DROP,
    _collect_line_actions,
    KIND_MODIFY,
    bbox_iou,
    clip_box,
    clip_iou,
    format_bbox_line,
    rule_by_error_code,
    rule_class_oob,
    rule_dup_box,
    rule_coord_oob,
    rule_tiny_box,
)
from core.labels import (
    ERR_LEX,
    ERR_NEG_CLS,
    ERR_POLY_FEW,
    ERR_POLY_ODD,
    ERR_POLY_SELF,
    ERR_POLY_ZERO,
    ERR_TOKEN,
    ERR_ZERO_WH,
)

_FORMAT_CODES = (ERR_LEX, ERR_TOKEN, ERR_POLY_ODD)
_POLY_CODES = (ERR_POLY_FEW, ERR_POLY_SELF, ERR_POLY_ZERO)

_BOX_COLS = ["box_id", "img_id", "cls", "x_c", "y_c", "w", "h",
             "px_area", "is_out_of_bound", "line_no",
             "error_code", "shape_type"]


def _boxes(rows):
    """构造最小可用的 boxes_df。

    Args:
        rows: 字典列表，每个字典对应一个标注框。

    Returns:
        含清洗所需列的 DataFrame，缺失字段填默认值。
    """
    if not rows:
        return pd.DataFrame(columns=_BOX_COLS)
    filled = []
    for row in rows:
        item = {"box_id": 0, "img_id": 0, "cls": 0, "x_c": 0.0,
                "y_c": 0.0, "w": 0.0, "h": 0.0, "px_area": 0.0,
                "is_out_of_bound": False, "line_no": 1,
                "error_code": "", "shape_type": "bbox"}
        item.update(row)
        filled.append(item)
    return pd.DataFrame(filled)[_BOX_COLS]


def test_clip_box_trims_to_unit_square():
    """贴边溢出的框被裁剪回 [0, 1]。"""
    got = clip_box(0.98, 0.5, 0.06, 0.2)
    assert got is not None
    new_xc, new_yc, new_w, new_h = got
    assert new_w == pytest.approx(0.05)
    assert new_xc == pytest.approx(0.975)
    assert new_yc == pytest.approx(0.5)
    assert new_h == pytest.approx(0.2)


def test_clip_box_returns_none_when_fully_outside():
    """整个框在图外时无法裁剪，返回 None。"""
    assert clip_box(1.80, 0.5, 0.30, 0.4) is None


def test_clip_iou_slight_overflow_above_threshold():
    """溢出很少时裁剪后 IoU 高，应走裁剪分支。"""
    assert clip_iou(0.98, 0.5, 0.06, 0.2) == pytest.approx(
        0.05 / 0.06)


def test_clip_iou_fully_outside_is_zero():
    """整框在外时 IoU 为 0。"""
    assert clip_iou(1.80, 0.5, 0.30, 0.4) == 0.0


def test_format_bbox_line_six_decimals():
    """标注行按 6 位小数格式化，类别号为整数。"""
    got = format_bbox_line(2, 0.975, 0.5, 0.05, 0.2)
    assert got == "2 0.975000 0.500000 0.050000 0.200000"


def test_coord_oob_slight_overflow_is_modified():
    """裁剪后 IoU >= 0.7 的框被裁剪保留。"""
    boxes = _boxes([{
        "box_id": 1, "img_id": 10, "cls": 0,
        "x_c": 0.98, "y_c": 0.5, "w": 0.06, "h": 0.2,
        "is_out_of_bound": True, "line_no": 7,
    }])
    actions = rule_coord_oob(boxes)
    assert len(actions) == 1
    img_id, act = actions[0]
    assert img_id == 10
    assert act.kind == KIND_MODIFY
    assert act.line_no == 7
    assert act.rule_id == "coord_oob"
    assert act.new_text.startswith("0 0.975000")


def test_coord_oob_severe_overflow_is_dropped():
    """裁剪后 IoU < 0.7 的框被删行，绝不裁剪成错框。"""
    boxes = _boxes([{
        "box_id": 1, "img_id": 10, "cls": 1,
        "x_c": 1.80, "y_c": 0.5, "w": 0.30, "h": 0.4,
        "is_out_of_bound": True, "line_no": 2,
    }])
    actions = rule_coord_oob(boxes)
    assert len(actions) == 1
    _, act = actions[0]
    assert act.kind == KIND_DROP
    assert act.new_text == ""


def test_coord_oob_threshold_boundary_keeps_box():
    """IoU 恰好等于 0.7 时按「>= 0.7 裁剪」保留该框。"""
    # w=0.10，右侧溢出 0.03，裁剪后宽 0.07，IoU = 0.7
    boxes = _boxes([{
        "box_id": 1, "img_id": 10, "cls": 0,
        "x_c": 0.98, "y_c": 0.5, "w": 0.10, "h": 0.2,
        "is_out_of_bound": True, "line_no": 1,
    }])
    actions = rule_coord_oob(boxes)
    _, act = actions[0]
    assert act.kind == KIND_MODIFY


def test_coord_oob_ignores_in_bound_boxes():
    """未越界的框不产生任何动作。"""
    boxes = _boxes([{
        "box_id": 1, "img_id": 10, "cls": 0,
        "x_c": 0.5, "y_c": 0.5, "w": 0.2, "h": 0.2,
        "is_out_of_bound": False, "line_no": 1,
    }])
    assert rule_coord_oob(boxes) == []


def test_coord_oob_skips_polygon_rows():
    """多边形行不做 bbox 裁剪，交由 poly_broken 处理。"""
    boxes = _boxes([{
        "box_id": 1, "img_id": 10, "cls": 0,
        "x_c": 1.2, "y_c": 0.5, "w": 0.2, "h": 0.2,
        "is_out_of_bound": True, "line_no": 1,
        "shape_type": "poly",
    }])
    assert rule_coord_oob(boxes) == []


def test_coord_oob_empty_frame():
    """空表不报错，返回空列表。"""
    assert rule_coord_oob(_boxes([])) == []


def test_by_error_code_drops_matching_rows():
    """命中错误码的行被删除，未命中的不动。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 5, "line_no": 1,
         "error_code": ERR_LEX},
        {"box_id": 2, "img_id": 5, "line_no": 2,
         "error_code": ""},
        {"box_id": 3, "img_id": 6, "line_no": 4,
         "error_code": ERR_TOKEN},
    ])
    actions = rule_by_error_code(boxes, "bad_format",
                                 _FORMAT_CODES)
    assert [(i, a.line_no) for i, a in actions] == [(5, 1), (6, 4)]
    assert all(a.kind == KIND_DROP for _, a in actions)
    assert all(a.rule_id == "bad_format" for _, a in actions)


def test_zero_wh_uses_its_own_rule_id():
    """零宽高走同一通用函数但 rule_id 独立，便于审计归因。"""
    boxes = _boxes([{"box_id": 1, "img_id": 5, "line_no": 3,
                     "error_code": ERR_ZERO_WH}])
    actions = rule_by_error_code(boxes, "zero_wh", (ERR_ZERO_WH,))
    assert actions[0][1].rule_id == "zero_wh"


def test_poly_broken_covers_three_codes():
    """多边形破损覆盖顶点不足、面积为零、自交叉三种错误码。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 1, "line_no": 1,
         "error_code": ERR_POLY_FEW},
        {"box_id": 2, "img_id": 1, "line_no": 2,
         "error_code": ERR_POLY_SELF},
        {"box_id": 3, "img_id": 1, "line_no": 3,
         "error_code": ERR_POLY_ZERO},
    ])
    actions = rule_by_error_code(boxes, "poly_broken", _POLY_CODES)
    assert len(actions) == 3


def test_class_oob_drops_over_range():
    """类别号 >= nc 的行被删除。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 2, "cls": 5, "line_no": 1},
        {"box_id": 2, "img_id": 2, "cls": 1, "line_no": 2},
    ])
    actions = rule_class_oob(boxes, nc=3, nc_source="data.yaml")
    assert [(i, a.line_no) for i, a in actions] == [(2, 1)]


def test_class_oob_drops_negative_class():
    """类别号为负同样删除。"""
    boxes = _boxes([{"box_id": 1, "img_id": 2, "cls": -1,
                     "line_no": 1, "error_code": ERR_NEG_CLS}])
    actions = rule_class_oob(boxes, nc=3, nc_source="data.yaml")
    assert len(actions) == 1


def test_class_oob_skipped_without_authoritative_nc():
    """无权威 nc 时整条规则跳过，避免按推断值误删合法框。"""
    boxes = _boxes([{"box_id": 1, "img_id": 2, "cls": 5,
                     "line_no": 1}])
    assert rule_class_oob(boxes, nc=3, nc_source="inferred") == []


def test_tiny_box_drops_below_min_pixel():
    """像素面积低于阈值的框被删除。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 3, "px_area": 20.0, "line_no": 1},
        {"box_id": 2, "img_id": 3, "px_area": 80.0, "line_no": 2},
    ])
    actions = rule_tiny_box(boxes, min_pixel=50)
    assert [(i, a.line_no) for i, a in actions] == [(3, 1)]


def test_bbox_iou_identical_boxes():
    """完全重合的框 IoU 为 1。"""
    box = (0.5, 0.5, 0.2, 0.2)
    assert bbox_iou(box, box) == pytest.approx(1.0)


def test_bbox_iou_disjoint_boxes():
    """不相交的框 IoU 为 0。"""
    assert bbox_iou((0.1, 0.1, 0.1, 0.1),
                    (0.9, 0.9, 0.1, 0.1)) == 0.0


def test_dup_box_keeps_first_line():
    """同图同类高 IoU 重复框保留行号最小的一个，删其余。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 7, "cls": 0, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 3},
        {"box_id": 2, "img_id": 7, "cls": 0, "x_c": 0.501,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 9},
    ])
    actions = rule_dup_box(boxes, iou_thresh=0.95)
    assert [(i, a.line_no) for i, a in actions] == [(7, 9)]


def test_dup_box_ignores_different_class():
    """类别不同的重叠框不算重复，位置重合是合理的。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 7, "cls": 0, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 1},
        {"box_id": 2, "img_id": 7, "cls": 1, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 2},
    ])
    assert rule_dup_box(boxes, iou_thresh=0.95) == []


def test_dup_box_deterministic_across_runs():
    """相同输入两次调用结果完全一致，保证清洗可重现。"""
    boxes = _boxes([
        {"box_id": 1, "img_id": 7, "cls": 0, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 5},
        {"box_id": 2, "img_id": 7, "cls": 0, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 2},
        {"box_id": 3, "img_id": 7, "cls": 0, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "line_no": 8},
    ])
    first = rule_dup_box(boxes, iou_thresh=0.95)
    second = rule_dup_box(boxes, iou_thresh=0.95)
    assert first == second
    # 保留 line_no 最小的 2，删 5 与 8
    assert [a.line_no for _, a in first] == [5, 8]


class _LineResult:
    """最小 ScanResult 替身，只提供 boxes_df 与 spec。"""

    def __init__(self, boxes):
        self.boxes_df = boxes
        self.images_df = pd.DataFrame()
        self.orphan_labels = []

        class _Spec:
            nc = 2
            nc_source = "data.yaml"
        self.spec = _Spec()


def test_overrides_exempt_line_action():
    """人工否决 (img_id, line_no, rule_id) 后该行动作消失。"""
    boxes = _boxes([
        {"img_id": 1, "line_no": 1, "error_code": ERR_ZERO_WH},
        {"img_id": 1, "line_no": 2, "error_code": ERR_ZERO_WH},
    ])
    th = {"dup_box_iou_thresh": 0.9, "anno_min_pixel": 4}
    ov = CleanOverrides(lines={(1, 1, "zero_wh")})
    grouped = _collect_line_actions(_LineResult(boxes), ["zero_wh"],
                                    th, ov)
    assert [a.line_no for a in grouped[1]] == [2]
