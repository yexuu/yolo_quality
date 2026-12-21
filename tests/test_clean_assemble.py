# -*- coding: utf-8 -*-
"""清洗计划组装测试：动作合并、执行顺序与不变量。"""
from pathlib import Path

import pandas as pd

from core.cleaning.plan import (
    KIND_DROP,
    KIND_LINK,
    KIND_REWRITE,
    KIND_SKIP,
    build_plan,
)
from core.labels import ERR_LEX, ERR_POLY_FEW, ERR_ZERO_WH


class _Spec:
    """最小 DatasetSpec 替身。"""

    def __init__(self, root):
        self.root = root
        self.name = "demo"
        self.nc = 2
        self.nc_source = "data.yaml"
        self.extra_dirs = []


class _Result:
    """最小 ScanResult 替身。"""

    def __init__(self, root, images, boxes, orphans=None):
        self.images_df = images
        self.boxes_df = boxes
        self.orphan_labels = orphans or []
        self.task_type = "detect"
        self.spec = _Spec(root)


_TH = {
    "phash_hamming_thresh": 5,
    "near_dup_max_images": 200000,
    "anno_min_pixel": 50,
    "dup_box_iou_thresh": 0.95,
}


def _make_dataset(tmp_path):
    """在 tmp_path 下摆一个两图一 yaml 的最小数据集。

    Args:
        tmp_path: pytest 提供的临时目录。

    Returns:
        (根目录, images_df, boxes_df)。
    """
    root = tmp_path / "ds"
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "labels").mkdir(parents=True)
    (root / "data.yaml").write_text("nc: 2\n", encoding="utf-8")
    for idx in (1, 2):
        (root / "train" / "images" / f"{idx}.jpg").write_bytes(
            b"\xff\xd8\xff")
        (root / "train" / "labels" / f"{idx}.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    images = pd.DataFrame([
        {"img_id": i, "split": "train",
         "img_path": str(root / "train" / "images" / f"{i}.jpg"),
         "label_path": str(root / "train" / "labels" / f"{i}.txt"),
         "md5": f"m{i}", "phash": i,
         "has_label_file": True, "box_count": 1}
        for i in (1, 2)])
    boxes = pd.DataFrame([
        {"box_id": i, "img_id": i, "cls": 0, "x_c": 0.5,
         "y_c": 0.5, "w": 0.2, "h": 0.2, "px_area": 900.0,
         "is_out_of_bound": False, "line_no": 1,
         "error_code": "", "shape_type": "bbox"}
        for i in (1, 2)])
    return root, images, boxes


def _by_rel(plan, rel):
    """从计划中取出指定相对路径的 FileAction。

    Args:
        plan: CleanPlan 实例。
        rel: 相对路径字符串。

    Returns:
        匹配的 FileAction，未找到时返回 None。
    """
    for act in plan.file_actions:
        if act.rel_path == Path(rel):
            return act
    return None


def test_healthy_dataset_all_link(tmp_path):
    """无问题的数据集全部走硬链接，无任何重写或跳过。"""
    root, images, boxes = _make_dataset(tmp_path)
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["coord_oob"], _TH)
    assert {a.kind for a in plan.file_actions} == {KIND_LINK}


def test_data_yaml_is_copied(tmp_path):
    """data.yaml 必须进计划，否则复检时分数不可比。"""
    root, images, boxes = _make_dataset(tmp_path)
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["coord_oob"], _TH)
    assert _by_rel(plan, "data.yaml") is not None


def test_oob_box_produces_rewrite(tmp_path):
    """越界框让对应标注文件变成 rewrite 并携带行级动作。"""
    root, images, boxes = _make_dataset(tmp_path)
    boxes.loc[0, "x_c"] = 1.80
    boxes.loc[0, "w"] = 0.30
    boxes.loc[0, "is_out_of_bound"] = True
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["coord_oob"], _TH)
    act = _by_rel(plan, "train/labels/1.txt")
    assert act.kind == KIND_REWRITE
    assert act.line_actions[0].kind == KIND_DROP


def test_deleted_image_also_deletes_its_label(tmp_path):
    """不变量：删图必删其标注，否则会造出孤儿标注。"""
    root, images, boxes = _make_dataset(tmp_path)
    images.loc[1, "md5"] = "m1"          # 与 img 1 精确重复
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["exact_dup"], _TH)
    assert _by_rel(plan, "train/images/2.jpg").kind == KIND_SKIP
    assert _by_rel(plan, "train/labels/2.txt").kind == KIND_SKIP


def test_emptied_label_keeps_image(tmp_path):
    """标注被删空时保留图片，该图降级为负样本而非一并删除。"""
    root, images, boxes = _make_dataset(tmp_path)
    boxes.loc[0, "error_code"] = ERR_ZERO_WH
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["zero_wh"], _TH)
    assert _by_rel(plan, "train/images/1.jpg").kind == KIND_LINK
    assert _by_rel(plan, "train/labels/1.txt").kind == KIND_REWRITE


def test_orphan_label_not_copied(tmp_path):
    """孤儿标注文件进计划但标记为不拷贝。"""
    root, images, boxes = _make_dataset(tmp_path)
    orphan = root / "train" / "labels" / "ghost.txt"
    orphan.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    plan = build_plan(
        _Result(root, images, boxes, orphans=[orphan]),
        tmp_path / "out", ["orphan_label"], _TH)
    assert _by_rel(plan, "train/labels/ghost.txt").kind == KIND_SKIP


def test_line_actions_sorted_by_line_no(tmp_path):
    """同一文件的行级动作按行号升序，便于 apply 顺序处理。"""
    root, images, boxes = _make_dataset(tmp_path)
    extra = boxes.iloc[[0]].copy()
    extra["box_id"] = 99
    extra["line_no"] = 5
    extra["error_code"] = ERR_ZERO_WH
    boxes.loc[0, "line_no"] = 2
    boxes.loc[0, "error_code"] = ERR_ZERO_WH
    boxes = pd.concat([boxes, extra], ignore_index=True)
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["zero_wh"], _TH)
    act = _by_rel(plan, "train/labels/1.txt")
    assert [a.line_no for a in act.line_actions] == [2, 5]


def test_plan_records_enabled_rules(tmp_path):
    """计划记录本次启用的规则，供报告与幂等判断使用。"""
    root, images, boxes = _make_dataset(tmp_path)
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["coord_oob", "zero_wh"],
                      _TH)
    assert plan.enabled_rules == ["coord_oob", "zero_wh"]
    assert plan.dst_root == tmp_path / "out"


# 全部 7 条行级规则的 rule_id，用于分发覆盖测试。
_LINE_RULES = ["coord_oob", "class_oob", "bad_format", "zero_wh",
               "poly_broken", "dup_box", "tiny_box"]


def _all_rules_boxes(root_boxes):
    """构造一张图上同时触发全部 7 条行级规则的 boxes_df。

    每条规则占据独立行号，彼此不重叠：坐标两两分离使 dup_box 只
    命中刻意重复的那一对，px_area 只在 tiny_box 行低于阈值。

    Args:
        root_boxes: _make_dataset 产出的 boxes_df，取其列结构。

    Returns:
        新的 boxes_df，img_id 1 含 8 行，img_id 2 保持原样。
    """
    template = root_boxes.iloc[0].to_dict()

    def _row(line_no, **over):
        row = dict(template)
        row.update({"box_id": 100 + line_no, "img_id": 1,
                    "line_no": line_no, "cls": 0, "w": 0.1,
                    "h": 0.1, "px_area": 900.0,
                    "is_out_of_bound": False, "error_code": ""})
        row.update(over)
        return row

    rows = [
        # coord_oob：整框落在图外，裁剪后 IoU 过低直接删行
        _row(1, x_c=1.80, y_c=0.5, w=0.3, h=0.2,
             is_out_of_bound=True),
        _row(2, x_c=0.1, y_c=0.1, cls=5),            # class_oob
        _row(3, x_c=0.1, y_c=0.3, error_code=ERR_LEX),
        _row(4, x_c=0.1, y_c=0.5, error_code=ERR_ZERO_WH),
        _row(5, x_c=0.1, y_c=0.7, error_code=ERR_POLY_FEW),
        _row(6, x_c=0.1, y_c=0.9, px_area=1.0),      # tiny_box
        _row(7, x_c=0.5, y_c=0.5, w=0.2, h=0.2, cls=1),
        _row(8, x_c=0.5, y_c=0.5, w=0.2, h=0.2, cls=1),  # dup_box
    ]
    keep = root_boxes[root_boxes["img_id"] == 2]
    return pd.concat([pd.DataFrame(rows), keep], ignore_index=True)


def test_all_line_rules_are_dispatched(tmp_path):
    """7 条行级规则的分发路径全部有断言，堵死静默失效。

    分发用字符串字面量与错误码常量集合做匹配，打错一个字母或传
    错常量集合都会让规则静默失效而测试仍绿——本测试逐条核验。
    """
    root, images, boxes = _make_dataset(tmp_path)
    boxes = _all_rules_boxes(boxes)
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", _LINE_RULES, _TH)
    act = _by_rel(plan, "train/labels/1.txt")
    assert act.kind == KIND_REWRITE
    hit = {a.rule_id for a in act.line_actions}
    assert hit == set(_LINE_RULES)


def test_build_plan_accepts_overrides(tmp_path):
    """overrides=None 与显式空 overrides 产出相同计划。"""
    from core.cleaning.plan import CleanOverrides
    root, images, boxes = _make_dataset(tmp_path)
    a = build_plan(_Result(root, images, boxes), root / "out",
                   ["exact_dup"], _TH)
    b = build_plan(_Result(root, images, boxes), root / "out",
                   ["exact_dup"], _TH, CleanOverrides())
    assert [f.kind for f in a.file_actions] == \
        [f.kind for f in b.file_actions]


def test_build_plan_overrides_exempt_encoding_rewrite(tmp_path):
    """否决的标注文件不再因编码异常被改写。"""
    from core.cleaning.plan import CleanOverrides
    root, images, boxes = _make_dataset(tmp_path)
    bad = root / "train" / "labels" / "1.txt"
    bad.write_bytes("0 0.5 0.5 0.2 0.2\n".encode("gbk") + b"\xd6\xd0")
    plain = build_plan(_Result(root, images, boxes), root / "out",
                       ["encoding"], _TH)
    assert _by_rel(plain, "train/labels/1.txt").kind == KIND_REWRITE
    exempt = build_plan(_Result(root, images, boxes), root / "out",
                        ["encoding"], _TH,
                        CleanOverrides(label_paths={bad}))
    assert _by_rel(exempt, "train/labels/1.txt").kind == KIND_LINK


def test_non_yolo_files_are_not_copied(tmp_path):
    """输出只含 YOLO 训练所需内容：README、labels.cache、
    非支持格式图片等一律不进计划，data.yaml 仍在。"""
    root, images, boxes = _make_dataset(tmp_path)
    (root / "README.md").write_text("x", encoding="utf-8")
    (root / "train" / "labels.cache").write_bytes(b"\x00")
    (root / "train" / "images" / "z.gif").write_bytes(b"GIF89a")
    (root / "quality_review.csv").write_text("a,b\n", encoding="utf-8")
    plan = build_plan(_Result(root, images, boxes),
                      tmp_path / "out", ["coord_oob"], _TH)
    rels = {str(a.rel_path) for a in plan.file_actions}
    assert "data.yaml" in rels
    assert not rels & {"README.md", "train/labels.cache",
                       "train/images/z.gif", "quality_review.csv"}
