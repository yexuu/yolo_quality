# -*- coding: utf-8 -*-
"""复核存储测试：CSV 往返、原子写、键匹配与清洗豁免转换。"""
import csv
from pathlib import Path

import pandas as pd

from core.review import REVIEW_FILE_NAME, ReviewKey, ReviewStore, \
    make_key


def _key(item: str = "模糊", line_no: int = 0) -> ReviewKey:
    return ReviewKey("images/a.jpg", item, line_no)


def test_load_missing_file_is_empty(tmp_path: Path) -> None:
    """复核文件不存在时加载为空存储，不报错。"""
    store = ReviewStore.load(tmp_path)
    assert store.is_dismissed(_key()) is False


def test_set_save_load_roundtrip(tmp_path: Path) -> None:
    """勾选后保存，重新加载仍为已否决。"""
    store = ReviewStore.load(tmp_path)
    store.set_dismissed(_key(), True)
    store.save()
    assert (tmp_path / REVIEW_FILE_NAME).is_file()
    again = ReviewStore.load(tmp_path)
    assert again.is_dismissed(_key()) is True
    assert again.is_dismissed(_key(line_no=3)) is False


def test_unset_removes_row(tmp_path: Path) -> None:
    """取消勾选后保存，文件里该行消失。"""
    store = ReviewStore.load(tmp_path)
    store.set_dismissed(_key(), True)
    store.set_dismissed(_key("过暗"), True)
    store.set_dismissed(_key(), False)
    store.save()
    with open(tmp_path / REVIEW_FILE_NAME, encoding="utf-8-sig",
              newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["item"] for r in rows] == ["过暗"]
    assert rows[0]["verdict"] == "not_issue"
    assert rows[0]["reviewed_at"]


def test_load_skips_broken_rows(tmp_path: Path) -> None:
    """缺列或行号非整数的行跳过，其余正常加载。"""
    text = ("file,item,line_no,verdict,reviewed_at\n"
            "images/a.jpg,模糊,0,not_issue,2026-09-14T10:00:00\n"
            "images/b.jpg,模糊,abc,not_issue,2026-09-14T10:00:00\n"
            ",,,\n")
    (tmp_path / REVIEW_FILE_NAME).write_text(text, encoding="utf-8-sig")
    store = ReviewStore.load(tmp_path)
    assert store.is_dismissed(_key()) is True
    assert store.is_dismissed(ReviewKey("images/b.jpg", "模糊", 0)) \
        is False


def test_make_key_uses_relative_posix_path(tmp_path: Path) -> None:
    """绝对路径转为相对数据集根目录的正斜杠路径。"""
    abs_path = str(tmp_path / "images" / "train" / "a.jpg")
    key = make_key(tmp_path, abs_path, "模糊", 0)
    assert key.file == "images/train/a.jpg"


def test_make_key_outside_root_keeps_original(tmp_path: Path) -> None:
    """不在根目录下的路径原样保留，不抛异常。"""
    key = make_key(tmp_path, "/elsewhere/x.txt", "有标注无图片", 0)
    assert key.file == "/elsewhere/x.txt"


class _Result:
    """最小 ScanResult 替身，只提供 images_df 与 spec.root。"""

    def __init__(self, root: Path, images: pd.DataFrame) -> None:
        self.images_df = images

        class _Spec:
            pass
        self.spec = _Spec()
        self.spec.root = root


def test_to_overrides_maps_files_lines_and_paths(tmp_path: Path
                                                 ) -> None:
    """图像级→files，框级→lines，标注文件级→label_paths。"""
    images = pd.DataFrame([
        {"img_id": 0, "img_path": str(tmp_path / "images/a.jpg"),
         "label_path": str(tmp_path / "labels/a.txt")},
        {"img_id": 1, "img_path": str(tmp_path / "images/b.jpg"),
         "label_path": str(tmp_path / "labels/b.txt")},
    ])
    store = ReviewStore.load(tmp_path)
    store.set_dismissed(ReviewKey("images/a.jpg", "模糊", 0), True)
    store.set_dismissed(ReviewKey("labels/b.txt", "极小目标", 3), True)
    store.set_dismissed(ReviewKey("labels/c.txt", "有标注无图片", 0),
                        True)
    store.set_dismissed(ReviewKey("images/a.jpg", "类别不平衡", 0),
                        True)
    ov = store.to_overrides(_Result(tmp_path, images))
    assert ov.files == {(0, "blur")}
    assert ov.lines == {(1, 3, "tiny_box")}
    assert ov.label_paths == {tmp_path / "labels/c.txt"}
