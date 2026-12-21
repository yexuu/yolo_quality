# -*- coding: utf-8 -*-
"""清洗端到端测试：解除熔断、幂等、原目录零改动。"""
import hashlib

import cv2
import numpy as np

from cli import main


def _write_image(path, width=64, height=64):
    """写出一张纯色 JPEG。

    Args:
        path: 目标路径。
        width: 图像宽。
        height: 图像高。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _make_dataset(root, oob=False):
    """构造一个 6 图的最小检测数据集。

    Args:
        root: 数据集根目录。
        oob: True 时给第 1 张图注入一个严重越界框。

    Returns:
        数据集根目录。
    """
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(
        "nc: 2\nnames: ['a', 'b']\n", encoding="utf-8")
    for idx in range(1, 7):
        _write_image(root / "train" / "images" / f"{idx}.jpg",
                     width=64 + idx, height=64 + idx)
        label = root / "train" / "labels" / f"{idx}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    if oob:
        (root / "train" / "labels" / "1.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n1 1.80 0.5 0.30 0.4\n",
            encoding="utf-8")
    return root


def _snapshot(root):
    """对目录下全部文件做 md5 快照。

    Args:
        root: 目录路径。

    Returns:
        相对路径到 md5 的字典。
    """
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            out[str(path.relative_to(root))] = digest
    return out


def test_clean_lifts_the_fuse(tmp_path):
    """核心断言：清洗解除熔断，总分从封顶 59 摆脱出来。"""
    root = _make_dataset(tmp_path / "ds", oob=True)
    code = main([str(root), "--clean",
                 "--clean-out", str(tmp_path / "out")])
    assert code == 0
    report = (tmp_path / "out_clean_logs"
              / "_clean_report.csv").read_text(encoding="utf-8")
    assert "score,before_fused,true" in report
    assert "score,after_fused,false" in report


def test_source_dataset_untouched(tmp_path):
    """核心承诺：原目录一个字节都不动。"""
    root = _make_dataset(tmp_path / "ds", oob=True)
    before = _snapshot(root)
    main([str(root), "--clean",
          "--clean-out", str(tmp_path / "out")])
    assert _snapshot(root) == before


def test_cleaned_output_is_idempotent(tmp_path):
    """幂等：对清洗结果再清洗，不应再产生任何改动。"""
    root = _make_dataset(tmp_path / "ds", oob=True)
    first = tmp_path / "out1"
    main([str(root), "--clean", "--clean-out", str(first)])
    second = tmp_path / "out2"
    main([str(first), "--clean", "--clean-out", str(second)])
    lines = (tmp_path / "out2_clean_logs"
             / "_clean_actions.csv").read_text(
        encoding="utf-8").strip().splitlines()
    assert len(lines) == 1          # 只有表头


def test_recleaning_keeps_previous_reports(tmp_path):
    """再清洗时不得改写上一次的审计记录。

    产物目录里的报告文件会被当作辅助文件硬链接进新目录，写报告
    时若直接以 "w" 打开，会连着 inode 把上一次的记录截断——
    「原目录一个字节都不动」在第二次清洗时静默失效。
    """
    root = _make_dataset(tmp_path / "ds", oob=True)
    first = tmp_path / "out1"
    main([str(root), "--clean", "--clean-out", str(first)])
    before = _snapshot(first)
    main([str(first), "--clean", "--clean-out", str(tmp_path / "o2")])
    assert _snapshot(first) == before


def test_data_yaml_survives_cleaning(tmp_path):
    """data.yaml 被拷贝，否则复检时分数不可比。"""
    root = _make_dataset(tmp_path / "ds", oob=True)
    out = tmp_path / "out"
    main([str(root), "--clean", "--clean-out", str(out)])
    assert (out / "data.yaml").is_file()


def test_output_is_pure_yolo_dataset(tmp_path):
    """输出目录只有 images/labels/data.yaml，报告写在旁边的
    <名字>_clean_logs/ 目录。"""
    root = _make_dataset(tmp_path / "ds", oob=True)
    (root / "README.md").write_text("x", encoding="utf-8")
    (root / "train" / "labels.cache").write_bytes(b"\x00")
    out = tmp_path / "out"
    main([str(root), "--clean", "--clean-out", str(out)])
    files = set(_snapshot(out))
    assert "data.yaml" in files
    assert all(f == "data.yaml" or f.startswith("train/images/")
               or f.startswith("train/labels/") for f in files)
    logs = tmp_path / "out_clean_logs"
    assert (logs / "_clean_report.csv").is_file()
    assert (logs / "_clean_actions.csv").is_file()


def test_no_clean_flag_writes_nothing(tmp_path):
    """不写 --clean 时行为与现在完全一致，不产生任何文件。"""
    root = _make_dataset(tmp_path / "ds")
    before = sorted(p.name for p in tmp_path.iterdir())
    assert main([str(root)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_clean_on_without_clean_fails(tmp_path):
    """写了 --clean-on 却没写 --clean 时报错，避免误以为清洗了。"""
    root = _make_dataset(tmp_path / "ds")
    assert main([str(root), "--clean-on", "tiny_box"]) == 4


def test_existing_output_dir_refused(tmp_path):
    """输出目录已存在时报错退出，不覆盖既有审计记录。"""
    root = _make_dataset(tmp_path / "ds")
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    assert main([str(root), "--clean",
                 "--clean-out", str(out)]) == 4
    assert (out / "keep.txt").read_text(encoding="utf-8") == "x"


def test_unknown_rule_id_fails(tmp_path):
    """未知规则 id 报错退出。"""
    root = _make_dataset(tmp_path / "ds")
    assert main([str(root), "--clean",
                 "--clean-on", "no_such_rule"]) == 4


def test_conflicting_on_off_fails(tmp_path):
    """同一 id 同时出现在 on 与 off 时报错。"""
    root = _make_dataset(tmp_path / "ds")
    assert main([str(root), "--clean", "--clean-on", "tiny_box",
                 "--clean-off", "tiny_box"]) == 4


def test_list_rules_exits_without_scanning(capsys):
    """--clean-list-rules 打印规则表后直接退出。"""
    assert main(["--clean-list-rules"]) == 0
    out = capsys.readouterr().out
    assert "coord_oob" in out
    assert "unlabeled_image" in out


# ---------- 按场景分组重划分 ----------

_SCENE_ITEM = "跨划分场景泄漏"


def _texture(seed):
    """生成一张信息量充足、彼此画面差异大的灰度纹理图。"""
    noise = np.random.RandomState(seed).randint(
        0, 256, (240, 320)).astype(np.uint8)
    blurred = cv2.GaussianBlur(noise, (0, 0), 8)
    return cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)


def _put(root, split, name, gray):
    """按 images/<划分>/ 布局写一张图和它的标注。"""
    img = root / "images" / split / f"{name}.png"
    lbl = root / "labels" / split / f"{name}.txt"
    img.parent.mkdir(parents=True, exist_ok=True)
    lbl.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(img), cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    lbl.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")


def _jitter(gray, seed):
    """给同一画面加轻微噪声，模拟视频相邻帧。"""
    noise = np.random.RandomState(seed).randint(-3, 4, gray.shape)
    return np.clip(gray.astype(int) + noise, 0, 255).astype(np.uint8)


def _make_video_dataset(root):
    """构造带场景泄漏的数据集，共 20 张图。

    clip1 的 6 帧分散在三个划分（靠文件名识别）；dupA / dupB 画面
    相近但文件名无关，分在 train 与 val（靠像素比对识别）；其余
    12 张互不相同。
    """
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(
        "nc: 1\nnames: ['a']\n", encoding="utf-8")
    clip = _texture(100)
    for idx, split in enumerate(
            ["train", "train", "val", "val", "test", "test"]):
        _put(root, split, f"clip1_frame{idx:04d}", _jitter(clip, idx))
    twin = _texture(200)
    _put(root, "train", "dupA", _jitter(twin, 50))
    _put(root, "val", "dupB", _jitter(twin, 51))
    for idx in range(12):
        split = "train" if idx < 8 else ("val" if idx < 10 else "test")
        _put(root, split, f"solo{idx}", _texture(300 + idx))
    return root


def _scene_check(target, thresholds=None):
    """对目录做质检并取出「跨划分场景泄漏」检查项。"""
    from cli import inspect_target
    report = inspect_target(target, workers=2,
                            thresholds=thresholds)[0]
    dim = next(d for d in report.dimensions if d.dimension == "D")
    return next(c for c in dim.checks if c.item == _SCENE_ITEM)


def _rel_files(root):
    """目录下全部文件的相对路径集合。"""
    return {p.relative_to(root).as_posix()
            for p in root.rglob("*") if p.is_file()}


def _split_of(root, stem):
    """某张图在产物里所在的划分目录名。"""
    hits = list((root / "images").rglob(f"{stem}.png"))
    assert len(hits) == 1, stem
    return hits[0].parent.name


def test_scene_leak_detected_before_clean(tmp_path):
    """清洗前能看见场景泄漏：8/20 张图命中，判严重。"""
    check = _scene_check(_make_video_dataset(tmp_path / "ds"))
    assert check.level == "fatal"
    assert "8/20" in check.detail
    assert "已跳过" not in check.detail


def test_resplit_removes_scene_leak(tmp_path):
    """启用重划分后泄漏归零，同场景的图进同一划分，图像不丢。"""
    root = _make_video_dataset(tmp_path / "ds")
    out = tmp_path / "out"
    code = main([str(root), "--clean", "--clean-on", "scene_resplit",
                 "--clean-out", str(out)])
    assert code == 0
    assert _scene_check(out).level == "pass"
    assert len({_split_of(out, f"clip1_frame{i:04d}")
                for i in range(6)}) == 1
    assert _split_of(out, "dupA") == _split_of(out, "dupB")
    assert len(list((out / "images").rglob("*.png"))) == 20
    assert len(list((out / "labels").rglob("*.txt"))) == 20
    report = (tmp_path / "out_clean_logs"
              / "_clean_report.csv").read_text(encoding="utf-8")
    assert "by_rule,scene_resplit.moved_files," in report
    actions = (tmp_path / "out_clean_logs"
               / "_clean_actions.csv").read_text(encoding="utf-8")
    assert "scene_resplit,move,images/" in actions


def test_resplit_is_reproducible(tmp_path):
    """同一输入清洗两次，产物的文件布局完全相同。"""
    root = _make_video_dataset(tmp_path / "ds")
    for name in ("out1", "out2"):
        assert main([str(root), "--clean", "--clean-on",
                     "scene_resplit", "--clean-out",
                     str(tmp_path / name)]) == 0
    assert _rel_files(tmp_path / "out1") == _rel_files(tmp_path / "out2")


def test_resplit_leaves_source_untouched(tmp_path):
    """重划分同样不动原目录一个字节。"""
    root = _make_video_dataset(tmp_path / "ds")
    before = _snapshot(root)
    main([str(root), "--clean", "--clean-on", "scene_resplit",
          "--clean-out", str(tmp_path / "out")])
    assert _snapshot(root) == before


def test_default_clean_layout_unchanged(tmp_path):
    """不启用重划分时，产物的文件布局与源数据集一致。"""
    root = _make_video_dataset(tmp_path / "ds")
    out = tmp_path / "out"
    assert main([str(root), "--clean", "--clean-out", str(out)]) == 0
    assert _rel_files(out) == _rel_files(root)


def test_custom_scene_regex_applies_to_check_and_clean(tmp_path):
    """自定义来源正则同时作用于质检与重划分。"""
    root = tmp_path / "ds"
    root.mkdir()
    (root / "data.yaml").write_text(
        "nc: 1\nnames: ['a']\n", encoding="utf-8")
    _put(root, "train", "clipA-1", _texture(1))
    _put(root, "val", "clipA-2", _texture(2))
    for idx in range(6):
        _put(root, "train", f"solo{idx}", _texture(10 + idx))
    regex = {"scene_source_regex": r"-\d+$"}
    assert _scene_check(root).level == "pass"
    assert _scene_check(root, regex).level != "pass"

    out = tmp_path / "out"
    assert main([str(root), "--clean", "--clean-on", "scene_resplit",
                 r"--scene-regex=-\d+$",
                 "--clean-out", str(out)]) == 0
    assert _split_of(out, "clipA-1") == _split_of(out, "clipA-2")
    assert _scene_check(out, regex).level == "pass"


def test_invalid_scene_regex_exits_2(tmp_path):
    """非法正则以退出码 2 结束，不扫描也不抛异常。"""
    root = _make_video_dataset(tmp_path / "ds")
    assert main([str(root), "--scene-regex", "(["]) == 2


def test_image_without_label_file_survives_clean(tmp_path):
    """有图无标注文件：清洗不应失败，该图作为负样本保留。"""
    root = _make_dataset(tmp_path / "ds")
    (root / "train" / "labels" / "3.txt").unlink()
    out = tmp_path / "out"
    code = main([str(root), "--clean", "--clean-out", str(out)])
    assert code == 0
    assert (out / "train" / "images" / "3.jpg").is_file()
    assert not (out / "train" / "labels" / "3.txt").exists()
    assert (out / "train" / "labels" / "2.txt").is_file()


def test_image_without_label_file_survives_resplit(tmp_path):
    """有图无标注文件：重划分时图照常搬运，不凭空生成标注。"""
    root = _make_video_dataset(tmp_path / "ds")
    removed = root / "labels" / "train" / "solo0.txt"
    removed.unlink()
    out = tmp_path / "out"
    code = main([str(root), "--clean", "--clean-on", "scene_resplit",
                 "--clean-out", str(out)])
    assert code == 0
    files = _rel_files(out)
    assert sum(removed.stem in f and f.endswith(".png")
               for f in files) == 1
    assert not any(removed.stem in f and f.endswith(".txt")
                   for f in files)
