# -*- coding: utf-8 -*-
"""encoding 清洗规则测试：BOM 剥除与非 UTF-8 转码。"""
from core.cleaning.plan import decode_label_bytes, rule_encoding


def test_decode_plain_utf8():
    """普通 UTF-8 内容原样解出。"""
    assert decode_label_bytes(b"0 0.5 0.5 0.2 0.2\n") == \
        "0 0.5 0.5 0.2 0.2\n"


def test_decode_strips_bom():
    """UTF-8 BOM 被剥除。"""
    raw = b"\xef\xbb\xbf0 0.5 0.5 0.2 0.2\n"
    assert decode_label_bytes(raw) == "0 0.5 0.5 0.2 0.2\n"


def test_decode_gbk_fallback():
    """非 UTF-8 时回退 GBK 解码。"""
    raw = "# 备注\n0 0.5 0.5 0.2 0.2\n".encode("gbk")
    got = decode_label_bytes(raw)
    assert got is not None
    assert "备注" in got


def test_decode_latin1_last_resort():
    """GBK 也失败时回退 Latin-1，该编码对任意字节都不抛异常。"""
    assert decode_label_bytes(b"\xff\xfe 0.5\n") is not None


def test_rule_encoding_reports_bom_file(tmp_path):
    """含 BOM 的标注文件被列入需重写清单，且 BOM 已剥除。"""
    path = tmp_path / "a.txt"
    path.write_bytes(b"\xef\xbb\xbf0 0.5 0.5 0.2 0.2\n")
    got = rule_encoding([path])
    assert path in got
    assert got[path] == "0 0.5 0.5 0.2 0.2\n"


def test_rule_encoding_skips_clean_file(tmp_path):
    """已是干净 UTF-8 的文件不进清单，避免无谓重写。"""
    path = tmp_path / "b.txt"
    path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    assert rule_encoding([path]) == {}


def test_rule_encoding_handles_gbk_file(tmp_path):
    """GBK 文件被转码为 UTF-8 文本。"""
    path = tmp_path / "c.txt"
    path.write_bytes("# 中文\n0 0.5 0.5 0.2 0.2\n".encode("gbk"))
    got = rule_encoding([path])
    assert path in got
    assert "中文" in got[path]


def test_rule_encoding_missing_file_is_skipped(tmp_path):
    """路径不存在时跳过且不抛异常。"""
    assert rule_encoding([tmp_path / "nope.txt"]) == {}


def test_rule_encoding_empty_input():
    """空输入返回空字典。"""
    assert rule_encoding([]) == {}
