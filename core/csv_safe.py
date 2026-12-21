# -*- coding: utf-8 -*-
"""CSV 单元格转义：防止表格软件把数据当成公式执行。

使用方法：
    from core.csv_safe import escape_cell, unescape_cell
    writer.writerow([escape_cell(v) for v in row])
    original = unescape_cell(cell)

设计说明：标注原文、文件名都来自数据集，可能以 = + - @ 开头；
Excel / WPS 打开 CSV 时会把这类单元格当公式求值。写出前加一个
单引号前缀即可让它按纯文本显示。本身以单引号开头的内容也加前缀，
保证 unescape_cell 能无歧义地还原。纯数字（如 -3.5）不是公式，
不加前缀，免得把审计里的负数改得面目全非。
"""
from typing import Any

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_QUOTE = "'"


def escape_cell(value: Any) -> Any:
    """转义一个即将写入 CSV 的单元格。

    Args:
        value: 单元格内容；非字符串原样返回。

    Returns:
        以公式触发字符或单引号开头的字符串加单引号前缀；非字符串、
        纯数字与其余内容原样返回。
    """
    if not isinstance(value, str) or not value.startswith(
            _FORMULA_PREFIXES + (_QUOTE,)):
        return value
    try:
        float(value)
    except ValueError:
        return _QUOTE + value
    return value


def unescape_cell(value: str) -> str:
    """还原 escape_cell 转义过的单元格。

    Args:
        value: 从 CSV 读出的字符串。

    Returns:
        去掉转义前缀后的原始内容；未转义的内容原样返回。
    """
    if value.startswith(_QUOTE):
        return value[1:]
    return value
