# -*- coding: utf-8 -*-
"""无头 Qt 测试环境自检：qapp fixture 能正常创建控件与截图。

运行方式：
    python3 -m pytest tests/test_qt_env.py -v
"""
from PySide6 import QtWidgets


def test_qapp_fixture_builds_widget(
        qapp: QtWidgets.QApplication) -> None:
    """qapp fixture 提供的 QApplication 能正常构造控件并截图。"""
    label = QtWidgets.QLabel("hello")
    label.resize(100, 50)
    pixmap = label.grab()
    assert pixmap.isNull() is False
