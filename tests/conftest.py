# -*- coding: utf-8 -*-
"""pytest 共享 fixture：PySide6 无头测试环境。

本项目 GUI 用 PySide6 实现，构造任意控件前必须先有一个存活的
QApplication 实例（Qt 要求进程内最多一个）。设置
QT_QPA_PLATFORM=offscreen 后可以在没有真实 DISPLAY 的机器上正常
创建、操作控件，不需要 Xvfb。

环境变量必须在导入 PySide6 之前设置，否则平台插件已经按默认值
初始化，再设置无效。
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtWidgets


@pytest.fixture(scope="session")
def qapp() -> QtWidgets.QApplication:
    """提供进程内唯一的 QApplication 实例。

    Returns:
        QApplication 单例；若已存在则直接复用，不重复创建（Qt 不
        允许同进程内存在两个实例）。
    """
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app
