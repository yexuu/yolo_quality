# -*- coding: utf-8 -*-
"""YOLO 数据集质量检测工具 · 图形界面入口。

使用方法：
    python3 main.py

命令行用法见 cli.py。图形界面覆盖「选目录 → 看质检结论 → 定位坏样本
→ 清洗 → 看前后分数」全链路。

依赖：PySide6（见 requirements.txt），缺失时提示
    pip install -r requirements.txt
"""
import logging
import sys


def main() -> int:
    """启动图形界面。

    Returns:
        退出码：0 正常退出，2 缺少 PySide6 依赖。
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        from PySide6 import QtWidgets
        from ui.app import MainWindow
    except ModuleNotFoundError as exc:
        if exc.name is None or not exc.name.startswith("PySide6"):
            raise
        logging.error("无法加载图形界面：%s；请先执行 "
                      "pip install -r requirements.txt", exc)
        return 2
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
