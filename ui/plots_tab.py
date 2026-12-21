# -*- coding: utf-8 -*-
"""页④ 特征空间：E/F 维度判定依据的 PCA 散点图（PySide6 + matplotlib）。

使用方法：
    from ui.plots_tab import PlotsTab
    tab = PlotsTab()
    some_layout.addWidget(tab.content)
    tab.update_report(scan_result)

设计说明：语义类判定不能只给一个分数，必须让人看到「它凭什么这么
判」——E 图按类别给 box_emb 散点着色，一个类别裂成两团即为「类内
语义分裂」的直观证据；F 图按域簇给 img_emb 散点着色并用形状区分
train/val/test，若某簇几乎全是同一形状即为「域跨划分不一致」的
直观证据。特征经 PCA 降到 2 维展示，不引入 t-SNE/UMAP 依赖。
每张图上方给出「当前级别」（差/一般/良好/优秀），判读标准放在悬浮
提示里，分级逻辑见 core.metrics.feature_grade。
"""
import logging
from typing import Tuple

import matplotlib
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6 import QtWidgets
from sklearn.decomposition import PCA

from config.defaults import DEFAULT_THRESHOLDS
from core.metrics.feature_grade import (
    LEVEL_BAD,
    LEVEL_EXCELLENT,
    LEVEL_FAIR,
    LEVEL_GOOD,
    LEVEL_NA,
    FeatureGrade,
    grade_class_separation,
    grade_split_mixing,
)
from core.scanner import ScanResult

logger = logging.getLogger(__name__)

# 图表标题含中文，默认字体 DejaVu Sans 不带中文字形会渲染成方块；
# 找不到该字体时 matplotlib 静默回退到默认字体，不影响画图本身。
matplotlib.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

_SPLIT_MARKERS = {"train": "o", "val": "^", "test": "s"}

_LEVEL_COLORS = {
    LEVEL_EXCELLENT: "#2e7d32",
    LEVEL_GOOD: "#1565c0",
    LEVEL_FAIR: "#ef6c00",
    LEVEL_BAD: "#c62828",
    LEVEL_NA: "#757575",
}

_T = DEFAULT_THRESHOLDS
_E_TOOLTIP = (
    "判读标准（E 类别语义分布）\n"
    "指标：以类别为簇的轮廓系数（余弦距离），越高越好\n"
    f"  优秀 ≥ {_T['plot_e_sil_excellent']:.2f}："
    "每个类别自成一团，团与团之间清晰分离\n"
    f"  良好 ≥ {_T['plot_e_sil_good']:.2f}："
    "类别大体成团，边界有少量交叠\n"
    f"  一般 ≥ {_T['plot_e_sil_fair']:.2f}："
    "类别之间明显交叠，需检查标注标准是否一致\n"
    f"  差   < {_T['plot_e_sil_fair']:.2f}："
    "多个类别混成一团（跨类混淆），或同一类别裂成多团（类内语义分裂）\n"
    "不适用：只有一个类别，或有效样本不足 10 个"
)
_F_TOOLTIP = (
    "判读标准（F 场景域分布）\n"
    "指标：以划分（train/val/test）为簇的轮廓系数，越低越好\n"
    f"  优秀 ≤ {_T['plot_f_sil_excellent']:.2f}："
    "每个颜色簇里 ○△□ 三种形状充分混杂，各划分覆盖相同场景\n"
    f"  良好 ≤ {_T['plot_f_sil_good']:.2f}："
    "各划分基本覆盖相同场景，个别簇形状偏单一\n"
    f"  一般 ≤ {_T['plot_f_sil_fair']:.2f}："
    "部分场景只出现在个别划分，验证结果代表性下降\n"
    f"  差   > {_T['plot_f_sil_fair']:.2f}："
    "某一划分单独成团（域偏移），验证/测试结果不可信\n"
    "不适用：只有一个划分，或有效样本不足 10 个"
)


def _pca_2d(emb: np.ndarray) -> np.ndarray:
    """把特征矩阵降到 2 维，用于散点图展示。

    Args:
        emb: 形状 (n, d) 的特征矩阵。

    Returns:
        形状 (n, 2) 的二维坐标；n 小于 2 时返回全零坐标（不足以
        做 PCA，避免抛异常打断界面刷新）。
    """
    if len(emb) < 2:
        return np.zeros((len(emb), 2))
    n_components = min(2, emb.shape[1])
    return PCA(n_components=n_components,
              random_state=0).fit_transform(emb)


class PlotsTab:
    """特征空间可视化页。"""

    def __init__(self) -> None:
        """构造特征空间页，初始为两张空图。"""
        self._e_figure = Figure(figsize=(5, 4))
        self._e_canvas = FigureCanvasQTAgg(self._e_figure)
        self._f_figure = Figure(figsize=(5, 4))
        self._f_canvas = FigureCanvasQTAgg(self._f_figure)
        self._e_grade_label = QtWidgets.QLabel()
        self._f_grade_label = QtWidgets.QLabel()
        self.content = self._build()
        self._set_grade(self._e_grade_label,
                        FeatureGrade(LEVEL_NA, None, "尚未扫描"))
        self._set_grade(self._f_grade_label,
                        FeatureGrade(LEVEL_NA, None, "尚未扫描"))

    def _build(self) -> QtWidgets.QWidget:
        """搭建左右两张图的布局。

        Returns:
            装进 QTabWidget 的根控件。
        """
        root = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(root)
        e_group = QtWidgets.QGroupBox("E 类别语义分布（box_emb）")
        e_group.setToolTip(_E_TOOLTIP)
        self._e_grade_label.setToolTip(_E_TOOLTIP)
        e_layout = QtWidgets.QVBoxLayout(e_group)
        e_layout.addWidget(self._e_grade_label)
        e_layout.addWidget(self._e_canvas)
        f_group = QtWidgets.QGroupBox("F 场景域分布（img_emb）")
        f_group.setToolTip(_F_TOOLTIP)
        self._f_grade_label.setToolTip(_F_TOOLTIP)
        f_layout = QtWidgets.QVBoxLayout(f_group)
        f_layout.addWidget(self._f_grade_label)
        f_layout.addWidget(self._f_canvas)
        layout.addWidget(e_group)
        layout.addWidget(f_group)
        return root

    @staticmethod
    def _set_grade(label: QtWidgets.QLabel, grade: FeatureGrade
                   ) -> None:
        """把分级结论写到标签上并按级别着色。"""
        label.setText(f"当前级别：{grade.level}（{grade.detail}）")
        label.setStyleSheet(
            f"color: {_LEVEL_COLORS[grade.level]}; font-weight: bold;")

    def grade_texts(self) -> Tuple[str, str]:
        """返回 (E, F) 两张图当前级别标签的文本，供测试断言。"""
        return (self._e_grade_label.text(),
                self._f_grade_label.text())

    def grade_tooltips(self) -> Tuple[str, str]:
        """返回 (E, F) 两张图判读标准的悬浮提示文本，供测试断言。"""
        return (self._e_grade_label.toolTip(),
                self._f_grade_label.toolTip())

    def _draw_e_plot(self, result: ScanResult) -> None:
        """按类别着色绘制 box_emb 的 PCA 散点图，并给出分级。"""
        self._e_figure.clear()
        axis = self._e_figure.add_subplot(111)
        if result.box_emb is None:
            axis.set_title("未提取语义特征")
            self._set_grade(self._e_grade_label,
                            FeatureGrade(LEVEL_NA, None, "未提取语义特征"))
            self._e_canvas.draw()
            return
        boxes = result.boxes_df
        valid = boxes[boxes["emb_idx"] >= 0]
        self._set_grade(self._e_grade_label, grade_class_separation(
            result.box_emb[valid["emb_idx"].to_numpy()],
            valid["cls"].to_numpy()))
        coords = _pca_2d(result.box_emb)
        for cls_id, group in valid.groupby("cls"):
            idx = group["emb_idx"].to_numpy()
            axis.scatter(coords[idx, 0], coords[idx, 1],
                        label=f"类别 {cls_id}", s=12)
        axis.legend(fontsize=8)
        axis.set_title("box_emb PCA 散点（按类别着色）")
        self._e_canvas.draw()

    def _draw_f_plot(self, result: ScanResult) -> None:
        """按域簇着色、按划分区分形状绘制 img_emb 的 PCA 散点图，
        并给出分级。"""
        self._f_figure.clear()
        axis = self._f_figure.add_subplot(111)
        if result.img_emb is None:
            axis.set_title("未提取语义特征")
            self._set_grade(self._f_grade_label,
                            FeatureGrade(LEVEL_NA, None, "未提取语义特征"))
            self._f_canvas.draw()
            return
        from sklearn.cluster import KMeans

        images = result.images_df
        valid = images[images["emb_idx"] >= 0]
        if valid.empty:
            axis.set_title("无有效整图特征")
            self._set_grade(self._f_grade_label,
                            FeatureGrade(LEVEL_NA, None, "无有效整图特征"))
            self._f_canvas.draw()
            return
        emb = result.img_emb[valid["emb_idx"].to_numpy()]
        self._set_grade(self._f_grade_label, grade_split_mixing(
            emb, valid["split"].to_numpy()))
        k = max(1, min(8, len(emb)))
        labels = (KMeans(n_clusters=k, n_init=10,
                         random_state=0).fit_predict(emb)
                 if k > 1 else np.zeros(len(emb), dtype=int))
        coords = _pca_2d(emb)
        for split, marker in _SPLIT_MARKERS.items():
            mask = (valid["split"] == split).to_numpy()
            if not mask.any():
                continue
            axis.scatter(coords[mask, 0], coords[mask, 1],
                        c=labels[mask], marker=marker,
                        label=split, s=12, cmap="tab10")
        axis.legend(fontsize=8)
        axis.set_title("img_emb PCA 散点（颜色=域簇，形状=划分）")
        self._f_canvas.draw()

    def update_report(self, result: ScanResult) -> None:
        """按最新扫描结果刷新两张特征空间图。

        Args:
            result: 扫描结果，img_emb/box_emb 为 None 时对应图只
                展示提示文案，不抛异常。
        """
        self._draw_e_plot(result)
        self._draw_f_plot(result)
