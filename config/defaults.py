# -*- coding: utf-8 -*-
"""默认阈值、维度权重与参数校验规则。

使用方法：
    from config.defaults import DIMENSION_WEIGHTS, normalize_weights
    weights = normalize_weights(["A", "B", "C", "D", "I"])
"""
from typing import Any, Dict, List, Tuple

# ========== 维度权重（和为 1.00，不可随意改动） ==========
DIMENSION_WEIGHTS: Dict[str, float] = {
    "A": 0.10,   # 图像层质量
    "B": 0.28,   # 标注合法性
    "C": 0.18,   # 标注几何合理性
    "D": 0.18,   # 分布与划分
    "E": 0.12,   # 标注语义一致性（计划 3 实现）
    "F": 0.08,   # 场景与域适配性（计划 3 实现）
    "I": 0.06,   # EXIF 方向标记
}

# ========== 维度说明（供界面展示，CLI 与 GUI 共用） ==========
# implemented=False 的维度依赖 CLIP 特征提取，由计划 3 实现，
# 界面上只展示、不可勾选。
DIMENSION_INFO: Dict[str, Dict[str, Any]] = {
    "A": {"name": "图像层质量", "implemented": True,
          "desc": "损坏图、过暗过亮、模糊、低信息熵、近重复、"
                  "分辨率异常"},
    "B": {"name": "标注合法性", "implemented": True,
          "desc": "坐标越界、类别号越界等标注硬错误"},
    "C": {"name": "标注几何合理性", "implemented": True,
          "desc": "框过小、宽高比异常、重复框、密集框、"
                  "多边形自相交"},
    "D": {"name": "分布与划分", "implemented": True,
          "desc": "类别分布不均衡、划分间分布差异、跨划分图像泄漏"},
    "E": {"name": "标注语义一致性", "implemented": True,
          "desc": "类内语义分裂、跨类语义混淆、类内离群标注、"
                  "同类尺寸双峰、单图内同类尺寸离群"},
    "F": {"name": "场景与域适配性", "implemented": True,
          "desc": "场景域聚类、域覆盖单一、域簇失衡、"
                  "域簇跨划分一致性、参考集域差异"},
    "I": {"name": "EXIF 方向标记", "implemented": True,
          "desc": "EXIF 方向标记导致解码尺寸随读取方式变化"},
}

# 维度固定展示/执行顺序，界面与判定流程共用，保证列表与结果列顺序
# 一致。
DIMENSION_ORDER: Tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "I")

# ========== 分级得分 ==========
LEVEL_SCORES: Dict[str, float] = {
    "pass": 1.0,
    "warn": 0.6,
    "fatal": 0.0,
}

# ========== 熔断封顶分 ==========
FUSE_CAP: int = 59

# ========== 触发「严重」所需的最小绝对命中数 ==========
# 占比型检查升级为「严重」需同时满足占比超阈值与命中数达到本值。
# 只看占比会让小数据集过度敏感：10 张图里 2 张重复即达 20%，按 5%
# 的严重阈值会直接熔断封顶 59 分，与实际风险不相称。
FATAL_MIN_COUNT: int = 4

# ========== CLIP 特征提取架构常量（不对用户开放配置） ==========
CLIP_MODEL_NAME: str = "ViT-B-32"
CLIP_EMBED_DIM: int = 512
CLIP_BATCH_SIZE_GPU: int = 256
CLIP_BATCH_SIZE_CPU: int = 32
CLIP_MIN_BOX_EDGE_PX: int = 8
CLIP_BOX_CONTEXT_EXPAND: float = 0.10

# ========== 像素采样（场景分组的像素比对依据，不开放配置） ==========
# 所有图必须用同一批点位才能逐点比对，改动任一项都会让旧缓存里的
# 采样与新扫描结果不可比。
PIXEL_SAMPLE_SIZE: int = 64      # 取点前先把灰度图缩放到的边长
PIXEL_SAMPLE_COUNT: int = 256    # 采样点个数
PIXEL_SAMPLE_SEED: int = 0       # 选取点位的随机种子

# ========== 按场景重划分（不开放配置） ==========
RESPLIT_RATIOS: Tuple[float, float, float] = (0.8, 0.1, 0.1)
RESPLIT_SEED: int = 0            # 固定种子，同一输入每次划分相同

# ========== 分级色彩阈值 ==========
GRADE_PASS: int = 80
GRADE_WARN: int = 60

# ========== 支持的图片扩展名 ==========
SUPPORT_IMG_EXTS: Tuple[str, ...] = (
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff",
)

# 类别号上限。标注里的类别号、data.yaml 的 nc 超过它一律视为错误：
# 类别数会被用来分配直方图与类别名列表，来源不可信的数据集可以
# 用一个巨大的类别号把内存占满。
MAX_CLASS_ID: int = 100000

# ========== 划分目录名归一化映射 ==========
SPLIT_ALIASES: Dict[str, str] = {
    "train": "train",
    "val": "val",
    "valid": "val",
    "test": "test",
    "testing": "test",
}

# ========== 清洗产物文件名 ==========
CLEAN_REPORT_NAME: str = "_clean_report.csv"
CLEAN_ACTIONS_NAME: str = "_clean_actions.csv"

# 落盘先写 .partial 目录，全部成功后再改名。
# 中途失败留下的半成品数据集比没有更危险——用户可能拿它去训练
# 而不自知。
PARTIAL_SUFFIX: str = ".partial"

# ========== 默认阈值 ==========
DEFAULT_THRESHOLDS: Dict[str, Any] = {
    # A 图像层
    "dark_mean_thresh": 40,
    "bright_mean_thresh": 215,
    # 100.0 曾误判大面积纯色/低纹理背景下的清晰小目标（如工业质检
    # 场景常见的浅景深留白构图）——这类图 lap_var 实测常落在
    # 20～35，而真实虚焦模糊同场景实测低于 10，两者有数量级差距，
    # 故下调阈值以消除该类误报，同时仍能识别真实模糊。
    "blur_lap_var_thresh": 15.0,
    "low_entropy_thresh": 4.0,
    "phash_hamming_thresh": 5,
    "resolution_deviation_ratio": 4.0,
    "near_dup_max_images": 200000,
    # 某一分辨率若被至少这么多张图共用，视为数据集里存在的另一种
    # 合法分辨率（如混合了两种相机/来源），不再按偏离全局中位数
    # 判定异常，避免整簇合法图片被误报。
    "resolution_cluster_min_count": 5,
    # E/F 语义与场景域
    "clip_sample_per_class": 2000,
    "e_silhouette_thresh": 0.5,
    "e_cluster_cos_dist_thresh": 0.35,
    "e_cross_class_cos_sim_thresh": 0.90,
    "e_outlier_sigma": 3.0,
    "e_outlier_ratio_warn": 0.01,
    "e_size_bimodal_ratio_thresh": 20.0,
    "e_size_bimodal_ratio_warn": 0.05,
    "f_domain_k": 8,
    "f_domain_dominant_ratio_warn": 0.80,
    "f_domain_imbalance_ratio_warn": 20.0,
    "f_reference_dist_warn": 0.30,
    # 特征空间页散点图分级（轮廓系数，余弦距离）。初值按 CLIP
    # ViT-B-32 特征经验给出，未经真实数据集校准，上线前请用自有
    # 数据集核对：E 以类别为簇，越高越好；F 以划分为簇，越低越好。
    "plot_e_sil_excellent": 0.30,
    "plot_e_sil_good": 0.15,
    "plot_e_sil_fair": 0.05,
    "plot_f_sil_excellent": 0.02,
    "plot_f_sil_good": 0.05,
    "plot_f_sil_fair": 0.10,
    # C 标注几何
    "anno_min_pixel": 50,
    "wh_ratio_thresh": 15.0,
    "dup_box_iou_thresh": 0.95,
    "edge_touch_pixel": 2,
    "dense_box_per_image": 100,
    # D 分布
    "class_imbalance_ratio": 50.0,
    "js_warn_thresh": 0.1,
    "js_fatal_thresh": 0.3,
    # 场景分组（跨划分场景泄漏检查与按场景重划分共用）
    # pHash 初筛的汉明距离上限。后面还有像素比对确认，故比近似重复
    # 的 phash_hamming_thresh 放得更宽。
    "scene_hamming_thresh": 12,
    # 像素比对：单个采样点的灰度差容差，与容差内点数占比下限。
    # 三个值用 bxt_all_marks / bxt_beilungang 校准：汉明距离 ≤12 的
    # 候选对约半数以上能通过像素确认，13～16 只剩一成多；占比在
    # 0.6～0.8 的图对抽看绝大多数是同一场景，低于 0.5 的全是不同
    # 场景；占比阈值降到 0.55 时开始出现链式合并（最大组翻倍），
    # 故取 0.65 并留出余量。
    "pixel_diff_tol": 16,
    "pixel_match_ratio": 0.65,
    # 识别视频帧号后缀的正则，空串表示用内置规则（见 core/scenes.py）
    "scene_source_regex": "",
    # 通用
    "max_total_boxes": 5000000,
    "thread_reserve_ratio": 0.2,
}

# ========== 参数校验规则 ==========
CONFIG_RULES: Dict[str, Dict[str, Any]] = {
    "dark_mean_thresh": {"type": int, "min": 1, "max": 128},
    "bright_mean_thresh": {"type": int, "min": 128, "max": 254},
    "blur_lap_var_thresh": {"type": float, "min": 1.0, "max": 5000.0},
    "low_entropy_thresh": {"type": float, "min": 0.0, "max": 8.0},
    "phash_hamming_thresh": {"type": int, "min": 0, "max": 32},
    "resolution_deviation_ratio": {"type": float, "min": 1.5,
                                   "max": 50.0},
    "near_dup_max_images": {"type": int, "min": 1000,
                            "max": 10000000},
    "resolution_cluster_min_count": {"type": int, "min": 1,
                                     "max": 10000},
    "clip_sample_per_class": {"type": int, "min": 100, "max": 100000},
    "e_silhouette_thresh": {"type": float, "min": 0.0, "max": 1.0},
    "e_cluster_cos_dist_thresh": {"type": float, "min": 0.0,
                                  "max": 2.0},
    "e_cross_class_cos_sim_thresh": {"type": float, "min": 0.0,
                                     "max": 1.0},
    "e_outlier_sigma": {"type": float, "min": 1.0, "max": 10.0},
    "e_outlier_ratio_warn": {"type": float, "min": 0.0, "max": 1.0},
    "e_size_bimodal_ratio_thresh": {"type": float, "min": 2.0,
                                    "max": 1000.0},
    "e_size_bimodal_ratio_warn": {"type": float, "min": 0.0,
                                  "max": 1.0},
    "f_domain_k": {"type": int, "min": 2, "max": 50},
    "f_domain_dominant_ratio_warn": {"type": float, "min": 0.0,
                                     "max": 1.0},
    "f_domain_imbalance_ratio_warn": {"type": float, "min": 1.0,
                                      "max": 1000.0},
    "f_reference_dist_warn": {"type": float, "min": 0.0, "max": 1.0},
    "plot_e_sil_excellent": {"type": float, "min": -1.0, "max": 1.0},
    "plot_e_sil_good": {"type": float, "min": -1.0, "max": 1.0},
    "plot_e_sil_fair": {"type": float, "min": -1.0, "max": 1.0},
    "plot_f_sil_excellent": {"type": float, "min": -1.0, "max": 1.0},
    "plot_f_sil_good": {"type": float, "min": -1.0, "max": 1.0},
    "plot_f_sil_fair": {"type": float, "min": -1.0, "max": 1.0},
    "anno_min_pixel": {"type": int, "min": 1, "max": 2000},
    "wh_ratio_thresh": {"type": float, "min": 1.0, "max": 100.0},
    "dup_box_iou_thresh": {"type": float, "min": 0.5, "max": 0.999},
    "edge_touch_pixel": {"type": int, "min": 0, "max": 50},
    "dense_box_per_image": {"type": int, "min": 10, "max": 10000},
    "class_imbalance_ratio": {"type": float, "min": 2.0,
                              "max": 10000.0},
    "js_warn_thresh": {"type": float, "min": 0.01, "max": 0.99},
    "js_fatal_thresh": {"type": float, "min": 0.01, "max": 0.99},
    "scene_hamming_thresh": {"type": int, "min": 0, "max": 32},
    "pixel_diff_tol": {"type": int, "min": 0, "max": 255},
    "pixel_match_ratio": {"type": float, "min": 0.0, "max": 1.0},
    "scene_source_regex": {"type": str},
    "max_total_boxes": {"type": int, "min": 10000,
                        "max": 100000000},
    "thread_reserve_ratio": {"type": float, "min": 0.0, "max": 0.9},
}


def normalize_weights(enabled: List[str]) -> Dict[str, float]:
    """按启用的维度重新归一化权重，使其和为 1.00。

    Args:
        enabled: 启用的维度编号列表，如 ["A", "B", "C", "D", "I"]。

    Returns:
        归一化后的权重字典，键为维度编号，值之和为 1.00。

    Raises:
        ValueError: 启用列表为空，或含有未知的维度编号。
    """
    if not enabled:
        raise ValueError("启用维度列表不能为空")
    unknown = [d for d in enabled if d not in DIMENSION_WEIGHTS]
    if unknown:
        raise ValueError(f"未知的维度编号：{unknown}")
    subtotal = sum(DIMENSION_WEIGHTS[d] for d in enabled)
    if subtotal <= 0:
        raise ValueError("启用维度的权重和为 0，无法归一化")
    return {d: DIMENSION_WEIGHTS[d] / subtotal for d in enabled}


def check_param_valid(name: str, value: Any) -> bool:
    """校验单个阈值参数的类型与取值区间。

    Args:
        name: 参数名，须存在于 CONFIG_RULES 中。
        value: 待校验的取值。

    Returns:
        合法返回 True，否则返回 False。未知参数名返回 False。
    """
    rule = CONFIG_RULES.get(name)
    if rule is None:
        return False
    # bool 是 int 的子类，需显式排除，避免 True 被当成合法整数
    if isinstance(value, bool):
        return False
    expected = rule["type"]
    if expected is float:
        if not isinstance(value, (int, float)):
            return False
        value = float(value)
    elif not isinstance(value, expected):
        return False
    if "min" in rule and value < rule["min"]:
        return False
    if "max" in rule and value > rule["max"]:
        return False
    return True
