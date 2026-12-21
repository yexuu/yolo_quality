# -*- coding: utf-8 -*-
"""清洗规则注册表与命令行开关解析。

使用方法：
    from core.cleaning.rules import resolve_enabled_rules
    enabled = resolve_enabled_rules(on=["tiny_box"], off=["exact_dup"])

设计说明：规则表是纯常量，不含任何判定逻辑。判定在 plan.py 中按
rule_id 分发。这样 `--clean-list-rules` 不需要加载 pandas 与扫描
结果，也让「有哪些规则」与「规则怎么做」两件事互不牵连。
"""
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

LEVEL_L0 = "L0"          # 只改所在划分目录，文件内容不变
LEVEL_L1 = "L1"          # 改标注行内容
LEVEL_L2 = "L2"          # 删标注行
LEVEL_L3 = "L3"          # 整个文件不拷贝
LEVEL_L1_L2 = "L1/L2"    # 视损伤程度二选一


@dataclass(frozen=True)
class CleanRule:
    """一条清洗规则的静态定义。

    Attributes:
        rule_id: CLI 使用的英文 id，如 "coord_oob"。
        name: 中文名，与质检检查项名称对齐。
        default_on: 是否默认启用。
        level: 破坏性等级，取 LEVEL_* 之一。
        needs_reread: 是否需要回读原文件。非 UTF-8 文件的行不会
            出现在 boxes_df 中，这类规则无法从表驱动。
    """

    rule_id: str
    name: str
    default_on: bool
    level: str
    needs_reread: bool = False


CLEAN_RULES: Tuple[CleanRule, ...] = (
    CleanRule("coord_oob", "归一化坐标越界", True, LEVEL_L1_L2),
    CleanRule("class_oob", "类别号越界", True, LEVEL_L2),
    CleanRule("bad_format", "txt 格式错误", True, LEVEL_L2),
    CleanRule("zero_wh", "零面积或负宽高框", True, LEVEL_L2),
    CleanRule("poly_broken", "多边形破损", True, LEVEL_L2),
    CleanRule("dup_box", "同类重复框与包含框", True, LEVEL_L2),
    CleanRule("orphan_label", "有标注无图片", True, LEVEL_L3),
    CleanRule("encoding", "文件编码异常", True, LEVEL_L1,
              needs_reread=True),
    CleanRule("exact_dup", "精确重复", True, LEVEL_L3),
    CleanRule("split_leak", "跨划分图像泄漏", True, LEVEL_L3),
    CleanRule("near_dup", "近似重复", False, LEVEL_L3),
    CleanRule("unlabeled_image", "未标注图", False, LEVEL_L3),
    CleanRule("tiny_box", "极小目标", False, LEVEL_L2),
    CleanRule("blur", "模糊", False, LEVEL_L3),
    CleanRule("dark", "过暗", False, LEVEL_L3),
    CleanRule("overexposed", "过曝", False, LEVEL_L3),
    CleanRule("low_entropy", "低信息量", False, LEVEL_L3),
    # 没有对应的人工豁免（不进 ITEM_TO_RULE）：豁免单张图等于把
    # 泄漏放回去。
    CleanRule("scene_resplit", "按场景分组重划分", False, LEVEL_L0),
)

RULE_BY_ID: Dict[str, CleanRule] = {r.rule_id: r for r in CLEAN_RULES}

_ALL_IDS: Tuple[str, ...] = tuple(r.rule_id for r in CLEAN_RULES)


def _check_known(ids: List[str]) -> None:
    """校验 rule_id 全部存在于注册表中。

    Args:
        ids: 待校验的 rule_id 列表。

    Raises:
        ValueError: 存在未知 rule_id，错误信息列出全部合法 id。
    """
    unknown = [i for i in ids if i not in RULE_BY_ID]
    if unknown:
        raise ValueError(
            f"未知的清洗规则 {unknown}；"
            f"可用规则为 {list(_ALL_IDS)}")


def resolve_enabled_rules(on: Optional[List[str]],
                          off: Optional[List[str]]) -> List[str]:
    """按开关覆盖计算最终启用的规则集合。

    返回顺序与注册表顺序一致，使得同一组参数每次得到相同结果，
    清洗动作因此可重现。

    Args:
        on: 额外启用的规则 id 列表，None 表示无。
        off: 关闭的规则 id 列表，None 表示无。

    Returns:
        启用的 rule_id 列表，按注册表顺序排列。

    Raises:
        ValueError: 存在未知 rule_id，或同一 id 同时出现在 on 与
            off 中。
    """
    on_ids = list(on or [])
    off_ids = list(off or [])
    _check_known(on_ids + off_ids)

    both = sorted(set(on_ids) & set(off_ids))
    if both:
        raise ValueError(
            f"规则 {both} 同时出现在 --clean-on 与 --clean-off 中，"
            f"指令矛盾，请只保留一处")

    enabled = {r.rule_id for r in CLEAN_RULES if r.default_on}
    enabled |= set(on_ids)
    enabled -= set(off_ids)
    return [rid for rid in _ALL_IDS if rid in enabled]


def format_rules_table() -> str:
    """把规则注册表格式化为可直接打印的文本表。

    Returns:
        多行字符串，含表头与 18 行规则明细。
    """
    header = f"{'规则 id':<18}{'默认':<6}{'破坏性':<8}中文名"
    lines = [header, "-" * 60]
    for rule in CLEAN_RULES:
        mark = "开" if rule.default_on else "关"
        lines.append(
            f"{rule.rule_id:<18}{mark:<6}{rule.level:<8}{rule.name}")
    return "\n".join(lines)


# 质检检查项名称 → 清洗规则 id。人工否决某条问题时，靠这张表找到
# 它在清洗计划里对应的规则，从而豁免该图/该行。没有出现在表里的
# 检查项（分布类、语义类、EXIF）没有清洗规则，人工否决只记录。
ITEM_TO_RULE: Dict[str, str] = {
    "txt 格式错误": "bad_format",
    "类别号越界": "class_oob",
    "归一化坐标越界": "coord_oob",
    "零面积或负宽高框": "zero_wh",
    "多边形顶点数不足": "poly_broken",
    "多边形自交叉": "poly_broken",
    "同类高 IoU 重复框": "dup_box",
    "同类框完全包含": "dup_box",
    "极小目标": "tiny_box",
    "有标注无图片": "orphan_label",
    "未标注图": "unlabeled_image",
    "文件编码异常": "encoding",
    "精确重复": "exact_dup",
    "近似重复": "near_dup",
    "跨划分图像泄漏": "split_leak",
    "模糊": "blur",
    "过暗": "dark",
    "过曝": "overexposed",
    "低信息量": "low_entropy",
}
