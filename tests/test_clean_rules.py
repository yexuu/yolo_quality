# -*- coding: utf-8 -*-
"""清洗规则注册表与开关解析测试。"""
import pytest

from core.cleaning.rules import (
    CLEAN_RULES,
    RULE_BY_ID,
    format_rules_table,
    resolve_enabled_rules,
)


def test_rule_count():
    """规则表固定 18 条。"""
    assert len(CLEAN_RULES) == 18


def test_default_on_off_split():
    """10 条默认启用，8 条默认关闭。"""
    on = [r for r in CLEAN_RULES if r.default_on]
    off = [r for r in CLEAN_RULES if not r.default_on]
    assert len(on) == 10
    assert len(off) == 8
    assert {r.rule_id for r in off} == {
        "near_dup", "unlabeled_image", "tiny_box",
        "blur", "dark", "overexposed", "low_entropy",
        "scene_resplit"}


def test_rule_ids_unique():
    """rule_id 不重复，且索引字典与元组等长。"""
    ids = [r.rule_id for r in CLEAN_RULES]
    assert len(ids) == len(set(ids))
    assert len(RULE_BY_ID) == len(CLEAN_RULES)


def test_only_encoding_needs_reread():
    """needs_reread 当前仅 encoding 一条为 True。"""
    hit = [r.rule_id for r in CLEAN_RULES if r.needs_reread]
    assert hit == ["encoding"]


def test_levels_are_valid():
    """破坏性等级只能取 L0 / L1 / L2 / L3 / L1/L2。"""
    valid = {"L0", "L1", "L2", "L3", "L1/L2"}
    for rule in CLEAN_RULES:
        assert rule.level in valid, rule.rule_id


def test_resolve_default():
    """不传开关时返回全部默认启用的规则。"""
    got = resolve_enabled_rules(None, None)
    assert len(got) == 10
    assert "near_dup" not in got


def test_resolve_turn_on():
    """clean-on 追加默认关闭的规则。"""
    got = resolve_enabled_rules(["unlabeled_image"], None)
    assert len(got) == 11
    assert "unlabeled_image" in got


def test_resolve_turn_off():
    """clean-off 关闭默认启用的规则。"""
    got = resolve_enabled_rules(None, ["exact_dup"])
    assert len(got) == 9
    assert "exact_dup" not in got


def test_resolve_result_is_sorted_by_registry_order():
    """返回顺序与注册表顺序一致，保证结果可重现。"""
    got = resolve_enabled_rules(["tiny_box"], None)
    order = [r.rule_id for r in CLEAN_RULES]
    assert got == [rid for rid in order if rid in set(got)]


def test_resolve_unknown_id_raises():
    """未知 rule_id 报错并列出全部合法 id。"""
    with pytest.raises(ValueError) as exc:
        resolve_enabled_rules(["no_such_rule"], None)
    msg = str(exc.value)
    assert "no_such_rule" in msg
    assert "coord_oob" in msg


def test_resolve_conflict_raises():
    """同一 id 同时出现在 on 与 off 时报错，不猜测意图。"""
    with pytest.raises(ValueError) as exc:
        resolve_enabled_rules(["tiny_box"], ["tiny_box"])
    assert "tiny_box" in str(exc.value)


def test_format_rules_table_lists_all():
    """规则表格式化输出含全部 13 条与默认状态标记。"""
    text = format_rules_table()
    for rule in CLEAN_RULES:
        assert rule.rule_id in text
        assert rule.name in text
    assert "开" in text and "关" in text


def test_image_quality_rules_are_l3_and_off():
    """图质四条规则均为整图删除且默认关闭。"""
    from core.cleaning.rules import LEVEL_L3
    for rid in ("blur", "dark", "overexposed", "low_entropy"):
        assert RULE_BY_ID[rid].level == LEVEL_L3
        assert RULE_BY_ID[rid].default_on is False


def test_item_to_rule_covers_every_rule():
    """每条规则至少被一个检查项引用，且映射值都是合法 rule_id。

    scene_resplit 例外：它不接受人工豁免（豁免单张图等于把泄漏放
    回去），因此有意不进映射。
    """
    from core.cleaning.rules import ITEM_TO_RULE
    assert (set(ITEM_TO_RULE.values())
            == set(RULE_BY_ID) - {"scene_resplit"})


def test_item_to_rule_image_quality_names():
    """图质四项按检查项中文名映射。"""
    from core.cleaning.rules import ITEM_TO_RULE
    assert ITEM_TO_RULE["模糊"] == "blur"
    assert ITEM_TO_RULE["过暗"] == "dark"
    assert ITEM_TO_RULE["过曝"] == "overexposed"
    assert ITEM_TO_RULE["低信息量"] == "low_entropy"
