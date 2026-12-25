"""TDD tests for in-game '/' Trade Market option-based price discovery & self-learning memory."""
from __future__ import annotations

from play_runtime.vision_market_price_learner import (
    MarketPriceLearner,
    convert_price_to_exalt,
    parse_poe2_item_clipboard,
)
from play_runtime.vision_trade_rl import TradeStateFeatures, allowed_trade_actions_for_state


def test_parse_poe2_item_clipboard_korean_unique_and_rare():
    """Parse Korean Unique ('과부우박') and Rare boots with life/res/movespeed into signature & '/' query."""
    uniq_txt = """
아이템 종류: 활
아이템 희귀도: 고유
과부우박
조잡한 활
--------
아이템 레벨: 65
"""
    u = parse_poe2_item_clipboard(uniq_txt)
    assert u.rarity == "unique"
    assert u.name == "과부우박"
    assert u.item_level == 65
    assert u.item_signature == "unique:과부우박"
    assert u.search_query == "과부우박"

    rare_txt = """
아이템 종류: 장화
아이템 희귀도: 희귀
폭풍 발걸음
사슬 장화
--------
아이템 레벨: 78
--------
최대 생명력 +98
화염 저항 +42%
이동 속도 30% 증가
"""
    r = parse_poe2_item_clipboard(rare_txt)
    assert r.rarity == "rare"
    assert r.base_type == "사슬 장화"
    assert r.mods["life"] == 98.0
    assert r.mods["res"] == 42.0
    assert r.mods["movespeed"] == 30.0
    assert "life_T1" in r.item_signature and "movespeed_T1" in r.item_signature and "res_T1" in r.item_signature
    assert "사슬 장화" in r.search_query


def test_market_price_learner_ema_persistence_sale_feedback_and_craft_ev_link(tmp_path):
    """MarketPriceLearner learns from '/' observations & sales, persists atomically, and feeds TradeRL craft_ev_margin."""
    assert convert_price_to_exalt(1, "신성한 오브") == 100.0
    assert convert_price_to_exalt(4, "카오스 오브") == 10.0

    learner = MarketPriceLearner(tmp_path)
    sig = "unique:과부우박"
    est1 = learner.record_market_observation(sig, [5.0, 8.0, 10.0, 12.0], search_query="과부우박")
    assert est1["known"] is True
    assert est1["floor_exalt"] == 5.0
    assert est1["estimated_exalt"] == 10.0
    assert est1["samples"] == 1
    assert est1["confidence"] > 0.0

    # Reload from disk preserves learned prices
    reloaded = MarketPriceLearner(tmp_path)
    assert reloaded.estimate_price(sig)["estimated_exalt"] == 10.0
    assert reloaded.snapshot()["learned_items"] == 1

    # Unsold listing nudges estimated price downward
    after_unsold = reloaded.record_sale_outcome(sig, 10.0, sold=False)
    assert after_unsold["estimated_exalt"] < 10.0
    assert after_unsold["unsold_count"] == 1

    # Sold listing confirms and nudges toward realized sale price
    after_sold = reloaded.record_sale_outcome(sig, 12.0, sold=True)
    assert after_sold["estimated_exalt"] > after_unsold["estimated_exalt"]
    assert after_sold["sold_count"] == 1

    # Craft EV margin feeds directly into 4th-axis TradeRL action mask
    pos_margin = reloaded.compute_craft_ev_margin(sig, craft_cost_exalt=4.0)
    neg_margin = reloaded.compute_craft_ev_margin(sig, craft_cost_exalt=20.0)
    assert pos_margin > 0.0
    assert neg_margin < 0.0

    s_pos = TradeStateFeatures(True, 0.8, 0.4, 0.5, 0.5, pos_margin, True)
    s_neg = TradeStateFeatures(True, 0.8, 0.4, 0.5, 0.5, neg_margin, True)
    assert "craft_upgrade_or_profit" in allowed_trade_actions_for_state(s_pos)
    assert "craft_upgrade_or_profit" not in allowed_trade_actions_for_state(s_neg)
