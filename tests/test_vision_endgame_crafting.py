import json

from play_runtime.vision_endgame_crafting import (
    ContentRunRecord,
    CraftEconomicAction,
    CraftTargetItem,
    CraftingUpgradePlanner,
    EndgameContentAdvisor,
    EndgameContentType,
    check_crafting_item_safety,
    compute_net_currency_per_hour,
    format_endgame_crafting_summary_line,
    summarize_endgame_crafting_progress,
)
from play_runtime.vision_game_knowledge import GameKnowledgeBase


def test_endgame_content_advisor_optimizes_net_currency_per_hour(tmp_path):
    advisor = EndgameContentAdvisor(root=tmp_path, exploration_bonus=5.0)

    # Breach yields high net currency/hr with 0 deaths
    cph_breach = advisor.record_run(
        ContentRunRecord(
            content_type=EndgameContentType.BREACH,
            duration_sec=180.0,
            gross_currency=18.0,
            investment_cost=2.0,
            deaths=0,
        )
    )
    assert cph_breach == compute_net_currency_per_hour(18.0, 2.0, 180.0)
    assert cph_breach == 320.0

    # Ritual yields lower net currency/hr
    advisor.record_run(
        ContentRunRecord(
            content_type=EndgameContentType.RITUAL,
            duration_sec=240.0,
            gross_currency=8.0,
            investment_cost=2.0,
            deaths=0,
        )
    )
    # Boss has deaths which penalize effective time
    advisor.record_run(
        ContentRunRecord(
            content_type=EndgameContentType.BOSS,
            duration_sec=180.0,
            gross_currency=12.0,
            investment_cost=4.0,
            deaths=2,
        )
    )

    rec = advisor.recommend_best_content(
        available=(EndgameContentType.BREACH, EndgameContentType.RITUAL, EndgameContentType.BOSS),
        explore_untried=False,
    )
    assert rec.content_type == EndgameContentType.BREACH
    assert rec.expected_currency_per_hour == 320.0

    # Untried content exploration recommends trying EXPEDITION
    rec_exp = advisor.recommend_best_content(
        available=(EndgameContentType.BREACH, EndgameContentType.EXPEDITION),
        explore_untried=True,
    )
    assert rec_exp.content_type == EndgameContentType.EXPEDITION
    assert rec_exp.reason == "explore_untried_content"


def test_crafting_planner_hard_blocks_equipped_and_irreversible_loss_but_learns_profit(tmp_path):
    planner = CraftingUpgradePlanner(root=tmp_path)

    # 1) Equipped gear or destroy/drop_ground MUST be 100% hard blocked
    equipped_bow = CraftTargetItem("bow_eq", "과부우박 활", base_value=50.0, equipped=True)
    ok, reason = check_crafting_item_safety(equipped_bow, action="craft")
    assert ok is False and reason == "equipped_item_protected"

    h_eq = planner.propose_craft(
        recipe_name="엑잘티드 슬램",
        target_item=equipped_bow,
        available_currency=100.0,
        orb_cost=5.0,
        expected_value_after=80.0,
    )
    assert h_eq.blocked_reason == "equipped_item_protected"

    stash_base = CraftTargetItem("ring_base", "자수정 반지 베이스", base_value=5.0, equipped=False)
    h_drop = planner.propose_craft(
        recipe_name="바닥 버리기",
        target_item=stash_base,
        available_currency=100.0,
        orb_cost=0.0,
        expected_value_after=0.0,
        action="drop_ground",
    )
    assert h_drop.blocked_reason == "irreversible_action_blocked:drop_ground"

    # 2) Non-equipped craft base: profitable craft -> adopted + logged
    h_ok = planner.propose_craft(
        recipe_name="에센스+엑잘 크래프팅",
        target_item=stash_base,
        available_currency=50.0,
        orb_cost=6.0,
        expected_value_after=20.0,
    )
    assert h_ok.blocked_reason is None
    out_win = planner.evaluate_craft(h_ok, actual_value_after=25.0, before_cph=200.0, after_cph=240.0)
    assert out_win.adopted is True
    assert out_win.net_currency_profit == 14.0  # 25 - 5 - 6
    assert out_win.cph_delta == 40.0

    # 3) Negative EV craft -> not adopted
    out_loss = planner.evaluate_craft(h_ok, actual_value_after=4.0, before_cph=200.0, after_cph=200.0)
    assert out_loss.adopted is False
    assert out_loss.net_currency_profit == -7.0


def test_endgame_crafting_summary_and_session_wiring(tmp_path):
    from play_runtime import vision_session

    advisor = EndgameContentAdvisor(root=tmp_path)
    advisor.record_run(ContentRunRecord(EndgameContentType.BREACH, duration_sec=180.0, gross_currency=15.0, investment_cost=1.0))

    planner = CraftingUpgradePlanner(root=tmp_path)
    base = CraftTargetItem("amulet_1", "목걸이 베이스", base_value=4.0)
    hyp = planner.propose_craft(recipe_name="카오스 스팸", target_item=base, available_currency=20.0, orb_cost=3.0, expected_value_after=15.0)
    planner.evaluate_craft(hyp, actual_value_after=18.0, before_cph=100.0, after_cph=120.0)

    summary = summarize_endgame_crafting_progress(tmp_path)
    assert summary["content_runs"] == 1
    assert summary["craft_attempts"] == 1
    assert summary["craft_wins"] == 1
    assert summary["best_content"] == "breach"
    assert summary["overall_currency_per_hour"] > 0.0

    line = format_endgame_crafting_summary_line(tmp_path)
    assert "엔드게임·크래프팅" in line and "시간당 커런시" in line and "균열" in line

    # Verify vision_session status wiring
    assert vision_session._summarize_endgame_crafting is not None
    diag = vision_session._SessionDiag(tmp_path, preview=False, practice=True)
    diag.record_endgame_crafting(summary)
    with diag._lock:
        payload = diag._build_status_payload_locked()
    assert payload["endgame_crafting"]["best_content"] == "breach"


def test_crafting_three_economic_opportunity_cost_principles(tmp_path):
    kb = GameKnowledgeBase(data_dir=tmp_path / "no_data", cache_path=tmp_path / "rates.json")
    planner = CraftingUpgradePlanner(root=tmp_path, knowledge_base=kb)

    stash_bow = CraftTargetItem("bow_base_1", "쌍줄 활", base_value=2.0, slot="bow", ilvl=81)

    # Principle 1a: market_price_ex > expected_craft_cost_ex -> craft cheaper than market
    d_craft = planner.decide_craft_or_buy(
        target_item=stash_bow,
        available_currency=30.0,
        market_price_ex=18.0,
        market_supply=5,
        orb_counts={"alchemy": 1, "exalted": 3},
        target_tier="T2",
        log_decision=True,
    )
    assert d_craft.decision == CraftEconomicAction.CRAFT_CHEAPER_THAN_MARKET
    assert d_craft.recommended is True
    assert d_craft.market_price_ex > d_craft.expected_craft_cost_ex
    assert d_craft.net_expected_profit_ex > 0.0

    # Principle 1b: market_price_ex <= expected_craft_cost_ex -> buy from market
    d_buy = planner.decide_craft_or_buy(
        target_item=stash_bow,
        available_currency=30.0,
        market_price_ex=4.0,
        market_supply=8,
        expected_craft_cost_ex=9.0,
        log_decision=True,
    )
    assert d_buy.decision == CraftEconomicAction.BUY_FROM_MARKET
    assert d_buy.recommended is True

    # Principle 2: market_supply == 0 -> craft unavailable upgrade directly
    d_no_supply = planner.decide_craft_or_buy(
        target_item=stash_bow,
        available_currency=30.0,
        market_price_ex=None,
        market_supply=0,
        expected_craft_cost_ex=6.0,
        log_decision=True,
    )
    assert d_no_supply.decision == CraftEconomicAction.CRAFT_UNAVAILABLE_UPGRADE
    assert d_no_supply.recommended is True

    # Principle 3a: High-value base small-craft for profit -> profit_craft_for_sale
    ring_base = CraftTargetItem("ring_good", "자수정 반지", base_value=1.0, slot="ring", ilvl=80)
    d_profit = planner.decide_craft_or_buy(
        target_item=ring_base,
        available_currency=15.0,
        orb_counts={"alchemy": 1, "exalted": 2},
        target_tier="T3",
        purpose="profit",
        expected_sale_price_ex=12.0,
        log_decision=True,
    )
    assert d_profit.decision == CraftEconomicAction.PROFIT_CRAFT_FOR_SALE
    assert d_profit.recommended is True
    assert d_profit.high_value_base is True
    assert d_profit.craft_roi >= 0.35

    # Principle 3b: Low-value base rejected for profit craft flip -> hold_or_skip
    bad_base = CraftTargetItem("bow_bad", "조잡한 활", base_value=0.5, slot="bow", ilvl=81)
    d_skip = planner.decide_craft_or_buy(
        target_item=bad_base,
        available_currency=15.0,
        expected_craft_cost_ex=2.0,
        purpose="profit",
        expected_sale_price_ex=10.0,
    )
    assert d_skip.decision == CraftEconomicAction.HOLD_OR_SKIP
    assert d_skip.recommended is False
    assert d_skip.high_value_base is False

    # Safety hard-block still applies in economic decision planner
    equipped_bow = CraftTargetItem("eq_1", "과부우박", base_value=50.0, equipped=True)
    d_blk = planner.decide_craft_or_buy(
        target_item=equipped_bow,
        available_currency=100.0,
        market_supply=0,
        expected_craft_cost_ex=2.0,
    )
    assert d_blk.decision == CraftEconomicAction.BLOCKED
    assert d_blk.blocked_reason == "equipped_item_protected"

    summary = summarize_endgame_crafting_progress(tmp_path)
    assert summary["economic_decisions"] == 4
    assert summary["buy_from_market_count"] == 1
    assert summary["profit_craft_count"] == 1
    line = format_endgame_crafting_summary_line(tmp_path)
    assert "경제판단 4건" in line
