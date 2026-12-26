"""TDD tests for HideoutExecutor (3rd/4th/5th axes) and CurrencyCounter (currency_per_hour -> RL rewards)."""
from __future__ import annotations

import numpy as np

from play_runtime.vision_hideout_executor import (
    HideoutExecutor,
    build_hideout_action_steps,
    is_in_equipped_danger_zone,
)
from play_runtime.vision_currency_counter import (
    CurrencyCounter,
    parse_currency_exalt_from_log_line,
)
from play_runtime.vision_meta_rl import MetaRLRuntime, MetaStateFeatures
from play_runtime.vision_atlas_rl import AtlasRLRuntime, AtlasStateFeatures
from play_runtime.vision_trade_rl import TradeRLRuntime, TradeStateFeatures
from play_runtime.vision_build_rl import BuildRLRuntime, BuildStateFeatures


def test_hideout_executor_blocks_combat_field_100_percent():
    """In combat fields (is_hideout=False), 3rd/4th/5th axis executor MUST return empty steps and never enqueue."""
    for axis, action in [
        ("atlas_rl", "restock_waystones"),
        ("atlas_rl", "stash_loot"),
        ("trade_rl", "search_trade_upgrade"),
        ("trade_rl", "list_on_angie_market"),
        ("build_rl", "invest_offense_passive"),
        ("build_rl", "tune_weapon_set_split"),
    ]:
        assert build_hideout_action_steps(axis, action, is_hideout=False, safe_loot_points=[(0.75, 0.70)]) == ()

    ex = HideoutExecutor(cooldown_sec=12.0)
    assert ex.enqueue("atlas_rl", "restock_waystones", is_hideout=False, now_mono=100.0) == ()
    assert ex.has_pending() is False


def test_hideout_executor_sequences_no_esc_no_equipped_and_enforces_cooldown():
    """Hideout steps for 3rd/4th/5th axes contain 0 Esc keys, 0 equipped-zone clicks, and obey 12s cooldown."""
    steps_restock = build_hideout_action_steps("atlas_rl", "restock_waystones", is_hideout=True)
    assert len(steps_restock) == 6
    assert steps_restock[-1].label == "close_stash_x"

    steps_trade = build_hideout_action_steps("trade_rl", "search_trade_upgrade", is_hideout=True)
    assert [s.key for s in steps_trade] == ["/", "/"]

    steps_build = build_hideout_action_steps("build_rl", "tune_weapon_set_split", is_hideout=True)
    assert steps_build[0].key == "p" and steps_build[-1].key == "p"

    # Hard check: ZERO Esc and ZERO equipped danger zone clicks across all built sequences
    for seq in (steps_restock, steps_trade, steps_build):
        for st in seq:
            assert str(st.key or "").lower() not in ("esc", "escape")
            if st.point is not None:
                assert is_in_equipped_danger_zone(*st.point) is False

    # Cooldown enforcement
    ex = HideoutExecutor(cooldown_sec=12.0)
    enq1 = ex.enqueue("trade_rl", "search_trade_upgrade", is_hideout=True, now_mono=100.0)
    assert len(enq1) == 2
    s1, done1, _, _ = ex.pop_ready_step(is_hideout=True, now_mono=100.0)
    assert s1 is not None and done1 is False
    s2, done2, ax2, act2 = ex.pop_ready_step(is_hideout=True, now_mono=101.0)
    assert s2 is not None and done2 is True and ax2 == "trade_rl" and act2 == "search_trade_upgrade"
    assert ex.snapshot()["ok"] is True and ex.snapshot()["executions"] == 1

    # Within 12s cooldown -> blocked
    assert ex.enqueue("build_rl", "tune_weapon_set_split", is_hideout=True, now_mono=108.0) == ()
    # After 12s cooldown -> allowed
    assert len(ex.enqueue("build_rl", "tune_weapon_set_split", is_hideout=True, now_mono=113.0)) >= 2


def test_currency_counter_computes_cph_without_unverified_policy_updates(tmp_path):
    assert parse_currency_exalt_from_log_line("엑잘티드 오브 x3 획득했습니다.") == 3.0
    assert parse_currency_exalt_from_log_line("Divine Orb received") == 100.0
    assert parse_currency_exalt_from_log_line("일반 채팅 메시지 엑잘티드 오브") == 0.0

    cc = CurrencyCounter(start_mono=100.0)
    cc.observe_log_line("엑잘티드 오브 x2 획득했습니다.")
    # Simulate open inventory with baseline dark frame -> then gold currency orbs added
    dark_inv = np.full((576, 960, 3), 20, dtype=np.uint8)
    cc.observe_inventory_frame(dark_inv, inventory_open=True)
    gold_inv = dark_inv.copy()
    gold_inv[360:420, 680:760] = (30, 150, 210)  # BGR gold/amber orb pixels
    gain_vis = cc.observe_inventory_frame(gold_inv, inventory_open=True)
    assert gain_vis > 0.0

    snap = cc.snapshot(now_mono=160.0)  # 60s elapsed
    assert snap["gained_exalt_eq"] > 2.0
    assert snap["currency_per_hour"] > 120.0
    assert snap["events"] == 2

    gained_delta, cph_delta_norm = cc.consume_reward_deltas(now_mono=160.0)
    assert gained_delta > 2.0 and cph_delta_norm > 0.0

    mh = "ed23b488_curr"
    meta = MetaRLRuntime(tmp_path, model_hash=mh, seed=1)
    meta.decide(MetaStateFeatures(True, False, 0.0, 1.0, 0.0, True, 0.8, 0.5, 0.0), greedy=True)
    e0 = meta.observe_outcome(currency_delta_exalted=gained_delta, progress_reward=0.2)
    assert e0 is None

    atlas = AtlasRLRuntime(tmp_path, model_hash=mh, seed=2)
    atlas.decide(AtlasStateFeatures(0.1, 0.0, True, 0.8, 0.5, 0.5, True), greedy=True)
    e3 = atlas.observe_outcome(map_entered_or_cleared=True, currency_delta_exalted=gained_delta)
    assert e3 is None

    trade = TradeRLRuntime(tmp_path, model_hash=mh, seed=3)
    trade.decide(TradeStateFeatures(True, 0.8, 0.5, 0.6, 0.6, 0.4, True), greedy=True)
    e4 = trade.observe_outcome(cph_delta_norm=cph_delta_norm, profitable_craft_or_upgrade=True)
    assert e4 is None

    build = BuildRLRuntime(tmp_path, model_hash=mh, seed=4)
    build.decide(BuildStateFeatures(True, 0.1, 0.6, 0.2, 0.5, 0.4, 0.6), greedy=True)
    e5 = build.observe_outcome(currency_rate_delta=cph_delta_norm)
    assert e5 is None

    for runtime in (meta, atlas, trade, build):
        snapshot = runtime.snapshot()
        assert snapshot["decisions"] == 1
        assert snapshot["learns"] == 0
        assert snapshot["policy_changed"] is False

    selected = meta.decide(MetaStateFeatures(True, False, 0.0, 1.0, 0.0, True, 0.8, 0.5, 0.0), greedy=True)
    assert selected.selected_axis == "atlas_loop_rl"
    assert meta.observe_outcome(
        credited_axis=selected.selected_axis, event_id="currency-only", currency_delta_exalted=gained_delta
    ) is None
    assert meta.snapshot()["learns"] == 0
    assert meta.snapshot()["policy_changed"] is False
