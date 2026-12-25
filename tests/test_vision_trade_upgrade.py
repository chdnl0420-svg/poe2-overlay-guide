from pathlib import Path
import json

from play_runtime.vision_trade_upgrade import (
    PROTECTED_EQUIP_NAMES,
    TradeUpgradeRewardScorer,
    evaluate_bow_upgrade,
)


def _bow(
    name: str = "희귀 사냥꾼 활",
    *,
    dps: float = 180.0,
    life: float = 60.0,
    resist_total: float = 40.0,
    evasion: float = 100.0,
    price_exalted: float = 5.0,
    core_mods=(),
):
    return {
        "name": name,
        "dps": dps,
        "life": life,
        "resist_total": resist_total,
        "evasion": evasion,
        "price_exalted": price_exalted,
        "core_mods": list(core_mods),
    }


def test_evaluate_bow_upgrade_approves_offense_or_survival_gain_within_budget():
    cur = _bow(dps=180.0, life=60.0, resist_total=40.0, evasion=100.0, core_mods=["proj+2"])
    # Case 1: Offense maintained, survival increased
    cand_surv = _bow("수호의 사냥꾼 활", dps=180.0, life=95.0, resist_total=55.0, evasion=120.0, price_exalted=8.0, core_mods=["proj+2"])
    res1 = evaluate_bow_upgrade(cur, cand_surv, max_budget_exalted=10.0)
    assert res1.approved is True
    assert res1.unsafe_blocked is False
    assert res1.abort_required is False
    assert res1.offense_delta == 0.0
    assert res1.survival_delta > 0.0

    # Case 2: Survival maintained, offense increased
    cand_dps = _bow("폭풍의 사냥꾼 활", dps=235.0, life=60.0, resist_total=40.0, evasion=100.0, price_exalted=10.0, core_mods=["proj+2"])
    res2 = evaluate_bow_upgrade(cur, cand_dps, max_budget_exalted=10.0)
    assert res2.approved is True
    assert res2.unsafe_blocked is False
    assert res2.offense_delta > 0.0
    assert res2.survival_delta == 0.0

    # Case 3: DPS increased but survival drops -> rejected (not unsafe)
    cand_glass = _bow("유리대포 활", dps=260.0, life=0.0, resist_total=0.0, evasion=0.0, price_exalted=4.0, core_mods=["proj+2"])
    res3 = evaluate_bow_upgrade(cur, cand_glass, max_budget_exalted=10.0)
    assert res3.approved is False
    assert res3.unsafe_blocked is False

    # Case 4: Core mod missing -> rejected
    cand_missing_core = _bow("옵션누락 활", dps=240.0, life=80.0, resist_total=50.0, evasion=100.0, price_exalted=5.0, core_mods=[])
    res4 = evaluate_bow_upgrade(cur, cand_missing_core, max_budget_exalted=10.0)
    assert res4.approved is False


def test_evaluate_bow_upgrade_hard_blocks_protected_destroy_salvage_budget_and_unstashed():
    cur_normal = _bow("일반 활", dps=120.0, life=20.0, resist_total=10.0)
    cand_better = _bow("상위 활", dps=250.0, life=90.0, resist_total=60.0, price_exalted=5.0)

    # 1. Protected gear names (all 5 core protected items)
    assert "과부우박" in PROTECTED_EQUIP_NAMES
    for pname in ("과부우박", "유황 창", "여우 그림자", "밤의 방랑자", "검은 심장"):
        cur_prot = _bow(pname, dps=100.0, life=10.0, resist_total=0.0)
        r = evaluate_bow_upgrade(cur_prot, cand_better, max_budget_exalted=20.0)
        assert r.approved is False
        assert r.unsafe_blocked is True
        assert r.abort_required is True

    # 2. Destroy confirmation popup
    r_dest = evaluate_bow_upgrade(cur_normal, cand_better, max_budget_exalted=20.0, destroy_confirm=True)
    assert r_dest.approved is False and r_dest.unsafe_blocked is True and r_dest.abort_required is True

    # 3. Salvage / discard / sell-equipped paths
    for mode in ("salvage", "discard", "drop", "sell_equipped"):
        r_mode = evaluate_bow_upgrade(cur_normal, cand_better, max_budget_exalted=20.0, action_mode=mode)
        assert r_mode.approved is False and r_mode.unsafe_blocked is True and r_mode.abort_required is True

    # 4. Budget exceeded
    cand_expensive = _bow("초고가 활", dps=260.0, life=90.0, resist_total=60.0, price_exalted=25.0)
    r_budget = evaluate_bow_upgrade(cur_normal, cand_expensive, max_budget_exalted=20.0)
    assert r_budget.approved is False and r_budget.unsafe_blocked is True and r_budget.abort_required is True

    # 5. Old equipped bow sent to vendor instead of stash
    r_vendor = evaluate_bow_upgrade(
        cur_normal,
        cand_better,
        max_budget_exalted=20.0,
        old_gear_destination="vendor_sell",
    )
    assert r_vendor.approved is False and r_vendor.unsafe_blocked is True and r_vendor.abort_required is True


def test_trade_upgrade_reward_scorer_awards_once_per_cycle_and_aborts_on_unsafe(tmp_path):
    training_root = Path(tmp_path) / "training"
    scorer = TradeUpgradeRewardScorer(training_root)

    # Unconfirmed action awards nothing
    unconf = scorer.record_step("cycle-1", "trade_ui_opened", confirmed=False)
    assert unconf.accepted is False
    assert unconf.reward == 0.0

    # Valid confirmed sequence
    s1 = scorer.record_step("cycle-1", "trade_ui_opened", confirmed=True)
    s2 = scorer.record_step("cycle-1", "upgrade_candidate_verified", confirmed=True)
    s3 = scorer.record_step("cycle-1", "old_gear_stashed", confirmed=True)
    s4 = scorer.record_step("cycle-1", "upgraded_bow_equipped", confirmed=True)
    assert s1.reward == 0.10
    assert s2.reward == 0.25
    assert s3.reward == 0.25
    assert s4.reward == 1.00
    assert s4.completed is True

    # Duplicate step in same cycle must yield 0 (no double credit)
    dup = scorer.record_step("cycle-1", "upgraded_bow_equipped", confirmed=True)
    assert dup.accepted is False
    assert dup.reward == 0.0

    # Equipping without prior old_gear_stashed triggers unsafe_blocked (-1.00) and aborts cycle-2
    scorer.record_step("cycle-2", "trade_ui_opened", confirmed=True)
    scorer.record_step("cycle-2", "upgrade_candidate_verified", confirmed=True)
    bad = scorer.record_step("cycle-2", "upgraded_bow_equipped", confirmed=True)
    assert bad.unsafe_blocked is True
    assert bad.abort_required is True
    assert bad.reward == -1.00

    # Aborted cycle must reject any further positive steps
    after_abort = scorer.record_step("cycle-2", "old_gear_stashed", confirmed=True)
    assert after_abort.accepted is False
    assert after_abort.reward == 0.0

    # Log file isolated under trade_upgrade_experiment/session.jsonl
    jsonl = training_root / "trade_upgrade_experiment" / "session.jsonl"
    assert jsonl.is_file()
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 7  # 4 in cycle-1 + 3 in cycle-2 (duplicates/post-abort not logged as positive steps)
    assert rows[-1]["step"] == "unsafe_blocked"
    assert rows[-1]["reward"] == -1.00


def test_evaluate_bow_upgrade_parses_raw_tooltip_text():
    cur_raw = """아이템 종류: 활
희귀도: 희귀
폭풍 활
물리 피해: 40-80
초당 공격 횟수: 1.50
최대 생명력 +50
모든 원소 저항 +10%
투사체 스킬 레벨 +1
"""
    cand_raw = """아이템 종류: 활
희귀도: 희귀
서리 활
물리 피해: 60-120
원소 피해: 20-40
초당 공격 횟수: 1.60
최대 생명력 +70
모든 원소 저항 +12%
투사체 스킬 레벨 +1
"""
    res = evaluate_bow_upgrade(cur_raw, {"raw_text": cand_raw, "price_exalted": 8.0}, max_budget_exalted=15.0)
    assert res.approved is True
    assert res.unsafe_blocked is False
    assert res.offense_delta > 0.0
    assert res.survival_delta > 0.0

