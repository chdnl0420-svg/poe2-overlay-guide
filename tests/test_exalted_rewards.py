import hashlib
import json
from pathlib import Path

import pytest

from play_runtime import exalted_rewards as er


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _evidence(conf=0.99, ambiguous=False, source="ocr_stash_all_tabs", **extra):
    payload = {
        "ocr_confidence": conf,
        "ocr_ambiguous": ambiguous,
        "source_kind": source,
    }
    payload.update(extra)
    return payload


def _snapshot(stash_tabs, inventory_exalted, *, all_tabs_confirmed=True, expected_tab_count=None,
              stash_total_exalted=None, character_inventories=None):
    snap = {
        "all_tabs_confirmed": all_tabs_confirmed,
        "stash_tabs": dict(stash_tabs),
        "stash_total_exalted": sum(stash_tabs.values()) if stash_total_exalted is None else stash_total_exalted,
        "inventory_exalted": inventory_exalted,
    }
    if expected_tab_count is not None:
        snap["expected_tab_count"] = expected_tab_count
    if character_inventories is not None:
        snap["character_inventories"] = dict(character_inventories)
    return snap


def _event(event_id, tx_id, ts, event_type, *, league="Dawn", account_id="acct1",
           character_id="ranger_a", evidence=None, **extra):
    row = {
        "schema_version": 1,
        "event_id": event_id,
        "transaction_id": tx_id,
        "timestamp": ts,
        "league": league,
        "account_id": account_id,
        "character_id": character_id,
        "event_type": event_type,
        "evidence": _evidence() if evidence is None else evidence,
    }
    row.update(extra)
    return row


def _write_events(root: Path, events: list, *, append: bool = False):
    path = root / er.EVIDENCE_FILENAME
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as stream:
        for item in events:
            if isinstance(item, str):
                stream.write(item + "\n")
            else:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    return path


def _read_sidecar(root: Path) -> dict:
    return json.loads((root / er.ECONOMY_WEIGHTS_FILENAME).read_text(encoding="utf-8"))


def test_missing_evidence_writes_exact_zero_sidecar_no_hidden_grant(tmp_path):
    result = er.evaluate_evidence(tmp_path)
    expected = {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
    assert result == expected
    assert _read_sidecar(tmp_path) == expected
    assert list(result.keys()) == ["version", "points_per_exalted", "points_by_digest", "total_points"]


def test_exalted_drop_requires_receipt_and_confirmed_all_tabs_storage_no_clamp_to_6(tmp_path):
    d_drop_en = _digest("drop-en")
    d_drop_ko = _digest("drop-ko")
    _write_events(tmp_path, [
        _event("e1", "tx1", 1.0, "baseline_snapshot",
               snapshot=_snapshot({"currency": 10, "quad": 0}, 0)),
        _event("e2", "tx2", 2.0, "exalted_receipt",
               provenance_id="prov-en-1",
               source_type="monster_drop",
               currency_name="Exalted Orb",
               quantity=4,
               frame_digest=d_drop_en,
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 4}),
    ])
    pending_only = er.evaluate_evidence(tmp_path)
    assert pending_only["points_by_digest"] == {}
    assert pending_only["total_points"] == 0

    _write_events(tmp_path, [
        _event("e3", "tx3", 3.0, "stash_confirmed",
               snapshot=_snapshot({"currency": 14, "quad": 0}, 0)),
        _event("e4", "tx4", 4.0, "exalted_receipt",
               provenance_id="prov-ko-1",
               source_type="monster_drop",
               currency_name="엑잘티드 오브",
               quantity=3,
               frame_digest=d_drop_ko,
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 3},
               snapshot=_snapshot({"currency": 17, "quad": 0}, 0)),
    ], append=True)

    result = er.evaluate_evidence(tmp_path)
    assert result == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d_drop_en: 4000, d_drop_ko: 3000},
        "total_points": 7000,
    }
    assert _read_sidecar(tmp_path) == result


def test_spend_100_to_97_minus_3000_then_distinct_fresh_gain_97_to_99_plus_2000_below_peak(tmp_path):
    d_spend = _digest("spend-3")
    d_gain = _digest("gain-2")
    _write_events(tmp_path, [
        _event("e1", "tx1", 10.0, "baseline_snapshot",
               snapshot=_snapshot({"currency": 100}, 0)),
        _event("e2", "tx2", 20.0, "exalted_spend",
               currency_name="Exalted Orb",
               quantity=3,
               spend_reason="crafting",
               spend_evidence={"finalized": True, "consumed_from": "stash"},
               frame_digest=d_spend,
               snapshot=_snapshot({"currency": 97}, 0)),
    ])
    after_spend = er.evaluate_evidence(tmp_path)
    assert after_spend == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d_spend: -3000},
        "total_points": -3000,
    }

    _write_events(tmp_path, [
        _event("e3", "tx3", 30.0, "exalted_receipt",
               provenance_id="prov-fresh-2",
               source_type="monster_drop",
               currency_name="엑잘티드 오브",
               quantity=2,
               frame_digest=d_gain,
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 2}),
        _event("e4", "tx4", 35.0, "stash_confirmed",
               snapshot=_snapshot({"currency": 99}, 0)),
    ], append=True)
    after_gain = er.evaluate_evidence(tmp_path)
    assert after_gain == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d_spend: -3000, d_gain: 2000},
        "total_points": -1000,
    }


def test_exclusions_internal_moves_recirculation_tab_transfers_and_multichar_shifts(tmp_path):
    d_char_a = _digest("char-a-earn")
    d_char_b = _digest("char-b-earn")
    _write_events(tmp_path, [
        _event("e1", "tx1", 1.0, "baseline_snapshot", character_id="char_a",
               snapshot=_snapshot({"tab1": 100, "tab2": 0}, 5)),
        _event("e2", "tx2", 2.0, "internal_transfer", character_id="char_a",
               direction="deposit", quantity=5,
               snapshot=_snapshot({"tab1": 105, "tab2": 0}, 0)),
        _event("e3", "tx3", 3.0, "internal_transfer", character_id="char_a",
               direction="tab_transfer", quantity=20,
               snapshot=_snapshot({"tab1": 85, "tab2": 20}, 0)),
        _event("e4", "tx4", 4.0, "internal_transfer", character_id="char_b",
               direction="character_shift", quantity=5,
               snapshot=_snapshot({"tab1": 80, "tab2": 20}, 5)),
        _event("e5", "tx5", 5.0, "stash_confirmed", character_id="char_b",
               snapshot=_snapshot({"tab1": 85, "tab2": 20}, 0)),
        _event("e6", "tx6", 6.0, "stash_confirmed", character_id="char_a",
               snapshot=_snapshot({"tab1": 82, "tab2": 20}, 0)),
        _event("e7", "tx7", 7.0, "stash_confirmed", character_id="char_a",
               snapshot=_snapshot({"tab1": 85, "tab2": 20}, 0)),
        _event("e8", "tx8", 8.0, "exalted_receipt", character_id="char_a",
               provenance_id="prov-a-1", source_type="monster_drop",
               currency_name="Exalted Orb", quantity=1, frame_digest=d_char_a,
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1}),
        _event("e9", "tx9", 9.0, "stash_confirmed", character_id="char_a",
               snapshot=_snapshot({"tab1": 86, "tab2": 20}, 0)),
        _event("e10", "tx10", 10.0, "exalted_receipt", character_id="char_b",
               provenance_id="prov-b-1", source_type="monster_drop",
               currency_name="엑잘티드 오브", quantity=1, frame_digest=d_char_b,
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1}),
        _event("e11", "tx11", 11.0, "stash_confirmed", character_id="char_b",
               snapshot=_snapshot({"tab1": 87, "tab2": 20}, 0)),
    ])
    result = er.evaluate_evidence(tmp_path)
    assert result == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d_char_a: 1000, d_char_b: 1000},
        "total_points": 2000,
    }


def test_repurchase_resale_excluded_while_identical_name_earned_provenance_credited(tmp_path):
    d_buy = _digest("buy-hh")
    d_resale = _digest("resale-hh")
    d_earned_sale = _digest("earned-hh-sale")
    d_dup_sale = _digest("dup-earned-hh-sale")
    d_pre_sale = _digest("preexisting-sale")
    _write_events(tmp_path, [
        _event("e1", "tx1", 1.0, "baseline_snapshot",
               snapshot=_snapshot({"currency": 50}, 0),
               preexisting_lots=[{
                   "provenance_id": "lot-pre-1",
                   "item_name": "Headhunter",
                   "item_category": "unique",
                   "quantity": 1,
               }]),
        _event("e2", "tx2", 2.0, "exalted_spend",
               currency_name="Exalted Orb", quantity=5,
               spend_reason="trade_purchase",
               spend_evidence={"finalized": True, "item_name": "Headhunter"},
               frame_digest=d_buy,
               purchased_lot={
                   "provenance_id": "lot-buy-1",
                   "item_name": "Headhunter",
                   "item_category": "unique",
                   "quantity": 1,
               },
               snapshot=_snapshot({"currency": 45}, 0)),
        _event("e3", "tx3", 3.0, "exalted_receipt",
               provenance_id="rec-resale-1",
               source_type="finalized_sale",
               source_lot_provenance_id="lot-buy-1",
               finalized=True,
               currency_name="Exalted Orb", quantity=6,
               frame_digest=d_resale,
               receipt_evidence={"trade_completed": True, "inventory_before": 0, "inventory_after": 6}),
        _event("e4", "tx4", 4.0, "stash_confirmed",
               snapshot=_snapshot({"currency": 51}, 0)),
        _event("e5", "tx5", 5.0, "exalted_receipt",
               provenance_id="rec-pre-1",
               source_type="finalized_sale",
               source_lot_provenance_id="lot-pre-1",
               finalized=True,
               currency_name="Exalted Orb", quantity=3,
               frame_digest=d_pre_sale,
               receipt_evidence={"trade_completed": True, "inventory_before": 0, "inventory_after": 3}),
        _event("e6", "tx6", 6.0, "stash_confirmed",
               snapshot=_snapshot({"currency": 54}, 0)),
        _event("e7", "tx7", 7.0, "lot_acquired",
               provenance_id="lot-drop-1",
               item_name="Headhunter",
               item_category="unique",
               quantity=1,
               acquisition_source="monster_drop"),
        _event("e8", "tx8", 8.0, "exalted_receipt",
               provenance_id="rec-earned-1",
               source_type="finalized_sale",
               source_lot_provenance_id="lot-drop-1",
               finalized=True,
               currency_name="Exalted Orb", quantity=4,
               frame_digest=d_earned_sale,
               receipt_evidence={"trade_completed": True, "inventory_before": 0, "inventory_after": 4}),
        _event("e9", "tx9", 9.0, "stash_confirmed",
               snapshot=_snapshot({"currency": 58}, 0)),
        _event("e10", "tx10", 10.0, "exalted_receipt",
               provenance_id="rec-earned-dup",
               source_type="finalized_sale",
               source_lot_provenance_id="lot-drop-1",
               finalized=True,
               currency_name="Exalted Orb", quantity=4,
               frame_digest=d_dup_sale,
               receipt_evidence={"trade_completed": True, "inventory_before": 0, "inventory_after": 4}),
        _event("e11", "tx11", 11.0, "stash_confirmed",
               snapshot=_snapshot({"currency": 62}, 0)),
    ])
    result = er.evaluate_evidence(tmp_path)
    assert result == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d_buy: -5000, d_earned_sale: 4000},
        "total_points": -1000,
    }


def test_one_way_conversion_and_reject_protected_ambiguous_magic_verified_and_price_inference(tmp_path):
    d_conv = _digest("one-way-conv")
    d_bad1 = _digest("protected-widowhail")
    d_bad2 = _digest("protected-jewel")
    d_bad3 = _digest("magic-verified")
    d_bad4 = _digest("ambiguous-ocr")
    d_bad5 = _digest("partial-tabs")
    d_bad6 = _digest("price-infer")
    d_bad7 = _digest("reversible-conv")
    _write_events(tmp_path, [
        "not valid json {",
        _event("e1", "tx1", 1.0, "baseline_snapshot",
               snapshot=_snapshot({"currency": 20, "quad": 0}, 0)),
        _event("e2", "tx2", 2.0, "lot_acquired",
               provenance_id="lot-div-1", item_name="Divine Orb",
               item_category="currency", quantity=1, acquisition_source="monster_drop"),
        _event("e3", "tx3", 3.0, "lot_acquired",
               provenance_id="lot-prot-1", item_name="과부우박",
               item_category="unique", quantity=1, acquisition_source="monster_drop"),
        _event("e4", "tx4", 4.0, "lot_acquired",
               provenance_id="lot-jewel-1", item_name="Crimson Jewel",
               item_category="jewel", quantity=1, acquisition_source="monster_drop",
               socketed_jewel=True),
        _event("e5", "tx5", 5.0, "exalted_receipt",
               provenance_id="rec-prot-1", source_type="finalized_sale",
               source_lot_provenance_id="lot-prot-1", finalized=True,
               currency_name="Exalted Orb", quantity=2, frame_digest=d_bad1,
               receipt_evidence={"trade_completed": True, "inventory_before": 0, "inventory_after": 2}),
        _event("e6", "tx6", 6.0, "exalted_receipt",
               provenance_id="rec-jewel-1", source_type="finalized_sale",
               source_lot_provenance_id="lot-jewel-1", finalized=True,
               currency_name="Exalted Orb", quantity=2, frame_digest=d_bad2,
               receipt_evidence={"trade_completed": True, "inventory_before": 0, "inventory_after": 2}),
        {
            "schema_version": 1, "event_id": "e7", "transaction_id": "tx7",
            "timestamp": 7.0, "league": "Dawn", "account_id": "acct1", "character_id": "ranger_a",
            "event_type": "exalted_receipt", "verified": True, "exalted_delta": 5,
            "frame_digest": d_bad3,
        },
        _event("e8", "tx8", 8.0, "exalted_receipt",
               provenance_id="rec-ambig", source_type="monster_drop",
               currency_name="Exalted Orb", quantity=1, frame_digest=d_bad4,
               evidence=_evidence(conf=0.80, ambiguous=False),
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1}),
        _event("e8b", "tx8b", 8.5, "exalted_receipt",
               provenance_id="rec-ambig-2", source_type="monster_drop",
               currency_name="Exalted Orb", quantity=1, frame_digest=d_bad4,
               evidence=_evidence(conf=0.99, ambiguous=True),
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1}),
        _event("e9", "tx9", 9.0, "exalted_receipt",
               provenance_id="rec-price", source_type="monster_drop",
               currency_name="Divine Orb", estimated_exalted=15, quantity=1, frame_digest=d_bad6,
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1}),
        _event("e10", "tx10", 10.0, "exalted_receipt",
               provenance_id="rec-rev-conv", source_type="one_way_conversion",
               source_lot_provenance_id="lot-div-1", finalized=True, one_way_final=False,
               currency_name="Exalted Orb", quantity=3, frame_digest=d_bad7,
               receipt_evidence={"trade_completed": True, "inventory_before": 0, "inventory_after": 3}),
        _event("e11", "tx11", 11.0, "exalted_receipt",
               provenance_id="rec-ok-conv", source_type="one_way_conversion",
               source_lot_provenance_id="lot-div-1", finalized=True, one_way_final=True,
               currency_name="Exalted Orb", quantity=3, frame_digest=d_conv,
               receipt_evidence={"trade_completed": True, "inventory_before": 0, "inventory_after": 3}),
        _event("e12", "tx12", 12.0, "stash_confirmed",
               snapshot=_snapshot({"currency": 23}, 0, all_tabs_confirmed=False, expected_tab_count=2),
               frame_digest=d_bad5),
    ])
    before_full_scan = er.evaluate_evidence(tmp_path)
    assert before_full_scan["points_by_digest"] == {}
    assert before_full_scan["total_points"] == 0

    _write_events(tmp_path, [
        _event("e13", "tx13", 13.0, "stash_confirmed",
               snapshot=_snapshot({"currency": 23, "quad": 0}, 0, expected_tab_count=2)),
    ], append=True)
    after_full_scan = er.evaluate_evidence(tmp_path)
    assert after_full_scan == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d_conv: 3000},
        "total_points": 3000,
    }


def test_idempotent_restart_overlapping_action_frames_and_corrupt_ledger_fail_closed(tmp_path):
    d1 = _digest("frame-1")
    d1_overlap = _digest("frame-1-overlap")
    d2 = _digest("frame-2")
    batch1 = [
        _event("e1", "tx1", 1.0, "baseline_snapshot",
               snapshot=_snapshot({"currency": 10}, 0)),
        _event("e2", "tx2", 10.2, "exalted_receipt",
               provenance_id="prov-drop-1", source_type="monster_drop",
               currency_name="Exalted Orb", quantity=1, frame_digest=d1,
               session_id="s1", action_window=[9.8, 10.6],
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1}),
        _event("e2_ov", "tx2_ov", 10.4, "exalted_receipt",
               provenance_id="prov-drop-1-overlap", source_type="monster_drop",
               currency_name="Exalted Orb", quantity=1, frame_digest=d1_overlap,
               session_id="s1", action_window=[10.0, 10.8],
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1}),
        _event("e3", "tx3", 12.0, "stash_confirmed",
               snapshot=_snapshot({"currency": 11}, 0)),
    ]
    _write_events(tmp_path, batch1)
    first = er.evaluate_evidence(tmp_path)
    second = er.evaluate_evidence(tmp_path)
    assert first == second == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d1: 1000},
        "total_points": 1000,
    }

    batch2 = [
        batch1[1],
        batch1[3],
        _event("e4", "tx4", 20.0, "exalted_receipt",
               provenance_id="prov-drop-2", source_type="monster_drop",
               currency_name="Exalted Orb", quantity=2, frame_digest=d2,
               session_id="s2", action_window=[19.6, 20.4],
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 2}),
        _event("e5", "tx5", 25.0, "stash_confirmed",
               snapshot=_snapshot({"currency": 13}, 0)),
    ]
    _write_events(tmp_path, batch2)
    after_restart = er.evaluate_evidence(tmp_path)
    assert after_restart == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d1: 1000, d2: 2000},
        "total_points": 3000,
    }

    (tmp_path / er.LEDGER_FILENAME).write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        er.evaluate_evidence(tmp_path)


def test_partial_deposit_prebaseline_rejection_league_isolation_and_realistic_e2e(tmp_path):
    d_pre = _digest("pre-baseline-rejected")
    d_spend = _digest("map-device-spend-3")
    d_drop2 = _digest("partial-drop-2")
    d_other_league = _digest("standard-league-drop")
    d_e2e_sale = _digest("e2e-earned-sale")

    _write_events(tmp_path, [
        _event("e0", "tx0", 0.5, "exalted_receipt",
               provenance_id="prov-no-base", source_type="monster_drop",
               currency_name="Exalted Orb", quantity=1, frame_digest=d_pre,
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1}),
        _event("e1", "tx1", 1.0, "baseline_snapshot", league="Dawn", account_id="acct1",
               character_id="ranger_a", snapshot=_snapshot({"currency": 100, "quad": 0}, 0)),
        _event("e2", "tx2", 2.0, "exalted_spend", league="Dawn", account_id="acct1",
               character_id="ranger_a", currency_name="Exalted Orb", quantity=3,
               spend_reason="map_device", spend_evidence={"finalized": True},
               frame_digest=d_spend, snapshot=_snapshot({"currency": 97, "quad": 0}, 0)),
        _event("e3", "tx3", 3.0, "exalted_receipt", league="Dawn", account_id="acct1",
               character_id="ranger_a", provenance_id="prov-partial-2",
               source_type="monster_drop", currency_name="Exalted Orb", quantity=2,
               frame_digest=d_drop2,
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 2}),
        _event("e4", "tx4", 4.0, "stash_confirmed", league="Dawn", account_id="acct1",
               character_id="ranger_a", snapshot=_snapshot({"currency": 98, "quad": 0}, 1)),
        _event("e5", "tx5", 5.0, "stash_confirmed", league="Dawn", account_id="acct1",
               character_id="ranger_a", snapshot=_snapshot({"currency": 99, "quad": 0}, 0)),
        _event("e6", "tx6", 6.0, "baseline_snapshot", league="Standard", account_id="acct1",
               character_id="ranger_std", snapshot=_snapshot({"currency": 5}, 0)),
        _event("e7", "tx7", 7.0, "exalted_receipt", league="Standard", account_id="acct1",
               character_id="ranger_std", provenance_id="prov-std-1",
               source_type="monster_drop", currency_name="엑잘티드 오브", quantity=1,
               frame_digest=d_other_league,
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1},
               snapshot=_snapshot({"currency": 6}, 0)),
        _event("e8", "tx8", 8.0, "lot_acquired", league="Dawn", account_id="acct1",
               character_id="ranger_b", provenance_id="lot-ring-drop",
               item_name="Polcirkeln", item_category="unique", quantity=1,
               acquisition_source="monster_drop"),
        _event("e9", "tx9", 9.0, "exalted_receipt", league="Dawn", account_id="acct1",
               character_id="ranger_a", provenance_id="rec-ring-sale",
               source_type="finalized_sale", source_lot_provenance_id="lot-ring-drop",
               finalized=True, currency_name="Exalted Orb", quantity=2,
               frame_digest=d_e2e_sale,
               receipt_evidence={"trade_completed": True, "inventory_before": 0, "inventory_after": 2},
               snapshot=_snapshot({"currency": 101, "quad": 0}, 0)),
    ])

    result = er.evaluate_evidence(tmp_path)
    assert d_pre not in result["points_by_digest"]
    assert result == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {
            d_spend: -3000,
            d_drop2: 2000,
            d_other_league: 1000,
            d_e2e_sale: 2000,
        },
        "total_points": 2000,
    }
    assert sum(result["points_by_digest"].values()) == result["total_points"]
    assert all(
        er.is_valid_digest(k) and type(v) is int and v != 0 and v % 1000 == 0
        for k, v in result["points_by_digest"].items()
    )
    assert type(result["total_points"]) is int and result["total_points"] % 1000 == 0


def test_unattributed_spend_preserves_sidecar_sum_invariant_for_vision_policy(tmp_path):
    d_gain = _digest("below-peak-gain")
    _write_events(tmp_path, [
        _event("e1", "tx1", 1.0, "baseline_snapshot", snapshot=_snapshot({"currency": 100}, 0)),
        _event("e2", "tx2", 2.0, "exalted_spend", currency_name="Exalted Orb", quantity=3,
               spend_reason="crafting", spend_evidence={"finalized": True},
               frame_digest=None, snapshot=_snapshot({"currency": 97}, 0)),
        _event("e3", "tx3", 3.0, "exalted_receipt", provenance_id="prov-below-peak",
               source_type="monster_drop", currency_name="Exalted Orb", quantity=2,
               frame_digest=d_gain,
               receipt_evidence={"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 2},
               snapshot=_snapshot({"currency": 99}, 0)),
    ])
    result = er.evaluate_evidence(tmp_path)
    assert result == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d_gain: 2000},
        "total_points": 2000,
    }
    assert sum(result["points_by_digest"].values()) == result["total_points"]

