from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from play_runtime import exalted_rewards as er
from play_runtime import exalted_confirmations as ec


def _hex64(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _hex16(label: str) -> str:
    return _hex64(label)[:16]


def _write_baseline(
    root: Path,
    *,
    reported_count: int = 100,
    recorded_at: str = "2026-12-23T10:00:00+09:00",
    account: str | None = "acct1",
    league: str | None = "Dawn",
    extra: dict | None = None,
) -> Path:
    payload: dict = {
        "version": 1,
        "currency": "exalted",
        "source": "user_reported",
        "reported_count": reported_count,
        "initial_points": 0,
        "status": "pending_reconciliation",
        "recorded_at": recorded_at,
    }
    if account is not None:
        payload["account"] = account
    if league is not None:
        payload["league"] = league
    if extra:
        payload.update(extra)
    target = root / "exalted_user_baseline.json"
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return target


def _obs_record(
    obs_label: str,
    *,
    seq: int,
    recording_t: float,
    timestamp: float,
    iso_time: str,
    exalted_count: int | None,
    session_label: str = "rec-session-1",
    tab_label: str = "currency-tab-1",
    frame_label: str | None = None,
    event: str = "currency_observation",
    stash_kind: str = "personal_stash",
    tab_kind: str = "currency",
    currency: str = "exalted",
    currency_name: str | None = "Exalted Orb",
    corroborated: bool = True,
    corroboration_frames: int = 2,
    gear_unchanged: bool | None = True,
    insufficiency: list[str] | None = None,
    extra: dict | None = None,
) -> dict:
    obs_id = _hex16(obs_label)
    session_hash = _hex16(session_label)
    tab_hash = _hex16(f"{session_hash}:{tab_label}") if tab_label else None
    frame_digest = _hex64(frame_label or f"frame-{obs_label}")
    if insufficiency is None:
        insufficiency = ["single_tab_only", "unobserved_provenance"]
        if not corroborated:
            insufficiency.extend(["single_stack_only", "uncorroborated_single_read"])
    row = {
        "schema_version": 1,
        "event_id": obs_id,
        "transaction_id": obs_id,
        "timestamp": timestamp,
        "time": iso_time,
        "recording_t": recording_t,
        "seq": seq,
        "session_hash": session_hash,
        "observation_id": obs_id,
        "source": "manual_recording_readonly",
        "event_type": "unverified_observation",
        "event": event,
        "panels": ["inventory", "stash"],
        "stash_kind": stash_kind,
        "tab_kind": tab_kind,
        "tab_hash": tab_hash,
        "loot_category": "none",
        "currency": currency,
        "currency_name": currency_name,
        "observed_count": exalted_count,
        "exalted_count": exalted_count if currency == "exalted" else None,
        "observed_delta": None,
        "exalted_delta": None,
        "corroborated": corroborated,
        "observation_corroborated": corroborated,
        "corroboration_frames": corroboration_frames,
        "verified": False,
        "total_inventory_verified": False,
        "scope": "single_tab" if corroborated and tab_kind == "currency" else "single_stack_tooltip",
        "provenance": "unobserved",
        "insufficiency": list(insufficiency),
        "evidence": {
            "source_kind": "manual_recording_readonly",
            "ocr_ambiguous": not corroborated,
            "partial_ocr": True,
        },
        "snapshot": {
            "all_tabs_confirmed": False,
            "single_tab_only": True,
            "observed_tab_kind": tab_kind,
            "observed_tabs_count": 1,
        },
        "counts": {
            "bag_occupied_cells": 4,
            "bag_free_cells": 56,
            "observed_tabs_count": 1,
            "stack_changes_count": 0,
        },
        "gear_unchanged": gear_unchanged,
        "frame_hash": frame_digest[:16],
        "frame_digest": frame_digest,
        "evidence_crop": None,
        "evidence_crop_hash": None,
        "linked_observation_id": None,
    }
    if extra:
        row.update(extra)
    return row


def _write_jsonl(path: Path, rows: list, *, append: bool = False) -> Path:
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as stream:
        for item in rows:
            if isinstance(item, str):
                stream.write(item + "\n")
            else:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    return path


def _confirmation(
    *,
    event_id: str,
    transaction_id: str,
    provenance_id: str,
    direction: str,
    balance_before: int,
    balance_after: int,
    verified_amount: int,
    confirmed_at: str,
    before_obs_id: str | None,
    after_obs_id: str | None,
    frame_digest: str | None = None,
    include_frame_digest: bool = True,
    source_kind: str | None = None,
    evidence_id: str | None = None,
    evidence_kind: str | None = None,
    evidence_mode: str = "personal_tab_observations",
    league: str = "Dawn",
    account_id: str = "acct1",
    character_id: str = "ranger_a",
    currency_name: str = "Exalted Orb",
    source_extra: dict | None = None,
    final_extra: dict | None = None,
    trusted_receipt: dict | None = None,
    extra: dict | None = None,
) -> dict:
    if source_kind is None:
        source_kind = "crafting" if direction == "spend" else "monster_drop"
    if evidence_kind is None:
        if direction == "spend":
            evidence_kind = "finalized_consumption"
        elif source_kind == "finalized_sale":
            evidence_kind = "finalized_sale_receipt"
        elif source_kind == "one_way_conversion":
            evidence_kind = "one_way_conversion_receipt"
        else:
            evidence_kind = "earned_drop_receipt"

    source_provenance: dict = {
        "provenance_id": provenance_id,
        "kind": source_kind,
    }
    if source_extra:
        source_provenance.update(source_extra)

    final_evidence: dict = {
        "evidence_id": evidence_id or f"fe-{event_id}",
        "evidence_kind": evidence_kind,
        "finalized": True,
        "user_confirmed": True,
        "confirmed_at": confirmed_at,
        "currency_name": currency_name,
        "amount": verified_amount,
    }
    if direction == "spend":
        final_evidence["consumed"] = True
        final_evidence["is_withdrawal"] = False
    else:
        final_evidence["is_redeposit"] = False
        final_evidence["from_own_stash"] = False
        final_evidence["from_other_character"] = False
    if final_extra:
        final_evidence.update(final_extra)

    payload: dict = {
        "schema_version": 1,
        "event_id": event_id,
        "transaction_id": transaction_id,
        "league": league,
        "account_id": account_id,
        "character_id": character_id,
        "confirmation_source": "direct_user_confirmation",
        "user_confirmed": True,
        "permission_granted": True,
        "confirmed_at": confirmed_at,
        "evidence_mode": evidence_mode,
        "currency_name": currency_name,
        "direction": direction,
        "balance_before": balance_before,
        "balance_after": balance_after,
        "verified_amount": verified_amount,
        "before_observation_id": before_obs_id,
        "after_observation_id": after_obs_id,
        "source_provenance": source_provenance,
        "final_evidence": final_evidence,
    }
    if include_frame_digest:
        payload["frame_digest"] = frame_digest
    if trusted_receipt is not None:
        payload["trusted_receipt"] = trusted_receipt
    if extra:
        payload.update(extra)
    return payload


def _read_ledger(root: Path) -> dict:
    return json.loads((root / er.LEDGER_FILENAME).read_text(encoding="utf-8"))


def test_personal_tab_spend_3_then_unrelated_earned_gain_2_yields_minus_1000_readonly_and_idempotent(tmp_path):
    baseline_path = _write_baseline(tmp_path, reported_count=100, recorded_at="2026-12-23T10:00:00+09:00")
    obs1 = _obs_record(
        "obs-100",
        seq=2,
        recording_t=2.0,
        timestamp=1798000000.0,
        iso_time="2026-12-23T10:05:00+09:00",
        exalted_count=100,
    )
    obs2 = _obs_record(
        "obs-97",
        seq=4,
        recording_t=8.0,
        timestamp=1798000006.0,
        iso_time="2026-12-23T10:06:00+09:00",
        exalted_count=97,
    )
    obs3 = _obs_record(
        "obs-99",
        seq=6,
        recording_t=15.0,
        timestamp=1798000013.0,
        iso_time="2026-12-23T10:08:00+09:00",
        exalted_count=99,
    )
    ev_path = _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs1, obs2, obs3])

    without_confirm = er.evaluate_evidence(tmp_path)
    assert without_confirm["total_points"] == 0
    assert without_confirm["points_by_digest"] == {}

    conf_spend = _confirmation(
        event_id="uc-ev-1",
        transaction_id="uc-tx-1",
        provenance_id="uc-prov-spend-1",
        direction="spend",
        balance_before=100,
        balance_after=97,
        verified_amount=3,
        confirmed_at="2026-12-23T10:06:30+09:00",
        before_obs_id=obs1["observation_id"],
        after_obs_id=obs2["observation_id"],
        frame_digest=obs2["frame_digest"],
        source_kind="crafting",
    )
    conf_gain = _confirmation(
        event_id="uc-ev-2",
        transaction_id="uc-tx-2",
        provenance_id="uc-prov-drop-1",
        direction="gain",
        balance_before=97,
        balance_after=99,
        verified_amount=2,
        confirmed_at="2026-12-23T10:08:30+09:00",
        before_obs_id=obs2["observation_id"],
        after_obs_id=obs3["observation_id"],
        frame_digest=obs3["frame_digest"],
        source_kind="monster_drop",
        currency_name="엑잘티드 오브",
    )
    conf_path = _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, [conf_spend, conf_gain])

    baseline_before = baseline_path.read_text(encoding="utf-8")
    ev_before = ev_path.read_text(encoding="utf-8")
    conf_before = conf_path.read_text(encoding="utf-8")

    result = er.evaluate_evidence(tmp_path)
    assert result == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }

    assert baseline_path.read_text(encoding="utf-8") == baseline_before
    assert ev_path.read_text(encoding="utf-8") == ev_before
    assert conf_path.read_text(encoding="utf-8") == conf_before

    ledger = _read_ledger(tmp_path)
    scope_acct = ledger["accounts"].get("dawn::acct1")
    assert scope_acct is None or scope_acct["initialized"] is False
    scope = ledger[ec.LEDGER_SECTION_KEY]["scopes"]["dawn::acct1"]
    assert scope["current_balance"] == 99
    assert scope["net_points"] == -1000

    rerun = er.evaluate_evidence(tmp_path)
    assert rerun == result


def test_rejects_uncorroborated_guild_wrong_tab_diff_recording_gear_change_and_reversed_order(tmp_path):
    _write_baseline(tmp_path, reported_count=20, recorded_at="2026-12-23T10:00:00+09:00")

    base_ok = _obs_record(
        "ok-20",
        seq=2,
        recording_t=2.0,
        timestamp=1798000000.0,
        iso_time="2026-12-23T10:05:00+09:00",
        exalted_count=20,
    )
    bad_single_frame = _obs_record(
        "bad-1f",
        seq=4,
        recording_t=4.0,
        timestamp=1798000002.0,
        iso_time="2026-12-23T10:05:02+09:00",
        exalted_count=22,
        corroborated=False,
        corroboration_frames=1,
    )
    bad_guild = _obs_record(
        "bad-guild",
        seq=5,
        recording_t=5.0,
        timestamp=1798000003.0,
        iso_time="2026-12-23T10:05:03+09:00",
        exalted_count=22,
        stash_kind="guild_stash",
        insufficiency=["guild_stash_excluded", "single_tab_only"],
    )
    bad_tab_kind = _obs_record(
        "bad-tabkind",
        seq=6,
        recording_t=6.0,
        timestamp=1798000004.0,
        iso_time="2026-12-23T10:05:04+09:00",
        exalted_count=22,
        tab_kind="storage",
    )
    bad_diff_tab = _obs_record(
        "bad-difftab",
        seq=7,
        recording_t=7.0,
        timestamp=1798000005.0,
        iso_time="2026-12-23T10:05:05+09:00",
        exalted_count=22,
        tab_label="currency-tab-2",
    )
    bad_diff_session = _obs_record(
        "bad-diffsess",
        seq=8,
        recording_t=8.0,
        timestamp=1798000006.0,
        iso_time="2026-12-23T10:05:06+09:00",
        exalted_count=22,
        session_label="rec-session-OTHER",
    )
    bad_gear = _obs_record(
        "bad-gear",
        seq=9,
        recording_t=9.0,
        timestamp=1798000007.0,
        iso_time="2026-12-23T10:05:07+09:00",
        exalted_count=22,
        gear_unchanged=False,
        insufficiency=["gear_changed_or_unverified", "single_tab_only"],
    )
    earlier_ok = _obs_record(
        "earlier-22",
        seq=1,
        recording_t=1.0,
        timestamp=1797999999.0,
        iso_time="2026-12-23T10:04:59+09:00",
        exalted_count=22,
    )

    _write_jsonl(
        tmp_path / er.EVIDENCE_FILENAME,
        [base_ok, bad_single_frame, bad_guild, bad_tab_kind, bad_diff_tab, bad_diff_session, bad_gear, earlier_ok],
    )

    bad_targets = [
        ("c1", bad_single_frame),
        ("c2", bad_guild),
        ("c3", bad_tab_kind),
        ("c4", bad_diff_tab),
        ("c5", bad_diff_session),
        ("c6", bad_gear),
        ("c7", earlier_ok),
    ]
    confs = [
        _confirmation(
            event_id=f"ev-{tag}",
            transaction_id=f"tx-{tag}",
            provenance_id=f"prov-{tag}",
            direction="gain",
            balance_before=20,
            balance_after=22,
            verified_amount=2,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=base_ok["observation_id"],
            after_obs_id=target["observation_id"],
            frame_digest=target["frame_digest"],
        )
        for tag, target in bad_targets
    ]
    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, confs)

    result = er.evaluate_evidence(tmp_path)
    assert result["total_points"] == 0
    assert result["points_by_digest"] == {}


def test_rejects_foreign_frame_digest_stale_timestamps_and_missing_permission(tmp_path):
    _write_baseline(tmp_path, reported_count=50, recorded_at="2026-12-23T10:00:00+09:00")
    obs_pre = _obs_record(
        "pre-50",
        seq=1,
        recording_t=1.0,
        timestamp=1797999000.0,
        iso_time="2026-12-23T09:59:00+09:00",
        exalted_count=50,
    )
    obs1 = _obs_record(
        "ok-50",
        seq=2,
        recording_t=2.0,
        timestamp=1798000000.0,
        iso_time="2026-12-23T10:05:00+09:00",
        exalted_count=50,
    )
    obs2 = _obs_record(
        "ok-52",
        seq=4,
        recording_t=6.0,
        timestamp=1798000004.0,
        iso_time="2026-12-23T10:05:04+09:00",
        exalted_count=52,
    )
    foreign_ground = _obs_record(
        "foreign-ground",
        seq=5,
        recording_t=7.0,
        timestamp=1798000005.0,
        iso_time="2026-12-23T10:05:05+09:00",
        exalted_count=None,
        event="loot_label_observation",
        stash_kind="none",
        tab_kind="none",
        insufficiency=["ground_label_only", "pickup_unconfirmed"],
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs_pre, obs1, obs2, foreign_ground])

    confs = [
        _confirmation(
            event_id="bad-foreign-1",
            transaction_id="tx-f1",
            provenance_id="p-f1",
            direction="gain",
            balance_before=50,
            balance_after=52,
            verified_amount=2,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs1["observation_id"],
            after_obs_id=obs2["observation_id"],
            frame_digest=_hex64("fabricated-foreign-digest"),
        ),
        _confirmation(
            event_id="bad-foreign-2",
            transaction_id="tx-f2",
            provenance_id="p-f2",
            direction="gain",
            balance_before=50,
            balance_after=52,
            verified_amount=2,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs1["observation_id"],
            after_obs_id=obs2["observation_id"],
            frame_digest=foreign_ground["frame_digest"],
        ),
        _confirmation(
            event_id="bad-pre-baseline",
            transaction_id="tx-pre",
            provenance_id="p-pre",
            direction="gain",
            balance_before=50,
            balance_after=52,
            verified_amount=2,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs_pre["observation_id"],
            after_obs_id=obs2["observation_id"],
            frame_digest=obs2["frame_digest"],
        ),
        _confirmation(
            event_id="bad-naive-ts",
            transaction_id="tx-naive",
            provenance_id="p-naive",
            direction="gain",
            balance_before=50,
            balance_after=52,
            verified_amount=2,
            confirmed_at="2026-12-23T10:06:00",
            before_obs_id=obs1["observation_id"],
            after_obs_id=obs2["observation_id"],
            frame_digest=obs2["frame_digest"],
        ),
        _confirmation(
            event_id="bad-pre-confirm",
            transaction_id="tx-early-confirm",
            provenance_id="p-early",
            direction="gain",
            balance_before=50,
            balance_after=52,
            verified_amount=2,
            confirmed_at="2026-12-23T10:05:01+09:00",
            before_obs_id=obs1["observation_id"],
            after_obs_id=obs2["observation_id"],
            frame_digest=obs2["frame_digest"],
        ),
        _confirmation(
            event_id="bad-stale-confirm",
            transaction_id="tx-stale",
            provenance_id="p-stale",
            direction="gain",
            balance_before=50,
            balance_after=52,
            verified_amount=2,
            confirmed_at="2026-12-26T10:06:00+09:00",
            before_obs_id=obs1["observation_id"],
            after_obs_id=obs2["observation_id"],
            frame_digest=obs2["frame_digest"],
        ),
        _confirmation(
            event_id="bad-no-perm",
            transaction_id="tx-noperm",
            provenance_id="p-noperm",
            direction="gain",
            balance_before=50,
            balance_after=52,
            verified_amount=2,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs1["observation_id"],
            after_obs_id=obs2["observation_id"],
            frame_digest=obs2["frame_digest"],
            extra={"permission_granted": False},
        ),
        _confirmation(
            event_id="bad-auto-source",
            transaction_id="tx-auto",
            provenance_id="p-auto",
            direction="gain",
            balance_before=50,
            balance_after=52,
            verified_amount=2,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs1["observation_id"],
            after_obs_id=obs2["observation_id"],
            frame_digest=obs2["frame_digest"],
            extra={"confirmation_source": "ocr_auto"},
        ),
    ]
    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, confs)

    result = er.evaluate_evidence(tmp_path)
    assert result["total_points"] == 0
    assert result["points_by_digest"] == {}


def test_prevents_withdrawal_redeposit_purchased_resale_cross_char_exchange_loop_and_mismatch(tmp_path):
    _write_baseline(tmp_path, reported_count=40, recorded_at="2026-12-23T10:00:00+09:00")
    obs40 = _obs_record(
        "o40", seq=2, recording_t=2.0, timestamp=1797987900.0, iso_time="2026-12-23T10:05:00+09:00", exalted_count=40
    )
    obs35_w = _obs_record(
        "o35w", seq=3, recording_t=4.0, timestamp=1797987902.0, iso_time="2026-12-23T10:05:02+09:00", exalted_count=35
    )
    obs35 = _obs_record(
        "o35", seq=4, recording_t=5.0, timestamp=1797987903.0, iso_time="2026-12-23T10:05:03+09:00", exalted_count=35
    )
    obs32 = _obs_record(
        "o32", seq=6, recording_t=8.0, timestamp=1797987906.0, iso_time="2026-12-23T10:05:06+09:00", exalted_count=32
    )
    obs38 = _obs_record(
        "o38", seq=8, recording_t=11.0, timestamp=1797987909.0, iso_time="2026-12-23T10:05:09+09:00", exalted_count=38
    )
    obs34_mm = _obs_record(
        "o34mm", seq=9, recording_t=13.0, timestamp=1797987911.0, iso_time="2026-12-23T10:05:11+09:00", exalted_count=34
    )
    obs34 = _obs_record(
        "o34", seq=10, recording_t=14.0, timestamp=1797987912.0, iso_time="2026-12-23T10:05:12+09:00", exalted_count=34
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs40, obs35_w, obs35, obs32, obs38, obs34_mm, obs34])

    confs = [
        _confirmation(
            event_id="ev-withdraw",
            transaction_id="tx-withdraw",
            provenance_id="p-withdraw",
            direction="spend",
            balance_before=40,
            balance_after=35,
            verified_amount=5,
            confirmed_at="2026-12-23T10:05:10+09:00",
            before_obs_id=obs40["observation_id"],
            after_obs_id=obs35_w["observation_id"],
            frame_digest=obs35_w["frame_digest"],
            source_kind="withdrawal",
            final_extra={"consumed": False, "is_withdrawal": True},
        ),
        _confirmation(
            event_id="ev-buy",
            transaction_id="tx-buy",
            provenance_id="p-buy",
            direction="spend",
            balance_before=40,
            balance_after=35,
            verified_amount=5,
            confirmed_at="2026-12-23T10:05:15+09:00",
            before_obs_id=obs40["observation_id"],
            after_obs_id=obs35["observation_id"],
            frame_digest=obs35["frame_digest"],
            source_kind="trade_purchase",
            evidence_kind="finalized_purchase_receipt",
            source_extra={
                "purchased_lot": {
                    "provenance_id": "lot-bought-1",
                    "item_name": "Headhunter",
                    "item_category": "unique",
                    "quantity": 1,
                }
            },
        ),
        _confirmation(
            event_id="ev-exch-out",
            transaction_id="tx-exch-out",
            provenance_id="p-exch-out",
            direction="spend",
            balance_before=35,
            balance_after=32,
            verified_amount=3,
            confirmed_at="2026-12-23T10:05:20+09:00",
            before_obs_id=obs35["observation_id"],
            after_obs_id=obs32["observation_id"],
            frame_digest=obs32["frame_digest"],
            source_kind="currency_exchange",
            evidence_kind="finalized_exchange_outflow",
            source_extra={"exchange_lot_id": "exch-div-lot-1"},
        ),
        _confirmation(
            event_id="ev-resale-bought",
            transaction_id="tx-resale-bought",
            provenance_id="p-resale-bought",
            direction="gain",
            balance_before=32,
            balance_after=38,
            verified_amount=6,
            confirmed_at="2026-12-23T10:05:25+09:00",
            before_obs_id=obs32["observation_id"],
            after_obs_id=obs38["observation_id"],
            frame_digest=obs38["frame_digest"],
            source_kind="finalized_sale",
            source_extra={
                "source_lot_provenance_id": "lot-bought-1",
                "source_lot_acquisition": "monster_drop",
                "item_name": "Headhunter",
            },
        ),
        _confirmation(
            event_id="ev-exchange-loop",
            transaction_id="tx-exch-loop",
            provenance_id="p-exch-loop",
            direction="gain",
            balance_before=32,
            balance_after=38,
            verified_amount=6,
            confirmed_at="2026-12-23T10:05:26+09:00",
            before_obs_id=obs32["observation_id"],
            after_obs_id=obs38["observation_id"],
            frame_digest=obs38["frame_digest"],
            source_kind="one_way_conversion",
            source_extra={
                "source_lot_provenance_id": "exch-div-lot-1",
                "source_lot_acquisition": "monster_drop",
            },
            final_extra={"one_way_final": True},
        ),
        _confirmation(
            event_id="ev-cross-char",
            transaction_id="tx-cross-char",
            provenance_id="p-cross-char",
            direction="gain",
            balance_before=32,
            balance_after=38,
            verified_amount=6,
            confirmed_at="2026-12-23T10:05:27+09:00",
            before_obs_id=obs32["observation_id"],
            after_obs_id=obs38["observation_id"],
            frame_digest=obs38["frame_digest"],
            source_kind="monster_drop",
            source_extra={"from_character_id": "alt_char", "to_character_id": "ranger_a"},
        ),
        _confirmation(
            event_id="ev-redeposit",
            transaction_id="tx-redeposit",
            provenance_id="p-redeposit",
            direction="gain",
            balance_before=32,
            balance_after=38,
            verified_amount=6,
            confirmed_at="2026-12-23T10:05:28+09:00",
            before_obs_id=obs32["observation_id"],
            after_obs_id=obs38["observation_id"],
            frame_digest=obs38["frame_digest"],
            source_kind="monster_drop",
            final_extra={"is_redeposit": True},
        ),
        _confirmation(
            event_id="ev-protected",
            transaction_id="tx-protected",
            provenance_id="p-protected",
            direction="gain",
            balance_before=32,
            balance_after=38,
            verified_amount=6,
            confirmed_at="2026-12-23T10:05:29+09:00",
            before_obs_id=obs32["observation_id"],
            after_obs_id=obs38["observation_id"],
            frame_digest=obs38["frame_digest"],
            source_kind="finalized_sale",
            source_extra={
                "source_lot_provenance_id": "lot-widow",
                "source_lot_acquisition": "monster_drop",
                "item_name": "과부우박",
            },
        ),
        _confirmation(
            event_id="ev-mismatch-qty",
            transaction_id="tx-mismatch",
            provenance_id="p-mismatch",
            direction="gain",
            balance_before=32,
            balance_after=34,
            verified_amount=5,
            confirmed_at="2026-12-23T10:05:30+09:00",
            before_obs_id=obs32["observation_id"],
            after_obs_id=obs34_mm["observation_id"],
            frame_digest=obs34_mm["frame_digest"],
            source_kind="monster_drop",
        ),
        _confirmation(
            event_id="ev-legit-gain",
            transaction_id="tx-legit-gain",
            provenance_id="p-legit-gain",
            direction="gain",
            balance_before=32,
            balance_after=34,
            verified_amount=2,
            confirmed_at="2026-12-23T10:05:31+09:00",
            before_obs_id=obs32["observation_id"],
            after_obs_id=obs34["observation_id"],
            frame_digest=obs34["frame_digest"],
            source_kind="finalized_sale",
            source_extra={
                "source_lot_provenance_id": "lot-earned-ring-1",
                "source_lot_acquisition": "monster_drop",
                "item_name": "Rare Ring",
                "item_category": "ring_drop",
            },
        ),
    ]
    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, confs)

    result = er.evaluate_evidence(tmp_path)
    assert result == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
    ledger = _read_ledger(tmp_path)
    scope = ledger[ec.LEDGER_SECTION_KEY]["scopes"]["dawn::acct1"]
    assert scope["current_balance"] == 34
    assert scope["net_points"] == -6000


def test_trusted_user_receipt_mode_requires_full_details_and_never_uses_initial_number_alone(tmp_path):
    _write_baseline(tmp_path, reported_count=15, recorded_at="2026-12-23T10:00:00+09:00")
    nav_spend = _obs_record(
        "nav-spend",
        seq=2,
        recording_t=2.0,
        timestamp=1797987960.0,
        iso_time="2026-12-23T10:06:00+09:00",
        exalted_count=None,
        event="stash_observation",
        currency="none",
        currency_name=None,
        corroborated=False,
        corroboration_frames=0,
        insufficiency=["navigation_only", "no_currency_count_observed", "single_tab_only", "unobserved_provenance"],
    )
    nav_gain = _obs_record(
        "nav-gain",
        seq=4,
        recording_t=8.0,
        timestamp=1797988080.0,
        iso_time="2026-12-23T10:08:00+09:00",
        exalted_count=None,
        event="stash_observation",
        currency="none",
        currency_name=None,
        corroborated=False,
        corroboration_frames=0,
        insufficiency=["navigation_only", "no_currency_count_observed", "single_tab_only", "unobserved_provenance"],
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [nav_spend, nav_gain])

    bad_initial_only = _confirmation(
        event_id="rcpt-bad-init",
        transaction_id="tx-rcpt-init",
        provenance_id="p-rcpt-init",
        direction="gain",
        balance_before=0,
        balance_after=15,
        verified_amount=15,
        confirmed_at="2026-12-23T10:05:00+09:00",
        before_obs_id=None,
        after_obs_id=None,
        include_frame_digest=False,
        evidence_mode="trusted_user_receipt",
        trusted_receipt={
            "receipt_id": "rcpt-1",
            "user_confirmed": True,
            "full_details_confirmed": True,
            "receipt_source": "direct_user_receipt",
            "tab_scope": "personal_currency_tab",
            "tab_id": "personal-currency-main",
            "currency_name": "Exalted Orb",
            "direction": "gain",
            "balance_before": 0,
            "balance_after": 15,
            "verified_amount": 15,
            "transaction_summary": "initial baseline count",
            "confirmed_at": "2026-12-23T10:05:00+09:00",
            "initial_number_only": True,
        },
    )
    bad_foreign_digest = _confirmation(
        event_id="rcpt-bad-fd",
        transaction_id="tx-rcpt-fd",
        provenance_id="p-rcpt-fd",
        direction="spend",
        balance_before=15,
        balance_after=12,
        verified_amount=3,
        confirmed_at="2026-12-23T10:06:30+09:00",
        before_obs_id=None,
        after_obs_id=None,
        frame_digest=_hex64("unlinked-foreign-frame"),
        evidence_mode="trusted_user_receipt",
        trusted_receipt={
            "receipt_id": "rcpt-2",
            "user_confirmed": True,
            "full_details_confirmed": True,
            "receipt_source": "direct_user_receipt",
            "tab_scope": "personal_currency_tab",
            "tab_id": "personal-currency-main",
            "currency_name": "Exalted Orb",
            "direction": "spend",
            "balance_before": 15,
            "balance_after": 12,
            "verified_amount": 3,
            "transaction_summary": "crafted weapon 3 ex",
            "confirmed_at": "2026-12-23T10:06:30+09:00",
        },
    )
    ok_spend_receipt = _confirmation(
        event_id="rcpt-ok-spend",
        transaction_id="tx-rcpt-spend",
        provenance_id="p-rcpt-spend",
        direction="spend",
        balance_before=15,
        balance_after=12,
        verified_amount=3,
        confirmed_at="2026-12-23T10:07:00+09:00",
        before_obs_id=None,
        after_obs_id=None,
        frame_digest=nav_spend["frame_digest"],
        evidence_mode="trusted_user_receipt",
        extra={"linked_observation_id": nav_spend["observation_id"]},
        trusted_receipt={
            "receipt_id": "rcpt-3",
            "user_confirmed": True,
            "full_details_confirmed": True,
            "receipt_source": "direct_user_receipt",
            "tab_scope": "personal_currency_tab",
            "tab_id": "personal-currency-main",
            "currency_name": "Exalted Orb",
            "direction": "spend",
            "balance_before": 15,
            "balance_after": 12,
            "verified_amount": 3,
            "transaction_summary": "crafted bow slammed 3 exalted orbs",
            "confirmed_at": "2026-12-23T10:07:00+09:00",
        },
    )
    ok_gain_receipt = _confirmation(
        event_id="rcpt-ok-gain",
        transaction_id="tx-rcpt-gain",
        provenance_id="p-rcpt-gain",
        direction="gain",
        balance_before=12,
        balance_after=14,
        verified_amount=2,
        confirmed_at="2026-12-23T10:09:00+09:00",
        before_obs_id=None,
        after_obs_id=None,
        frame_digest=nav_gain["frame_digest"],
        evidence_mode="trusted_user_receipt",
        source_kind="monster_drop",
        extra={"linked_observation_id": nav_gain["observation_id"]},
        trusted_receipt={
            "receipt_id": "rcpt-4",
            "user_confirmed": True,
            "full_details_confirmed": True,
            "receipt_source": "user_confirmed_receipt",
            "tab_scope": "personal_currency_tab",
            "tab_id": "personal-currency-main",
            "currency_name": "Exalted Orb",
            "direction": "gain",
            "balance_before": 12,
            "balance_after": 14,
            "verified_amount": 2,
            "transaction_summary": "2 exalted orb drops deposited to personal currency tab",
            "confirmed_at": "2026-12-23T10:09:00+09:00",
        },
    )
    ok_unweighted_receipt = _confirmation(
        event_id="rcpt-ok-unweighted",
        transaction_id="tx-rcpt-unweighted",
        provenance_id="p-rcpt-unweighted",
        direction="gain",
        balance_before=14,
        balance_after=15,
        verified_amount=1,
        confirmed_at="2026-12-23T10:10:00+09:00",
        before_obs_id=None,
        after_obs_id=None,
        frame_digest=None,
        evidence_mode="trusted_user_receipt",
        source_kind="monster_drop",
        trusted_receipt={
            "receipt_id": "rcpt-5",
            "user_confirmed": True,
            "full_details_confirmed": True,
            "receipt_source": "user_confirmed_receipt",
            "tab_scope": "personal_currency_tab",
            "tab_id": "personal-currency-main",
            "currency_name": "Exalted Orb",
            "direction": "gain",
            "balance_before": 14,
            "balance_after": 15,
            "verified_amount": 1,
            "transaction_summary": "1 exalted orb drop without frame digest",
            "confirmed_at": "2026-12-23T10:10:00+09:00",
        },
    )
    _write_jsonl(
        tmp_path / ec.CONFIRMATIONS_FILENAME,
        [bad_initial_only, bad_foreign_digest, ok_spend_receipt, ok_gain_receipt, ok_unweighted_receipt],
    )

    result = er.evaluate_evidence(tmp_path)
    assert result == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
    ledger = _read_ledger(tmp_path)
    scope = ledger[ec.LEDGER_SECTION_KEY]["scopes"]["dawn::acct1"]
    assert scope["current_balance"] == 15
    assert scope["net_points"] == 0


def test_interoperates_with_existing_ledger_baseline_and_prevents_cross_path_double_award(tmp_path):
    d_prior_spend = _hex64("prior-all-tabs-spend")
    t_base = datetime.fromisoformat("2026-12-23T10:05:00+09:00").timestamp()
    _write_jsonl(
        tmp_path / er.EVIDENCE_FILENAME,
        [
            {
                "schema_version": 1,
                "event_id": "er-e1",
                "transaction_id": "er-tx1",
                "timestamp": t_base,
                "league": "Dawn",
                "account_id": "acct1",
                "character_id": "ranger_a",
                "event_type": "baseline_snapshot",
                "evidence": {"ocr_confidence": 0.99, "ocr_ambiguous": False, "source_kind": "ocr_stash_all_tabs"},
                "snapshot": {
                    "all_tabs_confirmed": True,
                    "stash_tabs": {"currency": 100},
                    "stash_total_exalted": 100,
                    "inventory_exalted": 0,
                },
            },
            {
                "schema_version": 1,
                "event_id": "er-e2",
                "transaction_id": "er-tx-spend-3",
                "timestamp": t_base + 10.0,
                "league": "Dawn",
                "account_id": "acct1",
                "character_id": "ranger_a",
                "event_type": "exalted_spend",
                "evidence": {"ocr_confidence": 0.99, "ocr_ambiguous": False, "source_kind": "ocr_stash_all_tabs"},
                "currency_name": "Exalted Orb",
                "quantity": 3,
                "spend_reason": "crafting",
                "spend_evidence": {"finalized": True},
                "frame_digest": d_prior_spend,
                "snapshot": {
                    "all_tabs_confirmed": True,
                    "stash_tabs": {"currency": 97},
                    "stash_total_exalted": 97,
                    "inventory_exalted": 0,
                },
            },
        ],
    )
    first = er.evaluate_evidence(tmp_path)
    assert first["total_points"] == -3000

    obs97 = _obs_record(
        "o97-ledger",
        seq=2,
        recording_t=2.0,
        timestamp=t_base + 60.0,
        iso_time="2026-12-23T10:06:00+09:00",
        exalted_count=97,
    )
    obs99 = _obs_record(
        "o99-ledger",
        seq=4,
        recording_t=6.0,
        timestamp=t_base + 64.0,
        iso_time="2026-12-23T10:06:04+09:00",
        exalted_count=99,
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs97, obs99], append=True)

    dup_prior_spend = _confirmation(
        event_id="uc-dup-prior",
        transaction_id="er-tx-spend-3",
        provenance_id="p-dup-prior",
        direction="spend",
        balance_before=97,
        balance_after=94,
        verified_amount=3,
        confirmed_at="2026-12-23T10:06:30+09:00",
        before_obs_id=None,
        after_obs_id=None,
        frame_digest=None,
        evidence_mode="trusted_user_receipt",
        trusted_receipt={
            "receipt_id": "rcpt-dup",
            "user_confirmed": True,
            "full_details_confirmed": True,
            "receipt_source": "direct_user_receipt",
            "tab_scope": "personal_currency_tab",
            "tab_id": "main-currency",
            "currency_name": "Exalted Orb",
            "direction": "spend",
            "balance_before": 97,
            "balance_after": 94,
            "verified_amount": 3,
            "transaction_summary": "duplicate of prior spend",
            "confirmed_at": "2026-12-23T10:06:30+09:00",
        },
    )
    fresh_gain = _confirmation(
        event_id="uc-gain-after-ledger",
        transaction_id="uc-tx-gain-2",
        provenance_id="uc-prov-gain-2",
        direction="gain",
        balance_before=97,
        balance_after=99,
        verified_amount=2,
        confirmed_at="2026-12-23T10:06:35+09:00",
        before_obs_id=obs97["observation_id"],
        after_obs_id=obs99["observation_id"],
        frame_digest=obs99["frame_digest"],
        source_kind="monster_drop",
    )
    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, [dup_prior_spend, fresh_gain])

    after_gain = er.evaluate_evidence(tmp_path)
    assert after_gain == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {
            d_prior_spend: -3000,
        },
        "total_points": -3000,
    }
    ledger = _read_ledger(tmp_path)
    scope = ledger[ec.LEDGER_SECTION_KEY]["scopes"]["dawn::acct1"]
    assert scope["current_balance"] == 99
    assert scope["net_points"] == 2000

    _write_jsonl(
        tmp_path / er.EVIDENCE_FILENAME,
        [
            {
                "schema_version": 1,
                "event_id": "er-e-replay",
                "transaction_id": "er-tx-replay-different",
                "timestamp": 1798000040.0,
                "league": "Dawn",
                "account_id": "acct1",
                "character_id": "ranger_a",
                "event_type": "exalted_receipt",
                "evidence": {"ocr_confidence": 0.99, "ocr_ambiguous": False, "source_kind": "ocr_stash_all_tabs"},
                "provenance_id": "er-prov-different",
                "source_type": "monster_drop",
                "currency_name": "Exalted Orb",
                "quantity": 2,
                "frame_digest": _hex64("er-double-attempt"),
                "receipt_evidence": {"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 2},
                "snapshot": {
                    "all_tabs_confirmed": True,
                    "stash_tabs": {"currency": 99},
                    "stash_total_exalted": 99,
                    "inventory_exalted": 0,
                },
            }
        ],
        append=True,
    )
    after_replay = er.evaluate_evidence(tmp_path)
    assert after_replay == after_gain


def test_fails_closed_on_conflicts_corrupt_baseline_and_permission_error(tmp_path):
    _write_baseline(tmp_path, reported_count=10, recorded_at="2026-12-23T10:00:00+09:00")
    obs10 = _obs_record(
        "c10", seq=2, recording_t=2.0, timestamp=1798000000.0, iso_time="2026-12-23T10:05:00+09:00", exalted_count=10
    )
    obs12 = _obs_record(
        "c12", seq=4, recording_t=5.0, timestamp=1798000003.0, iso_time="2026-12-23T10:05:03+09:00", exalted_count=12
    )
    obs13 = _obs_record(
        "c13", seq=6, recording_t=8.0, timestamp=1798000006.0, iso_time="2026-12-23T10:05:06+09:00", exalted_count=13
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs10, obs12, obs13])

    c_a = _confirmation(
        event_id="conflict-ev",
        transaction_id="tx-conflict-1",
        provenance_id="p-conflict-1",
        direction="gain",
        balance_before=10,
        balance_after=12,
        verified_amount=2,
        confirmed_at="2026-12-23T10:06:00+09:00",
        before_obs_id=obs10["observation_id"],
        after_obs_id=obs12["observation_id"],
        frame_digest=obs12["frame_digest"],
    )
    c_b = _confirmation(
        event_id="conflict-ev",
        transaction_id="tx-conflict-1",
        provenance_id="p-conflict-1",
        direction="gain",
        balance_before=10,
        balance_after=13,
        verified_amount=3,
        confirmed_at="2026-12-23T10:06:05+09:00",
        before_obs_id=obs10["observation_id"],
        after_obs_id=obs13["observation_id"],
        frame_digest=obs13["frame_digest"],
    )
    conf_path = _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, [c_a, c_b])
    assert er.evaluate_evidence(tmp_path)["total_points"] == 0

    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, [c_a])
    real_open = Path.open

    def deny_confirmations(self, *args, **kwargs):
        if self.name == ec.CONFIRMATIONS_FILENAME:
            raise PermissionError("access denied")
        return real_open(self, *args, **kwargs)

    with patch.object(Path, "open", deny_confirmations):
        assert er.evaluate_evidence(tmp_path)["total_points"] == 0

    (tmp_path / "exalted_user_baseline.json").write_text("{corrupt", encoding="utf-8")
    assert er.evaluate_evidence(tmp_path)["total_points"] == 0

    _write_baseline(tmp_path, reported_count=10, account="different_account", league="Dawn")
    assert er.evaluate_evidence(tmp_path)["total_points"] == 0

    _write_baseline(tmp_path, reported_count=10, account="acct1", league="Dawn")
    assert er.evaluate_evidence(tmp_path, current_league="OtherLeague")["total_points"] == 0

    obs12_conflict = dict(obs12, exalted_count=19, observed_count=19)
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs10, obs12, obs12_conflict])
    assert er.evaluate_evidence(tmp_path)["total_points"] == 0

    ledger_path = tmp_path / er.LEDGER_FILENAME
    bad_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    bad_ledger[ec.LEDGER_SECTION_KEY] = {"version": 999, "scopes": "bad"}
    ledger_path.write_text(json.dumps(bad_ledger), encoding="utf-8")
    with pytest.raises(ValueError):
        er.evaluate_evidence(tmp_path)

    assert conf_path.is_file()
