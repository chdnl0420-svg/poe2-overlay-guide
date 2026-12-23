from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest

from play_runtime import economy_evidence as econ
from play_runtime import exalted_baseline as eb
from play_runtime import exalted_rewards as er


def _write_baseline(
    root: Path,
    *,
    version=1,
    currency="exalted",
    source="user_reported",
    reported_count=7,
    initial_points=0,
    status="pending_reconciliation",
    recorded_at="2026-12-23T10:00:00+09:00",
    extra: dict | None = None,
) -> Path:
    payload = {
        "version": version,
        "currency": currency,
        "source": source,
        "reported_count": reported_count,
        "initial_points": initial_points,
        "status": status,
        "recorded_at": recorded_at,
    }
    if extra:
        payload.update(extra)
    target = root / eb.BASELINE_FILENAME
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target


def _verified_audit(
    *,
    total=7,
    account="mock_account_alpha",
    league="MockLeague",
    audited_at="2026-12-23T10:05:00+09:00",
    source="official_api_audit",
    scope="account_wide_total",
    account_wide=True,
    verified=True,
    complete=True,
    is_partial=False,
    is_current_league=True,
    currency="exalted",
    extra: dict | None = None,
) -> dict:
    audit = {
        "account": account,
        "league": league,
        "currency": currency,
        "verified_total": total,
        "audited_at": audited_at,
        "source": source,
        "scope": scope,
        "account_wide": account_wide,
        "verified": verified,
        "complete": complete,
        "is_partial": is_partial,
        "is_current_league": is_current_league,
    }
    if extra:
        audit.update(extra)
    return audit


def test_no_local_baseline_preserves_normal_behavior(tmp_path):
    loaded = eb.load_user_baseline(root=tmp_path)
    assert loaded.exists is False
    assert loaded.valid is True
    assert loaded.status == eb.STATUS_NO_BASELINE
    assert loaded.baseline is None

    result = eb.reconcile_user_baseline(
        _verified_audit(total=12),
        root=tmp_path,
        current_league="MockLeague",
    )
    assert result.status == eb.STATUS_NO_BASELINE
    assert result.has_baseline is False
    assert result.preserve_normal_behavior is True
    assert result.abstain is False
    assert result.should_seed_opening is False
    assert result.points_awarded == 0
    assert result.opening_count is None
    assert eb.build_opening_ledger_seed(result) is None


def test_matching_first_verified_account_wide_audit_reconciles_with_zero_points(tmp_path):
    _write_baseline(tmp_path, reported_count=13, recorded_at="2026-12-23T10:00:00+09:00")
    audit = _verified_audit(
        total=13,
        account="mock_account_1",
        league="MockLeague",
        audited_at="2026-12-23T10:01:00+09:00",
    )
    result = eb.reconcile_user_baseline(
        audit,
        root=tmp_path,
        current_league="MockLeague",
    )
    assert result.status == eb.STATUS_RECONCILED
    assert result.has_baseline is True
    assert result.reconciled is True
    assert result.abstain is False
    assert result.should_seed_opening is True
    assert result.opening_count == 13
    assert result.reported_count == 13
    assert result.audited_count == 13
    assert result.points_awarded == 0
    assert result.account == "mock_account_1"
    assert result.league == "MockLeague"

    seed = eb.build_opening_ledger_seed(result, audited_at="2026-12-23T10:01:00+09:00")
    assert seed is not None
    assert seed["opening_count"] == 13
    assert seed["initial_points"] == 0
    assert seed["points"] == 0
    assert seed["opening_verified"] is True
    assert seed["baseline_reconciled"] is True


def test_zero_reported_count_is_valid_nonnegative_baseline(tmp_path):
    _write_baseline(tmp_path, reported_count=0, recorded_at="2026-12-23T01:00:00Z")
    audit = _verified_audit(
        total=0,
        account="mock_zero_acct",
        league="MockLeague",
        audited_at="2026-12-23T01:00:00Z",
    )
    result = eb.reconcile_user_baseline(audit, root=tmp_path, current_league="MockLeague")
    assert result.status == eb.STATUS_RECONCILED
    assert result.should_seed_opening is True
    assert result.opening_count == 0
    assert result.points_awarded == 0


def test_missing_audit_abstains_and_preserves_pending_with_zero_score(tmp_path):
    _write_baseline(tmp_path, reported_count=9)
    result = eb.reconcile_user_baseline(None, root=tmp_path, current_league="MockLeague")
    assert result.status == eb.STATUS_PENDING
    assert result.abstain is True
    assert result.reconciled is False
    assert result.should_seed_opening is False
    assert result.opening_count is None
    assert result.reported_count == 9
    assert result.audited_count is None
    assert result.points_awarded == 0
    assert result.reason == "missing_audit"
    assert result.explanation


def test_mismatched_verified_total_abstains_with_explanation_and_no_score(tmp_path):
    _write_baseline(tmp_path, reported_count=11)
    audit = _verified_audit(total=15, account="mock_acct", league="MockLeague")
    result = eb.reconcile_user_baseline(audit, root=tmp_path, current_league="MockLeague")
    assert result.status == eb.STATUS_PENDING
    assert result.abstain is True
    assert result.reconciled is False
    assert result.should_seed_opening is False
    assert result.opening_count is None
    assert result.reported_count == 11
    assert result.audited_count == 15
    assert result.points_awarded == 0
    assert result.reason == "count_mismatch"
    assert "11" in result.explanation and "15" in result.explanation


def test_prior_verified_ledger_for_same_account_prevents_double_seed_or_reset(tmp_path):
    _write_baseline(tmp_path, reported_count=5)
    prior_ledger = {
        "accounts": {
            "mock_acct": {
                "account": "mock_acct",
                "league": "MockLeague",
                "opening_count": 5,
                "opening_verified": True,
                "baseline_reconciled": True,
                "points": 3,
            }
        }
    }
    audit = _verified_audit(total=9, account="mock_acct", league="MockLeague")
    result = eb.reconcile_user_baseline(
        audit,
        root=tmp_path,
        prior_ledger=prior_ledger,
        account="mock_acct",
        current_league="MockLeague",
    )
    assert result.status == eb.STATUS_ALREADY_SEEDED
    assert result.preserve_existing_ledger is True
    assert result.preserve_normal_behavior is True
    assert result.should_seed_opening is False
    assert result.abstain is False
    assert result.points_awarded == 0
    assert result.opening_count is None
    assert prior_ledger["accounts"]["mock_acct"]["opening_count"] == 5
    assert prior_ledger["accounts"]["mock_acct"]["points"] == 3


def test_prior_verified_ledger_for_other_account_does_not_block_current_account(tmp_path):
    _write_baseline(tmp_path, reported_count=6)
    prior_ledger = {
        "accounts": {
            "other_acct": {
                "account": "other_acct",
                "league": "MockLeague",
                "opening_count": 20,
                "opening_verified": True,
            }
        }
    }
    audit = _verified_audit(total=6, account="fresh_acct", league="MockLeague")
    result = eb.reconcile_user_baseline(
        audit,
        root=tmp_path,
        prior_ledger=prior_ledger,
        account="fresh_acct",
        current_league="MockLeague",
    )
    assert result.status == eb.STATUS_RECONCILED
    assert result.should_seed_opening is True
    assert result.opening_count == 6
    assert result.points_awarded == 0


@pytest.mark.parametrize(
    "bad_audit,expected_reason",
    [
        (True, "untrusted_raw_flag"),
        (7, "untrusted_raw_flag"),
        ({"verified": True, "verified_total": 7}, "untrusted_raw_flag"),
        (
            _verified_audit(total=7, source="ocr"),
            "untrusted_ocr_evidence",
        ),
        (
            _verified_audit(total=7, source="tooltip_ocr"),
            "untrusted_ocr_evidence",
        ),
        (
            _verified_audit(total=7, extra={"is_ocr": True}),
            "untrusted_ocr_evidence",
        ),
        (
            _verified_audit(total=7, source="raw_flag"),
            "untrusted_raw_flag",
        ),
        (
            _verified_audit(total=7, extra={"raw_flag": True}),
            "untrusted_raw_flag",
        ),
        (
            _verified_audit(total=7, source="client_log"),
            "untrusted_evidence_source",
        ),
        (
            _verified_audit(total=7, source="user_reported"),
            "untrusted_evidence_source",
        ),
        (
            _verified_audit(total=7, verified=False),
            "unverified_audit",
        ),
        (
            _verified_audit(total=7, account_wide=False, scope="stash_tab"),
            "incomplete_audit_scope",
        ),
        (
            _verified_audit(total=7, is_partial=True),
            "incomplete_audit_scope",
        ),
        (
            _verified_audit(total=7, complete=False),
            "incomplete_audit_scope",
        ),
        (
            _verified_audit(total=7, league="OldLeague", is_current_league=False),
            "unrelated_or_old_league",
        ),
        (
            _verified_audit(total=7, league="MockLeague", extra={"league_status": "archived"}),
            "unrelated_or_old_league",
        ),
        (
            _verified_audit(total=7, audited_at="2026-12-23T09:59:59+09:00"),
            "pre_report_evidence",
        ),
        (
            _verified_audit(total=7, audited_at="2026-12-23T00:59:59Z"),
            "pre_report_evidence",
        ),
        (
            _verified_audit(total=7, audited_at="2026-12-23T10:05:00"),
            "ambiguous_audit_timestamp",
        ),
        (
            _verified_audit(total=7, currency="chaos"),
            "currency_mismatch",
        ),
        (
            _verified_audit(total=True),
            "missing_verified_total",
        ),
    ],
)
def test_untrusted_stale_partial_or_wrong_league_evidence_abstains(
    tmp_path, bad_audit, expected_reason
):
    _write_baseline(tmp_path, reported_count=7, recorded_at="2026-12-23T10:00:00+09:00")
    result = eb.reconcile_user_baseline(
        bad_audit,
        root=tmp_path,
        current_league="MockLeague",
    )
    assert result.status == eb.STATUS_PENDING
    assert result.abstain is True
    assert result.reconciled is False
    assert result.should_seed_opening is False
    assert result.opening_count is None
    assert result.points_awarded == 0
    assert result.reason == expected_reason


def test_cross_timezone_post_report_timestamp_matches(tmp_path):
    _write_baseline(tmp_path, reported_count=4, recorded_at="2026-12-23T10:00:00+09:00")
    audit = _verified_audit(
        total=4,
        account="tz_acct",
        league="MockLeague",
        audited_at="2026-12-23T01:00:01Z",
    )
    result = eb.reconcile_user_baseline(audit, root=tmp_path, current_league="MockLeague")
    assert result.status == eb.STATUS_RECONCILED
    assert result.opening_count == 4
    assert result.points_awarded == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"version": 2},
        {"version": True},
        {"currency": "divine"},
        {"source": "ocr"},
        {"reported_count": -1},
        {"reported_count": True},
        {"reported_count": 3.5},
        {"reported_count": "5"},
        {"initial_points": 1},
        {"initial_points": False},
        {"status": "reconciled"},
        {"recorded_at": "2026-12-23"},
        {"recorded_at": "not-a-date"},
    ],
)
def test_invalid_baseline_schema_fails_closed_with_zero_points(tmp_path, overrides):
    _write_baseline(tmp_path, **overrides)
    audit = _verified_audit(total=7, account="mock_acct", league="MockLeague")
    result = eb.reconcile_user_baseline(audit, root=tmp_path, current_league="MockLeague")
    assert result.status == eb.STATUS_INVALID_BASELINE
    assert result.abstain is True
    assert result.should_seed_opening is False
    assert result.opening_count is None
    assert result.points_awarded == 0


def test_corrupt_baseline_json_fails_closed_and_does_not_mutate_file(tmp_path):
    target = tmp_path / eb.BASELINE_FILENAME
    raw = "{corrupt json"
    target.write_text(raw, encoding="utf-8")
    result = eb.reconcile_user_baseline(
        _verified_audit(total=7),
        root=tmp_path,
        current_league="MockLeague",
    )
    assert result.status == eb.STATUS_INVALID_BASELINE
    assert result.abstain is True
    assert result.points_awarded == 0
    assert target.read_text(encoding="utf-8") == raw


def test_result_invariant_forbids_nonzero_points():
    with pytest.raises(ValueError):
        eb.BaselineReconciliationResult(
            status=eb.STATUS_RECONCILED,
            has_baseline=True,
            reconciled=True,
            abstain=False,
            should_seed_opening=True,
            preserve_normal_behavior=False,
            preserve_existing_ledger=False,
            opening_count=10,
            reported_count=10,
            audited_count=10,
            points_awarded=1,
            account="mock_acct",
            league="MockLeague",
            reason="baseline_reconciled",
            explanation="invalid",
        )


def test_baseline_file_is_never_modified_by_reconciliation(tmp_path):
    target = _write_baseline(tmp_path, reported_count=8)
    before = target.read_text(encoding="utf-8")
    result = eb.reconcile_user_baseline(
        _verified_audit(total=8, league="MockLeague"),
        root=tmp_path,
        current_league="MockLeague",
    )
    assert result.status == eb.STATUS_RECONCILED
    assert target.read_text(encoding="utf-8") == before


def test_unverified_league_without_current_league_context_abstains(tmp_path):
    _write_baseline(tmp_path, reported_count=8)
    audit = _verified_audit(total=8, league="UnknownLeague", is_current_league=None)
    result = eb.reconcile_user_baseline(audit, root=tmp_path, current_league=None)
    assert result.status == eb.STATUS_PENDING
    assert result.abstain is True
    assert result.reason == "unverified_league"
    assert result.points_awarded == 0


def test_nested_currency_totals_map_supported_for_evidence_compatibility(tmp_path):
    _write_baseline(tmp_path, reported_count=6)
    audit = {
        "account_name": "nested_acct",
        "league_name": "MockLeague",
        "totals": {"exalted": 6, "chaos": 42},
        "observed_at": "2026-12-23T10:15:00+09:00",
        "evidence_source": "official_account_audit",
        "audit_scope": "account_wide",
        "is_verified": True,
        "is_complete": True,
        "is_current_league": True,
    }
    result = eb.reconcile_user_baseline(audit, root=tmp_path, current_league="MockLeague")
    assert result.status == eb.STATUS_RECONCILED
    assert result.opening_count == 6
    assert result.points_awarded == 0


def test_economy_evidence_readonly_records_never_establish_opening(tmp_path):
    _write_baseline(tmp_path, reported_count=12, recorded_at="2026-12-23T10:00:00+09:00")
    router = econ.EvidenceRouter(session_id="baseline-compat-session")
    router.route_panel(
        t=1.0,
        panels=["inventory", "stash"],
        stash_kind="personal_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=("엑잘티드 오브", 12),
        bag_occupied=2,
        bag_free=58,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=None,
        frame_hash="aaaa000000000001",
    )
    rows = router.route_panel(
        t=1.4,
        panels=["inventory", "stash"],
        stash_kind="personal_stash",
        raw_tab_name="화폐",
        observed_tabs_count=1,
        currency_read=("엑잘티드 오브", 12),
        bag_occupied=2,
        bag_free=58,
        changed_stack_count=0,
        gear_unchanged=True,
        gold_observed=None,
        frame_hash="aaaa000000000002",
    )
    assert len(rows) == 1
    result = eb.reconcile_user_baseline(
        rows[0],
        root=tmp_path,
        account="mock_acct",
        current_league="MockLeague",
    )
    assert result.status == eb.STATUS_PENDING
    assert result.abstain is True
    assert result.should_seed_opening is False
    assert result.points_awarded == 0
    assert result.reason == "untrusted_ocr_evidence"

    forged = econ.sanitize_record(
        {
            **rows[0],
            "verified": True,
            "total_inventory_verified": True,
            "insufficiency": [],
            "time": "2026-12-23T10:05:00+09:00",
        }
    )
    forged_result = eb.reconcile_user_baseline(
        forged,
        root=tmp_path,
        account="mock_acct",
        current_league="MockLeague",
    )
    assert forged_result.status == eb.STATUS_PENDING
    assert forged_result.abstain is True
    assert forged_result.should_seed_opening is False
    assert forged_result.points_awarded == 0
    assert forged_result.reason == "untrusted_ocr_evidence"


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _write_reward_events(root: Path, events: list[dict], *, append: bool = False) -> Path:
    path = root / er.EVIDENCE_FILENAME
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as stream:
        for item in events:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    return path


def _reward_snapshot(stash_tabs: dict[str, int], inventory_exalted: int, *, char_invs: dict[str, int] | None = None) -> dict:
    snap = {
        "all_tabs_confirmed": True,
        "stash_tabs": dict(stash_tabs),
        "stash_total_exalted": sum(stash_tabs.values()),
        "inventory_exalted": inventory_exalted,
    }
    if char_invs is not None:
        snap["character_inventories"] = dict(char_invs)
    return snap


def _reward_baseline_event(
    event_id: str,
    tx_id: str,
    ts: float,
    *,
    league: str = "MockLeague",
    account_id: str = "mock_acct",
    character_id: str = "ranger_a",
    source_kind: str = "official_account_wide_audit",
    stash_tabs: dict[str, int] | None = None,
    inventory_exalted: int = 0,
    char_invs: dict[str, int] | None = None,
    verified: bool = True,
    account_wide: bool = True,
    is_current_league: bool = True,
    extra: dict | None = None,
) -> dict:
    tabs = {"currency": 10} if stash_tabs is None else stash_tabs
    invs = {character_id: inventory_exalted} if char_invs is None else char_invs
    row = {
        "schema_version": 1,
        "event_id": event_id,
        "transaction_id": tx_id,
        "timestamp": ts,
        "league": league,
        "account_id": account_id,
        "character_id": character_id,
        "event_type": "baseline_snapshot",
        "verified": verified,
        "account_wide": account_wide,
        "is_current_league": is_current_league,
        "evidence": {
            "ocr_confidence": 1.0,
            "ocr_ambiguous": False,
            "source_kind": source_kind,
        },
        "snapshot": _reward_snapshot(tabs, inventory_exalted, char_invs=invs),
    }
    if extra:
        row.update(extra)
    return row


def _read_ledger(root: Path) -> dict:
    return json.loads((root / er.LEDGER_FILENAME).read_text(encoding="utf-8"))


def test_rewards_without_local_baseline_preserves_normal_behavior(tmp_path):
    d1 = _digest("normal-drop")
    _write_reward_events(
        tmp_path,
        [
            {
                "schema_version": 1,
                "event_id": "e1",
                "transaction_id": "tx1",
                "timestamp": 1.0,
                "league": "MockLeague",
                "account_id": "mock_acct",
                "character_id": "ranger_a",
                "event_type": "baseline_snapshot",
                "evidence": {
                    "ocr_confidence": 0.99,
                    "ocr_ambiguous": False,
                    "source_kind": "ocr_stash_all_tabs",
                },
                "snapshot": _reward_snapshot({"currency": 10}, 0),
            },
            {
                "schema_version": 1,
                "event_id": "e2",
                "transaction_id": "tx2",
                "timestamp": 2.0,
                "league": "MockLeague",
                "account_id": "mock_acct",
                "character_id": "ranger_a",
                "event_type": "exalted_receipt",
                "provenance_id": "prov-1",
                "source_type": "monster_drop",
                "currency_name": "Exalted Orb",
                "quantity": 1,
                "frame_digest": d1,
                "evidence": {
                    "ocr_confidence": 0.99,
                    "ocr_ambiguous": False,
                    "source_kind": "ocr_stash_all_tabs",
                },
                "receipt_evidence": {"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1},
                "snapshot": _reward_snapshot({"currency": 11}, 0),
            },
        ],
    )
    sidecar = er.evaluate_evidence(tmp_path)
    assert sidecar == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d1: 1000},
        "total_points": 1000,
    }
    ledger = _read_ledger(tmp_path)
    assert "baseline_reconciliation" not in ledger


def test_rewards_with_pending_baseline_and_no_audit_abstains_with_zero_score(tmp_path):
    _write_baseline(tmp_path, reported_count=14, recorded_at="2026-12-23T10:00:00+00:00")
    sidecar = er.evaluate_evidence(tmp_path)
    assert sidecar == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
    ledger = _read_ledger(tmp_path)
    rec = ledger["baseline_reconciliation"]
    assert rec["status"] == eb.STATUS_PENDING
    assert rec["abstain"] is True
    assert rec["reason"] == "missing_audit"
    assert rec["points_awarded"] == 0
    assert rec["explanation"]


def test_rewards_with_baseline_rejects_ocr_prereport_old_league_and_mismatch_without_scoring(tmp_path):
    _write_baseline(tmp_path, reported_count=12, recorded_at="2026-12-23T10:00:00+00:00")
    d_drop = _digest("blocked-drop")
    post_report_ts = 1798020300.0
    pre_report_ts = 1798019900.0
    _write_reward_events(
        tmp_path,
        [
            _reward_baseline_event(
                "e-ocr", "tx-ocr", post_report_ts,
                source_kind="ocr_stash_all_tabs",
                stash_tabs={"currency": 12},
            ),
            _reward_baseline_event(
                "e-pre", "tx-pre", pre_report_ts,
                source_kind="official_account_wide_audit",
                stash_tabs={"currency": 12},
            ),
            _reward_baseline_event(
                "e-old", "tx-old", post_report_ts + 1.0,
                league="OldLeague",
                is_current_league=False,
                stash_tabs={"currency": 12},
            ),
            _reward_baseline_event(
                "e-mis", "tx-mis", post_report_ts + 2.0,
                stash_tabs={"currency": 15},
            ),
            {
                "schema_version": 1,
                "event_id": "e-drop",
                "transaction_id": "tx-drop",
                "timestamp": post_report_ts + 5.0,
                "league": "MockLeague",
                "account_id": "mock_acct",
                "character_id": "ranger_a",
                "event_type": "exalted_receipt",
                "provenance_id": "prov-blocked",
                "source_type": "monster_drop",
                "currency_name": "Exalted Orb",
                "quantity": 1,
                "frame_digest": d_drop,
                "evidence": {
                    "ocr_confidence": 0.99,
                    "ocr_ambiguous": False,
                    "source_kind": "ocr_stash_all_tabs",
                },
                "receipt_evidence": {"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1},
                "snapshot": _reward_snapshot({"currency": 16}, 0),
            },
        ],
    )
    sidecar = er.evaluate_evidence(tmp_path)
    assert sidecar["total_points"] == 0
    assert sidecar["points_by_digest"] == {}
    ledger = _read_ledger(tmp_path)
    acct = ledger["accounts"]["mockleague::mock_acct"]
    assert acct["initialized"] is False
    assert acct["baseline_reconciliation"]["status"] == eb.STATUS_PENDING
    assert acct["baseline_reconciliation"]["reason"] == "count_mismatch"
    assert acct["baseline_reconciliation"]["points_awarded"] == 0


def test_rewards_reconciles_matching_audit_at_zero_then_scores_only_new_gains_and_never_reseeds(tmp_path):
    _write_baseline(tmp_path, reported_count=12, recorded_at="2026-12-23T10:00:00+00:00")
    d_new = _digest("post-reconcile-drop")
    post_ts = 1798020300.0
    _write_reward_events(
        tmp_path,
        [
            _reward_baseline_event(
                "e-audit", "tx-audit", post_ts,
                stash_tabs={"currency": 11, "quad": 0},
                inventory_exalted=1,
                char_invs={"ranger_a": 1},
            ),
        ],
    )
    opening_sidecar = er.evaluate_evidence(tmp_path)
    assert opening_sidecar["total_points"] == 0
    assert opening_sidecar["points_by_digest"] == {}
    ledger_after_open = _read_ledger(tmp_path)
    acct_open = ledger_after_open["accounts"]["mockleague::mock_acct"]
    assert acct_open["initialized"] is True
    assert acct_open["committed_combined_total"] == 12
    assert acct_open["baseline_reconciliation"]["status"] == eb.STATUS_RECONCILED
    assert acct_open["baseline_reconciliation"]["points_awarded"] == 0

    _write_reward_events(
        tmp_path,
        [
            {
                "schema_version": 1,
                "event_id": "e-gain",
                "transaction_id": "tx-gain",
                "timestamp": post_ts + 10.0,
                "league": "MockLeague",
                "account_id": "mock_acct",
                "character_id": "ranger_a",
                "event_type": "exalted_receipt",
                "provenance_id": "prov-post-open",
                "source_type": "monster_drop",
                "currency_name": "Exalted Orb",
                "quantity": 2,
                "frame_digest": d_new,
                "evidence": {
                    "ocr_confidence": 0.99,
                    "ocr_ambiguous": False,
                    "source_kind": "ocr_stash_all_tabs",
                },
                "receipt_evidence": {"pickup_confirmed": True, "inventory_before": 1, "inventory_after": 3},
                "snapshot": _reward_snapshot({"currency": 13, "quad": 0}, 1, char_invs={"ranger_a": 1}),
            },
            _reward_baseline_event(
                "e-reseed-attempt", "tx-reseed-attempt", post_ts + 20.0,
                stash_tabs={"currency": 99},
                inventory_exalted=0,
                char_invs={"ranger_a": 0},
            ),
        ],
        append=True,
    )
    after_gain = er.evaluate_evidence(tmp_path)
    assert after_gain == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d_new: 2000},
        "total_points": 2000,
    }
    ledger_final = _read_ledger(tmp_path)
    acct_final = ledger_final["accounts"]["mockleague::mock_acct"]
    assert acct_final["committed_combined_total"] == 14
    assert acct_final["committed_stash_total"] == 13


def test_rewards_preserves_existing_prior_verified_ledger_without_reseeding_or_reset(tmp_path):
    d_old = _digest("prior-gain")
    d_new = _digest("subsequent-gain")
    _write_reward_events(
        tmp_path,
        [
            {
                "schema_version": 1,
                "event_id": "e-init",
                "transaction_id": "tx-init",
                "timestamp": 100.0,
                "league": "MockLeague",
                "account_id": "mock_acct",
                "character_id": "ranger_a",
                "event_type": "baseline_snapshot",
                "evidence": {
                    "ocr_confidence": 0.99,
                    "ocr_ambiguous": False,
                    "source_kind": "ocr_stash_all_tabs",
                },
                "snapshot": _reward_snapshot({"currency": 20}, 0),
            },
            {
                "schema_version": 1,
                "event_id": "e-first-drop",
                "transaction_id": "tx-first-drop",
                "timestamp": 110.0,
                "league": "MockLeague",
                "account_id": "mock_acct",
                "character_id": "ranger_a",
                "event_type": "exalted_receipt",
                "provenance_id": "prov-old",
                "source_type": "monster_drop",
                "currency_name": "Exalted Orb",
                "quantity": 2,
                "frame_digest": d_old,
                "evidence": {
                    "ocr_confidence": 0.99,
                    "ocr_ambiguous": False,
                    "source_kind": "ocr_stash_all_tabs",
                },
                "receipt_evidence": {"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 2},
                "snapshot": _reward_snapshot({"currency": 22}, 0),
            },
        ],
    )
    prior_sidecar = er.evaluate_evidence(tmp_path)
    assert prior_sidecar["total_points"] == 2000

    _write_baseline(tmp_path, reported_count=99, recorded_at="2026-12-23T10:00:00+00:00")
    post_ts = 1798020500.0
    _write_reward_events(
        tmp_path,
        [
            _reward_baseline_event(
                "e-dup-base", "tx-dup-base", post_ts,
                stash_tabs={"currency": 99},
                inventory_exalted=0,
                char_invs={"ranger_a": 0},
            ),
            {
                "schema_version": 1,
                "event_id": "e-next-drop",
                "transaction_id": "tx-next-drop",
                "timestamp": post_ts + 5.0,
                "league": "MockLeague",
                "account_id": "mock_acct",
                "character_id": "ranger_a",
                "event_type": "exalted_receipt",
                "provenance_id": "prov-next",
                "source_type": "monster_drop",
                "currency_name": "Exalted Orb",
                "quantity": 1,
                "frame_digest": d_new,
                "evidence": {
                    "ocr_confidence": 0.99,
                    "ocr_ambiguous": False,
                    "source_kind": "ocr_stash_all_tabs",
                },
                "receipt_evidence": {"pickup_confirmed": True, "inventory_before": 0, "inventory_after": 1},
                "snapshot": _reward_snapshot({"currency": 23}, 0),
            },
        ],
        append=True,
    )
    after = er.evaluate_evidence(tmp_path)
    assert after == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d_old: 2000, d_new: 1000},
        "total_points": 3000,
    }
    ledger = _read_ledger(tmp_path)
    acct = ledger["accounts"]["mockleague::mock_acct"]
    assert acct["committed_combined_total"] == 23
    assert acct["baseline_reconciliation"]["status"] == eb.STATUS_ALREADY_SEEDED
    assert acct["baseline_reconciliation"]["preserve_existing_ledger"] is True
    assert acct["baseline_reconciliation"]["points_awarded"] == 0


def test_snapshot_without_full_character_inventories_cannot_bypass_via_explicit_total(tmp_path):
    _write_baseline(tmp_path, reported_count=12, recorded_at="2026-12-23T10:00:00+00:00")
    audit = _verified_audit(
        total=12,
        account="mock_acct",
        league="MockLeague",
        audited_at="2026-12-23T10:05:00+00:00",
        extra={
            "snapshot": {
                "all_tabs_confirmed": True,
                "stash_tabs": {"currency": 10},
                "stash_total_exalted": 10,
                "inventory_exalted": 0,
            }
        },
    )
    result = eb.reconcile_user_baseline(audit, root=tmp_path, current_league="MockLeague")
    assert result.status == eb.STATUS_PENDING
    assert result.abstain is True
    assert result.reason == "missing_verified_total"
    assert result.points_awarded == 0




