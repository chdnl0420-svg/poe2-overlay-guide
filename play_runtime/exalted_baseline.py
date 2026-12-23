from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any


BASELINE_FILENAME = "exalted_user_baseline.json"
BASELINE_SCHEMA_VERSION = 1
BASELINE_CURRENCY = "exalted"
BASELINE_SOURCE = "user_reported"

STATUS_NO_BASELINE = "no_baseline"
STATUS_PENDING = "pending_reconciliation"
STATUS_RECONCILED = "reconciled"
STATUS_ALREADY_SEEDED = "already_seeded"
STATUS_INVALID_BASELINE = "invalid_baseline"

TRUSTED_AUDIT_SOURCES = frozenset(
    {
        "official_api",
        "official_api_audit",
        "official_account_audit",
        "official_account_wide_audit",
        "account_wide_audit",
        "account_wide_api_audit",
        "account_wide_total_audit",
        "verified_account_audit",
        "verified_account_wide_audit",
        "verified_api_audit",
        "poe_official_api",
        "poe_oauth_account_audit",
        "ggg_official_api",
    }
)

OCR_SOURCE_TOKENS = (
    "ocr",
    "vision",
    "screenshot",
    "tooltip",
    "screen_read",
    "manual_recording",
    "visual",
)

RAW_FLAG_SOURCE_TOKENS = (
    "raw_flag",
    "boolean_flag",
    "magic_flag",
    "override_flag",
    "mock_flag",
    "manual_flag",
    "flag_only",
)

ACCOUNT_WIDE_SCOPES = frozenset(
    {
        "account_wide",
        "account_wide_total",
        "full_account",
        "account_total",
        "all_tabs_and_characters",
    }
)

PARTIAL_SCOPES = frozenset(
    {
        "single_stack_tooltip",
        "single_tab",
        "stash_tab",
        "stash_only",
        "inventory_only",
        "character_only",
        "vendor_panel",
        "ground_label_only",
        "partial",
        "unknown",
    }
)

INACTIVE_LEAGUE_STATUSES = frozenset(
    {
        "old",
        "ended",
        "archived",
        "unrelated",
        "expired",
        "inactive",
        "legacy",
        "past",
        "retired",
    }
)

PRIOR_VERIFIED_LEDGER_STATUSES = frozenset(
    {
        "active",
        "reconciled",
        "verified",
        "established",
        "seeded",
        "confirmed",
    }
)


@dataclass(frozen=True)
class UserExaltedBaseline:
    version: int
    currency: str
    source: str
    reported_count: int
    initial_points: int
    status: str
    recorded_at: str
    account: str | None = None
    league: str | None = None


@dataclass(frozen=True)
class BaselineLoadResult:
    exists: bool
    valid: bool
    status: str
    baseline: UserExaltedBaseline | None
    reason: str
    explanation: str
    path: Path


@dataclass(frozen=True)
class BaselineReconciliationResult:
    status: str
    has_baseline: bool
    reconciled: bool
    abstain: bool
    should_seed_opening: bool
    preserve_normal_behavior: bool
    preserve_existing_ledger: bool
    opening_count: int | None
    reported_count: int | None
    audited_count: int | None
    points_awarded: int
    account: str | None
    league: str | None
    reason: str
    explanation: str

    def __post_init__(self) -> None:
        if type(self.points_awarded) is not int or self.points_awarded != 0:
            raise ValueError("baseline reconciliation must never award points")


def default_training_root() -> Path:
    local_app = os.getenv("LOCALAPPDATA")
    base = Path(local_app) if local_app else Path.home() / "AppData" / "Local"
    return base / "Poe2Guide" / "training"


def default_baseline_path(root: Path | str | None = None) -> Path:
    base = Path(root) if root is not None else default_training_root()
    return base / BASELINE_FILENAME


def _is_nonnegative_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _normalize_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _normalize_key(value: Any) -> str | None:
    text = _normalize_text(value)
    return text.casefold() if text is not None else None


def _parse_iso_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw or ("T" not in raw and "t" not in raw and " " not in raw):
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def _parse_audit_datetime(value: Any) -> datetime | None:
    parsed = _parse_iso_datetime(value)
    if parsed is not None:
        return parsed
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    return None


def _compare_timestamps(audit_dt: datetime, baseline_dt: datetime) -> tuple[bool, str]:
    audit_aware = audit_dt.tzinfo is not None and audit_dt.utcoffset() is not None
    base_aware = baseline_dt.tzinfo is not None and baseline_dt.utcoffset() is not None
    if audit_aware != base_aware:
        return False, "ambiguous_audit_timestamp"
    if audit_dt < baseline_dt:
        return False, "pre_report_evidence"
    return True, "ok"


def _field(obj: Any, *names: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj:
                return obj[name]
        return default
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _has_any_field(obj: Any, *names: str) -> bool:
    if isinstance(obj, Mapping):
        return any(name in obj for name in names)
    return any(hasattr(obj, name) for name in names)


def parse_user_baseline(payload: Any) -> tuple[UserExaltedBaseline | None, str, str]:
    if not isinstance(payload, Mapping):
        return None, "invalid_baseline_payload", "User baseline JSON must be an object."

    version = payload.get("version")
    if type(version) is not int or version != BASELINE_SCHEMA_VERSION:
        return None, "invalid_baseline_version", "User baseline version must be integer 1."

    currency = payload.get("currency")
    if currency != BASELINE_CURRENCY:
        return None, "invalid_baseline_currency", "User baseline currency must be 'exalted'."

    source = payload.get("source")
    if source != BASELINE_SOURCE:
        return None, "invalid_baseline_source", "User baseline source must be 'user_reported'."

    reported_count = payload.get("reported_count")
    if not _is_nonnegative_int(reported_count):
        return (
            None,
            "invalid_reported_count",
            "User baseline reported_count must be a nonnegative integer.",
        )

    initial_points = payload.get("initial_points")
    if type(initial_points) is not int or initial_points != 0:
        return (
            None,
            "invalid_initial_points",
            "User baseline initial_points must be strictly 0.",
        )

    status = payload.get("status")
    if status != STATUS_PENDING:
        return (
            None,
            "invalid_baseline_status",
            "User baseline status must be 'pending_reconciliation'.",
        )

    recorded_at = payload.get("recorded_at")
    if not isinstance(recorded_at, str) or _parse_iso_datetime(recorded_at) is None:
        return (
            None,
            "invalid_recorded_at",
            "User baseline recorded_at must be a valid ISO-8601 datetime string.",
        )

    account = None
    if "account" in payload and payload["account"] is not None:
        account = _normalize_text(payload["account"])
        if account is None:
            return None, "invalid_baseline_account", "User baseline account must be a non-empty string."
    elif "account_id" in payload and payload["account_id"] is not None:
        account = _normalize_text(payload["account_id"])
        if account is None:
            return None, "invalid_baseline_account", "User baseline account_id must be a non-empty string."

    league = None
    if "league" in payload and payload["league"] is not None:
        league = _normalize_text(payload["league"])
        if league is None:
            return None, "invalid_baseline_league", "User baseline league must be a non-empty string."

    baseline = UserExaltedBaseline(
        version=version,
        currency=currency,
        source=source,
        reported_count=reported_count,
        initial_points=initial_points,
        status=status,
        recorded_at=recorded_at.strip(),
        account=account,
        league=league,
    )
    return baseline, "loaded_pending_baseline", "Loaded pending user-reported Exalted Orb baseline."


def load_user_baseline(
    path: Path | str | None = None,
    *,
    root: Path | str | None = None,
) -> BaselineLoadResult:
    target = Path(path) if path is not None else default_baseline_path(root)
    if not target.exists():
        return BaselineLoadResult(
            exists=False,
            valid=True,
            status=STATUS_NO_BASELINE,
            baseline=None,
            reason="no_local_baseline",
            explanation="No local user Exalted Orb baseline file present; preserving normal behavior.",
            path=target,
        )
    if not target.is_file():
        return BaselineLoadResult(
            exists=True,
            valid=False,
            status=STATUS_INVALID_BASELINE,
            baseline=None,
            reason="invalid_baseline_path",
            explanation="Local user baseline path is not a readable file.",
            path=target,
        )
    try:
        raw_text = target.read_text(encoding="utf-8-sig")
    except OSError:
        return BaselineLoadResult(
            exists=True,
            valid=False,
            status=STATUS_INVALID_BASELINE,
            baseline=None,
            reason="unreadable_baseline_file",
            explanation="Local user baseline file could not be read.",
            path=target,
        )
    try:
        payload = json.loads(raw_text)
    except ValueError:
        return BaselineLoadResult(
            exists=True,
            valid=False,
            status=STATUS_INVALID_BASELINE,
            baseline=None,
            reason="corrupt_baseline_json",
            explanation="Local user baseline file contains invalid JSON.",
            path=target,
        )
    baseline, reason, explanation = parse_user_baseline(payload)
    if baseline is None:
        return BaselineLoadResult(
            exists=True,
            valid=False,
            status=STATUS_INVALID_BASELINE,
            baseline=None,
            reason=reason,
            explanation=explanation,
            path=target,
        )
    return BaselineLoadResult(
        exists=True,
        valid=True,
        status=STATUS_PENDING,
        baseline=baseline,
        reason=reason,
        explanation=explanation,
        path=target,
    )


def _entry_matches_scope(
    entry: Any,
    account_key: str,
    league_key: str | None,
    *,
    implicit_account_key: str | None = None,
) -> bool:
    entry_account = _normalize_key(
        _field(entry, "account", "account_id", "account_name")
    )
    if entry_account is None:
        entry_account = implicit_account_key
    if entry_account != account_key:
        return False
    if league_key is not None:
        entry_league = _normalize_key(_field(entry, "league", "league_name"))
        if entry_league is not None and entry_league != league_key:
            return False
    return True


def _entry_is_verified_ledger(entry: Any) -> bool:
    if entry is None or isinstance(entry, (bool, int, float, str, bytes)):
        return False
    if _field(entry, "initialized") is False:
        return False
    status = _normalize_key(_field(entry, "status", "baseline_status", "ledger_status"))
    if status in {"pending", STATUS_PENDING, "abstained", "unverified", "invalid", STATUS_INVALID_BASELINE}:
        return False
    for flag_name in (
        "initialized",
        "opening_verified",
        "verified_opening",
        "baseline_reconciled",
        "baseline_initialized",
        "seeded",
        "verified_ledger",
    ):
        if _field(entry, flag_name) is True:
            return True
    if status in PRIOR_VERIFIED_LEDGER_STATUSES:
        return True
    for count_name in (
        "opening_count",
        "verified_opening_count",
        "committed_baseline",
        "baseline_total",
        "last_verified_total",
        "verified_balance",
        "committed_combined_exalted",
    ):
        if _is_nonnegative_int(_field(entry, count_name)):
            if _field(entry, "opening_verified") is False or _field(entry, "verified") is False:
                continue
            return True
    for list_name in ("verified_audits", "verified_events", "history"):
        items = _field(entry, list_name)
        if isinstance(items, Sequence) and not isinstance(items, (str, bytes)) and len(items) > 0:
            if any(_entry_is_verified_ledger(item) for item in items):
                return True
    return False


def has_prior_verified_ledger(
    ledger: Any,
    account: str | None,
    *,
    league: str | None = None,
) -> bool:
    account_key = _normalize_key(account)
    if ledger is None or account_key is None:
        return False
    league_key = _normalize_key(league)

    accounts_map = _field(ledger, "accounts", "ledgers", "account_ledgers", "by_account")
    if isinstance(accounts_map, Mapping):
        for key, entry in accounts_map.items():
            key_norm = _normalize_key(key)
            if _entry_matches_scope(entry, account_key, league_key, implicit_account_key=key_norm):
                if _entry_is_verified_ledger(entry):
                    return True
        return False

    scopes_map = _field(ledger, "scopes", "buckets")
    if isinstance(scopes_map, Mapping):
        for entry in scopes_map.values():
            if _entry_matches_scope(entry, account_key, league_key):
                if _entry_is_verified_ledger(entry):
                    return True
        return False

    if isinstance(ledger, Sequence) and not isinstance(ledger, (str, bytes)):
        for entry in ledger:
            if _entry_matches_scope(entry, account_key, league_key):
                if _entry_is_verified_ledger(entry):
                    return True
        return False

    if _entry_matches_scope(ledger, account_key, league_key):
        return _entry_is_verified_ledger(ledger)

    if isinstance(ledger, Mapping):
        for key, entry in ledger.items():
            if not isinstance(entry, Mapping):
                continue
            key_norm = _normalize_key(key)
            if _entry_matches_scope(entry, account_key, league_key, implicit_account_key=key_norm):
                if _entry_is_verified_ledger(entry):
                    return True
    return False


def _pending_result(
    *,
    baseline: UserExaltedBaseline,
    reason: str,
    explanation: str,
    audited_count: int | None = None,
    account: str | None = None,
    league: str | None = None,
) -> BaselineReconciliationResult:
    return BaselineReconciliationResult(
        status=STATUS_PENDING,
        has_baseline=True,
        reconciled=False,
        abstain=True,
        should_seed_opening=False,
        preserve_normal_behavior=False,
        preserve_existing_ledger=False,
        opening_count=None,
        reported_count=baseline.reported_count,
        audited_count=audited_count,
        points_awarded=0,
        account=account,
        league=league,
        reason=reason,
        explanation=explanation,
    )


def _extract_audit_source(audit: Any) -> str | None:
    nested_evidence = _field(audit, "evidence")
    raw = _field(
        audit,
        "source",
        "evidence_source",
        "verification_source",
        "source_kind",
        "provider",
        "method",
        "kind",
    )
    if raw is None and nested_evidence is not None:
        raw = _field(
            nested_evidence,
            "source",
            "evidence_source",
            "verification_source",
            "source_kind",
            "provider",
            "method",
            "kind",
        )
    return _normalize_key(raw)


def _extract_snapshot_total(audit: Any) -> tuple[bool, int | None]:
    snapshot = _field(audit, "snapshot")
    if not isinstance(snapshot, Mapping):
        return False, None
    stash_total = snapshot.get("stash_total_exalted")
    if not _is_nonnegative_int(stash_total):
        return True, None
    stash_tabs = snapshot.get("stash_tabs")
    if stash_tabs is not None:
        if not isinstance(stash_tabs, Mapping) or not stash_tabs:
            return True, None
        if not all(_is_nonnegative_int(v) for v in stash_tabs.values()):
            return True, None
        if sum(stash_tabs.values()) != stash_total:
            return True, None
    inv_exalted = snapshot.get("inventory_exalted")
    char_invs = snapshot.get("character_inventories")
    char_id = _normalize_text(_field(audit, "character_id"))
    if isinstance(char_invs, Mapping) and char_invs:
        if not all(_is_nonnegative_int(v) for v in char_invs.values()):
            return True, None
        merged = dict(char_invs)
        if char_id is not None and inv_exalted is not None:
            if not _is_nonnegative_int(inv_exalted):
                return True, None
            if char_id in merged and merged[char_id] != inv_exalted:
                return True, None
            merged[char_id] = inv_exalted
        return True, stash_total + sum(merged.values())
    if snapshot.get("all_characters_confirmed") is True and _is_nonnegative_int(inv_exalted):
        return True, stash_total + inv_exalted
    return True, None


def _extract_audit_total(audit: Any) -> int | None:
    has_snapshot, snapshot_total = _extract_snapshot_total(audit)
    explicit_total = None
    has_explicit = False
    for name in (
        "verified_total",
        "account_total",
        "account_wide_total",
        "total_exalted",
        "exalted_total",
        "total_count",
        "exalted_count",
        "total",
        "count",
    ):
        if _has_any_field(audit, name):
            has_explicit = True
            val = _field(audit, name)
            explicit_total = val if _is_nonnegative_int(val) else None
            break

    if not has_explicit:
        for map_name in ("verified_totals", "totals", "currencies", "balances"):
            mapping = _field(audit, map_name)
            if isinstance(mapping, Mapping) and BASELINE_CURRENCY in mapping:
                has_explicit = True
                val = mapping[BASELINE_CURRENCY]
                explicit_total = val if _is_nonnegative_int(val) else None
                break

    if has_explicit:
        if explicit_total is None:
            return None
        if has_snapshot:
            if snapshot_total is None or explicit_total != snapshot_total:
                return None
        return explicit_total
    return snapshot_total if has_snapshot else None


def _validate_audit_source_and_flags(audit: Any, baseline: UserExaltedBaseline) -> BaselineReconciliationResult | None:
    if isinstance(audit, (bool, int, float, str, bytes)):
        return _pending_result(
            baseline=baseline,
            reason="untrusted_raw_flag",
            explanation="Raw boolean or scalar flag cannot establish opening Exalted Orb baseline.",
        )

    nested_evidence = _field(audit, "evidence")
    for container in (audit, nested_evidence):
        if container is None:
            continue
        for ocr_flag in ("is_ocr", "from_ocr", "ocr_used", "ocr_derived", "ocr_only", "partial_ocr", "ocr_ambiguous"):
            if _field(container, ocr_flag) is True:
                return _pending_result(
                    baseline=baseline,
                    reason="untrusted_ocr_evidence",
                    explanation="OCR-derived evidence cannot establish opening Exalted Orb baseline.",
                )
        for raw_flag in ("raw_flag", "trust_raw_flag", "flag_only", "manual_override"):
            if _field(container, raw_flag) is True:
                return _pending_result(
                    baseline=baseline,
                    reason="untrusted_raw_flag",
                    explanation="Raw verification flag cannot establish opening Exalted Orb baseline.",
                )

    source = _extract_audit_source(audit)
    if source is None:
        return _pending_result(
            baseline=baseline,
            reason="untrusted_raw_flag",
            explanation="Audit evidence lacks a verified official account-wide audit source.",
        )
    if any(token in source for token in OCR_SOURCE_TOKENS):
        return _pending_result(
            baseline=baseline,
            reason="untrusted_ocr_evidence",
            explanation=f"Evidence source '{source}' is OCR/visual and cannot establish opening baseline.",
        )
    if any(token in source for token in RAW_FLAG_SOURCE_TOKENS):
        return _pending_result(
            baseline=baseline,
            reason="untrusted_raw_flag",
            explanation=f"Evidence source '{source}' is a raw flag and cannot establish opening baseline.",
        )
    if source not in TRUSTED_AUDIT_SOURCES:
        return _pending_result(
            baseline=baseline,
            reason="untrusted_evidence_source",
            explanation=f"Evidence source '{source}' is not a trusted account-wide audit source.",
        )

    for verified_field in ("verified", "is_verified", "audit_verified", "genuine", "is_genuine"):
        val = _field(audit, verified_field)
        if val is False:
            return _pending_result(
                baseline=baseline,
                reason="unverified_audit",
                explanation="Audit is marked unverified and cannot reconcile pending baseline.",
            )
    has_explicit_verified = any(
        _field(audit, name) is True
        for name in ("verified", "is_verified", "audit_verified", "genuine", "is_genuine")
    )
    if not has_explicit_verified:
        return _pending_result(
            baseline=baseline,
            reason="unverified_audit",
            explanation="Audit did not confirm verified status.",
        )
    return None


def _validate_audit_scope(audit: Any, baseline: UserExaltedBaseline) -> BaselineReconciliationResult | None:
    insufficiency = _field(audit, "insufficiency")
    if isinstance(insufficiency, Sequence) and not isinstance(insufficiency, (str, bytes)) and len(insufficiency) > 0:
        return _pending_result(
            baseline=baseline,
            reason="incomplete_audit_scope",
            explanation="Audit reports insufficiency flags and is not a complete account-wide total.",
        )

    for bad_flag in ("is_partial", "partial", "truncated", "incomplete"):
        if _field(audit, bad_flag) is True:
            return _pending_result(
                baseline=baseline,
                reason="incomplete_audit_scope",
                explanation="Partial or truncated audit cannot establish opening Exalted Orb baseline.",
            )

    for req_true in ("complete", "is_complete", "total_inventory_verified", "all_tabs_confirmed", "all_characters_confirmed"):
        val = _field(audit, req_true)
        if val is False:
            return _pending_result(
                baseline=baseline,
                reason="incomplete_audit_scope",
                explanation=f"Audit coverage flag '{req_true}' is False; full account-wide total required.",
            )

    scope = _normalize_key(_field(audit, "scope", "audit_scope", "coverage_scope"))
    account_wide = _field(audit, "account_wide", "is_account_wide")
    if scope in PARTIAL_SCOPES or account_wide is False:
        return _pending_result(
            baseline=baseline,
            reason="incomplete_audit_scope",
            explanation="Audit scope is narrower than a full account-wide total.",
        )
    if account_wide is not True and scope not in ACCOUNT_WIDE_SCOPES:
        return _pending_result(
            baseline=baseline,
            reason="incomplete_audit_scope",
            explanation="Audit does not confirm full account-wide scope.",
        )

    snapshot = _field(audit, "snapshot")
    if isinstance(snapshot, Mapping):
        if snapshot.get("all_tabs_confirmed") is not True:
            return _pending_result(
                baseline=baseline,
                reason="incomplete_audit_scope",
                explanation="Audit snapshot did not confirm all stash tabs.",
            )
        if snapshot.get("all_characters_confirmed") is False:
            return _pending_result(
                baseline=baseline,
                reason="incomplete_audit_scope",
                explanation="Audit snapshot did not confirm all character inventories.",
            )
    return None


def _validate_audit_league(
    audit: Any,
    baseline: UserExaltedBaseline,
    *,
    current_league: str | None,
    account: str | None,
) -> tuple[str | None, BaselineReconciliationResult | None]:
    audit_league = _normalize_text(_field(audit, "league", "league_name"))
    if audit_league is None:
        return None, _pending_result(
            baseline=baseline,
            reason="unrelated_or_old_league",
            explanation="Audit is missing league identity and cannot establish opening baseline.",
            account=account,
        )

    is_current = _field(audit, "is_current_league", "league_active", "league_match")
    if is_current is False:
        return None, _pending_result(
            baseline=baseline,
            reason="unrelated_or_old_league",
            explanation=f"Audit league '{audit_league}' is marked old or inactive.",
            account=account,
            league=audit_league,
        )

    for old_flag in ("is_old_league", "old_league", "unrelated_league", "archived"):
        if _field(audit, old_flag) is True:
            return None, _pending_result(
                baseline=baseline,
                reason="unrelated_or_old_league",
                explanation=f"Audit league '{audit_league}' is marked old or unrelated.",
                account=account,
                league=audit_league,
            )

    league_status = _normalize_key(_field(audit, "league_status"))
    if league_status in INACTIVE_LEAGUE_STATUSES:
        return None, _pending_result(
            baseline=baseline,
            reason="unrelated_or_old_league",
            explanation=f"Audit league '{audit_league}' has inactive status '{league_status}'.",
            account=account,
            league=audit_league,
        )

    audit_league_key = audit_league.casefold()
    expected_current = _normalize_key(current_league)
    expected_baseline = _normalize_key(baseline.league)

    if expected_current is not None and audit_league_key != expected_current:
        return None, _pending_result(
            baseline=baseline,
            reason="unrelated_or_old_league",
            explanation=f"Audit league '{audit_league}' does not match current league '{current_league}'.",
            account=account,
            league=audit_league,
        )

    if expected_baseline is not None and audit_league_key != expected_baseline:
        return None, _pending_result(
            baseline=baseline,
            reason="unrelated_or_old_league",
            explanation=f"Audit league '{audit_league}' does not match baseline league '{baseline.league}'.",
            account=account,
            league=audit_league,
        )

    if expected_current is None and expected_baseline is None and is_current is not True:
        return None, _pending_result(
            baseline=baseline,
            reason="unverified_league",
            explanation="Current league context is missing; refusing to trust unverified league audit.",
            account=account,
            league=audit_league,
        )

    return audit_league, None


def reconcile_user_baseline(
    audit: Any,
    *,
    baseline_path: Path | str | None = None,
    root: Path | str | None = None,
    baseline_load: BaselineLoadResult | None = None,
    prior_ledger: Any = None,
    account: str | None = None,
    current_league: str | None = None,
) -> BaselineReconciliationResult:
    loaded = (
        baseline_load
        if baseline_load is not None
        else load_user_baseline(baseline_path, root=root)
    )
    if not loaded.exists:
        return BaselineReconciliationResult(
            status=STATUS_NO_BASELINE,
            has_baseline=False,
            reconciled=False,
            abstain=False,
            should_seed_opening=False,
            preserve_normal_behavior=True,
            preserve_existing_ledger=False,
            opening_count=None,
            reported_count=None,
            audited_count=None,
            points_awarded=0,
            account=_normalize_text(account),
            league=_normalize_text(current_league),
            reason="no_local_baseline",
            explanation=loaded.explanation,
        )

    audit_account = (
        _normalize_text(_field(audit, "account", "account_id", "account_name"))
        if audit is not None and not isinstance(audit, (bool, int, float, str, bytes))
        else None
    )
    audit_league_hint = (
        _normalize_text(_field(audit, "league", "league_name"))
        if audit is not None and not isinstance(audit, (bool, int, float, str, bytes))
        else None
    )
    baseline_account = loaded.baseline.account if loaded.baseline is not None else None
    effective_account = _normalize_text(account) or audit_account or baseline_account
    effective_league = _normalize_text(current_league) or audit_league_hint or (
        loaded.baseline.league if loaded.baseline is not None else None
    )

    if effective_account is not None and has_prior_verified_ledger(
        prior_ledger,
        effective_account,
        league=effective_league,
    ):
        return BaselineReconciliationResult(
            status=STATUS_ALREADY_SEEDED,
            has_baseline=True,
            reconciled=True,
            abstain=False,
            should_seed_opening=False,
            preserve_normal_behavior=True,
            preserve_existing_ledger=True,
            opening_count=None,
            reported_count=loaded.baseline.reported_count if loaded.baseline is not None else None,
            audited_count=None,
            points_awarded=0,
            account=effective_account,
            league=effective_league,
            reason="prior_verified_ledger_exists",
            explanation=(
                f"Prior verified ledger already exists for account '{effective_account}'; "
                "preserving existing ledger without double-seeding or reset."
            ),
        )

    if not loaded.valid or loaded.baseline is None:
        return BaselineReconciliationResult(
            status=STATUS_INVALID_BASELINE,
            has_baseline=True,
            reconciled=False,
            abstain=True,
            should_seed_opening=False,
            preserve_normal_behavior=False,
            preserve_existing_ledger=False,
            opening_count=None,
            reported_count=None,
            audited_count=None,
            points_awarded=0,
            account=effective_account,
            league=effective_league,
            reason=loaded.reason,
            explanation=loaded.explanation,
        )

    baseline = loaded.baseline

    if audit is None:
        return _pending_result(
            baseline=baseline,
            reason="missing_audit",
            explanation=(
                "No verified account-wide Exalted Orb audit available yet; "
                "preserving pending baseline with 0 points."
            ),
            account=effective_account,
            league=effective_league,
        )

    source_err = _validate_audit_source_and_flags(audit, baseline)
    if source_err is not None:
        return source_err

    scope_err = _validate_audit_scope(audit, baseline)
    if scope_err is not None:
        return scope_err

    audit_currency = _normalize_key(_field(audit, "currency"))
    if audit_currency is not None and audit_currency != BASELINE_CURRENCY:
        return _pending_result(
            baseline=baseline,
            reason="currency_mismatch",
            explanation=f"Audit currency '{audit_currency}' does not match 'exalted'.",
            account=effective_account,
            league=effective_league,
        )

    if audit_account is None:
        return _pending_result(
            baseline=baseline,
            reason="missing_account",
            explanation="Audit is missing account identity and cannot reconcile pending baseline.",
            league=effective_league,
        )

    explicit_account = _normalize_text(account)
    if explicit_account is not None and audit_account.casefold() != explicit_account.casefold():
        return _pending_result(
            baseline=baseline,
            reason="account_mismatch",
            explanation=f"Audit account '{audit_account}' does not match expected account '{explicit_account}'.",
            account=audit_account,
            league=effective_league,
        )
    if baseline.account is not None and audit_account.casefold() != baseline.account.casefold():
        return _pending_result(
            baseline=baseline,
            reason="account_mismatch",
            explanation=f"Audit account '{audit_account}' does not match baseline account '{baseline.account}'.",
            account=audit_account,
            league=effective_league,
        )

    audit_league, league_err = _validate_audit_league(
        audit,
        baseline,
        current_league=current_league,
        account=audit_account,
    )
    if league_err is not None:
        return league_err

    if has_prior_verified_ledger(prior_ledger, audit_account, league=audit_league):
        return BaselineReconciliationResult(
            status=STATUS_ALREADY_SEEDED,
            has_baseline=True,
            reconciled=True,
            abstain=False,
            should_seed_opening=False,
            preserve_normal_behavior=True,
            preserve_existing_ledger=True,
            opening_count=None,
            reported_count=baseline.reported_count,
            audited_count=None,
            points_awarded=0,
            account=audit_account,
            league=audit_league,
            reason="prior_verified_ledger_exists",
            explanation=(
                f"Prior verified ledger already exists for account '{audit_account}'; "
                "preserving existing ledger without double-seeding or reset."
            ),
        )

    raw_audit_time = _field(
        audit,
        "audited_at",
        "verified_at",
        "observed_at",
        "captured_at",
        "recorded_at",
        "timestamp",
        "time",
    )
    audit_dt = _parse_audit_datetime(raw_audit_time)
    baseline_dt = _parse_iso_datetime(baseline.recorded_at)
    if audit_dt is None or baseline_dt is None:
        return _pending_result(
            baseline=baseline,
            reason="missing_audit_timestamp",
            explanation="Audit timestamp is missing or invalid; cannot confirm post-report evidence.",
            account=audit_account,
            league=audit_league,
        )

    time_ok, time_reason = _compare_timestamps(audit_dt, baseline_dt)
    if not time_ok:
        explanation = (
            "Audit timestamp precedes user baseline recorded_at; pre-report evidence cannot establish opening."
            if time_reason == "pre_report_evidence"
            else "Audit timestamp timezone does not match baseline recorded_at; refusing ambiguous comparison."
        )
        return _pending_result(
            baseline=baseline,
            reason=time_reason,
            explanation=explanation,
            account=audit_account,
            league=audit_league,
        )

    audit_total = _extract_audit_total(audit)
    if audit_total is None:
        return _pending_result(
            baseline=baseline,
            reason="missing_verified_total",
            explanation="Audit is missing a valid nonnegative integer verified Exalted Orb total.",
            account=audit_account,
            league=audit_league,
        )

    if audit_total != baseline.reported_count:
        return _pending_result(
            baseline=baseline,
            reason="count_mismatch",
            explanation=(
                f"Verified account-wide Exalted Orb total ({audit_total}) does not match "
                f"pending user-reported baseline ({baseline.reported_count}); "
                "abstaining with 0 points until reconciled."
            ),
            audited_count=audit_total,
            account=audit_account,
            league=audit_league,
        )

    return BaselineReconciliationResult(
        status=STATUS_RECONCILED,
        has_baseline=True,
        reconciled=True,
        abstain=False,
        should_seed_opening=True,
        preserve_normal_behavior=False,
        preserve_existing_ledger=False,
        opening_count=audit_total,
        reported_count=baseline.reported_count,
        audited_count=audit_total,
        points_awarded=0,
        account=audit_account,
        league=audit_league,
        reason="baseline_reconciled",
        explanation=(
            f"First verified account-wide Exalted Orb total ({audit_total}) matched "
            "user-reported baseline; opening established with 0 initial points."
        ),
    )


def build_opening_ledger_seed(
    result: BaselineReconciliationResult,
    *,
    audited_at: str | None = None,
) -> dict[str, Any] | None:
    if not (result.reconciled and result.should_seed_opening and _is_nonnegative_int(result.opening_count)):
        return None
    seed: dict[str, Any] = {
        "version": BASELINE_SCHEMA_VERSION,
        "currency": BASELINE_CURRENCY,
        "account": result.account,
        "league": result.league,
        "opening_count": result.opening_count,
        "initial_points": 0,
        "points": 0,
        "opening_verified": True,
        "baseline_reconciled": True,
        "source": "verified_baseline_reconciliation",
    }
    if audited_at is not None:
        seed["audited_at"] = audited_at
    return seed


def reconciliation_record(result: BaselineReconciliationResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "reconciled": result.reconciled,
        "abstain": result.abstain,
        "should_seed_opening": result.should_seed_opening,
        "preserve_existing_ledger": result.preserve_existing_ledger,
        "opening_count": result.opening_count,
        "reported_count": result.reported_count,
        "audited_count": result.audited_count,
        "points_awarded": 0,
        "account": result.account,
        "league": result.league,
        "reason": result.reason,
        "explanation": result.explanation,
    }


def apply_baseline_gate(
    ledger: dict[str, Any],
    account: dict[str, Any],
    event: dict[str, Any],
    *,
    baseline_load: BaselineLoadResult,
    current_league: str | None = None,
) -> bool:
    if not baseline_load.exists:
        return True
    account_id = _normalize_text(account.get("account_id"))
    league = _normalize_text(account.get("league"))
    event_type = _normalize_text(event.get("event_type"))

    if account.get("initialized") is True or (
        account_id is not None and has_prior_verified_ledger(ledger, account_id, league=league)
    ):
        existing = account.get("baseline_reconciliation")
        if not isinstance(existing, Mapping):
            prior_result = reconcile_user_baseline(
                event,
                baseline_load=baseline_load,
                prior_ledger=ledger,
                account=account_id,
                current_league=current_league or league,
            )
            record = reconciliation_record(prior_result)
            account["baseline_reconciliation"] = record
            ledger["baseline_reconciliation"] = record
        if event_type == "baseline_snapshot":
            return False
        return True

    if event_type != "baseline_snapshot":
        existing = account.get("baseline_reconciliation")
        if not isinstance(existing, Mapping):
            pending = reconcile_user_baseline(
                None,
                baseline_load=baseline_load,
                prior_ledger=ledger,
                account=account_id,
                current_league=current_league,
            )
            record = reconciliation_record(pending)
            account["baseline_reconciliation"] = record
            ledger["baseline_reconciliation"] = record
        return False

    result = reconcile_user_baseline(
        event,
        baseline_load=baseline_load,
        prior_ledger=ledger,
        account=account_id,
        current_league=current_league,
    )
    record = reconciliation_record(result)
    account["baseline_reconciliation"] = record
    ledger["baseline_reconciliation"] = record
    return bool(result.reconciled and result.should_seed_opening)


def finalize_baseline_state(
    ledger: dict[str, Any],
    *,
    baseline_load: BaselineLoadResult,
    current_league: str | None = None,
) -> bool:
    if not baseline_load.exists:
        return False
    if isinstance(ledger.get("baseline_reconciliation"), Mapping):
        return True
    accounts = ledger.get("accounts")
    if isinstance(accounts, Mapping):
        for entry in accounts.values():
            if isinstance(entry, Mapping) and entry.get("initialized") is True:
                account_id = _normalize_text(entry.get("account_id"))
                league = _normalize_text(entry.get("league"))
                result = reconcile_user_baseline(
                    None,
                    baseline_load=baseline_load,
                    prior_ledger=ledger,
                    account=account_id,
                    current_league=current_league or league,
                )
                ledger["baseline_reconciliation"] = reconciliation_record(result)
                return True
    result = reconcile_user_baseline(
        None,
        baseline_load=baseline_load,
        prior_ledger=ledger,
        current_league=current_league,
    )
    ledger["baseline_reconciliation"] = reconciliation_record(result)
    return True
