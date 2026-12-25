from __future__ import annotations

from datetime import datetime
import importlib
import json
from pathlib import Path
import re

from .exalted_baseline import (
    STATUS_INVALID_BASELINE,
    STATUS_NO_BASELINE,
    load_user_baseline,
)
from .exalted_rewards import (
    EARNED_ACQUISITION_SOURCES,
    EVIDENCE_FILENAME,
    EXALTED_POINTS,
    SCHEMA_VERSION,
    VALID_SPEND_REASONS,
    _clean_text,
    _empty_account,
    _is_finite_number,
    _is_int,
    _is_non_negative_int,
    _is_positive_int,
    _is_protected_item,
    _register_lot,
    _unique_pairs,
    is_exalted_orb_name,
    is_valid_digest,
)
from .exalted_rewards import _child


CONFIRMATIONS_FILENAME = "exalted_user_confirmations.jsonl"
LEDGER_SECTION_KEY = "personal_tab_confirmations"
MAX_CONFIRMATION_STALENESS_SEC = 86400.0
MAX_RECORDING_SPAN_SEC = 86400.0
ACTION_TIME_TOLERANCE_SEC = 0.005

_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")

ALLOWED_ACTION_DATASETS = frozenset({
    "ui_recordings",
    "sessions",
})

ALLOWED_ACTION_KINDS = frozenset({
    "loot_click",
    "panel_click",
})

ACTION_REF_INPUT_KEYS = (
    "confirmed_action",
    "action_observation_id",
    "recording_session_hash",
    "action_frame_digest",
)

FORBIDDEN_ACTION_OBS_INSUFFICIENCIES = frozenset({
    "guild_stash_excluded",
    "stash_title_unverified",
    "gear_changed_or_unverified",
})

ALLOWED_CONFIRMATION_SOURCES = frozenset({
    "direct_user_confirmation",
    "user_manual_confirmation",
})

ALLOWED_EVIDENCE_MODES = frozenset({
    "personal_tab_observations",
    "trusted_user_receipt",
})

ALLOWED_DIRECTIONS = frozenset({"gain", "spend"})

ALLOWED_GAIN_SOURCE_KINDS = frozenset({
    "monster_drop",
    "quest_or_chest_drop",
    "finalized_sale",
    "one_way_conversion",
})

ALLOWED_SPEND_SOURCE_KINDS = VALID_SPEND_REASONS

FORBIDDEN_SOURCE_KINDS = frozenset({
    "withdrawal",
    "redeposit",
    "deposit",
    "internal_transfer",
    "tab_transfer",
    "stash_move",
    "character_shift",
    "cross_char_transfer",
    "cross_character_transfer",
    "purchased_resale",
    "resale",
    "repurchase",
    "exchange_loop",
    "round_trip",
    "recirculation",
    "preexisting",
    "preexisting_sale",
    "gift",
    "loan",
    "unobserved",
    "estimated_price",
    "initial_baseline",
})

GAIN_EVIDENCE_KIND_BY_SOURCE = {
    "monster_drop": "earned_drop_receipt",
    "quest_or_chest_drop": "earned_drop_receipt",
    "finalized_sale": "finalized_sale_receipt",
    "one_way_conversion": "one_way_conversion_receipt",
}

ALLOWED_SPEND_EVIDENCE_KINDS = frozenset({
    "finalized_consumption",
    "finalized_purchase_receipt",
    "finalized_exchange_outflow",
})

ALLOWED_RECEIPT_SOURCES = frozenset({
    "direct_user_receipt",
    "user_confirmed_receipt",
})

ALLOWED_OBSERVATION_EVENTS = frozenset({
    "currency_observation",
    "conversion_observation",
})

ALLOWED_RECEIPT_LINKED_EVENTS = frozenset({
    "stash_observation",
    "currency_observation",
    "conversion_observation",
})

DISQUALIFYING_OBS_INSUFFICIENCIES = frozenset({
    "uncorroborated_single_read",
    "guild_stash_excluded",
    "stash_title_unverified",
    "navigation_only",
    "no_currency_count_observed",
    "non_exalted_currency",
    "estimated_price_excluded",
    "ground_label_only",
    "gold_receipt_not_exalted",
    "gear_changed_or_unverified",
})

FORBIDDEN_TRUE_FLAGS = (
    "auto_confirmed",
    "auto_scored",
    "from_ocr_only",
    "estimated",
    "partial_only",
    "generate_fake_audit",
    "is_withdrawal",
    "is_redeposit",
    "is_internal_transfer",
    "internal_move",
    "is_cross_character",
    "cross_character",
    "is_exchange_loop",
    "exchange_loop",
    "reversible",
    "is_resale",
    "is_recirculation",
    "is_preexisting",
    "from_own_stash",
    "from_other_character",
    "to_other_character",
    "returned_to_stash",
    "stale",
    "initial_number_only",
)


def _is_hex16(value) -> bool:
    return isinstance(value, str) and bool(_HEX16_RE.fullmatch(value))


def _is_hex32(value) -> bool:
    return isinstance(value, str) and bool(_HEX32_RE.fullmatch(value))


def _parse_aware_iso(value) -> datetime | None:
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw or ("T" not in raw and "t" not in raw and " " not in raw):
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    return dt


def _has_forbidden_flag(container) -> bool:
    if not isinstance(container, dict):
        return False
    return any(container.get(flag) is True for flag in FORBIDDEN_TRUE_FLAGS)


def _empty_section() -> dict:
    return {
        "version": SCHEMA_VERSION,
        "scopes": {},
    }


def _empty_scope(league: str, account_id: str, initial_balance: int, baseline_epoch: float) -> dict:
    return {
        "league": league,
        "account_id": account_id,
        "initial_balance": initial_balance,
        "current_balance": initial_balance,
        "net_points": 0,
        "baseline_epoch": float(baseline_epoch),
        "last_committed_epoch": None,
        "last_session_hash": None,
        "last_tab_hash": None,
        "last_after_seq": None,
        "trusted_tab_id": None,
        "seen_event_ids": [],
        "seen_transaction_ids": [],
        "seen_provenance_ids": [],
        "seen_evidence_ids": [],
        "seen_receipt_ids": [],
        "seen_after_observation_ids": [],
        "seen_observation_pairs": [],
        "seen_action_observation_ids": [],
        "seen_action_frame_digests": [],
        "seen_action_ref_observation_ids": [],
        "action_attributions": [],
        "purchased_lot_ids": [],
        "exchange_lot_ids": [],
        "consumed_lot_ids": [],
    }


def _validate_action_attribution_entry(entry) -> None:
    if not isinstance(entry, dict):
        raise ValueError("Invalid personal tab action attribution")
    if not (_clean_text(entry.get("event_id"))
            and _clean_text(entry.get("transaction_id"))
            and _is_hex32(entry.get("action_observation_id"))
            and _is_hex16(entry.get("recording_session_hash"))
            and is_valid_digest(entry.get("action_frame_digest"))
            and entry.get("dataset") in ALLOWED_ACTION_DATASETS
            and entry.get("action_kind") in ALLOWED_ACTION_KINDS
            and _is_finite_number(entry.get("recording_t"))
            and float(entry["recording_t"]) >= 0
            and _parse_aware_iso(entry.get("captured_at")) is not None):
        raise ValueError("Invalid personal tab action attribution fields")
    obs_id = entry.get("observation_id")
    if obs_id is not None and not _is_hex16(obs_id):
        raise ValueError("Invalid personal tab action attribution observation_id")
    signed_points = entry.get("signed_points")
    if not _is_int(signed_points) or signed_points == 0 or signed_points % EXALTED_POINTS != 0:
        raise ValueError("Invalid personal tab action attribution points")
    if not isinstance(entry.get("confirmation"), dict):
        raise ValueError("Invalid personal tab action attribution confirmation")


def _validate_section(raw) -> dict:
    if raw is None:
        return _empty_section()
    if not isinstance(raw, dict):
        raise ValueError("Invalid personal tab confirmation ledger")
    if raw.get("version") != SCHEMA_VERSION or not isinstance(raw.get("scopes"), dict):
        raise ValueError("Invalid personal tab confirmation ledger structure")
    required_scope_keys = (
        "league",
        "account_id",
        "initial_balance",
        "current_balance",
        "net_points",
        "baseline_epoch",
        "last_committed_epoch",
        "last_session_hash",
        "last_tab_hash",
        "last_after_seq",
        "trusted_tab_id",
        "seen_event_ids",
        "seen_transaction_ids",
        "seen_provenance_ids",
        "seen_evidence_ids",
        "seen_receipt_ids",
        "seen_after_observation_ids",
        "seen_observation_pairs",
        "purchased_lot_ids",
        "exchange_lot_ids",
        "consumed_lot_ids",
    )
    list_keys = (
        "seen_event_ids",
        "seen_transaction_ids",
        "seen_provenance_ids",
        "seen_evidence_ids",
        "seen_receipt_ids",
        "seen_after_observation_ids",
        "seen_observation_pairs",
        "purchased_lot_ids",
        "exchange_lot_ids",
        "consumed_lot_ids",
    )
    for scope_key, scope in raw["scopes"].items():
        if not isinstance(scope_key, str) or not isinstance(scope, dict):
            raise ValueError("Invalid personal tab confirmation scope")
        if any(k not in scope for k in required_scope_keys):
            raise ValueError("Incomplete personal tab confirmation scope")
        if not (_is_non_negative_int(scope["initial_balance"])
                and _is_non_negative_int(scope["current_balance"])
                and _is_int(scope["net_points"])
                and scope["net_points"] % EXALTED_POINTS == 0
                and _is_finite_number(scope["baseline_epoch"])):
            raise ValueError("Invalid personal tab confirmation balances")
        if any(not isinstance(scope[k], list) for k in list_keys):
            raise ValueError("Invalid personal tab confirmation list")
        for opt_key in (
            "seen_action_observation_ids",
            "seen_action_frame_digests",
            "seen_action_ref_observation_ids",
            "action_attributions",
        ):
            if opt_key not in scope:
                scope[opt_key] = []
            elif not isinstance(scope[opt_key], list):
                raise ValueError("Invalid personal tab confirmation action list")
        for attr in scope["action_attributions"]:
            _validate_action_attribution_entry(attr)
    return raw


def _is_valid_personal_currency_obs(row: dict) -> bool:
    if not isinstance(row, dict):
        return False
    if row.get("schema_version") != SCHEMA_VERSION:
        return False
    if row.get("source") != "manual_recording_readonly":
        return False
    if row.get("event_type") != "unverified_observation":
        return False
    if row.get("event") not in ALLOWED_OBSERVATION_EVENTS:
        return False
    if row.get("stash_kind") != "personal_stash":
        return False
    if row.get("tab_kind") != "currency":
        return False
    if not (_is_hex16(row.get("observation_id"))
            and _is_hex16(row.get("session_hash"))
            and _is_hex16(row.get("tab_hash"))):
        return False
    if row.get("currency") != "exalted" or not is_exalted_orb_name(row.get("currency_name")):
        return False
    count = row.get("exalted_count")
    if not _is_non_negative_int(count):
        return False
    obs_count = row.get("observed_count")
    if obs_count is not None and obs_count != count:
        return False
    if row.get("corroborated") is not True or row.get("observation_corroborated") is not True:
        return False
    corr_frames = row.get("corroboration_frames")
    if not _is_int(corr_frames) or corr_frames < 2:
        return False
    if row.get("gear_unchanged") is not True:
        return False
    ev_meta = row.get("evidence")
    if isinstance(ev_meta, dict) and ev_meta.get("ocr_ambiguous") is not False:
        return False
    insuff = row.get("insufficiency")
    if isinstance(insuff, list) and any(code in DISQUALIFYING_OBS_INSUFFICIENCIES for code in insuff):
        return False
    if not (_is_positive_int(row.get("seq"))
            and _is_finite_number(row.get("recording_t")) and row["recording_t"] >= 0
            and _is_finite_number(row.get("timestamp")) and row["timestamp"] >= 0):
        return False
    if _parse_aware_iso(row.get("time")) is None:
        return False
    return True


def _is_valid_receipt_linked_obs(row: dict) -> bool:
    if not isinstance(row, dict):
        return False
    if row.get("schema_version") != SCHEMA_VERSION:
        return False
    if row.get("source") != "manual_recording_readonly":
        return False
    if row.get("event_type") != "unverified_observation":
        return False
    if row.get("event") not in ALLOWED_RECEIPT_LINKED_EVENTS:
        return False
    if row.get("stash_kind") != "personal_stash":
        return False
    if row.get("tab_kind") != "currency":
        return False
    if not (_is_hex16(row.get("observation_id"))
            and _is_hex16(row.get("session_hash"))
            and _is_hex16(row.get("tab_hash"))):
        return False
    if row.get("gear_unchanged") is not True:
        return False
    insuff = row.get("insufficiency")
    if isinstance(insuff, list):
        forbidden_for_receipt = (
            "guild_stash_excluded",
            "stash_title_unverified",
            "ground_label_only",
            "gold_receipt_not_exalted",
            "gear_changed_or_unverified",
            "non_exalted_currency",
            "estimated_price_excluded",
        )
        if any(code in forbidden_for_receipt for code in insuff):
            return False
    if not is_valid_digest(row.get("frame_digest")):
        return False
    if _parse_aware_iso(row.get("time")) is None:
        return False
    return True


def _load_observations_index(evidence_path: Path) -> tuple[bool, dict[str, dict | None], dict[str, float]]:
    if not evidence_path.exists():
        return True, {}, {}
    if not evidence_path.is_file():
        return False, {}, {}
    obs_by_id: dict[str, dict | None] = {}
    canonical_by_id: dict[str, str] = {}
    max_er_ts_by_scope: dict[str, float] = {}
    try:
        with evidence_path.open("rb") as stream:
            for raw_line in stream:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line, object_pairs_hook=_unique_pairs)
                except (ValueError, RecursionError):
                    continue
                if not isinstance(row, dict):
                    continue
                obs_id = row.get("observation_id")
                if _is_hex16(obs_id):
                    canon = json.dumps(row, sort_keys=True, ensure_ascii=False)
                    if obs_id in canonical_by_id:
                        if canonical_by_id[obs_id] != canon:
                            obs_by_id[obs_id] = None
                    else:
                        canonical_by_id[obs_id] = canon
                        obs_by_id[obs_id] = row
                league = _clean_text(row.get("league"))
                account_id = _clean_text(row.get("account_id"))
                ts = row.get("timestamp")
                if league and account_id and _is_finite_number(ts) and ts >= 0:
                    sk = f"{league.casefold()}::{account_id.casefold()}"
                    prev = max_er_ts_by_scope.get(sk, 0.0)
                    if float(ts) > prev:
                        max_er_ts_by_scope[sk] = float(ts)
    except OSError:
        return False, {}, {}
    return True, obs_by_id, max_er_ts_by_scope


def _collect_evidence_pixel_digests(evidence_path: Path) -> set[str]:
    digests: set[str] = set()
    if not evidence_path.exists() or not evidence_path.is_file():
        return digests
    try:
        with evidence_path.open("rb") as stream:
            for raw_line in stream:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line, object_pairs_hook=_unique_pairs)
                except (ValueError, RecursionError):
                    continue
                if isinstance(row, dict) and row.get("event_type") == "unverified_observation":
                    pixel_digest = row.get("frame_digest")
                    if is_valid_digest(pixel_digest):
                        digests.add(pixel_digest)
    except OSError:
        return digests
    return digests


def _read_confirmation_rows(confirmations_path: Path) -> tuple[bool, list[dict], set[tuple[str, str]]]:
    rows: list[dict] = []
    seen_canon: dict[tuple[str, str], str] = {}
    conflicted_keys: set[tuple[str, str]] = set()
    try:
        with confirmations_path.open("rb") as stream:
            for raw_line in stream:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line, object_pairs_hook=_unique_pairs)
                except (ValueError, RecursionError):
                    continue
                if not isinstance(item, dict):
                    continue
                rows.append(item)
                canon = json.dumps(item, sort_keys=True, ensure_ascii=False)
                for key_pair in _extract_conflict_keys(item):
                    prior = seen_canon.get(key_pair)
                    if prior is None:
                        seen_canon[key_pair] = canon
                    elif prior != canon:
                        conflicted_keys.add(key_pair)
    except OSError:
        return False, [], set()
    return True, rows, conflicted_keys


def _extract_conflict_keys(item: dict) -> list[tuple[str, str]]:
    keys: list[tuple[str, str]] = []
    league = _clean_text(item.get("league"))
    account_id = _clean_text(item.get("account_id"))
    scope = f"{league.casefold()}::{account_id.casefold()}" if league and account_id else ""
    ev_id = _clean_text(item.get("event_id"))
    if ev_id:
        keys.append(("event_id", f"{scope}:{ev_id}"))
    tx_id = _clean_text(item.get("transaction_id"))
    if tx_id:
        keys.append(("transaction_id", f"{scope}:{tx_id}"))
    src = item.get("source_provenance")
    if isinstance(src, dict):
        prov_id = _clean_text(src.get("provenance_id"))
        if prov_id:
            keys.append(("provenance_id", f"{scope}:{prov_id}"))
    fe = item.get("final_evidence")
    if isinstance(fe, dict):
        fe_id = _clean_text(fe.get("evidence_id"))
        if fe_id:
            keys.append(("evidence_id", f"{scope}:{fe_id}"))
    rcpt = item.get("trusted_receipt")
    if isinstance(rcpt, dict):
        rcpt_id = _clean_text(rcpt.get("receipt_id"))
        if rcpt_id:
            keys.append(("receipt_id", f"{scope}:{rcpt_id}"))
    after_id = item.get("after_observation_id")
    if _is_hex16(after_id):
        keys.append(("after_observation_id", f"{scope}:{after_id}"))
    linked_id = item.get("linked_observation_id")
    if _is_hex16(linked_id):
        keys.append(("linked_observation_id", f"{scope}:{linked_id}"))
    action_obs_id = item.get("action_observation_id")
    if _is_hex32(action_obs_id):
        keys.append(("action_observation_id", action_obs_id))
    action_frame_digest = item.get("action_frame_digest")
    if is_valid_digest(action_frame_digest):
        keys.append(("action_frame_digest", action_frame_digest))
    return keys


def _resolve_scope_baseline(
    *,
    scope_key: str,
    league: str,
    account_id: str,
    section: dict,
    ledger: dict,
    baseline_load,
    max_er_ts_by_scope: dict[str, float],
) -> tuple[dict | None, bool]:
    existing = section["scopes"].get(scope_key)
    if existing is not None:
        if baseline_load.exists:
            if not baseline_load.valid or baseline_load.baseline is None:
                return None, False
            bl = baseline_load.baseline
            if bl.account is not None and bl.account.casefold() != account_id.casefold():
                return None, False
            if bl.league is not None and bl.league.casefold() != league.casefold():
                return None, False
        return existing, False

    account = ledger["accounts"].get(scope_key)
    if isinstance(account, dict) and account.get("initialized") is True:
        init_balance = account["committed_stash_total"]
        baseline_epoch = max_er_ts_by_scope.get(scope_key, 0.0)
        if baseline_load.exists:
            if not baseline_load.valid or baseline_load.baseline is None:
                return None, False
            bl = baseline_load.baseline
            if bl.account is not None and bl.account.casefold() != account_id.casefold():
                return None, False
            if bl.league is not None and bl.league.casefold() != league.casefold():
                return None, False
            bl_dt = _parse_aware_iso(bl.recorded_at)
            if bl_dt is None:
                return None, False
            baseline_epoch = max(baseline_epoch, bl_dt.timestamp())
        return _empty_scope(league, account_id, init_balance, baseline_epoch), True

    if baseline_load.status == STATUS_NO_BASELINE or not baseline_load.exists:
        return None, False
    if baseline_load.status == STATUS_INVALID_BASELINE or not baseline_load.valid or baseline_load.baseline is None:
        return None, False
    bl = baseline_load.baseline
    if bl.account is not None and bl.account.casefold() != account_id.casefold():
        return None, False
    if bl.league is not None and bl.league.casefold() != league.casefold():
        return None, False
    bl_dt = _parse_aware_iso(bl.recorded_at)
    if bl_dt is None:
        return None, False
    return _empty_scope(league, account_id, bl.reported_count, bl_dt.timestamp()), True


def _validate_source_provenance(
    *,
    direction: str,
    character_id: str,
    src,
    scope: dict,
    account: dict | None,
) -> dict | None:
    if not isinstance(src, dict) or _has_forbidden_flag(src):
        return None
    prov_id = _clean_text(src.get("provenance_id"))
    kind = _clean_text(src.get("kind"))
    if not prov_id or not kind:
        return None
    if kind in FORBIDDEN_SOURCE_KINDS:
        return None
    if prov_id in scope["seen_provenance_ids"]:
        return None
    if account is not None and prov_id in account["seen_provenance_ids"]:
        return None

    from_char = _clean_text(src.get("from_character_id")) if "from_character_id" in src else None
    to_char = _clean_text(src.get("to_character_id")) if "to_character_id" in src else None
    other_char = _clean_text(src.get("other_character_id")) if "other_character_id" in src else None
    if other_char is not None and other_char.casefold() != character_id.casefold():
        return None
    if from_char is not None and from_char.casefold() != character_id.casefold():
        return None
    if to_char is not None and to_char.casefold() != character_id.casefold():
        return None
    if from_char is not None and to_char is not None and from_char.casefold() != to_char.casefold():
        return None

    source_lot_id = None
    source_lot_qty = 1
    purchased_lot = None
    exchange_lot_id = None

    if direction == "gain":
        if kind not in ALLOWED_GAIN_SOURCE_KINDS:
            return None
        if _is_protected_item(src):
            return None
        if kind in ("finalized_sale", "one_way_conversion"):
            source_lot_id = _clean_text(src.get("source_lot_provenance_id"))
            if not source_lot_id:
                return None
            lot_acq = _clean_text(src.get("source_lot_acquisition"))
            if lot_acq not in EARNED_ACQUISITION_SOURCES:
                return None
            if src.get("source_lot_protected") is True:
                return None
            if "source_lot_quantity" in src:
                source_lot_qty = src["source_lot_quantity"]
                if not _is_positive_int(source_lot_qty):
                    return None
            if (source_lot_id in scope["purchased_lot_ids"]
                    or source_lot_id in scope["exchange_lot_ids"]
                    or source_lot_id in scope["consumed_lot_ids"]):
                return None
            if account is not None and source_lot_id in account["lots"]:
                lot = account["lots"][source_lot_id]
                if (not lot["earned"] or lot["purchased"] or lot["preexisting"]
                        or lot["protected"] or lot["remaining_quantity"] < source_lot_qty
                        or _is_protected_item(lot)):
                    return None
            exch_ref = _clean_text(src.get("exchange_lot_id")) or _clean_text(src.get("exchange_pair_id"))
            if exch_ref and exch_ref in scope["exchange_lot_ids"]:
                return None
    else:
        if kind not in ALLOWED_SPEND_SOURCE_KINDS:
            return None
        if "purchased_lot" in src and src["purchased_lot"] is not None:
            raw_lot = src["purchased_lot"]
            if not isinstance(raw_lot, dict):
                return None
            lot_pid = _clean_text(raw_lot.get("provenance_id"))
            lot_name = _clean_text(raw_lot.get("item_name"))
            lot_cat = _clean_text(raw_lot.get("item_category"))
            lot_qty = raw_lot.get("quantity")
            if not (lot_pid and lot_name and lot_cat and _is_positive_int(lot_qty)):
                return None
            purchased_lot = raw_lot
        if kind == "currency_exchange":
            exch_id = (
                _clean_text(src.get("exchange_lot_id"))
                or _clean_text(src.get("exchange_pair_id"))
                or _clean_text(src.get("counterparty_lot_id"))
            )
            if exch_id:
                exchange_lot_id = exch_id

    return {
        "provenance_id": prov_id,
        "kind": kind,
        "source_lot_id": source_lot_id,
        "source_lot_qty": source_lot_qty,
        "purchased_lot": purchased_lot,
        "exchange_lot_id": exchange_lot_id,
    }


def _validate_final_evidence(
    *,
    direction: str,
    source_kind: str,
    verified_amount: int,
    event_id: str,
    transaction_id: str,
    provenance_id: str,
    fe,
    scope: dict,
    baseline_epoch: float,
    confirmed_epoch: float,
) -> tuple[str | None, float | None]:
    if not isinstance(fe, dict) or _has_forbidden_flag(fe):
        return None, None
    fe_id = _clean_text(fe.get("evidence_id"))
    if not fe_id or fe_id in scope["seen_evidence_ids"]:
        return None, None
    if fe_id in (event_id, transaction_id, provenance_id):
        return None, None
    if fe.get("finalized") is not True or fe.get("user_confirmed") is not True:
        return None, None
    if not is_exalted_orb_name(fe.get("currency_name")):
        return None, None
    if fe.get("amount") != verified_amount or not _is_positive_int(fe.get("amount")):
        return None, None
    fe_dt = _parse_aware_iso(fe.get("confirmed_at"))
    if fe_dt is None:
        return None, None
    fe_epoch = fe_dt.timestamp()
    if fe_epoch < baseline_epoch:
        return None, None
    if abs(confirmed_epoch - fe_epoch) > MAX_CONFIRMATION_STALENESS_SEC:
        return None, None
    ev_kind = _clean_text(fe.get("evidence_kind"))
    if direction == "gain":
        expected_kind = GAIN_EVIDENCE_KIND_BY_SOURCE.get(source_kind)
        if ev_kind != expected_kind:
            return None, None
        if source_kind == "one_way_conversion" and fe.get("one_way_final") is not True:
            return None, None
    else:
        if ev_kind not in ALLOWED_SPEND_EVIDENCE_KINDS:
            return None, None
        if fe.get("consumed") is not True:
            return None, None
    return fe_id, fe_epoch


def _validate_observation_mode(
    *,
    item: dict,
    balance_before: int,
    balance_after: int,
    confirmed_epoch: float,
    fe_epoch: float,
    scope: dict,
    obs_by_id: dict[str, dict | None],
) -> dict | None:
    before_id = item.get("before_observation_id")
    after_id = item.get("after_observation_id")
    if not (_is_hex16(before_id) and _is_hex16(after_id)) or before_id == after_id:
        return None
    if after_id in scope["seen_after_observation_ids"]:
        return None
    if [before_id, after_id] in scope["seen_observation_pairs"]:
        return None

    before_obs = obs_by_id.get(before_id)
    after_obs = obs_by_id.get(after_id)
    if before_obs is None or after_obs is None:
        return None
    if not (_is_valid_personal_currency_obs(before_obs) and _is_valid_personal_currency_obs(after_obs)):
        return None
    if before_obs["session_hash"] != after_obs["session_hash"]:
        return None
    if before_obs["tab_hash"] != after_obs["tab_hash"]:
        return None
    if before_obs["exalted_count"] != balance_before or after_obs["exalted_count"] != balance_after:
        return None
    if after_obs["seq"] <= before_obs["seq"]:
        return None
    if after_obs["recording_t"] < before_obs["recording_t"]:
        return None
    if after_obs["timestamp"] < before_obs["timestamp"]:
        return None

    before_dt = _parse_aware_iso(before_obs["time"])
    after_dt = _parse_aware_iso(after_obs["time"])
    if before_dt is None or after_dt is None:
        return None
    before_epoch = before_dt.timestamp()
    after_epoch = after_dt.timestamp()
    if before_epoch < scope["baseline_epoch"]:
        return None
    if after_epoch < before_epoch or (after_epoch - before_epoch) > MAX_RECORDING_SPAN_SEC:
        return None
    if confirmed_epoch < after_epoch or (confirmed_epoch - after_epoch) > MAX_CONFIRMATION_STALENESS_SEC:
        return None
    if fe_epoch < before_epoch:
        return None

    if scope["last_committed_epoch"] is not None and after_epoch < scope["last_committed_epoch"]:
        return None
    if scope["last_session_hash"] == before_obs["session_hash"]:
        if scope["last_tab_hash"] is not None and before_obs["tab_hash"] != scope["last_tab_hash"]:
            return None
        if scope["last_after_seq"] is not None and before_obs["seq"] < scope["last_after_seq"]:
            return None

    obs_digest = after_obs.get("frame_digest")
    if "frame_digest" in item:
        req_digest = item["frame_digest"]
        if req_digest is None:
            effective_digest = None
        else:
            if not is_valid_digest(req_digest):
                return None
            if not is_valid_digest(obs_digest) or req_digest != obs_digest:
                return None
            effective_digest = req_digest
    else:
        effective_digest = obs_digest if is_valid_digest(obs_digest) else None

    return {
        "frame_digest": effective_digest,
        "committed_epoch": after_epoch,
        "session_hash": after_obs["session_hash"],
        "tab_hash": after_obs["tab_hash"],
        "after_seq": after_obs["seq"],
        "before_obs_id": before_id,
        "after_obs_id": after_id,
        "receipt_id": None,
        "trusted_tab_id": None,
    }


def _validate_receipt_mode(
    *,
    item: dict,
    direction: str,
    balance_before: int,
    balance_after: int,
    verified_amount: int,
    event_id: str,
    transaction_id: str,
    provenance_id: str,
    evidence_id: str,
    confirmed_epoch: float,
    scope: dict,
    obs_by_id: dict[str, dict | None],
) -> dict | None:
    if item.get("before_observation_id") is not None or item.get("after_observation_id") is not None:
        return None
    rcpt = item.get("trusted_receipt")
    if not isinstance(rcpt, dict) or _has_forbidden_flag(rcpt):
        return None
    rcpt_id = _clean_text(rcpt.get("receipt_id"))
    if not rcpt_id or rcpt_id in scope["seen_receipt_ids"]:
        return None
    if rcpt_id in (event_id, transaction_id, provenance_id, evidence_id):
        return None
    if rcpt.get("user_confirmed") is not True or rcpt.get("full_details_confirmed") is not True:
        return None
    if _clean_text(rcpt.get("receipt_source")) not in ALLOWED_RECEIPT_SOURCES:
        return None
    if _clean_text(rcpt.get("tab_scope")) != "personal_currency_tab":
        return None
    tab_id = _clean_text(rcpt.get("tab_id"))
    if not tab_id:
        return None
    if scope["trusted_tab_id"] is not None and scope["trusted_tab_id"] != tab_id:
        return None
    if not is_exalted_orb_name(rcpt.get("currency_name")):
        return None
    if rcpt.get("direction") != direction:
        return None
    if (rcpt.get("balance_before") != balance_before
            or rcpt.get("balance_after") != balance_after
            or rcpt.get("verified_amount") != verified_amount):
        return None
    if not _clean_text(rcpt.get("transaction_summary")):
        return None
    rcpt_dt = _parse_aware_iso(rcpt.get("confirmed_at"))
    if rcpt_dt is None:
        return None
    rcpt_epoch = rcpt_dt.timestamp()
    if rcpt_epoch < scope["baseline_epoch"]:
        return None
    if abs(confirmed_epoch - rcpt_epoch) > MAX_CONFIRMATION_STALENESS_SEC:
        return None
    if scope["last_committed_epoch"] is not None:
        if confirmed_epoch < scope["last_committed_epoch"] or rcpt_epoch < scope["last_committed_epoch"]:
            return None

    req_digest = item.get("frame_digest")
    linked_obs_id = item.get("linked_observation_id")
    used_linked_id = None
    linked_session_hash = None
    if req_digest is not None or linked_obs_id is not None:
        if not _is_hex16(linked_obs_id):
            return None
        if req_digest is not None and not is_valid_digest(req_digest):
            return None
        if linked_obs_id in scope["seen_after_observation_ids"]:
            return None
        linked_obs = obs_by_id.get(linked_obs_id)
        if linked_obs is None or not _is_valid_receipt_linked_obs(linked_obs):
            return None
        if req_digest is not None and linked_obs["frame_digest"] != req_digest:
            return None
        linked_dt = _parse_aware_iso(linked_obs["time"])
        if linked_dt is None:
            return None
        linked_epoch = linked_dt.timestamp()
        if linked_epoch < scope["baseline_epoch"]:
            return None
        if confirmed_epoch < linked_epoch or (confirmed_epoch - linked_epoch) > MAX_CONFIRMATION_STALENESS_SEC:
            return None
        if scope["last_committed_epoch"] is not None and linked_epoch < scope["last_committed_epoch"]:
            return None
        used_linked_id = linked_obs_id
        linked_session_hash = linked_obs["session_hash"]

    return {
        "frame_digest": None,
        "committed_epoch": max(confirmed_epoch, rcpt_epoch),
        "session_hash": linked_session_hash if linked_session_hash is not None else scope["last_session_hash"],
        "tab_hash": scope["last_tab_hash"],
        "after_seq": scope["last_after_seq"],
        "before_obs_id": None,
        "after_obs_id": used_linked_id,
        "receipt_id": rcpt_id,
        "trusted_tab_id": tab_id,
    }


def _lookup_verified_action_ref(
    root: Path,
    confirmation: dict,
    observations: dict[str, dict],
) -> dict | None:
    try:
        mod = importlib.import_module(".economy_action_link", __package__)
    except ImportError:
        return None
    resolver = getattr(mod, "verified_action_ref", None)
    if not callable(resolver):
        return None
    try:
        ref = resolver(root, confirmation, observations)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return None
    return ref if isinstance(ref, dict) else None


def _classify_action_request(item: dict) -> str:
    present = [key for key in ACTION_REF_INPUT_KEYS if key in item]
    if not present:
        return "none"
    if "confirmed_action" in item and type(item["confirmed_action"]) is not bool:
        return "invalid"
    has_ref_fields = any(
        key in item and item[key] is not None
        for key in ("action_observation_id", "recording_session_hash", "action_frame_digest")
    )
    if item.get("confirmed_action") is False and not has_ref_fields:
        return "none"
    if item.get("confirmed_action") is not True:
        return "invalid"
    if not (_is_hex32(item.get("action_observation_id"))
            and _is_hex16(item.get("recording_session_hash"))
            and is_valid_digest(item.get("action_frame_digest"))):
        return "invalid"
    return "action"


def _validate_action_ref_record(
    *,
    ref: dict | None,
    item: dict,
    account_id: str,
    league: str,
    character_id: str,
    evidence_mode: str,
    baseline_epoch: float,
    confirmed_epoch: float,
    fe_epoch: float | None,
    valid_observations: dict[str, dict],
    evidence_pixel_digests: set[str],
) -> dict | None:
    if not isinstance(ref, dict) or _has_forbidden_flag(ref):
        return None
    if type(ref.get("version")) is not int or ref["version"] != SCHEMA_VERSION:
        return None
    action_obs_id = ref.get("action_observation_id")
    rec_session_hash = ref.get("recording_session_hash")
    action_digest = ref.get("action_frame_digest")
    if not (_is_hex32(action_obs_id)
            and _is_hex16(rec_session_hash)
            and is_valid_digest(action_digest)):
        return None
    if (action_obs_id != item.get("action_observation_id")
            or rec_session_hash != item.get("recording_session_hash")
            or action_digest != item.get("action_frame_digest")):
        return None
    if action_digest in evidence_pixel_digests:
        return None
    dataset = ref.get("dataset")
    action_kind = ref.get("action_kind")
    if dataset not in ALLOWED_ACTION_DATASETS or action_kind not in ALLOWED_ACTION_KINDS:
        return None
    rec_t = ref.get("recording_t")
    if not _is_finite_number(rec_t) or float(rec_t) < 0:
        return None
    captured_at = ref.get("captured_at")
    captured_dt = _parse_aware_iso(captured_at)
    if captured_dt is None:
        return None
    captured_epoch = captured_dt.timestamp()
    if captured_epoch < baseline_epoch:
        return None
    if confirmed_epoch < captured_epoch or (confirmed_epoch - captured_epoch) > MAX_CONFIRMATION_STALENESS_SEC:
        return None
    if fe_epoch is not None and abs(fe_epoch - captured_epoch) > MAX_CONFIRMATION_STALENESS_SEC:
        return None

    ref_acct = _clean_text(ref.get("account_id")) if "account_id" in ref and ref["account_id"] is not None else None
    if "account_id" in ref and ref["account_id"] is not None and (ref_acct is None or ref_acct.casefold() != account_id.casefold()):
        return None
    ref_league = _clean_text(ref.get("league")) if "league" in ref and ref["league"] is not None else None
    if "league" in ref and ref["league"] is not None and (ref_league is None or ref_league.casefold() != league.casefold()):
        return None
    ref_char = _clean_text(ref.get("character_id")) if "character_id" in ref and ref["character_id"] is not None else None
    if "character_id" in ref and ref["character_id"] is not None and (ref_char is None or ref_char.casefold() != character_id.casefold()):
        return None
    if "user_confirmed" in ref and ref["user_confirmed"] is not True:
        return None

    ref_obs_id = ref.get("observation_id")
    if ref_obs_id is not None:
        if not _is_hex16(ref_obs_id):
            return None
        ref_obs = valid_observations.get(ref_obs_id)
        if ref_obs is None:
            return None
        if ref_obs.get("session_hash") != rec_session_hash:
            return None
        if ref_obs.get("stash_kind") in ("guild_stash", "unverified_stash"):
            return None
        if ref_obs.get("gear_unchanged") is False:
            return None
        insuff = ref_obs.get("insufficiency")
        if isinstance(insuff, list) and any(code in FORBIDDEN_ACTION_OBS_INSUFFICIENCIES for code in insuff):
            return None
        ref_obs_dt = _parse_aware_iso(ref_obs.get("time"))
        if ref_obs_dt is None:
            return None
        ref_obs_epoch = ref_obs_dt.timestamp()
        if ref_obs_epoch < baseline_epoch:
            return None
        if abs(ref_obs_epoch - captured_epoch) > MAX_RECORDING_SPAN_SEC:
            return None

    if evidence_mode == "personal_tab_observations":
        after_id = item.get("after_observation_id")
        before_id = item.get("before_observation_id")
        before_obs = valid_observations.get(before_id) if _is_hex16(before_id) else None
        after_obs = valid_observations.get(after_id) if _is_hex16(after_id) else None
        if before_obs is None or after_obs is None:
            return None
        if not (_is_valid_personal_currency_obs(before_obs) and _is_valid_personal_currency_obs(after_obs)):
            return None
        if rec_session_hash != after_obs["session_hash"]:
            return None
        after_dt = _parse_aware_iso(after_obs["time"])
        if after_dt is None:
            return None
        after_epoch = after_dt.timestamp()
        if captured_epoch > after_epoch + ACTION_TIME_TOLERANCE_SEC or (after_epoch - captured_epoch) > MAX_RECORDING_SPAN_SEC:
            return None
        if float(rec_t) > float(after_obs["recording_t"]) + ACTION_TIME_TOLERANCE_SEC:
            return None
    else:
        linked_id = item.get("linked_observation_id")
        if linked_id is not None:
            linked_obs = valid_observations.get(linked_id) if _is_hex16(linked_id) else None
            if linked_obs is None or not _is_valid_receipt_linked_obs(linked_obs):
                return None
            if rec_session_hash != linked_obs["session_hash"]:
                return None
            linked_dt = _parse_aware_iso(linked_obs["time"])
            if linked_dt is None:
                return None
            if abs(linked_dt.timestamp() - captured_epoch) > MAX_RECORDING_SPAN_SEC:
                return None

    return {
        "action_observation_id": action_obs_id,
        "recording_session_hash": rec_session_hash,
        "action_frame_digest": action_digest,
        "dataset": dataset,
        "action_kind": action_kind,
        "recording_t": float(rec_t),
        "captured_at": captured_at.strip(),
        "observation_id": ref_obs_id,
    }


def _action_id_used_in_section(section: dict, action_obs_id: str) -> bool:
    for scope in section["scopes"].values():
        if action_obs_id in scope["seen_action_observation_ids"]:
            return True
    return False


def _action_digest_used_in_section(section: dict, action_frame_digest: str) -> bool:
    for scope in section["scopes"].values():
        if action_frame_digest in scope["seen_action_frame_digests"]:
            return True
    return False


def apply_user_confirmations(
    root: Path,
    ledger: dict,
    *,
    current_league: str | None = None,
) -> bool:
    root = Path(root).absolute()
    confirmations_path = _child(root, CONFIRMATIONS_FILENAME)
    if not confirmations_path.exists():
        return False
    if not confirmations_path.is_file():
        return False

    section = _validate_section(ledger.get(LEDGER_SECTION_KEY))
    ok_rows, rows, conflicted_keys = _read_confirmation_rows(confirmations_path)
    if not ok_rows or not rows:
        return False

    evidence_path = _child(root, EVIDENCE_FILENAME)
    ok_obs, obs_by_id, max_er_ts_by_scope = _load_observations_index(evidence_path)
    if not ok_obs:
        return False
    evidence_pixel_digests = _collect_evidence_pixel_digests(evidence_path)
    valid_observations = {oid: row for oid, row in obs_by_id.items() if isinstance(row, dict)}

    baseline_load = load_user_baseline(root=root)
    mutated = False

    for item in rows:
        if _has_forbidden_flag(item):
            continue
        if item.get("schema_version") != SCHEMA_VERSION:
            continue
        if item.get("user_confirmed") is not True or item.get("permission_granted") is not True:
            continue
        if _clean_text(item.get("confirmation_source")) not in ALLOWED_CONFIRMATION_SOURCES:
            continue
        if any(kp in conflicted_keys for kp in _extract_conflict_keys(item)):
            continue

        event_id = _clean_text(item.get("event_id"))
        tx_id = _clean_text(item.get("transaction_id"))
        league = _clean_text(item.get("league"))
        account_id = _clean_text(item.get("account_id"))
        character_id = _clean_text(item.get("character_id"))
        direction = _clean_text(item.get("direction"))
        evidence_mode = _clean_text(item.get("evidence_mode"))
        if not (event_id and tx_id and league and account_id and character_id
                and direction in ALLOWED_DIRECTIONS and evidence_mode in ALLOWED_EVIDENCE_MODES):
            continue
        expected_league = _clean_text(current_league)
        if expected_league is not None and league.casefold() != expected_league.casefold():
            continue
        if not is_exalted_orb_name(item.get("currency_name")):
            continue

        balance_before = item.get("balance_before")
        balance_after = item.get("balance_after")
        verified_amount = item.get("verified_amount")
        if not (_is_non_negative_int(balance_before)
                and _is_non_negative_int(balance_after)
                and _is_positive_int(verified_amount)):
            continue
        if direction == "gain" and (balance_after - balance_before) != verified_amount:
            continue
        if direction == "spend" and (balance_before - balance_after) != verified_amount:
            continue

        confirmed_dt = _parse_aware_iso(item.get("confirmed_at"))
        if confirmed_dt is None:
            continue
        confirmed_epoch = confirmed_dt.timestamp()

        scope_key = f"{league.casefold()}::{account_id.casefold()}"
        scope, is_new_scope = _resolve_scope_baseline(
            scope_key=scope_key,
            league=league,
            account_id=account_id,
            section=section,
            ledger=ledger,
            baseline_load=baseline_load,
            max_er_ts_by_scope=max_er_ts_by_scope,
        )
        if scope is None:
            continue
        if confirmed_epoch < scope["baseline_epoch"]:
            continue
        if balance_before != scope["current_balance"]:
            continue

        account = ledger["accounts"].get(scope_key)
        if event_id in scope["seen_event_ids"] or tx_id in scope["seen_transaction_ids"]:
            continue
        if account is not None and (
            event_id in account["seen_event_ids"] or tx_id in account["seen_transaction_ids"]
        ):
            continue

        src_info = _validate_source_provenance(
            direction=direction,
            character_id=character_id,
            src=item.get("source_provenance"),
            scope=scope,
            account=account,
        )
        if src_info is None:
            continue

        fe_id, fe_epoch = _validate_final_evidence(
            direction=direction,
            source_kind=src_info["kind"],
            verified_amount=verified_amount,
            event_id=event_id,
            transaction_id=tx_id,
            provenance_id=src_info["provenance_id"],
            fe=item.get("final_evidence"),
            scope=scope,
            baseline_epoch=scope["baseline_epoch"],
            confirmed_epoch=confirmed_epoch,
        )
        if fe_id is None or fe_epoch is None:
            continue

        if evidence_mode == "personal_tab_observations":
            mode_result = _validate_observation_mode(
                item=item,
                balance_before=balance_before,
                balance_after=balance_after,
                confirmed_epoch=confirmed_epoch,
                fe_epoch=fe_epoch,
                scope=scope,
                obs_by_id=obs_by_id,
            )
        else:
            mode_result = _validate_receipt_mode(
                item=item,
                direction=direction,
                balance_before=balance_before,
                balance_after=balance_after,
                verified_amount=verified_amount,
                event_id=event_id,
                transaction_id=tx_id,
                provenance_id=src_info["provenance_id"],
                evidence_id=fe_id,
                confirmed_epoch=confirmed_epoch,
                scope=scope,
                obs_by_id=obs_by_id,
            )
        if mode_result is None:
            continue

        action_req_kind = _classify_action_request(item)
        if action_req_kind == "invalid":
            continue
        verified_action = None
        if action_req_kind == "action":
            action_obs_id = item["action_observation_id"]
            action_frame_digest = item["action_frame_digest"]
            if _action_id_used_in_section(section, action_obs_id):
                continue
            if _action_digest_used_in_section(section, action_frame_digest):
                continue
            raw_ref = _lookup_verified_action_ref(root, item, valid_observations)
            verified_action = _validate_action_ref_record(
                ref=raw_ref,
                item=item,
                account_id=account_id,
                league=league,
                character_id=character_id,
                evidence_mode=evidence_mode,
                baseline_epoch=scope["baseline_epoch"],
                confirmed_epoch=confirmed_epoch,
                fe_epoch=fe_epoch,
                valid_observations=valid_observations,
                evidence_pixel_digests=evidence_pixel_digests,
            )
            if verified_action is None:
                continue
            ref_obs_id = verified_action["observation_id"]
            if ref_obs_id is not None and ref_obs_id in scope["seen_action_ref_observation_ids"]:
                continue

        signed_delta = verified_amount if direction == "gain" else -verified_amount
        if account is not None and account.get("initialized") is True:
            if (account["committed_stash_total"] + signed_delta < 0
                    or account["committed_combined_total"] + signed_delta < 0):
                continue

        if is_new_scope:
            section["scopes"][scope_key] = scope
        ledger[LEDGER_SECTION_KEY] = section

        scope["current_balance"] = balance_after
        scope["net_points"] += signed_delta * EXALTED_POINTS
        scope["last_committed_epoch"] = mode_result["committed_epoch"]
        scope["last_session_hash"] = mode_result["session_hash"]
        scope["last_tab_hash"] = mode_result["tab_hash"]
        scope["last_after_seq"] = mode_result["after_seq"]
        if mode_result["trusted_tab_id"] is not None:
            scope["trusted_tab_id"] = mode_result["trusted_tab_id"]

        scope["seen_event_ids"].append(event_id)
        scope["seen_transaction_ids"].append(tx_id)
        scope["seen_provenance_ids"].append(src_info["provenance_id"])
        scope["seen_evidence_ids"].append(fe_id)
        if mode_result["receipt_id"] is not None:
            scope["seen_receipt_ids"].append(mode_result["receipt_id"])
        if mode_result["after_obs_id"] is not None:
            scope["seen_after_observation_ids"].append(mode_result["after_obs_id"])
            if mode_result["before_obs_id"] is not None:
                scope["seen_observation_pairs"].append(
                    [mode_result["before_obs_id"], mode_result["after_obs_id"]]
                )
        if verified_action is not None:
            scope["seen_action_observation_ids"].append(verified_action["action_observation_id"])
            scope["seen_action_frame_digests"].append(verified_action["action_frame_digest"])
            if verified_action["observation_id"] is not None:
                scope["seen_action_ref_observation_ids"].append(verified_action["observation_id"])
            scope["action_attributions"].append({
                "event_id": event_id,
                "transaction_id": tx_id,
                "action_observation_id": verified_action["action_observation_id"],
                "recording_session_hash": verified_action["recording_session_hash"],
                "action_frame_digest": verified_action["action_frame_digest"],
                "dataset": verified_action["dataset"],
                "action_kind": verified_action["action_kind"],
                "recording_t": verified_action["recording_t"],
                "captured_at": verified_action["captured_at"],
                "observation_id": verified_action["observation_id"],
                "signed_points": signed_delta * EXALTED_POINTS,
                "confirmation": json.loads(json.dumps(item, ensure_ascii=False)),
            })
        if src_info["purchased_lot"] is not None:
            scope["purchased_lot_ids"].append(src_info["purchased_lot"]["provenance_id"].strip())
        if src_info["exchange_lot_id"] is not None:
            scope["exchange_lot_ids"].append(src_info["exchange_lot_id"])
        if src_info["source_lot_id"] is not None:
            scope["consumed_lot_ids"].append(src_info["source_lot_id"])

        if account is None:
            account = _empty_account(league, account_id)
            ledger["accounts"][scope_key] = account
        account["seen_event_ids"].append(event_id)
        account["seen_transaction_ids"].append(tx_id)
        account["seen_provenance_ids"].append(src_info["provenance_id"])
        if src_info["purchased_lot"] is not None:
            _register_lot(account, src_info["purchased_lot"], forced_source="purchase")
        if src_info["source_lot_id"] is not None and src_info["source_lot_id"] in account["lots"]:
            account["lots"][src_info["source_lot_id"]]["remaining_quantity"] -= src_info["source_lot_qty"]
        if account["initialized"] is True:
            account["committed_stash_total"] += signed_delta
            account["committed_combined_total"] += signed_delta

        mutated = True

    return mutated


def resolve_verified_action_credits(root: Path, ledger: dict) -> tuple[dict[str, int], dict[str, int]]:
    raw_section = ledger.get(LEDGER_SECTION_KEY)
    if raw_section is None:
        return {}, {}
    section = _validate_section(raw_section)
    has_any = any(scope["action_attributions"] for scope in section["scopes"].values())
    if not has_any:
        return {}, {}

    root = Path(root).absolute()
    evidence_path = _child(root, EVIDENCE_FILENAME)
    ok_obs, obs_by_id, _ = _load_observations_index(evidence_path)
    if not ok_obs:
        return {}, {}
    evidence_pixel_digests = _collect_evidence_pixel_digests(evidence_path)
    valid_observations = {oid: row for oid, row in obs_by_id.items() if isinstance(row, dict)}

    baseline_load = load_user_baseline(root=root)
    if baseline_load.exists and (not baseline_load.valid or baseline_load.baseline is None):
        return {}, {}

    session_points: dict[str, int] = {}
    ui_points: dict[str, int] = {}
    used_action_ids: set[str] = set()
    used_action_digests: set[str] = set()

    for scope in section["scopes"].values():
        if baseline_load.exists and baseline_load.baseline is not None:
            bl = baseline_load.baseline
            if bl.account is not None and bl.account.casefold() != scope["account_id"].casefold():
                continue
            if bl.league is not None and bl.league.casefold() != scope["league"].casefold():
                continue
        for attr in scope["action_attributions"]:
            action_obs_id = attr["action_observation_id"]
            action_digest = attr["action_frame_digest"]
            if action_obs_id in used_action_ids or action_digest in used_action_digests:
                continue
            conf = attr["confirmation"]
            if _classify_action_request(conf) != "action":
                continue
            confirmed_dt = _parse_aware_iso(conf.get("confirmed_at"))
            if confirmed_dt is None:
                continue
            fe = conf.get("final_evidence")
            fe_dt = _parse_aware_iso(fe.get("confirmed_at")) if isinstance(fe, dict) else None
            if fe_dt is None:
                continue
            evidence_mode = _clean_text(conf.get("evidence_mode"))
            character_id = _clean_text(conf.get("character_id"))
            if evidence_mode not in ALLOWED_EVIDENCE_MODES or not character_id:
                continue
            raw_ref = _lookup_verified_action_ref(root, conf, valid_observations)
            verified = _validate_action_ref_record(
                ref=raw_ref,
                item=conf,
                account_id=scope["account_id"],
                league=scope["league"],
                character_id=character_id,
                evidence_mode=evidence_mode,
                baseline_epoch=scope["baseline_epoch"],
                confirmed_epoch=confirmed_dt.timestamp(),
                fe_epoch=fe_dt.timestamp(),
                valid_observations=valid_observations,
                evidence_pixel_digests=evidence_pixel_digests,
            )
            if verified is None:
                continue
            if (verified["action_observation_id"] != attr["action_observation_id"]
                    or verified["recording_session_hash"] != attr["recording_session_hash"]
                    or verified["action_frame_digest"] != attr["action_frame_digest"]
                    or verified["dataset"] != attr["dataset"]
                    or verified["action_kind"] != attr["action_kind"]
                    or abs(verified["recording_t"] - float(attr["recording_t"])) > 1e-6
                    or verified["captured_at"] != attr["captured_at"]
                    or verified["observation_id"] != attr["observation_id"]):
                continue
            used_action_ids.add(action_obs_id)
            used_action_digests.add(action_digest)
            target = session_points if verified["dataset"] == "sessions" else ui_points
            digest = verified["action_frame_digest"]
            updated = target.get(digest, 0) + attr["signed_points"]
            if updated == 0:
                target.pop(digest, None)
            else:
                target[digest] = updated

    return session_points, ui_points
