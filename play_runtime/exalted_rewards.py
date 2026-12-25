"""Verified Exalted Orb economy reward contract and atomic ledger evaluator."""

import json
import math
from pathlib import Path, PureWindowsPath
import re
import stat
from tempfile import NamedTemporaryFile

from .currency_rewards import (
    is_supported_currency_name,
    points_per_currency,
    resolve_currency_multipliers,
)
from .exalted_baseline import apply_baseline_gate, finalize_baseline_state, load_user_baseline
try:
    from .vision_exam import _child
except ImportError:
    def _child(parent, name):
        if (not isinstance(name, str) or not name or name.endswith((" ", "."))
                or any(c in name for c in '/\\:<>"|?*\0') or PureWindowsPath(name).is_reserved()):
            raise ValueError("Unsafe exam path")
        path = Path(parent) / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            return path
        if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024
                or path.resolve(strict=True) != path.parent.resolve(strict=True) / name):
            raise ValueError("Unsafe exam path")
        return path

EXALTED_POINTS = 1000
SCHEMA_VERSION = 1
EVIDENCE_FILENAME = "economy_evidence.jsonl"
ECONOMY_WEIGHTS_FILENAME = "vision_economy_weights.json"
UI_ECONOMY_WEIGHTS_FILENAME = "vision_ui_economy_weights.json"
LEDGER_FILENAME = "vision_economy_ledger.json"
MIN_OCR_CONFIDENCE = 0.95

DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")

EXALTED_ORB_NAMES = frozenset({
    "Exalted Orb",
    "엑잘티드 오브",
})

EXALTED_ORB_NAMES_CF = frozenset(name.casefold() for name in EXALTED_ORB_NAMES)

PROTECTED_ITEM_NAMES_CF = frozenset({
    "과부우박",
    "widowhail",
    "유황 창",
    "sulfur spear",
    "brimstone spear",
    "여우 그림자",
    "foxshade",
    "밤의 방랑자",
    "wanderlust",
    "검은 심장",
    "blackheart",
})

PROTECTED_SLOTS = frozenset({
    "equipped",
    "weapon",
    "offhand",
    "helmet",
    "body",
    "body_armour",
    "gloves",
    "boots",
    "amulet",
    "ring",
    "ring1",
    "ring2",
    "belt",
    "flask",
    "charm",
    "jewel",
    "jewel_socket",
    "socketed_jewel",
})

PROTECTED_CATEGORIES = frozenset({
    "equipped_gear",
    "protected_gear",
    "protected_jewel",
    "equipped_jewel",
})

EVENT_TYPES = frozenset({
    "baseline_snapshot",
    "lot_acquired",
    "exalted_receipt",
    "currency_receipt",
    "stash_confirmed",
    "exalted_spend",
    "currency_spend",
    "internal_transfer",
})

EARNED_ACQUISITION_SOURCES = frozenset({
    "monster_drop",
    "quest_or_chest_drop",
})

EXCLUDED_ACQUISITION_SOURCES = frozenset({
    "purchase",
    "preexisting",
    "trade_in",
    "transfer",
    "recirculation",
})

ALL_ACQUISITION_SOURCES = EARNED_ACQUISITION_SOURCES | EXCLUDED_ACQUISITION_SOURCES

ELIGIBLE_RECEIPT_SOURCES = frozenset({
    "monster_drop",
    "finalized_sale",
    "one_way_conversion",
})

VALID_SPEND_REASONS = frozenset({
    "trade_purchase",
    "crafting",
    "currency_exchange",
    "npc_purchase",
    "map_device",
    "other_verified_spend",
})

INTERNAL_TRANSFER_DIRECTIONS = frozenset({
    "deposit",
    "withdrawal",
    "tab_transfer",
    "character_shift",
})

EVENT_SCHEMA_CONTRACT = {
    "version": SCHEMA_VERSION,
    "evidence_file": EVIDENCE_FILENAME,
    "output_file": ECONOMY_WEIGHTS_FILENAME,
    "ledger_file": LEDGER_FILENAME,
    "points_per_exalted": EXALTED_POINTS,
    "accepted_exalted_names": sorted(EXALTED_ORB_NAMES),
    "common_required_fields": {
        "schema_version": "int == 1",
        "event_id": "non-empty str (unique per JSONL line)",
        "transaction_id": "non-empty str (idempotency key per logical transaction)",
        "timestamp": "finite int|float >= 0",
        "league": "non-empty str",
        "account_id": "non-empty str",
        "character_id": "non-empty str",
        "event_type": sorted(EVENT_TYPES),
        "evidence": {
            "ocr_confidence": f"finite int|float >= {MIN_OCR_CONFIDENCE}",
            "ocr_ambiguous": "exact bool False",
            "source_kind": "non-empty str",
            "ocr_readings": "optional non-empty list of identical readings",
            "partial_ocr": "optional exact bool False",
        },
    },
    "snapshot_object": {
        "all_tabs_confirmed": "exact bool True",
        "stash_tabs": "non-empty dict[str, int >= 0] of all stash tabs Exalted counts",
        "stash_total_exalted": "int == sum(stash_tabs.values())",
        "inventory_exalted": "int >= 0 for event character_id",
        "expected_tab_count": "optional int == len(stash_tabs)",
        "character_inventories": "optional dict[str, int >= 0] consistent with inventory_exalted",
    },
    "event_types": {
        "baseline_snapshot": {
            "required": ["snapshot"],
            "optional": ["preexisting_lots"],
            "points_effect": "0 (initializes baseline and excludes pre-existing assets)",
        },
        "lot_acquired": {
            "required": [
                "provenance_id",
                "item_name",
                "item_category",
                "quantity",
                "acquisition_source",
            ],
            "optional": [
                "protected",
                "is_protected",
                "equipped",
                "socketed_jewel",
                "slot",
                "frame_digest",
            ],
            "points_effect": "0 (registers earned vs purchased/preexisting/protected lot by provenance_id)",
        },
        "exalted_receipt": {
            "required": [
                "provenance_id",
                "source_type",
                "currency_name",
                "quantity",
                "frame_digest",
                "receipt_evidence",
            ],
            "conditional_required": {
                "finalized_sale": [
                    "source_lot_provenance_id",
                    "finalized == True",
                ],
                "one_way_conversion": [
                    "source_lot_provenance_id",
                    "finalized == True",
                    "one_way_final == True",
                ],
            },
            "optional": [
                "source_lot_quantity",
                "snapshot",
                "session_id",
                "action_window",
                "action_window_id",
            ],
            "points_effect": "+1000 per orb only when backed by verified receipt AND confirmed all-tabs stash + combined gain",
        },
        "stash_confirmed": {
            "required": ["snapshot"],
            "optional": ["deposit_provenance_ids", "frame_digest", "session_id"],
            "points_effect": "settles pending verified earned receipts up to min(pending, stash_delta, combined_delta) * 1000",
        },
        "exalted_spend": {
            "required": [
                "currency_name",
                "quantity",
                "spend_reason",
                "spend_evidence",
                "snapshot",
            ],
            "optional": ["frame_digest", "purchased_lot", "session_id", "action_window"],
            "points_effect": "-1000 per verified net outflow from tracked store; lowers committed baseline; never zero-clamped",
        },
        "internal_transfer": {
            "required": ["direction", "snapshot"],
            "optional": ["from_character_id", "to_character_id", "quantity"],
            "points_effect": "0 (reconciles internal deposit/withdrawal/tab transfer/character shift)",
        },
    },
    "output_contract": {
        "version": SCHEMA_VERSION,
        "points_per_exalted": EXALTED_POINTS,
        "points_by_digest": {"<64 lowercase hex>": "signed int multiple of 1000 (non-zero)"},
        "total_points": "signed int multiple of 1000 (never zero-clamped, never clamped to 6)",
    },
    "forbidden": [
        "market API calls or price inference",
        "magic standalone verified flag without structural evidence",
        "crediting pre-existing assets, internal transfers, withdrawals, deposits, tab moves, character shifts, recirculation, resale/repurchase",
        "crediting protected gear or jewels",
        "crediting ambiguous or low-confidence OCR or partial stash tab scans",
        "duplicate credit across retries, restarts, or overlapping action frames",
    ],
}


def is_exalted_orb_name(name) -> bool:
    return isinstance(name, str) and name.strip().casefold() in EXALTED_ORB_NAMES_CF


def is_valid_digest(value) -> bool:
    return isinstance(value, str) and bool(DIGEST_RE.fullmatch(value))


def _unique_pairs(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate JSON key")
    return obj


def _is_int(value) -> bool:
    return type(value) is int


def _is_non_negative_int(value) -> bool:
    return type(value) is int and value >= 0


def _is_positive_int(value) -> bool:
    return type(value) is int and value >= 1


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _clean_text(value):
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _is_protected_item(payload: dict) -> bool:
    if not isinstance(payload, dict):
        return True
    for flag in ("protected", "is_protected", "equipped", "was_equipped", "socketed", "socketed_jewel"):
        if payload.get(flag) is True:
            return True
    slot = _clean_text(payload.get("slot"))
    if slot and slot.casefold() in PROTECTED_SLOTS:
        return True
    category = _clean_text(payload.get("item_category"))
    if category and category.casefold() in PROTECTED_CATEGORIES:
        return True
    name = _clean_text(payload.get("item_name"))
    if name and name.casefold() in PROTECTED_ITEM_NAMES_CF:
        return True
    return False


def _validate_evidence(evidence) -> bool:
    if not isinstance(evidence, dict):
        return False
    confidence = evidence.get("ocr_confidence")
    if not _is_finite_number(confidence) or confidence < MIN_OCR_CONFIDENCE or confidence > 1.0:
        return False
    if evidence.get("ocr_ambiguous") is not False:
        return False
    if not _clean_text(evidence.get("source_kind")):
        return False
    if "partial_ocr" in evidence and evidence["partial_ocr"] is not False:
        return False
    if "ocr_readings" in evidence:
        readings = evidence["ocr_readings"]
        if not isinstance(readings, list) or not readings:
            return False
        first = readings[0]
        if any(item != first for item in readings[1:]):
            return False
    return True


def _validate_snapshot(snapshot, character_id: str):
    if not isinstance(snapshot, dict):
        return None
    if snapshot.get("all_tabs_confirmed") is not True:
        return None
    tabs = snapshot.get("stash_tabs")
    if not isinstance(tabs, dict) or not tabs:
        return None
    stash_sum = 0
    for tab_name, count in tabs.items():
        if not _clean_text(tab_name) or not _is_non_negative_int(count):
            return None
        stash_sum += count
    stash_total = snapshot.get("stash_total_exalted")
    if not _is_non_negative_int(stash_total) or stash_total != stash_sum:
        return None
    inventory_exalted = snapshot.get("inventory_exalted")
    if not _is_non_negative_int(inventory_exalted):
        return None
    if "expected_tab_count" in snapshot:
        expected_tabs = snapshot["expected_tab_count"]
        if not _is_positive_int(expected_tabs) or expected_tabs != len(tabs):
            return None
    char_invs = None
    if "character_inventories" in snapshot:
        raw_invs = snapshot["character_inventories"]
        if not isinstance(raw_invs, dict):
            return None
        char_invs = {}
        for cid, count in raw_invs.items():
            clean_cid = _clean_text(cid)
            if not clean_cid or not _is_non_negative_int(count):
                return None
            char_invs[clean_cid] = count
        if character_id in char_invs and char_invs[character_id] != inventory_exalted:
            return None
    return {
        "stash_total": stash_total,
        "inventory_exalted": inventory_exalted,
        "character_inventories": char_invs,
    }


def _validate_action_window(raw):
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return False
    start_t, end_t = raw
    if not (_is_finite_number(start_t) and _is_finite_number(end_t) and 0 <= start_t <= end_t):
        return False
    return [float(start_t), float(end_t)]


def _empty_ledger() -> dict:
    return {
        "version": SCHEMA_VERSION,
        "points_per_exalted": EXALTED_POINTS,
        "accounts": {},
        "points_by_digest": {},
        "total_points": 0,
    }


def _empty_account(league: str, account_id: str) -> dict:
    return {
        "league": league,
        "account_id": account_id,
        "initialized": False,
        "committed_stash_total": 0,
        "committed_combined_total": 0,
        "character_inventories": {},
        "lots": {},
        "pending_receipts": [],
        "seen_event_ids": [],
        "seen_transaction_ids": [],
        "seen_provenance_ids": [],
        "seen_action_window_ids": [],
        "seen_receipt_windows": [],
    }


def _validate_ledger(data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError("Invalid economy ledger")
    if data.get("version") != SCHEMA_VERSION or data.get("points_per_exalted") != EXALTED_POINTS:
        raise ValueError("Invalid economy ledger version")
    accounts = data.get("accounts")
    points_by_digest = data.get("points_by_digest")
    total_points = data.get("total_points")
    if not isinstance(accounts, dict) or not isinstance(points_by_digest, dict):
        raise ValueError("Invalid economy ledger structure")
    if not _is_int(total_points) or total_points % EXALTED_POINTS != 0:
        raise ValueError("Invalid economy ledger total_points")
    for digest, pts in points_by_digest.items():
        if not is_valid_digest(digest) or not _is_int(pts) or pts == 0 or pts % EXALTED_POINTS != 0:
            raise ValueError("Invalid economy ledger points_by_digest")
    for scope_key, account in accounts.items():
        if not isinstance(scope_key, str) or not isinstance(account, dict):
            raise ValueError("Invalid economy ledger account")
        required_account_keys = (
            "league",
            "account_id",
            "initialized",
            "committed_stash_total",
            "committed_combined_total",
            "character_inventories",
            "lots",
            "pending_receipts",
            "seen_event_ids",
            "seen_transaction_ids",
            "seen_provenance_ids",
            "seen_action_window_ids",
            "seen_receipt_windows",
        )
        if any(k not in account for k in required_account_keys):
            raise ValueError("Incomplete economy ledger account")
        if not isinstance(account["initialized"], bool):
            raise ValueError("Invalid economy ledger initialized flag")
        if not (_is_non_negative_int(account["committed_stash_total"])
                and _is_non_negative_int(account["committed_combined_total"])):
            raise ValueError("Invalid economy ledger balances")
        if not isinstance(account["character_inventories"], dict) or not isinstance(account["lots"], dict):
            raise ValueError("Invalid economy ledger maps")
        for list_key in (
            "pending_receipts",
            "seen_event_ids",
            "seen_transaction_ids",
            "seen_provenance_ids",
            "seen_action_window_ids",
            "seen_receipt_windows",
        ):
            if not isinstance(account[list_key], list):
                raise ValueError("Invalid economy ledger list")
    return data


def _load_ledger(path: Path) -> dict:
    if not path.exists():
        return _empty_ledger()
    if not path.is_file():
        raise ValueError("Invalid economy ledger path")
    try:
        raw = json.loads(path.read_bytes(), object_pairs_hook=_unique_pairs)
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError("Corrupt economy ledger") from exc
    return _validate_ledger(raw)


def _atomic_write_json(root: Path, target: Path, payload: dict) -> None:
    tmp = NamedTemporaryFile(dir=root, delete=False, mode="w", encoding="utf-8")
    temp = Path(tmp.name)
    try:
        with tmp:
            json.dump(payload, tmp, ensure_ascii=False, sort_keys=False)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def _add_points(ledger: dict, frame_digest, delta_points: int) -> None:
    if delta_points == 0:
        return
    if not _is_int(delta_points) or delta_points % EXALTED_POINTS != 0:
        raise ValueError("Points delta must be an integer multiple of EXALTED_POINTS")
    if frame_digest is not None:
        if not is_valid_digest(frame_digest):
            raise ValueError("Invalid frame digest")
        updated = ledger["points_by_digest"].get(frame_digest, 0) + delta_points
        if updated == 0:
            ledger["points_by_digest"].pop(frame_digest, None)
        else:
            ledger["points_by_digest"][frame_digest] = updated
        ledger["total_points"] = sum(ledger["points_by_digest"].values())


def _register_lot(account: dict, lot_payload: dict, *, forced_source=None) -> bool:
    if not isinstance(lot_payload, dict):
        return False
    prov_id = _clean_text(lot_payload.get("provenance_id"))
    item_name = _clean_text(lot_payload.get("item_name"))
    item_category = _clean_text(lot_payload.get("item_category"))
    quantity = lot_payload.get("quantity")
    source = forced_source if forced_source is not None else _clean_text(lot_payload.get("acquisition_source"))
    if not (prov_id and item_name and item_category and _is_positive_int(quantity)):
        return False
    if source not in ALL_ACQUISITION_SOURCES:
        return False
    if prov_id in account["lots"] or prov_id in account["seen_provenance_ids"]:
        return False
    protected = _is_protected_item(lot_payload)
    earned = (source in EARNED_ACQUISITION_SOURCES) and (not protected)
    account["lots"][prov_id] = {
        "provenance_id": prov_id,
        "item_name": item_name,
        "item_category": item_category,
        "acquisition_source": source,
        "earned": earned,
        "purchased": source == "purchase",
        "preexisting": source == "preexisting",
        "protected": protected,
        "initial_quantity": quantity,
        "remaining_quantity": quantity,
    }
    account["seen_provenance_ids"].append(prov_id)
    return True


def _apply_character_inventories(account: dict, character_id: str, snap: dict, *, allow_new_char_baseline: bool) -> None:
    char_invs = account["character_inventories"]
    if (allow_new_char_baseline and character_id not in char_invs
            and snap["inventory_exalted"] > 0 and account["initialized"]):
        tentative_combined = snap["stash_total"] + sum(char_invs.values()) + snap["inventory_exalted"]
        pending_for_char = sum(
            p["remaining_to_store"] for p in account["pending_receipts"]
            if p["character_id"] == character_id
        )
        preexisting_excess = max(
            0, tentative_combined - account["committed_combined_total"] - pending_for_char
        )
        if preexisting_excess > 0:
            account["committed_combined_total"] += preexisting_excess
    char_invs[character_id] = snap["inventory_exalted"]
    if snap["character_inventories"]:
        for cid, count in snap["character_inventories"].items():
            if cid == character_id:
                continue
            if allow_new_char_baseline and cid not in char_invs and count > 0 and account["initialized"]:
                tentative_combined = snap["stash_total"] + sum(char_invs.values()) + count
                preexisting_excess = max(0, tentative_combined - account["committed_combined_total"])
                if preexisting_excess > 0:
                    account["committed_combined_total"] += preexisting_excess
            char_invs[cid] = count


def _settle_stash(ledger: dict, account: dict, character_id: str, snap: dict,
                  deposit_provenance_ids=None) -> bool:
    if not account["initialized"]:
        _apply_character_inventories(account, character_id, snap, allow_new_char_baseline=False)
        account["committed_stash_total"] = snap["stash_total"]
        account["committed_combined_total"] = snap["stash_total"] + sum(account["character_inventories"].values())
        account["initialized"] = True
        return True

    _apply_character_inventories(account, character_id, snap, allow_new_char_baseline=True)
    new_combined = snap["stash_total"] + sum(account["character_inventories"].values())
    stash_delta = snap["stash_total"] - account["committed_stash_total"]
    combined_delta = new_combined - account["committed_combined_total"]

    if stash_delta > 0 and combined_delta > 0:
        if deposit_provenance_ids is not None:
            allowed = set(deposit_provenance_ids)
            candidates = [p for p in account["pending_receipts"] if p["provenance_id"] in allowed]
        else:
            candidates = list(account["pending_receipts"])
        pending_total = sum(p["remaining_to_store"] for p in candidates)
        credit_qty = min(stash_delta, combined_delta, pending_total)
        remaining_credit = credit_qty
        for pending in candidates:
            if remaining_credit <= 0:
                break
            take = min(pending["remaining_to_store"], remaining_credit)
            if take > 0:
                pending["remaining_to_store"] -= take
                remaining_credit -= take
                unit_points = pending.get("points_per_unit", EXALTED_POINTS)
                _add_points(ledger, pending["frame_digest"], take * unit_points)
        account["pending_receipts"] = [
            p for p in account["pending_receipts"] if p["remaining_to_store"] > 0
        ]
        remaining_pending = sum(p["remaining_to_store"] for p in account["pending_receipts"])
        account["committed_stash_total"] = snap["stash_total"]
        account["committed_combined_total"] = max(
            account["committed_combined_total"] + credit_qty,
            new_combined - remaining_pending,
        )
        return True

    if combined_delta == 0:
        account["committed_stash_total"] = snap["stash_total"]
        return True

    if combined_delta > 0 and stash_delta <= 0:
        return True

    return True


def _validate_receipt_evidence(source_type: str, receipt_evidence, quantity: int, has_snapshot: bool):
    if not isinstance(receipt_evidence, dict):
        return False, None
    if source_type == "monster_drop":
        if receipt_evidence.get("pickup_confirmed") is not True:
            return False, None
    elif source_type == "finalized_sale":
        if receipt_evidence.get("trade_completed") is not True:
            return False, None
    elif source_type == "one_way_conversion":
        if receipt_evidence.get("trade_completed") is not True and receipt_evidence.get("conversion_completed") is not True:
            return False, None
    else:
        return False, None

    inv_before = receipt_evidence.get("inventory_before")
    inv_after = receipt_evidence.get("inventory_after")
    if inv_before is not None or inv_after is not None:
        if not (_is_non_negative_int(inv_before) and _is_non_negative_int(inv_after)):
            return False, None
        if inv_after - inv_before != quantity:
            return False, None
        return True, [inv_before, inv_after]
    if has_snapshot:
        return True, None
    return False, None


def _overlaps_previous_receipt(account: dict, session_id, character_id: str, action_window,
                               inv_transition, source_lot_id) -> bool:
    if action_window is None:
        return False
    start_t, end_t = action_window
    sess_key = session_id or ""
    for prior in account["seen_receipt_windows"]:
        if prior["session_id"] != sess_key or prior["character_id"] != character_id:
            continue
        if start_t <= prior["end_t"] and prior["start_t"] <= end_t:
            if inv_transition is not None and prior["inventory_transition"] == inv_transition:
                return True
            if source_lot_id is not None and prior["source_lot_provenance_id"] == source_lot_id:
                return True
    return False


def _handle_baseline(account: dict, character_id: str, event: dict) -> bool:
    snap = _validate_snapshot(event.get("snapshot"), character_id)
    if snap is None:
        return False
    if not account["initialized"]:
        _apply_character_inventories(account, character_id, snap, allow_new_char_baseline=False)
        account["committed_stash_total"] = snap["stash_total"]
        account["committed_combined_total"] = snap["stash_total"] + sum(account["character_inventories"].values())
        account["initialized"] = True
    else:
        _apply_character_inventories(account, character_id, snap, allow_new_char_baseline=True)
    preexisting_lots = event.get("preexisting_lots")
    if preexisting_lots is not None:
        if not isinstance(preexisting_lots, list):
            return False
        for lot in preexisting_lots:
            _register_lot(account, lot, forced_source="preexisting")
    return True


def _handle_lot_acquired(account: dict, event: dict) -> bool:
    return _register_lot(account, event)


def _handle_internal_transfer(account: dict, character_id: str, event: dict) -> bool:
    direction = _clean_text(event.get("direction"))
    if direction not in INTERNAL_TRANSFER_DIRECTIONS:
        return False
    snap = _validate_snapshot(event.get("snapshot"), character_id)
    if snap is None:
        return False
    if not account["initialized"]:
        _apply_character_inventories(account, character_id, snap, allow_new_char_baseline=False)
        account["committed_stash_total"] = snap["stash_total"]
        account["committed_combined_total"] = snap["stash_total"] + sum(account["character_inventories"].values())
        account["initialized"] = True
        return True
    _apply_character_inventories(account, character_id, snap, allow_new_char_baseline=True)
    new_combined = snap["stash_total"] + sum(account["character_inventories"].values())
    if new_combined == account["committed_combined_total"]:
        account["committed_stash_total"] = snap["stash_total"]
    return True


def _handle_exalted_receipt(
    ledger: dict,
    account: dict,
    character_id: str,
    event: dict,
    *,
    allow_multi_currency: bool = False,
    currency_multipliers: dict[str, float] | None = None,
) -> bool:
    if not account["initialized"]:
        return False
    prov_id = _clean_text(event.get("provenance_id"))
    source_type = _clean_text(event.get("source_type"))
    currency_name = event.get("currency_name")
    quantity = event.get("quantity")
    frame_digest = event.get("frame_digest")
    valid_currency = (
        is_supported_currency_name(currency_name)
        if allow_multi_currency
        else is_exalted_orb_name(currency_name)
    )
    if not (prov_id and source_type in ELIGIBLE_RECEIPT_SOURCES and valid_currency
            and _is_positive_int(quantity) and is_valid_digest(frame_digest)):
        return False
    if prov_id in account["seen_provenance_ids"]:
        return False

    action_window = _validate_action_window(event.get("action_window"))
    if action_window is False:
        return False
    action_window_id = _clean_text(event.get("action_window_id")) if "action_window_id" in event else None
    if "action_window_id" in event and action_window_id is None:
        return False
    if action_window_id and action_window_id in account["seen_action_window_ids"]:
        return False

    has_snapshot = "snapshot" in event and event["snapshot"] is not None
    snap = _validate_snapshot(event.get("snapshot"), character_id) if has_snapshot else None
    if has_snapshot and snap is None:
        return False

    ok_receipt, inv_transition = _validate_receipt_evidence(
        source_type, event.get("receipt_evidence"), quantity, has_snapshot
    )
    if not ok_receipt:
        return False

    source_lot_id = None
    source_lot_qty = 1
    if source_type in ("finalized_sale", "one_way_conversion"):
        if event.get("finalized") is not True:
            return False
        if source_type == "one_way_conversion" and event.get("one_way_final") is not True:
            return False
        source_lot_id = _clean_text(event.get("source_lot_provenance_id"))
        if not source_lot_id:
            return False
        if "source_lot_quantity" in event:
            source_lot_qty = event["source_lot_quantity"]
            if not _is_positive_int(source_lot_qty):
                return False
        lot = account["lots"].get(source_lot_id)
        if lot is None:
            return False
        if (not lot["earned"] or lot["purchased"] or lot["preexisting"]
                or lot["protected"] or lot["remaining_quantity"] < source_lot_qty):
            return False
        if _is_protected_item(lot):
            return False

    session_id = _clean_text(event.get("session_id")) if "session_id" in event else None
    if _overlaps_previous_receipt(
        account, session_id, character_id, action_window, inv_transition, source_lot_id
    ):
        return False

    if source_lot_id is not None:
        account["lots"][source_lot_id]["remaining_quantity"] -= source_lot_qty

    account["seen_provenance_ids"].append(prov_id)
    if action_window_id:
        account["seen_action_window_ids"].append(action_window_id)
    if action_window is not None:
        account["seen_receipt_windows"].append({
            "session_id": session_id or "",
            "character_id": character_id,
            "start_t": action_window[0],
            "end_t": action_window[1],
            "inventory_transition": inv_transition,
            "source_lot_provenance_id": source_lot_id,
        })

    unit_points = (
        points_per_currency(currency_name, multipliers=currency_multipliers, base_points=EXALTED_POINTS)
        if allow_multi_currency
        else EXALTED_POINTS
    )
    account["pending_receipts"].append({
        "provenance_id": prov_id,
        "transaction_id": event["transaction_id"],
        "character_id": character_id,
        "frame_digest": frame_digest,
        "quantity": quantity,
        "remaining_to_store": quantity,
        "points_per_unit": unit_points,
        "source_type": source_type,
        "session_id": session_id,
        "action_window": action_window,
        "action_window_id": action_window_id,
        "inventory_transition": inv_transition,
    })

    if snap is not None:
        _settle_stash(ledger, account, character_id, snap, deposit_provenance_ids=[prov_id])
    return True


def _handle_stash_confirmed(ledger: dict, account: dict, character_id: str, event: dict) -> bool:
    snap = _validate_snapshot(event.get("snapshot"), character_id)
    if snap is None:
        return False
    dep_ids = event.get("deposit_provenance_ids")
    if dep_ids is not None:
        if not isinstance(dep_ids, list) or not all(_clean_text(x) for x in dep_ids):
            return False
        dep_ids = [_clean_text(x) for x in dep_ids]
    return _settle_stash(ledger, account, character_id, snap, deposit_provenance_ids=dep_ids)


def _handle_exalted_spend(
    ledger: dict,
    account: dict,
    character_id: str,
    event: dict,
    *,
    allow_multi_currency: bool = False,
    currency_multipliers: dict[str, float] | None = None,
) -> bool:
    if not account["initialized"]:
        return False
    currency_name = event.get("currency_name")
    valid_currency = (
        is_supported_currency_name(currency_name)
        if allow_multi_currency
        else is_exalted_orb_name(currency_name)
    )
    if not valid_currency:
        return False
    quantity = event.get("quantity")
    if not _is_positive_int(quantity):
        return False
    spend_reason = _clean_text(event.get("spend_reason"))
    if spend_reason not in VALID_SPEND_REASONS:
        return False
    spend_evidence = event.get("spend_evidence")
    if not isinstance(spend_evidence, dict) or spend_evidence.get("finalized") is not True:
        return False
    frame_digest = event.get("frame_digest")
    if frame_digest is not None and not is_valid_digest(frame_digest):
        return False
    snap = _validate_snapshot(event.get("snapshot"), character_id)
    if snap is None:
        return False

    prior_char_invs = dict(account["character_inventories"])
    prior_combined_total = account["committed_combined_total"]
    _apply_character_inventories(account, character_id, snap, allow_new_char_baseline=True)
    new_combined = snap["stash_total"] + sum(account["character_inventories"].values())
    pending_unstored = sum(p["remaining_to_store"] for p in account["pending_receipts"])
    effective_combined = new_combined - pending_unstored
    combined_drop = account["committed_combined_total"] - effective_combined
    if combined_drop <= 0 or snap["stash_total"] > account["committed_stash_total"]:
        account["character_inventories"] = prior_char_invs
        account["committed_combined_total"] = prior_combined_total
        return False

    verified_spent = min(quantity, combined_drop)
    unit_points = (
        points_per_currency(currency_name, multipliers=currency_multipliers, base_points=EXALTED_POINTS)
        if allow_multi_currency
        else EXALTED_POINTS
    )
    _add_points(ledger, frame_digest, -verified_spent * unit_points)
    account["committed_stash_total"] = snap["stash_total"]
    account["committed_combined_total"] -= verified_spent

    purchased_lot = event.get("purchased_lot")
    if purchased_lot is not None:
        _register_lot(account, purchased_lot, forced_source="purchase")
    return True


def _process_event(
    ledger: dict,
    event: dict,
    *,
    baseline_load=None,
    current_league=None,
    currency_multipliers: dict[str, float] | None = None,
) -> bool:
    if not isinstance(event, dict):
        return False
    if event.get("schema_version") != SCHEMA_VERSION:
        return False
    event_id = _clean_text(event.get("event_id"))
    tx_id = _clean_text(event.get("transaction_id"))
    ts = event.get("timestamp")
    league = _clean_text(event.get("league"))
    account_id = _clean_text(event.get("account_id"))
    character_id = _clean_text(event.get("character_id"))
    event_type = _clean_text(event.get("event_type"))
    if not (event_id and tx_id and _is_finite_number(ts) and ts >= 0
            and league and account_id and character_id and event_type in EVENT_TYPES):
        return False
    if not _validate_evidence(event.get("evidence")):
        return False

    scope_key = f"{league.casefold()}::{account_id.casefold()}"
    account = ledger["accounts"].get(scope_key)
    if account is None:
        account = _empty_account(league, account_id)
        ledger["accounts"][scope_key] = account

    if event_id in account["seen_event_ids"] or tx_id in account["seen_transaction_ids"]:
        return False

    if baseline_load is not None and baseline_load.exists:
        if not apply_baseline_gate(
            ledger,
            account,
            event,
            baseline_load=baseline_load,
            current_league=current_league,
        ):
            return False

    committed = False
    if event_type == "baseline_snapshot":
        committed = _handle_baseline(account, character_id, event)
    elif event_type == "lot_acquired":
        committed = _handle_lot_acquired(account, event)
    elif event_type == "internal_transfer":
        committed = _handle_internal_transfer(account, character_id, event)
    elif event_type == "exalted_receipt":
        committed = _handle_exalted_receipt(ledger, account, character_id, event)
    elif event_type == "currency_receipt":
        committed = _handle_exalted_receipt(
            ledger,
            account,
            character_id,
            event,
            allow_multi_currency=True,
            currency_multipliers=currency_multipliers,
        )
    elif event_type == "stash_confirmed":
        committed = _handle_stash_confirmed(ledger, account, character_id, event)
    elif event_type == "exalted_spend":
        committed = _handle_exalted_spend(ledger, account, character_id, event)
    elif event_type == "currency_spend":
        committed = _handle_exalted_spend(
            ledger,
            account,
            character_id,
            event,
            allow_multi_currency=True,
            currency_multipliers=currency_multipliers,
        )

    if committed:
        account["seen_event_ids"].append(event_id)
        account["seen_transaction_ids"].append(tx_id)
    return committed


def _build_weights_sidecar(points_map: dict[str, int]) -> dict:
    points_by_digest = {}
    running_total = 0
    for digest, pts in sorted(points_map.items()):
        if not is_valid_digest(digest) or not _is_int(pts) or pts == 0:
            raise ValueError("Invalid economy sidecar entry")
        points_by_digest[digest] = pts
        running_total += pts
    return {
        "version": SCHEMA_VERSION,
        "points_per_exalted": EXALTED_POINTS,
        "points_by_digest": points_by_digest,
        "total_points": running_total,
    }


def _build_sidecar(ledger: dict, *, extra_points: dict[str, int] | None = None) -> dict:
    base_sidecar = _build_weights_sidecar(ledger["points_by_digest"])
    ledger["total_points"] = base_sidecar["total_points"]
    if not extra_points:
        return base_sidecar
    combined = dict(base_sidecar["points_by_digest"])
    for digest, pts in extra_points.items():
        if not is_valid_digest(digest) or not _is_int(pts) or pts == 0:
            raise ValueError("Invalid economy sidecar entry")
        updated = combined.get(digest, 0) + pts
        if updated == 0:
            combined.pop(digest, None)
        else:
            combined[digest] = updated
    return _build_weights_sidecar(combined)


def evaluate_evidence(root: Path, *, current_league: str | None = None) -> dict:
    root = Path(root).absolute()
    if root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Invalid training root")
    evidence_path = _child(root, EVIDENCE_FILENAME)
    ledger_path = _child(root, LEDGER_FILENAME)
    output_path = _child(root, ECONOMY_WEIGHTS_FILENAME)
    ui_output_path = _child(root, UI_ECONOMY_WEIGHTS_FILENAME)
    if ui_output_path.exists() and not ui_output_path.is_file():
        raise ValueError("Invalid UI economy weights file")

    ledger = _load_ledger(ledger_path)
    baseline_load = load_user_baseline(root=root)
    currency_multipliers = resolve_currency_multipliers(root=root)
    mutated = False

    if evidence_path.exists():
        if not evidence_path.is_file():
            raise ValueError("Invalid evidence file")
        with evidence_path.open("rb") as stream:
            for raw_line in stream:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line, object_pairs_hook=_unique_pairs)
                except (ValueError, RecursionError):
                    continue
                if _process_event(
                    ledger,
                    event,
                    baseline_load=baseline_load,
                    current_league=current_league,
                    currency_multipliers=currency_multipliers,
                ):
                    mutated = True

    if finalize_baseline_state(ledger, baseline_load=baseline_load, current_league=current_league):
        mutated = True

    from .exalted_confirmations import apply_user_confirmations, resolve_verified_action_credits
    if apply_user_confirmations(root, ledger, current_league=current_league):
        mutated = True

    session_action_points, ui_action_points = resolve_verified_action_credits(root, ledger)
    sidecar = _build_sidecar(ledger, extra_points=session_action_points)
    ui_sidecar = _build_weights_sidecar(ui_action_points)
    if mutated or not ledger_path.exists():
        _atomic_write_json(root, ledger_path, ledger)
    _atomic_write_json(root, output_path, sidecar)
    if ui_sidecar["points_by_digest"] or ui_output_path.exists():
        _atomic_write_json(root, ui_output_path, ui_sidecar)
    return sidecar
