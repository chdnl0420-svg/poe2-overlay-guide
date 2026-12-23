from __future__ import annotations

from collections import deque
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import queue
import re
import threading
import time
import uuid

import cv2
import numpy as np

from .economy_action_link import (
    ALLOWED_PANEL_ACTION_EVENTS,
    DISQUALIFYING_ACTION_OBS_INSUFFICIENCIES,
    append_action_ref,
    build_action_ref,
)


SCHEMA_VERSION = 1
EVIDENCE_FILENAME = "economy_evidence.jsonl"
CROPS_DIRNAME = "economy_evidence_crops"
MAX_CROP_WIDTH = 220
MAX_CROP_HEIGHT = 180
MAX_SAVED_CROPS = 120
DEFAULT_MAX_QUEUE = 8
DEFAULT_PANEL_INTERVAL_SEC = 0.55
DEFAULT_LOOT_INTERVAL_SEC = 0.25
DEFAULT_CORROBORATION_WINDOW_SEC = 5.0
MIN_CORROBORATION_GAP_SEC = 0.15

ALLOWED_SOURCES = frozenset({"manual_recording_readonly"})
ALLOWED_EVENT_TYPES = frozenset({"unverified_observation"})
ALLOWED_EVENTS = frozenset(
    {
        "stash_observation",
        "currency_observation",
        "stash_deposit_observation",
        "loot_label_observation",
        "vendor_receipt_observation",
        "conversion_observation",
    }
)
ALLOWED_PANELS = frozenset({"inventory", "stash", "vendor"})
ALLOWED_STASH_KINDS = frozenset({"personal_stash", "guild_stash", "unverified_stash", "none"})
ALLOWED_TAB_KINDS = frozenset(
    {
        "currency",
        "storage",
        "skill",
        "map",
        "delirium",
        "essence",
        "material",
        "tablet",
        "flask",
        "other",
        "unknown",
        "none",
    }
)
ALLOWED_CURRENCIES = frozenset(
    {
        "exalted",
        "divine",
        "chaos",
        "regal",
        "alchemy",
        "vaal",
        "annul",
        "chance",
        "mirror",
        "transmutation",
        "augmentation",
        "scroll",
        "none",
    }
)
ALLOWED_CANONICAL_CURRENCY_NAMES = frozenset({"Exalted Orb"})
ALLOWED_LOOT_CATEGORIES = frozenset(
    {"currency", "currency_other", "gem", "gold", "flask", "scroll", "unknown", "none"}
)
ALLOWED_SCOPES = frozenset(
    {
        "single_stack_tooltip",
        "single_tab",
        "vendor_panel",
        "ground_label_only",
        "inventory_only",
        "unknown",
    }
)
ALLOWED_PROVENANCES = frozenset(
    {
        "unobserved",
        "ground_label_candidate",
        "bag_to_stash_transition",
        "vendor_interaction",
        "conversion_candidate",
    }
)
ALLOWED_INSUFFICIENCIES = frozenset(
    {
        "uncorroborated_single_read",
        "single_tab_only",
        "single_stack_only",
        "incomplete_stash_coverage",
        "unobserved_provenance",
        "guild_stash_excluded",
        "stash_title_unverified",
        "navigation_only",
        "no_currency_count_observed",
        "non_exalted_currency",
        "estimated_price_excluded",
        "ground_label_only",
        "pickup_unconfirmed",
        "settlement_unconfirmed",
        "deposit_item_unidentified",
        "stash_net_unconfirmed",
        "gold_receipt_not_exalted",
        "gear_changed_or_unverified",
    }
)
ALLOWED_COUNT_KEYS = frozenset(
    {
        "bag_occupied_cells",
        "bag_free_cells",
        "bag_delta_cells",
        "stack_changes_count",
        "observed_tabs_count",
        "gold_observed",
        "gold_delta",
    }
)
SIGNED_COUNT_KEYS = frozenset({"bag_delta_cells", "gold_delta"})

_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_CROP_NAME_RE = re.compile(r"^ev_[0-9a-f]{16}\.jpg$")
_ISO_TIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$"
)

_CURRENCY_NAME_MAP = {
    "엑잘티드오브": "exalted",
    "exaltedorb": "exalted",
    "신성한오브": "divine",
    "디바인오브": "divine",
    "divineorb": "divine",
    "카오스오브": "chaos",
    "chaosorb": "chaos",
    "제왕의오브": "regal",
    "regalorb": "regal",
    "연금술의오브": "alchemy",
    "orbofalchemy": "alchemy",
    "바알오브": "vaal",
    "vaalorb": "vaal",
    "소멸의오브": "annul",
    "orbofannulment": "annul",
    "기회의오브": "chance",
    "orbofchance": "chance",
    "칼란드라의거울": "mirror",
    "mirrorofkalandra": "mirror",
    "진화의오브": "transmutation",
    "orboftransmutation": "transmutation",
    "확장의오브": "augmentation",
    "orbofaugmentation": "augmentation",
    "감정주문서": "scroll",
    "scrollofwisdom": "scroll",
}

_TAB_KIND_MAP = {
    "화폐": "currency",
    "currency": "currency",
    "창고": "storage",
    "제작전": "storage",
    "보관함": "storage",
    "stash": "storage",
    "스킬": "skill",
    "skill": "skill",
    "지도": "map",
    "map": "map",
    "환영": "delirium",
    "delirium": "delirium",
    "에센스": "essence",
    "essence": "essence",
    "합성재료": "material",
    "material": "material",
    "서판": "tablet",
    "tablet": "tablet",
    "플라스크": "flask",
    "flask": "flask",
}


def _compact_token(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"[^0-9A-Za-z가-힣]+", "", text).lower()


def hash_identifier(value: str, salt: str = "poe2-economy-v1") -> str:
    payload = f"{salt}:{value}".encode("utf-8", errors="ignore")
    return hashlib.sha256(payload).hexdigest()[:16]


def hash_digest64(value: str, salt: str = "poe2-economy-v1") -> str:
    payload = f"{salt}:{value}".encode("utf-8", errors="ignore")
    return hashlib.sha256(payload).hexdigest()


def frame_fingerprint(frame: np.ndarray) -> str:
    if not isinstance(frame, np.ndarray) or frame.shape != (576, 960, 3) or frame.dtype != np.uint8:
        return hash_digest64("invalid", "frame")
    masked = frame.copy()
    masked[:96] = 0
    masked[245:, :448] = 0
    masked[96:230, 800:] = 0
    return hashlib.sha256(masked.tobytes()).hexdigest()


def classify_tab_kind(raw_tab_name: str | None) -> str:
    if not isinstance(raw_tab_name, str) or not raw_tab_name.strip():
        return "none"
    compact = _compact_token(raw_tab_name)
    if compact in _TAB_KIND_MAP:
        return _TAB_KIND_MAP[compact]
    if re.fullmatch(
        r"(?:개인)?(?:보관함|창고|장비|임시|예비|일반|여유|잡템|보관|제작전|stash|storage)\d{0,3}|\d{1,3}",
        compact,
    ):
        return "storage"
    return "other"


def classify_currency_name(raw_name: str | None) -> str | None:
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    compact = _compact_token(raw_name)
    return _CURRENCY_NAME_MAP.get(compact)


def classify_loot_rows(ocr_rows) -> tuple[str, str]:
    if not isinstance(ocr_rows, (list, tuple)):
        return "unknown", "none"
    tokens = []
    for row in ocr_rows:
        if isinstance(row, dict) and isinstance(row.get("text"), str):
            tok = _compact_token(row["text"])
            if tok:
                tokens.append(tok)
    if not tokens:
        return "unknown", "none"
    joined = "".join(tokens)
    for tok in (*tokens, joined):
        curr = _CURRENCY_NAME_MAP.get(tok)
        if curr:
            return ("scroll" if curr == "scroll" else "currency"), curr
    for key, curr in _CURRENCY_NAME_MAP.items():
        if len(key) >= 4 and key in joined:
            return ("scroll" if curr == "scroll" else "currency"), curr
    if any(re.fullmatch(r"\d+[골곰결월글금졸]드", tok) or tok == "gold" for tok in tokens):
        return "gold", "none"
    if any("플라스크" in tok or "flask" in tok for tok in tokens):
        return "flask", "none"
    if any("감정주문서" in tok or tok.endswith("주문서") or "scroll" in tok for tok in tokens):
        return "scroll", "scroll"
    if any("미가공" in tok or "스킬젬" in tok or "보조젬" in tok or "gem" in tok for tok in tokens):
        return "gem", "none"
    if any(tok.endswith("오브") or tok.endswith("orb") for tok in tokens):
        return "currency_other", "none"
    return "unknown", "none"


def _is_strict_int(value) -> bool:
    return type(value) is int


def _valid_hex16(value) -> str | None:
    if isinstance(value, str) and _HEX16_RE.fullmatch(value):
        return value
    return None


def _valid_hex64(value) -> str | None:
    if isinstance(value, str) and _HEX64_RE.fullmatch(value):
        return value
    return None


def _valid_enum(value, allowed: frozenset[str], default: str) -> str:
    if isinstance(value, str) and value in allowed:
        return value
    return default


def _sanitize_evidence_meta(raw, *, corroborated: bool) -> dict:
    src = "manual_recording_readonly"
    if isinstance(raw, dict) and raw.get("source_kind") in ALLOWED_SOURCES:
        src = raw["source_kind"]
    return {
        "source_kind": src,
        "ocr_ambiguous": not corroborated,
        "partial_ocr": True,
    }


def _sanitize_snapshot_meta(raw, *, stash_kind: str, tab_kind: str, observed_tabs_count: int) -> dict | None:
    if stash_kind == "none" and not isinstance(raw, dict):
        return None
    tabs_cnt = observed_tabs_count if _is_strict_int(observed_tabs_count) and observed_tabs_count >= 0 else 0
    return {
        "all_tabs_confirmed": False,
        "single_tab_only": True,
        "observed_tab_kind": _valid_enum(tab_kind, ALLOWED_TAB_KINDS, "none"),
        "observed_tabs_count": tabs_cnt,
    }


def sanitize_record(record: dict) -> dict:
    if not isinstance(record, dict):
        raise ValueError("record must be dict")
    ts = record.get("time")
    if not isinstance(ts, str) or not _ISO_TIME_RE.fullmatch(ts):
        ts = datetime.now().astimezone().isoformat(timespec="milliseconds")
    epoch_raw = record.get("timestamp")
    if type(epoch_raw) in (int, float) and math.isfinite(epoch_raw) and epoch_raw >= 0:
        epoch_clean = round(float(epoch_raw), 3)
    else:
        epoch_clean = round(time.time(), 3)
    rec_t = record.get("recording_t")
    if type(rec_t) in (int, float) and math.isfinite(rec_t) and rec_t >= 0:
        rec_t_clean = round(float(rec_t), 3)
    else:
        rec_t_clean = 0.0
    seq = record.get("seq")
    seq_clean = seq if _is_strict_int(seq) and seq >= 1 else 1
    panels_raw = record.get("panels")
    panels_clean = sorted(
        {p for p in (panels_raw if isinstance(panels_raw, (list, tuple, set)) else ()) if p in ALLOWED_PANELS}
    )
    stash_kind = _valid_enum(record.get("stash_kind"), ALLOWED_STASH_KINDS, "none")
    tab_kind = _valid_enum(record.get("tab_kind"), ALLOWED_TAB_KINDS, "none")
    currency = _valid_enum(record.get("currency"), ALLOWED_CURRENCIES, "none")
    currency_name = "Exalted Orb" if currency == "exalted" else None
    observed_count = record.get("observed_count")
    observed_count_clean = observed_count if _is_strict_int(observed_count) and observed_count >= 0 else None
    exalted_count = record.get("exalted_count")
    exalted_count_clean = (
        exalted_count
        if currency == "exalted" and _is_strict_int(exalted_count) and exalted_count >= 0
        else None
    )
    observed_delta = record.get("observed_delta")
    observed_delta_clean = observed_delta if _is_strict_int(observed_delta) else None
    exalted_delta = record.get("exalted_delta")
    exalted_delta_clean = (
        exalted_delta if currency == "exalted" and _is_strict_int(exalted_delta) else None
    )
    corroborated = bool(record.get("corroborated") is True)
    corr_frames = record.get("corroboration_frames")
    corr_frames_clean = corr_frames if _is_strict_int(corr_frames) and corr_frames >= 0 else 0
    if corr_frames_clean < 2:
        corroborated = False
    insuff_raw = record.get("insufficiency")
    insuff_clean = sorted(
        {
            code
            for code in (insuff_raw if isinstance(insuff_raw, (list, tuple, set)) else ())
            if code in ALLOWED_INSUFFICIENCIES
        }
    )
    total_inv_verified = False
    verified = False
    counts_raw = record.get("counts")
    counts_clean = {}
    if isinstance(counts_raw, dict):
        for k, v in counts_raw.items():
            if k in ALLOWED_COUNT_KEYS and _is_strict_int(v):
                if k in SIGNED_COUNT_KEYS or v >= 0:
                    counts_clean[k] = v
    gear_raw = record.get("gear_unchanged")
    gear_clean = gear_raw if type(gear_raw) is bool else None
    crop_raw = record.get("evidence_crop")
    crop_clean = crop_raw if isinstance(crop_raw, str) and _CROP_NAME_RE.fullmatch(crop_raw) else None
    crop_hash_clean = _valid_hex16(record.get("evidence_crop_hash")) if crop_clean else None
    session_hash = _valid_hex16(record.get("session_hash")) or hash_identifier("default", "session")
    obs_id = _valid_hex16(record.get("observation_id")) or hash_identifier(str(seq_clean), "obs")
    event_id = _valid_hex16(record.get("event_id")) or obs_id
    tx_id = _valid_hex16(record.get("transaction_id")) or obs_id
    raw_digest = record.get("frame_digest")
    raw_fhash = record.get("frame_hash")
    digest64 = _valid_hex64(raw_digest) or _valid_hex64(raw_fhash)
    if digest64 is None and _valid_hex16(raw_fhash):
        digest64 = hash_digest64(raw_fhash, "frame-short")
    fhash16 = digest64[:16] if digest64 else _valid_hex16(raw_fhash)
    tabs_count = counts_clean.get("observed_tabs_count", 0)
    return {
        "schema_version": SCHEMA_VERSION,
        "event_id": event_id,
        "transaction_id": tx_id,
        "timestamp": epoch_clean,
        "time": ts,
        "recording_t": rec_t_clean,
        "seq": seq_clean,
        "session_hash": session_hash,
        "observation_id": obs_id,
        "source": _valid_enum(record.get("source"), ALLOWED_SOURCES, "manual_recording_readonly"),
        "event_type": _valid_enum(record.get("event_type"), ALLOWED_EVENT_TYPES, "unverified_observation"),
        "event": _valid_enum(record.get("event"), ALLOWED_EVENTS, "stash_observation"),
        "panels": panels_clean,
        "stash_kind": stash_kind,
        "tab_kind": tab_kind,
        "tab_hash": _valid_hex16(record.get("tab_hash")),
        "loot_category": _valid_enum(record.get("loot_category"), ALLOWED_LOOT_CATEGORIES, "none"),
        "currency": currency,
        "currency_name": currency_name,
        "observed_count": observed_count_clean,
        "exalted_count": exalted_count_clean,
        "observed_delta": observed_delta_clean,
        "exalted_delta": exalted_delta_clean,
        "corroborated": corroborated,
        "observation_corroborated": corroborated,
        "corroboration_frames": corr_frames_clean,
        "verified": verified,
        "total_inventory_verified": total_inv_verified,
        "scope": _valid_enum(record.get("scope"), ALLOWED_SCOPES, "unknown"),
        "provenance": _valid_enum(record.get("provenance"), ALLOWED_PROVENANCES, "unobserved"),
        "insufficiency": insuff_clean,
        "evidence": _sanitize_evidence_meta(record.get("evidence"), corroborated=corroborated),
        "snapshot": _sanitize_snapshot_meta(
            record.get("snapshot"),
            stash_kind=stash_kind,
            tab_kind=tab_kind,
            observed_tabs_count=tabs_count,
        ),
        "counts": counts_clean,
        "gear_unchanged": gear_clean,
        "frame_hash": fhash16,
        "frame_digest": digest64,
        "evidence_crop": crop_clean,
        "evidence_crop_hash": crop_hash_clean,
        "linked_observation_id": _valid_hex16(record.get("linked_observation_id")),
    }


def _overlaps_forbidden_zone(x0: int, y0: int, x1: int, y1: int, region_kind: str) -> bool:
    if y0 < 96:
        return True
    if x1 > 800 and y0 < 230:
        return True
    if region_kind == "ground_label":
        if x0 < 190 and y0 < 245:
            return True
        if x0 < 448 and y1 > 245:
            return True
    elif region_kind == "currency_tooltip":
        if x1 > 520 or y1 > 470:
            return True
        if x0 < 348 and y1 > 285:
            return True
    else:
        return True
    return False


def extract_masked_item_crop(
    frame: np.ndarray | None,
    region_kind: str,
    box: tuple[int, int, int, int] | list[int] | None = None,
) -> np.ndarray | None:
    if not isinstance(frame, np.ndarray) or frame.shape != (576, 960, 3) or frame.dtype != np.uint8:
        return None
    if region_kind not in ("ground_label", "currency_tooltip") or not box or len(box) != 4:
        return None
    try:
        x, y, w, h = (int(v) for v in box)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0 or w > MAX_CROP_WIDTH or h > MAX_CROP_HEIGHT:
        return None
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(960, x + w)
    y1 = min(576, y + h)
    if x1 - x0 < 8 or y1 - y0 < 8 or x1 - x0 > MAX_CROP_WIDTH or y1 - y0 > MAX_CROP_HEIGHT:
        return None
    if _overlaps_forbidden_zone(x0, y0, x1, y1, region_kind):
        return None
    return frame[y0:y1, x0:x1].copy()


class EvidenceRouter:
    def __init__(
        self,
        session_id: str | None = None,
        corroboration_window_sec: float = DEFAULT_CORROBORATION_WINDOW_SEC,
    ) -> None:
        self.session_hash = hash_identifier(session_id or uuid.uuid4().hex, "session")
        self.corroboration_window_sec = max(0.5, float(corroboration_window_sec))
        self._seq = 0
        self._recent_reads: deque[dict] = deque(maxlen=24)
        self._last_corroborated: dict[tuple[str, str, str | None, str], tuple[int, str, float]] = {}
        self._last_stash_nav: tuple[str, str, str | None] | None = None
        self._last_stash_bag: tuple[int, int] | None = None
        self._last_vendor_state: tuple[int | None, int | None] | None = None

    def reset_continuity(self) -> None:
        self._recent_reads.clear()
        self._last_stash_nav = None
        self._last_stash_bag = None
        self._last_vendor_state = None

    def _next_ids(self, t: float, tag: str) -> tuple[int, str]:
        self._seq += 1
        obs_id = hash_identifier(f"{self.session_hash}:{self._seq}:{tag}:{t:.3f}", "obs")
        return self._seq, obs_id

    def _base_record(
        self,
        t: float,
        event: str,
        panels: list[str],
        frame_hash: str | None,
        evidence_crop: str | None = None,
        evidence_crop_hash: str | None = None,
    ) -> dict:
        seq, obs_id = self._next_ids(t, event)
        return {
            "schema_version": SCHEMA_VERSION,
            "event_id": obs_id,
            "transaction_id": obs_id,
            "timestamp": round(time.time(), 3),
            "time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "recording_t": round(float(t), 3),
            "seq": seq,
            "session_hash": self.session_hash,
            "observation_id": obs_id,
            "source": "manual_recording_readonly",
            "event_type": "unverified_observation",
            "event": event,
            "panels": sorted({p for p in panels if p in ALLOWED_PANELS}),
            "stash_kind": "none",
            "tab_kind": "none",
            "tab_hash": None,
            "loot_category": "none",
            "currency": "none",
            "currency_name": None,
            "observed_count": None,
            "exalted_count": None,
            "observed_delta": None,
            "exalted_delta": None,
            "corroborated": False,
            "observation_corroborated": False,
            "corroboration_frames": 0,
            "verified": False,
            "total_inventory_verified": False,
            "scope": "unknown",
            "provenance": "unobserved",
            "insufficiency": [],
            "counts": {},
            "gear_unchanged": None,
            "frame_hash": frame_hash,
            "frame_digest": frame_hash if _valid_hex64(frame_hash) else None,
            "evidence_crop": evidence_crop,
            "evidence_crop_hash": evidence_crop_hash,
            "linked_observation_id": None,
        }

    def route_loot_label(
        self,
        *,
        t: float,
        ocr_rows,
        frame_hash: str | None,
        evidence_crop: str | None = None,
        evidence_crop_hash: str | None = None,
    ) -> list[dict]:
        loot_category, currency = classify_loot_rows(ocr_rows)
        if loot_category == "unknown" and currency == "none":
            return []
        insuff = ["ground_label_only", "pickup_unconfirmed", "settlement_unconfirmed"]
        if currency != "exalted":
            insuff.append("non_exalted_currency")
            if currency != "none":
                insuff.append("estimated_price_excluded")
        rec = self._base_record(
            t,
            "loot_label_observation",
            [],
            frame_hash,
            evidence_crop=evidence_crop,
            evidence_crop_hash=evidence_crop_hash,
        )
        rec.update(
            loot_category=loot_category,
            currency=currency,
            exalted_count=None,
            scope="ground_label_only",
            provenance="ground_label_candidate",
            insufficiency=insuff,
        )
        return [sanitize_record(rec)]

    def route_panel(
        self,
        *,
        t: float,
        panels: list[str],
        stash_kind: str,
        raw_tab_name: str | None,
        observed_tabs_count: int,
        currency_read: tuple[str, int] | None,
        bag_occupied: int | None,
        bag_free: int | None,
        changed_stack_count: int,
        gear_unchanged: bool | None,
        gold_observed: int | None,
        frame_hash: str | None,
        evidence_crop: str | None = None,
        evidence_crop_hash: str | None = None,
    ) -> list[dict]:
        panel_set = {p for p in (panels or ()) if p in ALLOWED_PANELS}
        if not panel_set:
            return []
        if "vendor" in panel_set and "stash" not in panel_set:
            return self._route_vendor(
                t=t,
                panels=sorted(panel_set),
                bag_occupied=bag_occupied,
                bag_free=bag_free,
                changed_stack_count=changed_stack_count,
                gear_unchanged=gear_unchanged,
                gold_observed=gold_observed,
                frame_hash=frame_hash,
            )
        if "stash" not in panel_set:
            return []
        return self._route_stash(
            t=t,
            panels=sorted(panel_set),
            stash_kind=stash_kind,
            raw_tab_name=raw_tab_name,
            observed_tabs_count=observed_tabs_count,
            currency_read=currency_read,
            bag_occupied=bag_occupied,
            bag_free=bag_free,
            changed_stack_count=changed_stack_count,
            gear_unchanged=gear_unchanged,
            frame_hash=frame_hash,
            evidence_crop=evidence_crop,
            evidence_crop_hash=evidence_crop_hash,
        )

    def _route_vendor(
        self,
        *,
        t: float,
        panels: list[str],
        bag_occupied: int | None,
        bag_free: int | None,
        changed_stack_count: int,
        gear_unchanged: bool | None,
        gold_observed: int | None,
        frame_hash: str | None,
    ) -> list[dict]:
        prev = self._last_vendor_state
        self._last_vendor_state = (gold_observed, bag_occupied)
        if prev is None or gear_unchanged is False:
            return []
        prev_gold, prev_bag = prev
        gold_delta = (
            gold_observed - prev_gold
            if _is_strict_int(gold_observed) and _is_strict_int(prev_gold)
            else None
        )
        bag_delta = (
            bag_occupied - prev_bag
            if _is_strict_int(bag_occupied) and _is_strict_int(prev_bag)
            else None
        )
        has_gold_change = gold_delta is not None and gold_delta != 0
        has_bag_change = (bag_delta is not None and bag_delta != 0) or (
            _is_strict_int(changed_stack_count) and changed_stack_count > 0
        )
        if not (has_gold_change or has_bag_change):
            return []
        counts = {}
        if _is_strict_int(bag_occupied) and bag_occupied >= 0:
            counts["bag_occupied_cells"] = bag_occupied
        if _is_strict_int(bag_free) and bag_free >= 0:
            counts["bag_free_cells"] = bag_free
        if bag_delta is not None:
            counts["bag_delta_cells"] = bag_delta
        if _is_strict_int(changed_stack_count) and changed_stack_count >= 0:
            counts["stack_changes_count"] = changed_stack_count
        if _is_strict_int(gold_observed) and gold_observed >= 0:
            counts["gold_observed"] = gold_observed
        if gold_delta is not None:
            counts["gold_delta"] = gold_delta
        rec = self._base_record(t, "vendor_receipt_observation", panels, frame_hash)
        rec.update(
            scope="vendor_panel",
            provenance="vendor_interaction",
            insufficiency=["gold_receipt_not_exalted", "unobserved_provenance"],
            counts=counts,
            gear_unchanged=gear_unchanged,
        )
        return [sanitize_record(rec)]

    def _count_distinct_corroborations(self, scope_key: tuple, count: int) -> int:
        matching = [
            entry
            for entry in self._recent_reads
            if entry["scope_key"] == scope_key and entry["count"] == count
        ]
        if not matching:
            return 0
        accepted = [matching[0]]
        for entry in matching[1:]:
            prev = accepted[-1]
            if (
                entry["frame_hash"] != prev["frame_hash"]
                or abs(entry["t"] - prev["t"]) >= MIN_CORROBORATION_GAP_SEC
            ):
                accepted.append(entry)
        return len(accepted)

    def _route_stash(
        self,
        *,
        t: float,
        panels: list[str],
        stash_kind: str,
        raw_tab_name: str | None,
        observed_tabs_count: int,
        currency_read: tuple[str, int] | None,
        bag_occupied: int | None,
        bag_free: int | None,
        changed_stack_count: int,
        gear_unchanged: bool | None,
        frame_hash: str | None,
        evidence_crop: str | None,
        evidence_crop_hash: str | None,
    ) -> list[dict]:
        stash_kind_clean = _valid_enum(stash_kind, ALLOWED_STASH_KINDS, "unverified_stash")
        tab_kind = classify_tab_kind(raw_tab_name)
        tab_hash = (
            hash_identifier(f"{self.session_hash}:{_compact_token(raw_tab_name or '')}", "tab")
            if isinstance(raw_tab_name, str) and raw_tab_name.strip()
            else None
        )
        base_counts = {}
        if _is_strict_int(bag_occupied) and bag_occupied >= 0:
            base_counts["bag_occupied_cells"] = bag_occupied
        if _is_strict_int(bag_free) and bag_free >= 0:
            base_counts["bag_free_cells"] = bag_free
        if _is_strict_int(observed_tabs_count) and observed_tabs_count >= 0:
            base_counts["observed_tabs_count"] = observed_tabs_count
        if _is_strict_int(changed_stack_count) and changed_stack_count >= 0:
            base_counts["stack_changes_count"] = changed_stack_count

        if stash_kind_clean != "personal_stash":
            nav_key = (stash_kind_clean, tab_kind, tab_hash)
            if self._last_stash_nav == nav_key:
                return []
            self._last_stash_nav = nav_key
            insuff = ["unobserved_provenance"]
            if stash_kind_clean == "guild_stash":
                insuff.append("guild_stash_excluded")
            else:
                insuff.append("stash_title_unverified")
            rec = self._base_record(t, "stash_observation", panels, frame_hash)
            rec.update(
                stash_kind=stash_kind_clean,
                tab_kind=tab_kind,
                tab_hash=tab_hash,
                exalted_count=None,
                scope="single_tab",
                provenance="unobserved",
                insufficiency=insuff,
                counts=base_counts,
                gear_unchanged=gear_unchanged,
            )
            return [sanitize_record(rec)]

        emitted: list[dict] = []

        if "inventory" in panels and _is_strict_int(bag_occupied):
            prev_bag = self._last_stash_bag
            self._last_stash_bag = (bag_occupied, bag_free if _is_strict_int(bag_free) else 0)
            if prev_bag is not None and gear_unchanged is True:
                bag_delta = bag_occupied - prev_bag[0]
                if bag_delta < 0 or (_is_strict_int(changed_stack_count) and changed_stack_count > 0):
                    dep_counts = dict(base_counts)
                    dep_counts["bag_delta_cells"] = bag_delta
                    dep_rec = self._base_record(t, "stash_deposit_observation", panels, frame_hash)
                    dep_rec.update(
                        stash_kind="personal_stash",
                        tab_kind=tab_kind,
                        tab_hash=tab_hash,
                        scope="single_tab",
                        provenance="bag_to_stash_transition",
                        insufficiency=[
                            "deposit_item_unidentified",
                            "single_tab_only",
                            "stash_net_unconfirmed",
                            "unobserved_provenance",
                        ],
                        counts=dep_counts,
                        gear_unchanged=True,
                    )
                    emitted.append(sanitize_record(dep_rec))

        parsed_currency = None
        parsed_count = None
        if isinstance(currency_read, (tuple, list)) and len(currency_read) == 2:
            curr_key = classify_currency_name(currency_read[0])
            cnt_val = currency_read[1]
            if curr_key and curr_key != "none" and _is_strict_int(cnt_val) and cnt_val > 0:
                parsed_currency = curr_key
                parsed_count = cnt_val

        if parsed_currency is None:
            nav_key = ("personal_stash", tab_kind, tab_hash)
            if not emitted and self._last_stash_nav != nav_key:
                self._last_stash_nav = nav_key
                nav_rec = self._base_record(t, "stash_observation", panels, frame_hash)
                nav_rec.update(
                    stash_kind="personal_stash",
                    tab_kind=tab_kind,
                    tab_hash=tab_hash,
                    exalted_count=None,
                    scope="single_tab",
                    provenance="unobserved",
                    insufficiency=[
                        "navigation_only",
                        "no_currency_count_observed",
                        "single_tab_only",
                        "unobserved_provenance",
                    ],
                    counts=base_counts,
                    gear_unchanged=gear_unchanged,
                )
                emitted.append(sanitize_record(nav_rec))
            return emitted

        self._last_stash_nav = ("personal_stash", tab_kind, tab_hash)
        while self._recent_reads and (t - self._recent_reads[0]["t"]) > self.corroboration_window_sec:
            self._recent_reads.popleft()

        scope_key = ("personal_stash", tab_kind, tab_hash, parsed_currency)
        can_corroborate = gear_unchanged is not False
        if can_corroborate:
            self._recent_reads.append(
                {
                    "t": t,
                    "scope_key": scope_key,
                    "count": parsed_count,
                    "frame_hash": frame_hash or hash_digest64(f"{t:.3f}", "fh"),
                }
            )
            corroboration_frames = self._count_distinct_corroborations(scope_key, parsed_count)
            corroborated = corroboration_frames >= 2 and gear_unchanged is True
        else:
            corroboration_frames = 1
            corroborated = False

        insuff = ["single_tab_only", "unobserved_provenance"]
        if not corroborated:
            insuff.append("uncorroborated_single_read")
            insuff.append("single_stack_only")
        if gear_unchanged is False:
            insuff.append("gear_changed_or_unverified")
        if parsed_currency != "exalted":
            insuff.append("non_exalted_currency")
            insuff.append("estimated_price_excluded")

        curr_rec = self._base_record(
            t,
            "currency_observation",
            panels,
            frame_hash,
            evidence_crop=evidence_crop,
            evidence_crop_hash=evidence_crop_hash,
        )
        curr_rec.update(
            stash_kind="personal_stash",
            tab_kind=tab_kind,
            tab_hash=tab_hash,
            currency=parsed_currency,
            observed_count=parsed_count,
            exalted_count=parsed_count if parsed_currency == "exalted" else None,
            corroborated=corroborated,
            observation_corroborated=corroborated,
            corroboration_frames=corroboration_frames,
            verified=False,
            total_inventory_verified=False,
            scope="single_tab" if corroborated and tab_kind == "currency" else "single_stack_tooltip",
            provenance="unobserved",
            insufficiency=insuff,
            counts=base_counts,
            gear_unchanged=gear_unchanged,
        )
        sanitized_curr = sanitize_record(curr_rec)
        emitted.append(sanitized_curr)

        if corroborated:
            prev_corr = self._last_corroborated.get(scope_key)
            if prev_corr is not None and prev_corr[0] != parsed_count:
                delta = parsed_count - prev_corr[0]
                conv_insuff = ["single_tab_only", "unobserved_provenance"]
                if parsed_currency != "exalted":
                    conv_insuff.extend(["non_exalted_currency", "estimated_price_excluded"])
                conv_rec = self._base_record(
                    t,
                    "conversion_observation",
                    panels,
                    frame_hash,
                    evidence_crop=evidence_crop,
                    evidence_crop_hash=evidence_crop_hash,
                )
                conv_rec.update(
                    stash_kind="personal_stash",
                    tab_kind=tab_kind,
                    tab_hash=tab_hash,
                    currency=parsed_currency,
                    observed_count=parsed_count,
                    exalted_count=parsed_count if parsed_currency == "exalted" else None,
                    observed_delta=delta,
                    exalted_delta=delta if parsed_currency == "exalted" else None,
                    corroborated=True,
                    observation_corroborated=True,
                    corroboration_frames=corroboration_frames,
                    verified=False,
                    total_inventory_verified=False,
                    scope="single_tab",
                    provenance="conversion_candidate",
                    insufficiency=conv_insuff,
                    counts=base_counts,
                    gear_unchanged=True,
                    linked_observation_id=prev_corr[1],
                )
                emitted.append(sanitize_record(conv_rec))
            self._last_corroborated[scope_key] = (parsed_count, sanitized_curr["observation_id"], t)

        return emitted


def _tooltip_crop_box(ocr_rows, roi_x: int, roi_y: int) -> tuple[int, int, int, int] | None:
    if not ocr_rows:
        return None
    xs0, ys0, xs1, ys1 = [], [], [], []
    for row in ocr_rows:
        if not isinstance(row, dict):
            continue
        try:
            rx = int(row["x"])
            ry = int(row["y"])
            rw = int(row["w"])
            rh = int(row["h"])
        except (KeyError, TypeError, ValueError):
            continue
        if rw <= 0 or rh <= 0:
            continue
        xs0.append(roi_x + rx)
        ys0.append(roi_y + ry)
        xs1.append(roi_x + rx + rw)
        ys1.append(roi_y + ry + rh)
    if not xs0:
        return None
    x0 = max(0, min(xs0) - 8)
    y0 = max(0, min(ys0) - 8)
    x1 = min(960, max(xs1) + 8)
    y1 = min(576, max(ys1) + 8)
    w = x1 - x0
    h = y1 - y0
    if 8 <= w <= MAX_CROP_WIDTH and 8 <= h <= MAX_CROP_HEIGHT:
        return (x0, y0, w, h)
    return None


class _DefaultReadonlyAnalyzer:
    def __init__(self) -> None:
        self._ocr = None

    def _reader(self):
        if self._ocr is None:
            from .poe2_quest_goal_matcher import PersistentWinRtOcr

            self._ocr = PersistentWinRtOcr("ko")
        return self._ocr

    def close(self) -> None:
        if self._ocr is not None:
            try:
                self._ocr.close()
            except Exception:
                pass
            self._ocr = None

    def __call__(self, kind: str, frame: np.ndarray, prev_frame: np.ndarray | None, panels: list[str], box):
        from . import inventory
        from . import panels as panel_tools
        from currency_stash_scanner import detect_currency_stash_panel

        if kind == "loot":
            crop = extract_masked_item_crop(frame, "ground_label", box=box)
            if crop is None:
                return {"ocr_rows": [], "crop_box": None}
            rows = self._reader().recognize_bgr(crop, upscale=3)
            return {"ocr_rows": rows, "crop_box": box}

        bag = panel_tools.bag_mask(frame)
        bag_occupied = int(bag.sum()) if bag is not None else None
        bag_free = int((~bag).sum()) if bag is not None else None
        gear_unchanged = None
        changed_stack_count = 0
        if prev_frame is not None and prev_frame.shape == frame.shape:
            gear_unchanged = bool(panel_tools.same_gear(prev_frame, frame))
            changed_stack_count = len(panel_tools.changed_stacks(prev_frame, frame))

        stash_kind = "none"
        raw_tab_name = ""
        observed_tabs_count = 0
        currency_read = None
        crop_box = None
        gold_observed = None

        if "stash" in panels:
            title = panel_tools.stash_title(frame)
            if title == "stash":
                stash_kind = "personal_stash"
                tabs = inventory.tab_rows(frame)
                observed_tabs_count = len(tabs)
                selected = inventory.selected_tab(frame)
                raw_tab_name = selected[0] if selected else ""
                tab_kind = classify_tab_kind(raw_tab_name)
                if tab_kind in ("currency", "storage") or detect_currency_stash_panel(frame) is not None:
                    roi_y0, roi_y1 = 96, 285
                    roi_x0, roi_x1 = 0, 500
                    roi = frame[roi_y0:roi_y1, roi_x0:roi_x1]
                    ocr_rows = self._reader().recognize_bgr(roi, upscale=2)
                    currency_read = inventory.currency_stack(ocr_rows)
                    if currency_read:
                        crop_box = _tooltip_crop_box(ocr_rows, roi_x0, roi_y0)
            elif title == "guild_stash":
                stash_kind = "guild_stash"
            else:
                stash_kind = "unverified_stash"

        if "vendor" in panels:
            gold_observed = inventory.gold_amount(frame)

        return {
            "stash_kind": stash_kind,
            "raw_tab_name": raw_tab_name,
            "observed_tabs_count": observed_tabs_count,
            "currency_read": currency_read,
            "bag_occupied": bag_occupied,
            "bag_free": bag_free,
            "changed_stack_count": changed_stack_count,
            "gear_unchanged": gear_unchanged,
            "gold_observed": gold_observed,
            "crop_box": crop_box,
        }


class EconomyEvidenceCollector:
    def __init__(
        self,
        root: Path,
        *,
        analyzer=None,
        max_queue: int = DEFAULT_MAX_QUEUE,
        panel_interval_sec: float = DEFAULT_PANEL_INTERVAL_SEC,
        loot_interval_sec: float = DEFAULT_LOOT_INTERVAL_SEC,
        corroboration_window_sec: float = DEFAULT_CORROBORATION_WINDOW_SEC,
        session_id: str | None = None,
    ) -> None:
        self.root = Path(root)
        self.output_path = self.root / EVIDENCE_FILENAME
        self.crops_dir = self.root / CROPS_DIRNAME
        self._default_analyzer = _DefaultReadonlyAnalyzer() if analyzer is None else None
        self._analyzer = analyzer if analyzer is not None else self._default_analyzer
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(max_queue)))
        self._panel_interval = max(0.0, float(panel_interval_sec))
        self._loot_interval = max(0.0, float(loot_interval_sec))
        self._router = EvidenceRouter(
            session_id=session_id,
            corroboration_window_sec=corroboration_window_sec,
        )
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_panel_submit = -math.inf
        self._last_loot_submit = -math.inf
        self._prev_panel_frame: np.ndarray | None = None
        self.dropped_count = 0
        self.error_count = 0

    @property
    def session_hash(self) -> str:
        return self._router.session_hash

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._stop.is_set():
                return
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._worker_loop,
                    name="economy-evidence-worker",
                    daemon=True,
                )
                self._thread.start()

    def _enqueue(self, item: tuple) -> bool:
        if self._stop.is_set():
            return False
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self.dropped_count += 1
            return False
        self._ensure_worker()
        return True

    def reset_continuity(self) -> None:
        if self._stop.is_set():
            return
        try:
            self._queue.put_nowait(("reset",))
        except queue.Full:
            self.dropped_count += 1

    def observe_panel(self, frame: np.ndarray | None, t: float, panels, *, action_meta: dict | None = None) -> bool:
        if self._stop.is_set():
            return False
        if not isinstance(frame, np.ndarray) or frame.shape != (576, 960, 3) or frame.dtype != np.uint8:
            return False
        clean_panels = sorted({p for p in (panels or ()) if p in ALLOWED_PANELS})
        if not clean_panels or not ({"stash", "vendor"} & set(clean_panels)):
            return False
        if action_meta is None and (t - self._last_panel_submit) < self._panel_interval:
            return False
        if self._queue.full():
            self.dropped_count += 1
            return False
        self._last_panel_submit = float(t)
        return self._enqueue(("panel", float(t), frame.copy(), clean_panels, None, action_meta))

    def observe_loot(self, frame: np.ndarray | None, t: float, box, *, action_meta: dict | None = None) -> bool:
        if self._stop.is_set():
            return False
        if not isinstance(frame, np.ndarray) or frame.shape != (576, 960, 3) or frame.dtype != np.uint8:
            return False
        if not box or len(box) != 4:
            return False
        if action_meta is None and (t - self._last_loot_submit) < self._loot_interval:
            return False
        if self._queue.full():
            self.dropped_count += 1
            return False
        self._last_loot_submit = float(t)
        return self._enqueue(("loot", float(t), frame.copy(), [], tuple(int(v) for v in box), action_meta))

    def close(self, timeout: float = 0.5) -> None:
        self._stop.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.05, float(timeout)))

    def _save_crop(self, crop: np.ndarray | None) -> tuple[str | None, str | None]:
        if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
            return None, None
        if crop.shape[0] > MAX_CROP_HEIGHT or crop.shape[1] > MAX_CROP_WIDTH:
            return None, None
        ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None, None
        raw_bytes = encoded.tobytes()
        crop_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
        name = f"ev_{crop_hash}.jpg"
        try:
            self.crops_dir.mkdir(parents=True, exist_ok=True)
            target = self.crops_dir / name
            if not target.exists():
                tmp = target.with_suffix(".tmp")
                tmp.write_bytes(raw_bytes)
                tmp.replace(target)
                existing = sorted(self.crops_dir.glob("ev_*.jpg"), key=lambda p: p.stat().st_mtime)
                for stale in existing[:-MAX_SAVED_CROPS]:
                    stale.unlink(missing_ok=True)
            return name, crop_hash
        except OSError:
            return None, None

    def _append_records(self, records: list[dict]) -> None:
        if not records:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8") as stream:
            for rec in records:
                stream.write(json.dumps(sanitize_record(rec), ensure_ascii=False) + "\n")

    def _select_action_evidence_row(self, action_kind: str, rows: list[dict]) -> dict | None:
        if not rows:
            return None
        if action_kind == "loot_click":
            for row in rows:
                if row.get("event") == "loot_label_observation" and row.get("currency") == "exalted":
                    return row
            return None
        if action_kind != "panel_click":
            return None
        eligible = [
            row
            for row in rows
            if row.get("event") in ALLOWED_PANEL_ACTION_EVENTS
            and row.get("stash_kind") == "personal_stash"
            and row.get("gear_unchanged") is True
            and not any(code in DISQUALIFYING_ACTION_OBS_INSUFFICIENCIES for code in (row.get("insufficiency") or ()))
        ]
        for target_event in ("currency_observation", "conversion_observation", "stash_deposit_observation"):
            for row in eligible:
                if row.get("event") == target_event:
                    return row
        return None

    def _record_action_ref(self, action_meta: dict | None, rows: list[dict]) -> None:
        if not isinstance(action_meta, dict):
            return
        action_kind = action_meta.get("action_kind")
        if not isinstance(action_kind, str):
            return
        linked = self._select_action_evidence_row(action_kind, rows)
        if linked is None:
            return
        try:
            ref = build_action_ref(
                recording_session_hash=linked["session_hash"],
                action_frame_digest=action_meta["action_frame_digest"],
                recording_t=linked["recording_t"],
                captured_at=linked["time"],
                dataset=action_meta["dataset"],
                folder=action_meta["folder"],
                frame=action_meta["frame"],
                manifest_row_digest=action_meta["manifest_row_digest"],
                action_kind=action_kind,
                context=action_meta["context"],
                observation_id=linked["observation_id"],
            )
        except (KeyError, TypeError, ValueError):
            return
        append_action_ref(self.root, ref)

    def _process_item(self, item: tuple) -> None:
        tag = item[0]
        if tag == "reset":
            self._prev_panel_frame = None
            self._router.reset_continuity()
            return
        _, t, frame, panels, box, action_meta = item
        fhash = frame_fingerprint(frame)
        if tag == "loot":
            analysis = self._analyzer("loot", frame, None, [], box) or {}
            ocr_rows = analysis.get("ocr_rows", [])
            loot_category, currency = classify_loot_rows(ocr_rows)
            crop_name = crop_hash = None
            if currency == "exalted" or loot_category == "currency":
                crop_img = extract_masked_item_crop(frame, "ground_label", box=analysis.get("crop_box") or box)
                crop_name, crop_hash = self._save_crop(crop_img)
            rows = self._router.route_loot_label(
                t=t,
                ocr_rows=ocr_rows,
                frame_hash=fhash,
                evidence_crop=crop_name,
                evidence_crop_hash=crop_hash,
            )
            self._append_records(rows)
            self._record_action_ref(action_meta, rows)
            return

        analysis = self._analyzer("panel", frame, self._prev_panel_frame, panels, None) or {}
        self._prev_panel_frame = frame
        crop_name = crop_hash = None
        currency_read = analysis.get("currency_read")
        if (
            analysis.get("stash_kind") == "personal_stash"
            and isinstance(currency_read, (tuple, list))
            and len(currency_read) == 2
            and classify_currency_name(currency_read[0]) is not None
            and analysis.get("crop_box") is not None
        ):
            crop_img = extract_masked_item_crop(frame, "currency_tooltip", box=analysis.get("crop_box"))
            crop_name, crop_hash = self._save_crop(crop_img)

        rows = self._router.route_panel(
            t=t,
            panels=panels,
            stash_kind=analysis.get("stash_kind", "none"),
            raw_tab_name=analysis.get("raw_tab_name", ""),
            observed_tabs_count=analysis.get("observed_tabs_count", 0),
            currency_read=currency_read,
            bag_occupied=analysis.get("bag_occupied"),
            bag_free=analysis.get("bag_free"),
            changed_stack_count=analysis.get("changed_stack_count", 0),
            gear_unchanged=analysis.get("gear_unchanged"),
            gold_observed=analysis.get("gold_observed"),
            frame_hash=fhash,
            evidence_crop=crop_name,
            evidence_crop_hash=crop_hash,
        )
        self._append_records(rows)
        self._record_action_ref(action_meta, rows)

    def _worker_loop(self) -> None:
        try:
            while True:
                try:
                    item = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._stop.is_set():
                        break
                    continue
                try:
                    self._process_item(item)
                except Exception:
                    self.error_count += 1
                finally:
                    self._queue.task_done()
        finally:
            if self._default_analyzer is not None:
                self._default_analyzer.close()
