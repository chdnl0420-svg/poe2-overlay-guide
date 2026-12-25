"""Official read-only pending Exalted observation query and verified confirmation controller."""

from __future__ import annotations

from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
import uuid
from typing import Any

from . import exalted_confirmations as ec
from . import exalted_rewards as er
from .exalted_baseline import BASELINE_FILENAME, load_user_baseline


def _vision_exam_module():
    from . import vision_exam
    return vision_exam

ACTION_REFS_FILENAME = "economy_action_refs.jsonl"
ALLOWED_DATASETS = frozenset({"ui_recordings", "sessions"})
ALLOWED_ACTION_KINDS = frozenset({"loot_click", "panel_click"})

DEFAULT_PENDING_LIMIT = 20
MAX_PENDING_LIMIT = 50
PREFLIGHT_TTL_SEC = 600.0
MAX_JPEG_BYTES = 10 * 1024 * 1024

_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

CONFIRM_REQUIRED_KEYS = frozenset(
    {
        "user_confirmed",
        "permission_granted",
        "user_consent_statement",
        "before_observation_id",
        "after_observation_id",
        "action_observation_id",
        "league",
        "account_id",
        "character_id",
        "currency_name",
        "direction",
        "balance_before",
        "balance_after",
        "verified_amount",
        "source_provenance",
        "final_evidence",
    }
)
CONFIRM_OPTIONAL_KEYS = frozenset({"event_id", "transaction_id", "confirmed_at"})
CONFIRM_ALLOWED_KEYS = CONFIRM_REQUIRED_KEYS | CONFIRM_OPTIONAL_KEYS

SOURCE_PROVENANCE_ALLOWED_KEYS = frozenset(
    {
        "provenance_id",
        "kind",
        "source_lot_provenance_id",
        "source_lot_acquisition",
        "source_lot_quantity",
        "source_lot_protected",
        "purchased_lot",
        "exchange_lot_id",
        "exchange_pair_id",
        "counterparty_lot_id",
    }
)
PURCHASED_LOT_ALLOWED_KEYS = frozenset(
    {
        "provenance_id",
        "item_name",
        "item_category",
        "quantity",
    }
)
FINAL_EVIDENCE_ALLOWED_KEYS = frozenset(
    {
        "evidence_id",
        "evidence_kind",
        "finalized",
        "confirmed_at",
        "consumed",
        "one_way_final",
        "is_withdrawal",
        "is_redeposit",
        "from_own_stash",
        "from_other_character",
        "to_other_character",
        "returned_to_stash",
        "is_internal_transfer",
        "is_cross_character",
        "is_exchange_loop",
        "is_preexisting",
        "is_resale",
        "is_recirculation",
        "reversible",
    }
)


def _is_hex16(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX16_RE.fullmatch(value))


def _is_hex32(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX32_RE.fullmatch(value))


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64_RE.fullmatch(value))


def _is_clean_text(value: Any, *, min_len: int = 1, max_len: int = 300) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if len(text) < min_len or len(text) > max_len:
        return None
    if any(ord(ch) < 32 for ch in text):
        return None
    return text


def _action_link_module():
    from . import economy_action_link as eal

    return eal


def pending_observations_input_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_PENDING_LIMIT,
                "default": DEFAULT_PENDING_LIMIT,
            }
        },
        "additionalProperties": False,
    }


def confirm_exalted_change_input_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "user_confirmed": {"type": "boolean"},
            "permission_granted": {"type": "boolean"},
            "user_consent_statement": {"type": "string", "minLength": 5, "maxLength": 300},
            "before_observation_id": {"type": "string", "minLength": 16, "maxLength": 16},
            "after_observation_id": {"type": "string", "minLength": 16, "maxLength": 16},
            "action_observation_id": {"type": "string", "minLength": 32, "maxLength": 32},
            "league": {"type": "string", "minLength": 1, "maxLength": 80},
            "account_id": {"type": "string", "minLength": 1, "maxLength": 80},
            "character_id": {"type": "string", "minLength": 1, "maxLength": 80},
            "currency_name": {"type": "string", "minLength": 1, "maxLength": 40},
            "direction": {"type": "string", "enum": ["gain", "spend"]},
            "balance_before": {"type": "integer", "minimum": 0},
            "balance_after": {"type": "integer", "minimum": 0},
            "verified_amount": {"type": "integer", "minimum": 1},
            "event_id": {"type": "string", "minLength": 1, "maxLength": 120},
            "transaction_id": {"type": "string", "minLength": 1, "maxLength": 120},
            "confirmed_at": {"type": "string", "minLength": 10, "maxLength": 64},
            "source_provenance": {
                "type": "object",
                "properties": {
                    "provenance_id": {"type": "string", "minLength": 1, "maxLength": 120},
                    "kind": {
                        "type": "string",
                        "enum": sorted(ec.ALLOWED_GAIN_SOURCE_KINDS | ec.ALLOWED_SPEND_SOURCE_KINDS),
                    },
                    "source_lot_provenance_id": {"type": "string", "minLength": 1, "maxLength": 120},
                    "source_lot_acquisition": {
                        "type": "string",
                        "enum": sorted(er.EARNED_ACQUISITION_SOURCES),
                    },
                    "source_lot_quantity": {"type": "integer", "minimum": 1},
                    "source_lot_protected": {"type": "boolean"},
                    "purchased_lot": {
                        "type": "object",
                        "properties": {
                            "provenance_id": {"type": "string", "minLength": 1, "maxLength": 120},
                            "item_name": {"type": "string", "minLength": 1, "maxLength": 120},
                            "item_category": {"type": "string", "minLength": 1, "maxLength": 80},
                            "quantity": {"type": "integer", "minimum": 1},
                        },
                        "required": ["provenance_id", "item_name", "item_category", "quantity"],
                        "additionalProperties": False,
                    },
                    "exchange_lot_id": {"type": "string", "minLength": 1, "maxLength": 120},
                    "exchange_pair_id": {"type": "string", "minLength": 1, "maxLength": 120},
                    "counterparty_lot_id": {"type": "string", "minLength": 1, "maxLength": 120},
                },
                "required": ["provenance_id", "kind"],
                "additionalProperties": False,
            },
            "final_evidence": {
                "type": "object",
                "properties": {
                    "evidence_id": {"type": "string", "minLength": 1, "maxLength": 120},
                    "evidence_kind": {
                        "type": "string",
                        "enum": sorted(
                            set(ec.GAIN_EVIDENCE_KIND_BY_SOURCE.values()) | set(ec.ALLOWED_SPEND_EVIDENCE_KINDS)
                        ),
                    },
                    "finalized": {"type": "boolean"},
                    "confirmed_at": {"type": "string", "minLength": 10, "maxLength": 64},
                    "consumed": {"type": "boolean"},
                    "one_way_final": {"type": "boolean"},
                    "is_withdrawal": {"type": "boolean"},
                    "is_redeposit": {"type": "boolean"},
                    "from_own_stash": {"type": "boolean"},
                    "from_other_character": {"type": "boolean"},
                    "to_other_character": {"type": "boolean"},
                    "returned_to_stash": {"type": "boolean"},
                    "is_internal_transfer": {"type": "boolean"},
                    "is_cross_character": {"type": "boolean"},
                    "is_exchange_loop": {"type": "boolean"},
                    "is_preexisting": {"type": "boolean"},
                    "is_resale": {"type": "boolean"},
                    "is_recirculation": {"type": "boolean"},
                    "reversible": {"type": "boolean"},
                },
                "required": [
                    "evidence_kind",
                    "finalized",
                    "is_internal_transfer",
                    "is_cross_character",
                    "is_exchange_loop",
                    "reversible",
                ],
                "additionalProperties": False,
            },
        },
        "required": sorted(CONFIRM_REQUIRED_KEYS),
        "additionalProperties": False,
    }


def validate_pending_query_args(args: Any) -> dict[str, int]:
    if args is None:
        return {"limit": DEFAULT_PENDING_LIMIT}
    if not isinstance(args, dict):
        raise ValueError("인자 형식이 올바르지 않습니다.")
    extra = set(args) - {"limit"}
    if extra:
        raise ValueError("지원하지 않는 인자가 포함되어 있습니다.")
    limit = args.get("limit", DEFAULT_PENDING_LIMIT)
    if type(limit) is not int or not (1 <= limit <= MAX_PENDING_LIMIT):
        raise ValueError(f"limit은 1~{MAX_PENDING_LIMIT} 사이 정수여야 합니다.")
    return {"limit": limit}


def validate_confirm_args(args: Any) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise ValueError("확정 요청은 객체 형태여야 합니다.")
    unknown = set(args) - CONFIRM_ALLOWED_KEYS
    if unknown:
        raise ValueError("허용되지 않은 인자가 포함되어 있습니다.")
    missing = CONFIRM_REQUIRED_KEYS - set(args)
    if missing:
        raise ValueError("필수 확정 정보가 누락되었습니다.")

    if args["user_confirmed"] is not True or args["permission_granted"] is not True:
        raise ValueError("명시적 사용자 동의와 권한 허용이 필요합니다.")
    consent_stmt = _is_clean_text(args["user_consent_statement"], min_len=5, max_len=300)
    if consent_stmt is None:
        raise ValueError("구체적인 사용자 동의 문구가 필요합니다.")

    before_id = args["before_observation_id"]
    after_id = args["after_observation_id"]
    action_id = args["action_observation_id"]
    if not (_is_hex16(before_id) and _is_hex16(after_id)) or before_id == after_id:
        raise ValueError("유효한 이전/이후 관측 ID가 필요합니다.")
    if not _is_hex32(action_id):
        raise ValueError("유효한 32자리 행동 관측 ID가 필요합니다.")

    league = _is_clean_text(args["league"], min_len=1, max_len=80)
    account_id = _is_clean_text(args["account_id"], min_len=1, max_len=80)
    character_id = _is_clean_text(args["character_id"], min_len=1, max_len=80)
    if not (league and account_id and character_id):
        raise ValueError("리그, 계정, 캐릭터 범위 정보가 필요합니다.")

    currency_name = _is_clean_text(args["currency_name"], min_len=1, max_len=40)
    if not currency_name or not er.is_exalted_orb_name(currency_name):
        raise ValueError("엑잘티드 오브 화폐명만 허용됩니다.")

    direction = args["direction"]
    if direction not in ("gain", "spend"):
        raise ValueError("direction은 gain 또는 spend여야 합니다.")

    balance_before = args["balance_before"]
    balance_after = args["balance_after"]
    verified_amount = args["verified_amount"]
    if not (
        er._is_non_negative_int(balance_before)
        and er._is_non_negative_int(balance_after)
        and er._is_positive_int(verified_amount)
    ):
        raise ValueError("잔액과 확정 수량은 유효한 정수여야 합니다.")
    if direction == "gain" and (balance_after - balance_before) != verified_amount:
        raise ValueError("증가 방향의 잔액 차이와 확정 수량이 일치하지 않습니다.")
    if direction == "spend" and (balance_before - balance_after) != verified_amount:
        raise ValueError("소비 방향의 잔액 차이와 확정 수량이 일치하지 않습니다.")

    event_id = None
    if "event_id" in args:
        event_id = _is_clean_text(args["event_id"], min_len=1, max_len=120)
        if event_id is None:
            raise ValueError("event_id가 유효하지 않습니다.")
    transaction_id = None
    if "transaction_id" in args:
        transaction_id = _is_clean_text(args["transaction_id"], min_len=1, max_len=120)
        if transaction_id is None:
            raise ValueError("transaction_id가 유효하지 않습니다.")
    confirmed_at = None
    if "confirmed_at" in args:
        confirmed_at = _is_clean_text(args["confirmed_at"], min_len=10, max_len=64)
        if confirmed_at is None or ec._parse_aware_iso(confirmed_at) is None:
            raise ValueError("confirmed_at은 시간대가 포함된 ISO-8601 형식이어야 합니다.")

    src = args["source_provenance"]
    if not isinstance(src, dict) or (set(src) - SOURCE_PROVENANCE_ALLOWED_KEYS):
        raise ValueError("source_provenance 형식이 올바르지 않습니다.")
    prov_id = _is_clean_text(src.get("provenance_id"), min_len=1, max_len=120)
    src_kind = _is_clean_text(src.get("kind"), min_len=1, max_len=60)
    if not (prov_id and src_kind) or src_kind in ec.FORBIDDEN_SOURCE_KINDS:
        raise ValueError("허용되지 않거나 누락된 출처(source_provenance)입니다.")

    clean_src: dict[str, Any] = {"provenance_id": prov_id, "kind": src_kind}
    if direction == "gain":
        if src_kind not in ec.ALLOWED_GAIN_SOURCE_KINDS:
            raise ValueError("획득 방향에 허용되지 않은 출처 종류입니다.")
        if src_kind in ("finalized_sale", "one_way_conversion"):
            lot_id = _is_clean_text(src.get("source_lot_provenance_id"), min_len=1, max_len=120)
            lot_acq = _is_clean_text(src.get("source_lot_acquisition"), min_len=1, max_len=60)
            if not lot_id or lot_acq not in er.EARNED_ACQUISITION_SOURCES:
                raise ValueError("판매·전환 획득에는 획득 원본 로트 출처 정보가 필요합니다.")
            if src.get("source_lot_protected") is True:
                raise ValueError("보호 장비 로트는 확정할 수 없습니다.")
            clean_src["source_lot_provenance_id"] = lot_id
            clean_src["source_lot_acquisition"] = lot_acq
            if "source_lot_protected" in src:
                if type(src["source_lot_protected"]) is not bool:
                    raise ValueError("source_lot_protected는 불리언이어야 합니다.")
                clean_src["source_lot_protected"] = False
            if "source_lot_quantity" in src:
                qty = src["source_lot_quantity"]
                if not er._is_positive_int(qty):
                    raise ValueError("source_lot_quantity는 양의 정수여야 합니다.")
                clean_src["source_lot_quantity"] = qty
    else:
        if src_kind not in ec.ALLOWED_SPEND_SOURCE_KINDS:
            raise ValueError("소비 방향에 허용되지 않은 출처 종류입니다.")
        if "purchased_lot" in src:
            raw_lot = src["purchased_lot"]
            if not isinstance(raw_lot, dict) or set(raw_lot) != PURCHASED_LOT_ALLOWED_KEYS:
                raise ValueError("purchased_lot 형식이 올바르지 않습니다.")
            lpid = _is_clean_text(raw_lot.get("provenance_id"), min_len=1, max_len=120)
            lname = _is_clean_text(raw_lot.get("item_name"), min_len=1, max_len=120)
            lcat = _is_clean_text(raw_lot.get("item_category"), min_len=1, max_len=80)
            lqty = raw_lot.get("quantity")
            if not (lpid and lname and lcat and er._is_positive_int(lqty)):
                raise ValueError("purchased_lot 필수 값이 유효하지 않습니다.")
            clean_src["purchased_lot"] = {
                "provenance_id": lpid,
                "item_name": lname,
                "item_category": lcat,
                "quantity": lqty,
            }
        for exch_key in ("exchange_lot_id", "exchange_pair_id", "counterparty_lot_id"):
            if exch_key in src:
                exch_val = _is_clean_text(src[exch_key], min_len=1, max_len=120)
                if exch_val is None:
                    raise ValueError(f"{exch_key}가 유효하지 않습니다.")
                clean_src[exch_key] = exch_val

    fe = args["final_evidence"]
    if not isinstance(fe, dict) or (set(fe) - FINAL_EVIDENCE_ALLOWED_KEYS):
        raise ValueError("final_evidence 형식이 올바르지 않습니다.")
    ev_kind = _is_clean_text(fe.get("evidence_kind"), min_len=1, max_len=60)
    if ev_kind is None:
        raise ValueError("evidence_kind가 필요합니다.")

    if fe.get("finalized") is not True:
        raise ValueError("최종 확정(finalized=true) 사실이 필요합니다.")
    for must_false in (
        "is_internal_transfer",
        "is_cross_character",
        "is_exchange_loop",
        "reversible",
    ):
        if fe.get(must_false) is not False:
            raise ValueError(f"소유권·이동 검증 항목 {must_false}=false가 필요합니다.")

    clean_fe: dict[str, Any] = {
        "evidence_kind": ev_kind,
        "finalized": True,
        "is_internal_transfer": False,
        "is_cross_character": False,
        "is_exchange_loop": False,
        "reversible": False,
    }

    if direction == "spend":
        if ev_kind not in ec.ALLOWED_SPEND_EVIDENCE_KINDS:
            raise ValueError("소비 방향에 허용되지 않은 evidence_kind입니다.")
        if fe.get("consumed") is not True:
            raise ValueError("소비 확정에는 consumed=true가 필요합니다.")
        for must_false in ("is_withdrawal", "to_other_character", "returned_to_stash"):
            if fe.get(must_false) is not False:
                raise ValueError(f"소비 확정에는 {must_false}=false가 필요합니다.")
        clean_fe.update(
            consumed=True,
            is_withdrawal=False,
            to_other_character=False,
            returned_to_stash=False,
        )
    else:
        expected_ev_kind = ec.GAIN_EVIDENCE_KIND_BY_SOURCE.get(src_kind)
        if ev_kind != expected_ev_kind:
            raise ValueError("획득 출처와 evidence_kind가 일치하지 않습니다.")
        for must_false in (
            "is_redeposit",
            "from_own_stash",
            "from_other_character",
            "is_preexisting",
            "is_resale",
            "is_recirculation",
        ):
            if fe.get(must_false) is not False:
                raise ValueError(f"획득 확정에는 {must_false}=false가 필요합니다.")
        clean_fe.update(
            is_redeposit=False,
            from_own_stash=False,
            from_other_character=False,
            is_preexisting=False,
            is_resale=False,
            is_recirculation=False,
        )
        if src_kind == "one_way_conversion":
            if fe.get("one_way_final") is not True:
                raise ValueError("단방향 전환 확정에는 one_way_final=true가 필요합니다.")
            clean_fe["one_way_final"] = True

    if "evidence_id" in fe:
        fe_id = _is_clean_text(fe["evidence_id"], min_len=1, max_len=120)
        if fe_id is None:
            raise ValueError("evidence_id가 유효하지 않습니다.")
        clean_fe["evidence_id"] = fe_id
    if "confirmed_at" in fe:
        fe_at = _is_clean_text(fe["confirmed_at"], min_len=10, max_len=64)
        if fe_at is None or ec._parse_aware_iso(fe_at) is None:
            raise ValueError("final_evidence.confirmed_at이 유효하지 않습니다.")
        clean_fe["confirmed_at"] = fe_at

    out: dict[str, Any] = {
        "user_confirmed": True,
        "permission_granted": True,
        "user_consent_statement": consent_stmt,
        "before_observation_id": before_id,
        "after_observation_id": after_id,
        "action_observation_id": action_id,
        "league": league,
        "account_id": account_id,
        "character_id": character_id,
        "currency_name": currency_name,
        "direction": direction,
        "balance_before": balance_before,
        "balance_after": balance_after,
        "verified_amount": verified_amount,
        "source_provenance": clean_src,
        "final_evidence": clean_fe,
    }
    if event_id is not None:
        out["event_id"] = event_id
    if transaction_id is not None:
        out["transaction_id"] = transaction_id
    if confirmed_at is not None:
        out["confirmed_at"] = confirmed_at
    return out


def _is_valid_jpeg_structure(raw: bytes) -> bool:
    if len(raw) < 32 or len(raw) > MAX_JPEG_BYTES:
        return False
    if not (raw.startswith(b"\xff\xd8") and raw.endswith(b"\xff\xd9")):
        return False
    pos = 2
    n = len(raw)
    seen_sof = False
    seen_sos = False
    while pos < n - 1:
        if raw[pos] != 0xFF:
            return False
        while pos < n and raw[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return False
        marker = raw[pos]
        pos += 1
        if marker == 0xD9:
            return seen_sof and seen_sos
        if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8):
            continue
        if pos + 2 > n:
            return False
        seg_len = int.from_bytes(raw[pos : pos + 2], "big")
        if seg_len < 2 or pos + seg_len > n:
            return False
        if marker in (0xC0, 0xC1, 0xC2):
            if seg_len < 8:
                return False
            height = int.from_bytes(raw[pos + 3 : pos + 5], "big")
            width = int.from_bytes(raw[pos + 5 : pos + 7], "big")
            comps = raw[pos + 7]
            if width <= 0 or height <= 0 or comps not in (1, 3):
                return False
            seen_sof = True
        if marker == 0xDA:
            seen_sos = True
            return seen_sof
        pos += seg_len
    return False


def _is_valid_jpeg_bytes(raw: bytes) -> bool:
    if not _is_valid_jpeg_structure(raw):
        return False
    try:
        from PIL import Image
    except ImportError:
        return True
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format != "JPEG":
                return False
            w, h = img.size
            if w <= 0 or h <= 0:
                return False
            img.load()
        return True
    except Exception:
        return False


def _load_obs_index(evidence_path: Path) -> tuple[bool, dict[str, dict | None], dict[str, float], set[str]]:
    res = ec._load_observations_index(evidence_path)
    if len(res) == 4:
        return res
    ok_obs, obs_by_id, max_er_ts = res
    pixel_digests = {
        row["frame_digest"]
        for row in obs_by_id.values()
        if isinstance(row, dict) and _is_hex64(row.get("frame_digest"))
    }
    return ok_obs, obs_by_id, max_er_ts, pixel_digests


def _verify_ref_jpeg_and_manifest(
    root: Path,
    ref: dict[str, Any],
    *,
    held_digests: set[str],
    held_folders: set[tuple[str, str]],
    evidence_pixel_digests: set[str],
) -> bool:
    eal = _action_link_module()
    digest = ref["action_frame_digest"]
    if digest in evidence_pixel_digests:
        return False
    if digest in held_digests or (ref["dataset"], ref["folder"].casefold()) in held_folders:
        return False
    dataset_dir = eal._safe_dir(root / ref["dataset"])
    if dataset_dir is None:
        return False
    folder_dir = eal._safe_dir(dataset_dir / ref["folder"])
    if folder_dir is None:
        return False
    frames_dir = eal._safe_dir(folder_dir / "frames")
    if frames_dir is None:
        return False
    frame_match = eal._FRAME_REL_RE.fullmatch(ref["frame"])
    if frame_match is None:
        return False
    frame_path = eal._safe_regular_file(frames_dir, frame_match.group(1), max_bytes=eal.MAX_FRAME_BYTES)
    if frame_path is None:
        return False
    try:
        raw = frame_path.read_bytes()
    except OSError:
        return False
    if not _is_valid_jpeg_bytes(raw):
        return False
    if hashlib.sha256(raw).hexdigest() != digest:
        return False
    if eal._verify_jpeg_file(frame_path, digest) != digest:
        return False
    return bool(eal._verify_manifest_row(folder_dir, ref))


def _action_matches_pair(
    ref: dict[str, Any],
    before_obs: dict[str, Any],
    after_obs: dict[str, Any],
    valid_observations: dict[str, dict[str, Any]],
    *,
    direction: str,
    baseline_epoch: float | None,
) -> bool:
    eal = _action_link_module()
    ref_obs = valid_observations.get(ref["observation_id"])
    if not eal._is_valid_action_obs(ref_obs, ref, direction):
        return False
    if before_obs["session_hash"] != ref["recording_session_hash"]:
        return False
    if after_obs["session_hash"] != ref["recording_session_hash"]:
        return False
    if before_obs["tab_hash"] != after_obs["tab_hash"]:
        return False
    if ref["action_kind"] == "panel_click" and ref_obs.get("tab_hash") != before_obs["tab_hash"]:
        return False
    if not (before_obs["seq"] < ref_obs["seq"] <= after_obs["seq"]):
        return False
    if not (
        float(before_obs["recording_t"]) - eal.TIME_TOLERANCE_SEC
        <= float(ref["recording_t"])
        <= float(after_obs["recording_t"])
    ):
        return False

    before_dt = ec._parse_aware_iso(before_obs["time"])
    after_dt = ec._parse_aware_iso(after_obs["time"])
    ref_dt = ec._parse_aware_iso(ref["captured_at"])
    if before_dt is None or after_dt is None or ref_dt is None:
        return False
    before_epoch = before_dt.timestamp()
    after_epoch = after_dt.timestamp()
    ref_epoch = ref_dt.timestamp()
    if baseline_epoch is not None and ref_epoch < baseline_epoch:
        return False
    if not (before_epoch - eal.TIME_TOLERANCE_SEC <= ref_epoch <= after_epoch):
        return False
    return True


def _load_existing_confirmation_ids(root: Path) -> tuple[bool, dict[str, set[Any]]]:
    seen: dict[str, set[Any]] = {
        "after_obs_ids": set(),
        "pairs": set(),
        "action_ids": set(),
        "action_digests": set(),
        "event_ids": set(),
        "tx_ids": set(),
        "prov_ids": set(),
        "ev_ids": set(),
    }
    try:
        conf_path = _vision_exam_module()._child(root, ec.CONFIRMATIONS_FILENAME)
    except ValueError:
        return False, seen
    if not conf_path.exists():
        return True, seen
    if not conf_path.is_file():
        return False, seen
    ok, rows, _ = ec._read_confirmation_rows(conf_path)
    if not ok:
        return False, seen
    for row in rows:
        after_id = row.get("after_observation_id")
        before_id = row.get("before_observation_id")
        if _is_hex16(after_id):
            seen["after_obs_ids"].add(after_id)
            if _is_hex16(before_id):
                seen["pairs"].add((before_id, after_id))
        act_id = row.get("action_observation_id")
        if _is_hex32(act_id):
            seen["action_ids"].add(act_id)
        act_dig = row.get("action_frame_digest")
        if _is_hex64(act_dig):
            seen["action_digests"].add(act_dig)
        ev_id = er._clean_text(row.get("event_id"))
        if ev_id:
            seen["event_ids"].add(ev_id)
        tx_id = er._clean_text(row.get("transaction_id"))
        if tx_id:
            seen["tx_ids"].add(tx_id)
        src = row.get("source_provenance")
        if isinstance(src, dict):
            pid = er._clean_text(src.get("provenance_id"))
            if pid:
                seen["prov_ids"].add(pid)
        fe = row.get("final_evidence")
        if isinstance(fe, dict):
            fid = er._clean_text(fe.get("evidence_id"))
            if fid:
                seen["ev_ids"].add(fid)
    return True, seen


def _required_missing_facts(direction: str, *, baseline_ready: bool) -> list[str]:
    facts = [
        "user_confirmed_and_permission_granted",
        "user_consent_statement",
        "scope_league_account_character",
        "source_provenance_kind_and_id",
        "exact_direction_and_amount_confirmation",
        "finalized_fact_and_non_reversible",
    ]
    if direction == "spend":
        facts.extend(["consumed_fact", "non_withdrawal_and_no_internal_or_cross_character_transfer"])
    else:
        facts.extend(
            [
                "non_redeposit_and_not_from_own_stash_or_other_character",
                "non_preexisting_non_resale_non_recirculation",
            ]
        )
    if not baseline_ready:
        facts.append("valid_user_baseline_or_initialized_ledger")
    return facts


def _collect_candidate_pairs(
    obs_by_id: dict[str, dict[str, Any] | None],
    *,
    baseline_epoch: float | None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in obs_by_id.values():
        if row is None or not ec._is_valid_personal_currency_obs(row):
            continue
        key = (row["session_hash"], row["tab_hash"])
        grouped.setdefault(key, []).append(row)

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_pair_ids: set[tuple[str, str]] = set()
    for rows in grouped.values():
        rows.sort(key=lambda r: (r["seq"], r["recording_t"], r["timestamp"]))
        last_obs: dict[str, Any] | None = None
        for curr in rows:
            curr_dt = ec._parse_aware_iso(curr["time"])
            if curr_dt is None:
                continue
            if last_obs is None:
                last_obs = curr
                continue
            if curr["exalted_count"] != last_obs["exalted_count"]:
                prev_dt = ec._parse_aware_iso(last_obs["time"])
                if prev_dt is not None:
                    prev_epoch = prev_dt.timestamp()
                    curr_epoch = curr_dt.timestamp()
                    if (
                        curr["seq"] > last_obs["seq"]
                        and curr["recording_t"] >= last_obs["recording_t"]
                        and curr["timestamp"] >= last_obs["timestamp"]
                        and curr_epoch >= prev_epoch
                        and (curr_epoch - prev_epoch) <= ec.MAX_RECORDING_SPAN_SEC
                        and (baseline_epoch is None or prev_epoch >= baseline_epoch)
                    ):
                        pair_key = (last_obs["observation_id"], curr["observation_id"])
                        if pair_key not in seen_pair_ids:
                            seen_pair_ids.add(pair_key)
                            pairs.append((last_obs, curr))
                last_obs = curr
            else:
                linked_id = curr.get("linked_observation_id")
                if curr.get("event") == "conversion_observation" and _is_hex16(linked_id):
                    linked_obs = obs_by_id.get(linked_id)
                    if (
                        linked_obs is not None
                        and ec._is_valid_personal_currency_obs(linked_obs)
                        and linked_obs["session_hash"] == curr["session_hash"]
                        and linked_obs["tab_hash"] == curr["tab_hash"]
                        and linked_obs["exalted_count"] != curr["exalted_count"]
                        and curr["seq"] > linked_obs["seq"]
                    ):
                        prev_dt = ec._parse_aware_iso(linked_obs["time"])
                        if prev_dt is not None:
                            prev_epoch = prev_dt.timestamp()
                            curr_epoch = curr_dt.timestamp()
                            if (
                                curr_epoch >= prev_epoch
                                and (curr_epoch - prev_epoch) <= ec.MAX_RECORDING_SPAN_SEC
                                and (baseline_epoch is None or prev_epoch >= baseline_epoch)
                            ):
                                pair_key = (linked_obs["observation_id"], curr["observation_id"])
                                if pair_key not in seen_pair_ids:
                                    seen_pair_ids.add(pair_key)
                                    pairs.append((linked_obs, curr))
                else:
                    last_obs = curr

    pairs.sort(
        key=lambda pair: (
            ec._parse_aware_iso(pair[1]["time"]).timestamp(),
            pair[1]["seq"],
        )
    )
    return pairs


def _read_sidecar_if_exists(root: Path, filename: str) -> dict[str, Any]:
    path = _vision_exam_module()._child(root, filename)
    if not path.exists():
        return {
            "version": er.SCHEMA_VERSION,
            "points_per_exalted": er.EXALTED_POINTS,
            "points_by_digest": {},
            "total_points": 0,
        }
    return json.loads(path.read_bytes(), object_pairs_hook=er._unique_pairs)


def _build_staged_copy(
    root: Path,
    stage_root: Path,
    *,
    refs_by_id: dict[str, dict[str, Any] | None],
) -> None:
    eal = _action_link_module()
    for filename in (
        BASELINE_FILENAME,
        er.EVIDENCE_FILENAME,
        ACTION_REFS_FILENAME,
        ec.CONFIRMATIONS_FILENAME,
        er.LEDGER_FILENAME,
        er.ECONOMY_WEIGHTS_FILENAME,
        er.UI_ECONOMY_WEIGHTS_FILENAME,
    ):
        src = _vision_exam_module()._child(root, filename)
        if src.is_file():
            shutil.copyfile(src, stage_root / filename)

    copied_manifests: set[tuple[str, str]] = set()
    copied_frames: set[tuple[str, str, str]] = set()
    for ref in refs_by_id.values():
        if not isinstance(ref, dict):
            continue
        dataset = ref["dataset"]
        folder = ref["folder"]
        frame_match = eal._FRAME_REL_RE.fullmatch(ref["frame"])
        if frame_match is None:
            continue
        frame_name = frame_match.group(1)
        dataset_dir = eal._safe_dir(root / dataset)
        if dataset_dir is None:
            continue
        folder_dir = eal._safe_dir(dataset_dir / folder)
        if folder_dir is None:
            continue
        manifest_src = eal._safe_regular_file(folder_dir, "manifest.jsonl", max_bytes=eal.MAX_MANIFEST_BYTES)
        frames_dir = eal._safe_dir(folder_dir / "frames")
        frame_src = (
            eal._safe_regular_file(frames_dir, frame_name, max_bytes=eal.MAX_FRAME_BYTES)
            if frames_dir is not None
            else None
        )
        if manifest_src is None or frame_src is None:
            continue
        dst_folder = stage_root / dataset / folder
        dst_frames = dst_folder / "frames"
        dst_frames.mkdir(parents=True, exist_ok=True)
        if (dataset, folder) not in copied_manifests:
            shutil.copyfile(manifest_src, dst_folder / "manifest.jsonl")
            copied_manifests.add((dataset, folder))
        if (dataset, folder, frame_name) not in copied_frames:
            shutil.copyfile(frame_src, dst_frames / frame_name)
            copied_frames.add((dataset, folder, frame_name))


def _atomic_append_jsonl(root: Path, target: Path, record: dict[str, Any]) -> None:
    existing = b""
    if target.exists():
        existing = target.read_bytes()
        if existing and not existing.endswith(b"\n"):
            existing += b"\n"
    line_bytes = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    tmp = tempfile.NamedTemporaryFile(dir=root, delete=False, mode="wb")
    temp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(existing)
            tmp.write(line_bytes)
            tmp.flush()
            os.fsync(tmp.fileno())
        temp_path.replace(target)
    finally:
        temp_path.unlink(missing_ok=True)


def _verify_eval_commit(
    *,
    eval_root: Path,
    dataset: str,
    before_session_sidecar: dict[str, Any],
    before_ui_sidecar: dict[str, Any],
    returned_session_sidecar: dict[str, Any],
    scope_key: str,
    event_id: str,
    transaction_id: str,
    after_obs_id: str,
    action_obs_id: str,
    balance_after: int,
    expected_delta_points: int,
    action_frame_digest: str,
) -> tuple[bool, str, dict[str, Any], dict[str, Any]]:
    empty_sidecar = {
        "version": er.SCHEMA_VERSION,
        "points_per_exalted": er.EXALTED_POINTS,
        "points_by_digest": {},
        "total_points": 0,
    }
    try:
        ledger = er._load_ledger(_vision_exam_module()._child(eval_root, er.LEDGER_FILENAME))
    except Exception:
        return False, "원장 검증에 실패했습니다.", empty_sidecar, empty_sidecar

    section = ledger.get(ec.LEDGER_SECTION_KEY)
    if not isinstance(section, dict) or not isinstance(section.get("scopes"), dict):
        return False, "확정 원장 섹션이 기록되지 않았습니다.", empty_sidecar, empty_sidecar
    scope = section["scopes"].get(scope_key)
    if not isinstance(scope, dict):
        return False, "확정 범위가 원장에 반영되지 않았습니다.", empty_sidecar, empty_sidecar
    if event_id not in scope.get("seen_event_ids", []):
        return False, "확정 이벤트가 평가에서 수락되지 않았습니다.", empty_sidecar, empty_sidecar
    if transaction_id not in scope.get("seen_transaction_ids", []):
        return False, "확정 트랜잭션이 평가에서 수락되지 않았습니다.", empty_sidecar, empty_sidecar
    if after_obs_id not in scope.get("seen_after_observation_ids", []):
        return False, "확정 이후 관측이 원장에 반영되지 않았습니다.", empty_sidecar, empty_sidecar
    if action_obs_id not in scope.get("seen_action_observation_ids", []):
        return False, "확정 행동 관측 ID가 원장에 반영되지 않았습니다.", empty_sidecar, empty_sidecar
    if action_frame_digest not in scope.get("seen_action_frame_digests", []):
        return False, "확정 행동 프레임 다이제스트가 원장에 반영되지 않았습니다.", empty_sidecar, empty_sidecar
    if scope.get("current_balance") != balance_after:
        return False, "확정 후 원장 잔액이 일치하지 않습니다.", empty_sidecar, empty_sidecar

    try:
        disk_session_sidecar = _read_sidecar_if_exists(eval_root, er.ECONOMY_WEIGHTS_FILENAME)
        disk_ui_sidecar = _read_sidecar_if_exists(eval_root, er.UI_ECONOMY_WEIGHTS_FILENAME)
    except Exception:
        return False, "사이드카 파일 검증에 실패했습니다.", empty_sidecar, empty_sidecar

    if disk_session_sidecar != returned_session_sidecar:
        return False, "디스크 사이드카가 평가 결과와 일치하지 않습니다.", disk_session_sidecar, disk_ui_sidecar

    if dataset == "sessions":
        before_target = before_session_sidecar
        after_target = disk_session_sidecar
        before_other = before_ui_sidecar
        after_other = disk_ui_sidecar
    else:
        before_target = before_ui_sidecar
        after_target = disk_ui_sidecar
        before_other = before_session_sidecar
        after_other = disk_session_sidecar

    if after_other != before_other:
        return False, "무관한 데이터셋 사이드카가 변경되었습니다.", disk_session_sidecar, disk_ui_sidecar

    before_total = before_target.get("total_points")
    after_total = after_target.get("total_points")
    if not (er._is_int(before_total) and er._is_int(after_total)):
        return False, "사이드카 점수 형식이 올바르지 않습니다.", disk_session_sidecar, disk_ui_sidecar
    if (after_total - before_total) != expected_delta_points:
        return False, "확정 점수 변화량이 예상값과 일치하지 않습니다.", disk_session_sidecar, disk_ui_sidecar

    before_map = before_target.get("points_by_digest") or {}
    after_map = after_target.get("points_by_digest") or {}
    all_keys = set(before_map) | set(after_map)
    for digest in all_keys:
        diff = int(after_map.get(digest, 0)) - int(before_map.get(digest, 0))
        if diff == 0:
            continue
        if digest != action_frame_digest:
            return False, "허용되지 않은 프레임 다이제스트 점수가 변경되었습니다.", disk_session_sidecar, disk_ui_sidecar
    if int(after_map.get(action_frame_digest, 0)) - int(before_map.get(action_frame_digest, 0)) != expected_delta_points:
        return False, "선택한 행동 프레임 점수 반영이 확인되지 않았습니다.", disk_session_sidecar, disk_ui_sidecar

    return True, "ok", disk_session_sidecar, disk_ui_sidecar


class EconomyConfirmController:
    def __init__(self, root: Path, *, preflight_ttl_sec: float = PREFLIGHT_TTL_SEC) -> None:
        self.root = Path(root).absolute()
        self._preflight_ttl_sec = max(1.0, float(preflight_ttl_sec))
        self._lock = threading.Lock()
        self._preflight: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _prune_preflight(self, now: float) -> None:
        expired = [
            key
            for key, entry in self._preflight.items()
            if (now - entry["presented_at"]) > self._preflight_ttl_sec
        ]
        for key in expired:
            self._preflight.pop(key, None)

    def _safe_root(self) -> Path:
        resolved = self.root.resolve(strict=True)
        if resolved != self.root or not self.root.is_dir():
            raise ValueError("유효하지 않은 학습 데이터 경로입니다.")
        return self.root

    def _load_readonly_state(self, root: Path) -> dict[str, Any]:
        eal = _action_link_module()
        ve = _vision_exam_module()
        evidence_path = ve._child(root, er.EVIDENCE_FILENAME)
        ok_obs, obs_by_id, max_er_ts_by_scope, evidence_pixel_digests = _load_obs_index(evidence_path)
        if not ok_obs:
            raise ValueError("경제 관측 기록을 읽지 못했습니다.")
        valid_observations = {oid: row for oid, row in obs_by_id.items() if isinstance(row, dict)}

        ok_refs, refs_by_id, conflicted_refs = eal.load_action_refs(root)
        if not ok_refs:
            raise ValueError("행동 연결 기록을 읽지 못했습니다.")

        ok_heldout, held_digests, held_folders = eal._collect_heldout_exclusions(root)
        if not ok_heldout:
            raise ValueError("평가 제외 목록을 확인하지 못했습니다.")

        ok_conf, existing_conf_ids = _load_existing_confirmation_ids(root)
        if not ok_conf:
            raise ValueError("기존 확정 기록을 읽지 못했습니다.")

        ledger_path = ve._child(root, er.LEDGER_FILENAME)
        ledger = er._load_ledger(ledger_path) if ledger_path.exists() else er._empty_ledger()
        section = ec._validate_section(ledger.get(ec.LEDGER_SECTION_KEY))
        baseline_load = load_user_baseline(root=root)

        ledger_seen_after: set[str] = set()
        ledger_seen_pairs: set[tuple[str, str]] = set()
        ledger_seen_actions: set[str] = set()
        ledger_seen_action_digests: set[str] = set()
        for scope in section["scopes"].values():
            ledger_seen_after.update(scope.get("seen_after_observation_ids", ()))
            ledger_seen_actions.update(scope.get("seen_action_observation_ids", ()))
            ledger_seen_action_digests.update(scope.get("seen_action_frame_digests", ()))
            for pair in scope.get("seen_observation_pairs", ()):
                if isinstance(pair, list) and len(pair) == 2:
                    ledger_seen_pairs.add((pair[0], pair[1]))

        baseline_epoch: float | None = None
        baseline_ready = False
        if baseline_load.exists and baseline_load.valid and baseline_load.baseline is not None:
            bl_dt = ec._parse_aware_iso(baseline_load.baseline.recorded_at)
            if bl_dt is not None:
                baseline_epoch = bl_dt.timestamp()
                baseline_ready = True
        if any(
            isinstance(acc, dict) and acc.get("initialized") is True
            for acc in ledger["accounts"].values()
        ):
            baseline_ready = True

        return {
            "obs_by_id": obs_by_id,
            "valid_observations": valid_observations,
            "evidence_pixel_digests": evidence_pixel_digests,
            "max_er_ts_by_scope": max_er_ts_by_scope,
            "refs_by_id": refs_by_id,
            "conflicted_refs": conflicted_refs,
            "held_digests": held_digests,
            "held_folders": held_folders,
            "existing_conf_ids": existing_conf_ids,
            "ledger": ledger,
            "section": section,
            "baseline_load": baseline_load,
            "baseline_epoch": baseline_epoch,
            "baseline_ready": baseline_ready,
            "ledger_seen_after": ledger_seen_after,
            "ledger_seen_pairs": ledger_seen_pairs,
            "ledger_seen_actions": ledger_seen_actions,
            "ledger_seen_action_digests": ledger_seen_action_digests,
        }

    def get_pending_observations(
        self,
        args: Any = None,
        *,
        blocked_reason: str = "",
    ) -> dict[str, Any]:
        try:
            clean = validate_pending_query_args(args)
        except ValueError as exc:
            return {"error": str(exc)}
        limit = clean["limit"]

        with self._lock:
            now = time.monotonic()
            self._prune_preflight(now)
            if not self.root.exists():
                return {
                    "observations": [],
                    "baseline_ready": False,
                    "confirmation_allowed": not bool(blocked_reason),
                    "blocked_reason": blocked_reason,
                    "skipped_without_verified_action": 0,
                }
            try:
                root = self._safe_root()
                st = self._load_readonly_state(root)
            except ValueError as exc:
                return {"error": str(exc)}
            except Exception:
                return {"error": "대기 중인 관측을 조회하지 못했습니다."}

            eal = _action_link_module()
            seen_after = st["ledger_seen_after"] | st["existing_conf_ids"]["after_obs_ids"]
            seen_pairs = st["ledger_seen_pairs"] | st["existing_conf_ids"]["pairs"]
            seen_actions = st["ledger_seen_actions"] | st["existing_conf_ids"]["action_ids"]
            seen_action_digests = st["ledger_seen_action_digests"] | st["existing_conf_ids"]["action_digests"]

            pairs = _collect_candidate_pairs(st["obs_by_id"], baseline_epoch=st["baseline_epoch"])

            verified_refs: list[dict[str, Any]] = []
            for ref in st["refs_by_id"].values():
                if not isinstance(ref, dict):
                    continue
                if any(kp in st["conflicted_refs"] for kp in eal._ref_unique_keys(ref)):
                    continue
                if ref["action_observation_id"] in seen_actions:
                    continue
                if ref["action_frame_digest"] in seen_action_digests:
                    continue
                if _verify_ref_jpeg_and_manifest(
                    root,
                    ref,
                    held_digests=st["held_digests"],
                    held_folders=st["held_folders"],
                    evidence_pixel_digests=st["evidence_pixel_digests"],
                ):
                    verified_refs.append(ref)
            verified_refs.sort(key=lambda r: (r["recording_t"], r["captured_at"]))

            items: list[dict[str, Any]] = []
            skipped_without_action = 0
            new_preflight: dict[tuple[str, str, str], dict[str, Any]] = {}

            for before_obs, after_obs in pairs:
                before_id = before_obs["observation_id"]
                after_id = after_obs["observation_id"]
                if after_id in seen_after or (before_id, after_id) in seen_pairs:
                    continue

                bal_before = before_obs["exalted_count"]
                bal_after = after_obs["exalted_count"]
                delta = bal_after - bal_before
                direction = "gain" if delta > 0 else "spend"
                amount = abs(delta)

                matched_refs = [
                    ref
                    for ref in verified_refs
                    if _action_matches_pair(
                        ref,
                        before_obs,
                        after_obs,
                        st["valid_observations"],
                        direction=direction,
                        baseline_epoch=st["baseline_epoch"],
                    )
                ]
                if not matched_refs:
                    skipped_without_action += 1
                    continue

                for ref in matched_refs:
                    action_id = ref["action_observation_id"]
                    items.append(
                        {
                            "before_observation_id": before_id,
                            "after_observation_id": after_id,
                            "action_observation_id": action_id,
                            "currency_name": "Exalted Orb",
                            "balance_before": bal_before,
                            "balance_after": bal_after,
                            "delta": delta,
                            "direction": direction,
                            "amount": amount,
                            "before_time": before_obs["time"],
                            "occurred_at": after_obs["time"],
                            "action_captured_at": ref["captured_at"],
                            "action_kind": ref["action_kind"],
                            "context": ref["context"],
                            "required_missing_facts": _required_missing_facts(
                                direction,
                                baseline_ready=st["baseline_ready"],
                            ),
                        }
                    )
                    new_preflight[(before_id, after_id, action_id)] = {
                        "presented_at": now,
                        "balance_before": bal_before,
                        "balance_after": bal_after,
                        "session_hash": after_obs["session_hash"],
                        "tab_hash": after_obs["tab_hash"],
                        "after_time": after_obs["time"],
                        "action_frame_digest": ref["action_frame_digest"],
                        "recording_session_hash": ref["recording_session_hash"],
                    }

            if len(items) > limit:
                items = items[-limit:]
                kept_keys = {
                    (it["before_observation_id"], it["after_observation_id"], it["action_observation_id"])
                    for it in items
                }
                new_preflight = {k: v for k, v in new_preflight.items() if k in kept_keys}

            self._preflight.update(new_preflight)

            return {
                "observations": items,
                "baseline_ready": st["baseline_ready"],
                "confirmation_allowed": not bool(blocked_reason),
                "blocked_reason": blocked_reason,
                "skipped_without_verified_action": skipped_without_action,
            }

    def confirm_change(
        self,
        args: Any,
        *,
        blocked_reason: str = "",
    ) -> dict[str, Any]:
        if blocked_reason:
            return {"error": blocked_reason}
        try:
            req = validate_confirm_args(args)
        except ValueError as exc:
            return {"error": str(exc)}

        with self._lock:
            now = time.monotonic()
            self._prune_preflight(now)

            triple = (
                req["before_observation_id"],
                req["after_observation_id"],
                req["action_observation_id"],
            )
            preflight_entry = self._preflight.get(triple)
            if preflight_entry is None:
                return {
                    "error": "먼저 get_pending_exalted_observations로 대기 중인 관측·행동 ID를 조회한 뒤 확정하세요."
                }

            try:
                root = self._safe_root()
                st = self._load_readonly_state(root)
            except ValueError as exc:
                return {"error": str(exc)}
            except Exception:
                return {"error": "학습 데이터를 검증하지 못했습니다."}

            eal = _action_link_module()
            before_id, after_id, action_id = triple
            before_obs = st["obs_by_id"].get(before_id)
            after_obs = st["obs_by_id"].get(after_id)
            if before_obs is None or after_obs is None:
                return {"error": "디스크에서 관측 기록을 찾을 수 없거나 충돌했습니다."}
            if not (
                ec._is_valid_personal_currency_obs(before_obs)
                and ec._is_valid_personal_currency_obs(after_obs)
            ):
                return {"error": "개인 화폐 탭의 교차 검증된 엑잘 관측이 아닙니다."}

            if before_obs["session_hash"] != after_obs["session_hash"]:
                return {"error": "이전·이후 관측의 녹화 세션이 일치하지 않습니다."}
            if before_obs["tab_hash"] != after_obs["tab_hash"]:
                return {"error": "이전·이후 관측의 보관함 탭이 일치하지 않습니다."}
            if (
                before_obs["exalted_count"] != req["balance_before"]
                or after_obs["exalted_count"] != req["balance_after"]
            ):
                return {"error": "요청 잔액이 디스크의 관측 잔액과 일치하지 않습니다."}
            if (
                after_obs["seq"] <= before_obs["seq"]
                or after_obs["recording_t"] < before_obs["recording_t"]
                or after_obs["timestamp"] < before_obs["timestamp"]
            ):
                return {"error": "관측 순서 또는 시간이 올바르지 않습니다."}

            action_ref = st["refs_by_id"].get(action_id)
            if not isinstance(action_ref, dict) or any(
                kp in st["conflicted_refs"] for kp in eal._ref_unique_keys(action_ref)
            ):
                return {"error": "발급된 유효 행동 기록(economy_action_refs.jsonl)이 없습니다."}

            if not _verify_ref_jpeg_and_manifest(
                root,
                action_ref,
                held_digests=st["held_digests"],
                held_folders=st["held_folders"],
                evidence_pixel_digests=st["evidence_pixel_digests"],
            ):
                return {"error": "행동 프레임 JPEG 또는 데이터셋 멤버십 검증에 실패했습니다."}

            if (
                preflight_entry["balance_before"] != before_obs["exalted_count"]
                or preflight_entry["balance_after"] != after_obs["exalted_count"]
                or preflight_entry["session_hash"] != after_obs["session_hash"]
                or preflight_entry["tab_hash"] != after_obs["tab_hash"]
                or preflight_entry["after_time"] != after_obs["time"]
                or preflight_entry["action_frame_digest"] != action_ref["action_frame_digest"]
                or preflight_entry["recording_session_hash"] != action_ref["recording_session_hash"]
            ):
                return {"error": "사전 조회 이후 디스크 데이터가 변경되었습니다. 다시 조회한 뒤 확정하세요."}

            league = req["league"]
            account_id = req["account_id"]
            character_id = req["character_id"]
            scope_key = f"{league.casefold()}::{account_id.casefold()}"

            scope, _is_new_scope = ec._resolve_scope_baseline(
                scope_key=scope_key,
                league=league,
                account_id=account_id,
                section=st["section"],
                ledger=st["ledger"],
                baseline_load=st["baseline_load"],
                max_er_ts_by_scope=st["max_er_ts_by_scope"],
            )
            if scope is None:
                return {"error": "계정·리그 기준선 또는 초기화된 원장이 일치하지 않습니다."}

            if not _action_matches_pair(
                action_ref,
                before_obs,
                after_obs,
                st["valid_observations"],
                direction=req["direction"],
                baseline_epoch=scope["baseline_epoch"],
            ):
                return {"error": "선택한 행동 기록이 관측 세션, 방향 또는 시간 구간과 일치하지 않습니다."}

            before_dt = ec._parse_aware_iso(before_obs["time"])
            after_dt = ec._parse_aware_iso(after_obs["time"])
            ref_dt = ec._parse_aware_iso(action_ref["captured_at"])
            if before_dt is None or after_dt is None or ref_dt is None:
                return {"error": "관측 또는 행동 시각 형식이 올바르지 않습니다."}
            before_epoch = before_dt.timestamp()
            after_epoch = after_dt.timestamp()
            ref_epoch = ref_dt.timestamp()
            if before_epoch < scope["baseline_epoch"]:
                return {"error": "기준선 이전의 관측은 확정할 수 없습니다."}
            if after_epoch < before_epoch or (after_epoch - before_epoch) > ec.MAX_RECORDING_SPAN_SEC:
                return {"error": "관측 시간 간격이 허용 범위를 벗어났습니다."}

            confirmed_at = req.get("confirmed_at") or datetime.now().astimezone().isoformat(timespec="seconds")
            confirmed_dt = ec._parse_aware_iso(confirmed_at)
            if confirmed_dt is None:
                return {"error": "확정 시각 형식이 올바르지 않습니다."}
            confirmed_epoch = confirmed_dt.timestamp()
            if confirmed_epoch < scope["baseline_epoch"]:
                return {"error": "확정 시각이 기준선보다 앞섭니다."}
            if confirmed_epoch < after_epoch or (confirmed_epoch - after_epoch) > ec.MAX_CONFIRMATION_STALENESS_SEC:
                return {"error": "확정 시각이 관측 시각과 맞지 않거나 만료되었습니다."}
            if confirmed_epoch < ref_epoch or (confirmed_epoch - ref_epoch) > ec.MAX_CONFIRMATION_STALENESS_SEC:
                return {"error": "행동 기록 시각이 확정 시각과 맞지 않거나 만료되었습니다."}

            fe_confirmed_at = req["final_evidence"].get("confirmed_at") or confirmed_at
            fe_dt = ec._parse_aware_iso(fe_confirmed_at)
            if fe_dt is None:
                return {"error": "최종 근거 확정 시각이 올바르지 않습니다."}
            fe_epoch = fe_dt.timestamp()
            if fe_epoch < scope["baseline_epoch"] or fe_epoch < before_epoch:
                return {"error": "최종 근거 시각이 기준선 또는 이전 관측보다 앞섭니다."}
            if abs(confirmed_epoch - fe_epoch) > ec.MAX_CONFIRMATION_STALENESS_SEC:
                return {"error": "최종 근거 시각과 확정 시각의 차이가 너무 큽니다."}

            if req["balance_before"] != scope["current_balance"]:
                return {"error": "이전 잔액이 현재 확정 원장 잔액과 일치하지 않습니다."}
            if scope["last_committed_epoch"] is not None and after_epoch < scope["last_committed_epoch"]:
                return {"error": "이미 더 최신 시점이 확정되었습니다."}
            if scope["last_session_hash"] == before_obs["session_hash"]:
                if scope["last_tab_hash"] is not None and before_obs["tab_hash"] != scope["last_tab_hash"]:
                    return {"error": "동일 세션 내 다른 보관함 탭 관측입니다."}
                if scope["last_after_seq"] is not None and before_obs["seq"] < scope["last_after_seq"]:
                    return {"error": "관측 순번이 이미 확정된 순번보다 앞섭니다."}

            existing = st["existing_conf_ids"]
            if after_id in existing["after_obs_ids"] or after_id in scope["seen_after_observation_ids"]:
                return {"error": "이미 확정된 이후 관측 ID입니다."}
            if (before_id, after_id) in existing["pairs"] or [before_id, after_id] in scope["seen_observation_pairs"]:
                return {"error": "이미 확정된 관측 쌍입니다."}
            if action_id in existing["action_ids"] or action_id in st["ledger_seen_actions"]:
                return {"error": "이미 확정된 행동 관측 ID입니다."}
            if (
                action_ref["action_frame_digest"] in existing["action_digests"]
                or action_ref["action_frame_digest"] in st["ledger_seen_action_digests"]
            ):
                return {"error": "이미 확정된 행동 프레임입니다."}

            event_id = req.get("event_id") or f"uc-ev-{uuid.uuid4().hex[:16]}"
            transaction_id = req.get("transaction_id") or f"uc-tx-{uuid.uuid4().hex[:16]}"
            provenance_id = req["source_provenance"]["provenance_id"]
            evidence_id = req["final_evidence"].get("evidence_id") or f"uc-fe-{uuid.uuid4().hex[:16]}"

            if len({event_id, transaction_id, provenance_id, evidence_id}) != 4:
                return {"error": "event_id, transaction_id, provenance_id, evidence_id는 서로 달라야 합니다."}

            account = st["ledger"]["accounts"].get(scope_key)
            if (
                event_id in existing["event_ids"]
                or event_id in scope["seen_event_ids"]
                or (account is not None and event_id in account["seen_event_ids"])
            ):
                return {"error": "중복된 event_id입니다."}
            if (
                transaction_id in existing["tx_ids"]
                or transaction_id in scope["seen_transaction_ids"]
                or (account is not None and transaction_id in account["seen_transaction_ids"])
            ):
                return {"error": "중복된 transaction_id입니다."}
            if (
                provenance_id in existing["prov_ids"]
                or provenance_id in scope["seen_provenance_ids"]
                or (account is not None and provenance_id in account["seen_provenance_ids"])
            ):
                return {"error": "중복된 provenance_id입니다."}
            if evidence_id in existing["ev_ids"] or evidence_id in scope["seen_evidence_ids"]:
                return {"error": "중복된 evidence_id입니다."}

            src_info = ec._validate_source_provenance(
                direction=req["direction"],
                character_id=character_id,
                src=req["source_provenance"],
                scope=scope,
                account=account,
            )
            if src_info is None:
                return {"error": "출처(source_provenance) 검증에 실패했습니다."}

            final_evidence = dict(req["final_evidence"])
            final_evidence.update(
                {
                    "evidence_id": evidence_id,
                    "finalized": True,
                    "user_confirmed": True,
                    "confirmed_at": fe_confirmed_at,
                    "currency_name": req["currency_name"],
                    "amount": req["verified_amount"],
                }
            )
            fe_check_id, _ = ec._validate_final_evidence(
                direction=req["direction"],
                source_kind=src_info["kind"],
                verified_amount=req["verified_amount"],
                event_id=event_id,
                transaction_id=transaction_id,
                provenance_id=provenance_id,
                fe=final_evidence,
                scope=scope,
                baseline_epoch=scope["baseline_epoch"],
                confirmed_epoch=confirmed_epoch,
            )
            if fe_check_id is None:
                return {"error": "최종 근거(final_evidence) 검증에 실패했습니다."}

            record: dict[str, Any] = {
                "schema_version": er.SCHEMA_VERSION,
                "event_id": event_id,
                "transaction_id": transaction_id,
                "league": league,
                "account_id": account_id,
                "character_id": character_id,
                "confirmation_source": "direct_user_confirmation",
                "user_confirmed": True,
                "permission_granted": True,
                "confirmed_at": confirmed_at,
                "evidence_mode": "personal_tab_observations",
                "currency_name": req["currency_name"],
                "direction": req["direction"],
                "balance_before": req["balance_before"],
                "balance_after": req["balance_after"],
                "verified_amount": req["verified_amount"],
                "before_observation_id": before_id,
                "after_observation_id": after_id,
                "confirmed_action": True,
                "action_observation_id": action_ref["action_observation_id"],
                "recording_session_hash": action_ref["recording_session_hash"],
                "action_frame_digest": action_ref["action_frame_digest"],
                "source_provenance": dict(req["source_provenance"]),
                "final_evidence": final_evidence,
            }

            if eal.verified_action_ref(root, record, st["valid_observations"]) is None:
                return {"error": "행동 연결 최종 검증(verified_action_ref)에 실패했습니다."}

            signed_delta = req["verified_amount"] if req["direction"] == "gain" else -req["verified_amount"]
            expected_delta_points = signed_delta * er.EXALTED_POINTS

            with tempfile.TemporaryDirectory(prefix="poe2-econ-stage-") as stage_tmp:
                stage_root = Path(stage_tmp).resolve()
                try:
                    _build_staged_copy(root, stage_root, refs_by_id=st["refs_by_id"])
                    before_stage_session = er.evaluate_evidence(stage_root, current_league=league)
                    before_stage_ui = _read_sidecar_if_exists(stage_root, er.UI_ECONOMY_WEIGHTS_FILENAME)
                    _atomic_append_jsonl(
                        stage_root,
                        _vision_exam_module()._child(stage_root, ec.CONFIRMATIONS_FILENAME),
                        record,
                    )
                    after_stage_session = er.evaluate_evidence(stage_root, current_league=league)
                except Exception:
                    return {"error": "격리 사본 근거 평가에 실패해 저장하지 않았습니다."}

                stage_ok, stage_err, _, _ = _verify_eval_commit(
                    eval_root=stage_root,
                    dataset=action_ref["dataset"],
                    before_session_sidecar=before_stage_session,
                    before_ui_sidecar=before_stage_ui,
                    returned_session_sidecar=after_stage_session,
                    scope_key=scope_key,
                    event_id=event_id,
                    transaction_id=transaction_id,
                    after_obs_id=after_id,
                    action_obs_id=action_id,
                    balance_after=req["balance_after"],
                    expected_delta_points=expected_delta_points,
                    action_frame_digest=action_ref["action_frame_digest"],
                )
                if not stage_ok:
                    return {"error": stage_err}

            conf_target = _vision_exam_module()._child(root, ec.CONFIRMATIONS_FILENAME)
            _atomic_append_jsonl(root, conf_target, record)
            real_session_sidecar = er.evaluate_evidence(root, current_league=league)

            real_ok, real_err, disk_session, disk_ui = _verify_eval_commit(
                eval_root=root,
                dataset=action_ref["dataset"],
                before_session_sidecar=before_stage_session,
                before_ui_sidecar=before_stage_ui,
                returned_session_sidecar=real_session_sidecar,
                scope_key=scope_key,
                event_id=event_id,
                transaction_id=transaction_id,
                after_obs_id=after_id,
                action_obs_id=action_id,
                balance_after=req["balance_after"],
                expected_delta_points=expected_delta_points,
                action_frame_digest=action_ref["action_frame_digest"],
            )
            if not real_ok:
                return {"error": real_err}

            self._preflight.pop(triple, None)

            return {
                "confirmed": True,
                "event_id": event_id,
                "transaction_id": transaction_id,
                "before_observation_id": before_id,
                "after_observation_id": after_id,
                "action_observation_id": action_id,
                "action_kind": action_ref["action_kind"],
                "direction": req["direction"],
                "currency_name": req["currency_name"],
                "balance_before": req["balance_before"],
                "balance_after": req["balance_after"],
                "verified_amount": req["verified_amount"],
                "points_delta": expected_delta_points,
                "total_points": disk_session["total_points"] + disk_ui["total_points"],
                "session_total_points": disk_session["total_points"],
                "ui_total_points": disk_ui["total_points"],
                "sidecar_updated": True,
                "confirmed_at": confirmed_at,
            }


def _active_busy_reason(page: Any) -> str:
    is_playing = bool(callable(getattr(page, "is_playing", None)) and page.is_playing())
    if is_playing:
        return "연습 플레이 진행 중에는 엑잘티드 변동 확정을 수행할 수 없습니다."
    is_training = bool(callable(getattr(page, "is_training", None)) and page.is_training())
    if is_training:
        return "AI 학습 진행 중에는 엑잘티드 변동 확정을 수행할 수 없습니다."
    is_recording = bool(getattr(page, "_recording", False))
    if not is_recording and callable(getattr(page, "is_recording", None)):
        is_recording = bool(page.is_recording())
    if is_recording:
        return "데모 녹화 진행 중에는 엑잘티드 변동 확정을 수행할 수 없습니다."
    if getattr(page, "_job", None) is not None:
        return "시각 AI 작업 진행 중에는 엑잘티드 변동 확정을 수행할 수 없습니다."
    return ""


def handle_economy_confirm_command(owner: Any, page: Any, action: str, args: Any = None) -> dict[str, Any]:
    page_root = Path(getattr(page, "root")).absolute()
    controller = getattr(owner, "_economy_confirm_controller", None)
    if not isinstance(controller, EconomyConfirmController) or controller.root != page_root:
        controller = EconomyConfirmController(page_root)
        owner._economy_confirm_controller = controller

    blocked_reason = _active_busy_reason(page)
    if action == "get_pending_exalted_observations":
        return controller.get_pending_observations(args, blocked_reason=blocked_reason)
    if action == "confirm_exalted_change":
        return controller.confirm_change(args, blocked_reason=blocked_reason)
    return {"error": "지원하지 않는 경제 확정 명령입니다."}
