from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

from play_runtime import exalted_confirmations as ec
from play_runtime import exalted_rewards as er


def _hex64(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _hex32(label: str) -> str:
    return _hex64(label)[:32]


def _hex16(label: str) -> str:
    return _hex64(label)[:16]


def _write_baseline(
    root: Path,
    *,
    reported_count: int = 100,
    recorded_at: str = "2026-12-23T10:00:00+09:00",
    account: str | None = "acct1",
    league: str | None = "Dawn",
) -> Path:
    payload = {
        "version": 1,
        "currency": "exalted",
        "source": "user_reported",
        "reported_count": reported_count,
        "initial_points": 0,
        "status": "pending_reconciliation",
        "recorded_at": recorded_at,
        "account": account,
        "league": league,
    }
    target = root / "exalted_user_baseline.json"
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return target


def _write_jsonl(path: Path, rows: list[dict], *, append: bool = False) -> Path:
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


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
    event: str = "currency_observation",
    stash_kind: str = "personal_stash",
    tab_kind: str = "currency",
    corroborated: bool = True,
    corroboration_frames: int = 2,
    gear_unchanged: bool | None = True,
    insufficiency: list[str] | None = None,
) -> dict:
    obs_id = _hex16(obs_label)
    session_hash = _hex16(session_label)
    tab_hash = _hex16(f"{session_hash}:{tab_label}") if tab_label else None
    masked_pixel_digest = _hex64(f"masked-pixel-{obs_label}")
    if insufficiency is None:
        insufficiency = ["single_tab_only", "unobserved_provenance"]
    return {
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
        "panels": ["inventory", "stash"] if stash_kind != "none" else [],
        "stash_kind": stash_kind,
        "tab_kind": tab_kind,
        "tab_hash": tab_hash,
        "loot_category": "currency" if event == "loot_label_observation" else "none",
        "currency": "exalted" if exalted_count is not None or event == "loot_label_observation" else "none",
        "currency_name": "Exalted Orb" if exalted_count is not None or event == "loot_label_observation" else None,
        "observed_count": exalted_count,
        "exalted_count": exalted_count,
        "observed_delta": None,
        "exalted_delta": None,
        "corroborated": corroborated,
        "observation_corroborated": corroborated,
        "corroboration_frames": corroboration_frames,
        "verified": False,
        "total_inventory_verified": False,
        "scope": "single_tab" if stash_kind != "none" else "ground_label_only",
        "provenance": "unobserved" if stash_kind != "none" else "ground_label_candidate",
        "insufficiency": list(insufficiency),
        "evidence": {
            "source_kind": "manual_recording_readonly",
            "ocr_ambiguous": not corroborated,
            "partial_ocr": True,
        },
        "snapshot": (
            {
                "all_tabs_confirmed": False,
                "single_tab_only": True,
                "observed_tab_kind": tab_kind,
                "observed_tabs_count": 1,
            }
            if stash_kind != "none"
            else None
        ),
        "counts": {"observed_tabs_count": 1} if stash_kind != "none" else {},
        "gear_unchanged": gear_unchanged,
        "frame_hash": masked_pixel_digest[:16],
        "frame_digest": masked_pixel_digest,
        "evidence_crop": None,
        "evidence_crop_hash": None,
        "linked_observation_id": None,
    }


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
    source_kind: str | None = None,
    evidence_kind: str | None = None,
    evidence_mode: str = "personal_tab_observations",
    league: str = "Dawn",
    account_id: str = "acct1",
    character_id: str = "ranger_a",
    currency_name: str = "Exalted Orb",
    source_extra: dict | None = None,
    final_extra: dict | None = None,
    trusted_receipt: dict | None = None,
    action_fields: dict | None = None,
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

    source_provenance = {"provenance_id": provenance_id, "kind": source_kind}
    if source_extra:
        source_provenance.update(source_extra)

    final_evidence = {
        "evidence_id": f"fe-{event_id}",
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

    payload = {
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
    if trusted_receipt is not None:
        payload["trusted_receipt"] = trusted_receipt
    if action_fields:
        payload.update(action_fields)
    if extra:
        payload.update(extra)
    return payload


def _save_mock_action_media(
    root: Path,
    *,
    dataset: str,
    recording_name: str,
    frame_name: str,
    jpeg_bytes: bytes,
    recording_t: float,
    action_kind: str,
) -> tuple[Path, Path, str]:
    folder = root / dataset / recording_name
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_path = frames_dir / frame_name
    frame_path.write_bytes(jpeg_bytes)
    digest = hashlib.sha256(jpeg_bytes).hexdigest()
    manifest_path = folder / "manifest.jsonl"
    row = {
        "frame": f"frames/{frame_name}",
        "t": recording_t,
        "actions": ["mouse_left"],
        "action_kind": action_kind,
        "sha256": digest,
    }
    with manifest_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return frame_path, manifest_path, digest


class _MockActionLinkStore:
    def __init__(self) -> None:
        self.records: dict[str, tuple[Path, Path, dict]] = {}

    def register(
        self,
        *,
        frame_path: Path,
        manifest_path: Path,
        record: dict,
    ) -> None:
        self.records[record["action_observation_id"]] = (frame_path, manifest_path, dict(record))

    def verified_action_ref(self, root: Path, confirmation: dict, observations: dict) -> dict | None:
        if confirmation.get("confirmed_action") is not True:
            return None
        action_id = confirmation.get("action_observation_id")
        if not isinstance(action_id, str) or action_id not in self.records:
            return None
        frame_path, manifest_path, rec = self.records[action_id]
        if confirmation.get("recording_session_hash") != rec["recording_session_hash"]:
            return None
        if confirmation.get("action_frame_digest") != rec["action_frame_digest"]:
            return None
        if not frame_path.is_file() or not manifest_path.is_file():
            return None
        actual_digest = hashlib.sha256(frame_path.read_bytes()).hexdigest()
        if actual_digest != rec["action_frame_digest"]:
            return None
        found_manifest = False
        for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            try:
                entry = json.loads(raw_line)
            except ValueError:
                return None
            if (
                entry.get("frame") == f"frames/{frame_path.name}"
                and entry.get("sha256") == actual_digest
                and entry.get("action_kind") == rec["action_kind"]
                and float(entry.get("t")) == float(rec["recording_t"])
            ):
                found_manifest = True
                break
        if not found_manifest:
            return None
        obs_id = rec.get("observation_id")
        if obs_id is not None and obs_id not in observations:
            return None
        return dict(rec)


def _patch_action_link(resolver):
    fake_mod = types.ModuleType("play_runtime.economy_action_link")
    fake_mod.verified_action_ref = resolver
    return patch.dict(sys.modules, {"play_runtime.economy_action_link": fake_mod})


def test_sessions_action_linkage_credits_plus_1000_and_minus_1000_without_pixel_hash_or_ui_file(tmp_path):
    _write_baseline(tmp_path, reported_count=100, recorded_at="2026-12-23T10:00:00+09:00")
    obs1 = _obs_record(
        "s-obs-100",
        seq=2,
        recording_t=2.0,
        timestamp=1798000000.0,
        iso_time="2026-12-23T10:05:00+09:00",
        exalted_count=100,
    )
    obs_loot = _obs_record(
        "s-obs-loot",
        seq=3,
        recording_t=5.0,
        timestamp=1798000003.0,
        iso_time="2026-12-23T10:05:03+09:00",
        exalted_count=None,
        event="loot_label_observation",
        stash_kind="none",
        tab_kind="none",
        corroborated=False,
        corroboration_frames=0,
        gear_unchanged=None,
        insufficiency=["ground_label_only", "pickup_unconfirmed"],
    )
    obs2 = _obs_record(
        "s-obs-101",
        seq=4,
        recording_t=8.0,
        timestamp=1798000006.0,
        iso_time="2026-12-23T10:05:06+09:00",
        exalted_count=101,
    )
    obs3 = _obs_record(
        "s-obs-100-after",
        seq=6,
        recording_t=14.0,
        timestamp=1798000012.0,
        iso_time="2026-12-23T10:05:12+09:00",
        exalted_count=100,
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs1, obs_loot, obs2, obs3])

    gain_jpg, gain_manifest, gain_digest = _save_mock_action_media(
        tmp_path,
        dataset="sessions",
        recording_name="sess_1",
        frame_name="frame_00000005.jpg",
        jpeg_bytes=b"\xff\xd8\xff\xe0real-session-loot-jpeg",
        recording_t=5.0,
        action_kind="loot_click",
    )
    spend_jpg, spend_manifest, spend_digest = _save_mock_action_media(
        tmp_path,
        dataset="sessions",
        recording_name="sess_1",
        frame_name="frame_00000012.jpg",
        jpeg_bytes=b"\xff\xd8\xff\xe0real-session-spend-jpeg",
        recording_t=12.0,
        action_kind="panel_click",
    )

    store = _MockActionLinkStore()
    act_gain_id = _hex32("act-session-gain-1")
    act_spend_id = _hex32("act-session-spend-1")
    store.register(
        frame_path=gain_jpg,
        manifest_path=gain_manifest,
        record={
            "version": 1,
            "action_observation_id": act_gain_id,
            "recording_session_hash": obs1["session_hash"],
            "action_frame_digest": gain_digest,
            "dataset": "sessions",
            "action_kind": "loot_click",
            "recording_t": 5.0,
            "captured_at": "2026-12-23T10:05:03+09:00",
            "observation_id": obs_loot["observation_id"],
        },
    )
    store.register(
        frame_path=spend_jpg,
        manifest_path=spend_manifest,
        record={
            "version": 1,
            "action_observation_id": act_spend_id,
            "recording_session_hash": obs2["session_hash"],
            "action_frame_digest": spend_digest,
            "dataset": "sessions",
            "action_kind": "panel_click",
            "recording_t": 12.0,
            "captured_at": "2026-12-23T10:05:10+09:00",
            "observation_id": obs3["observation_id"],
        },
    )

    conf_gain = _confirmation(
        event_id="ev-s-gain",
        transaction_id="tx-s-gain",
        provenance_id="prov-s-gain",
        direction="gain",
        balance_before=100,
        balance_after=101,
        verified_amount=1,
        confirmed_at="2026-12-23T10:05:30+09:00",
        before_obs_id=obs1["observation_id"],
        after_obs_id=obs2["observation_id"],
        source_kind="monster_drop",
        action_fields={
            "confirmed_action": True,
            "action_observation_id": act_gain_id,
            "recording_session_hash": obs1["session_hash"],
            "action_frame_digest": gain_digest,
        },
    )
    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, [conf_gain])

    with _patch_action_link(store.verified_action_ref):
        after_gain = er.evaluate_evidence(tmp_path)

    assert after_gain == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {gain_digest: 1000},
        "total_points": 1000,
    }
    assert obs2["frame_digest"] not in after_gain["points_by_digest"]
    assert not (tmp_path / er.UI_ECONOMY_WEIGHTS_FILENAME).exists()

    conf_spend = _confirmation(
        event_id="ev-s-spend",
        transaction_id="tx-s-spend",
        provenance_id="prov-s-spend",
        direction="spend",
        balance_before=101,
        balance_after=100,
        verified_amount=1,
        confirmed_at="2026-12-23T12:05:30+09:00",
        before_obs_id=obs2["observation_id"],
        after_obs_id=obs3["observation_id"],
        source_kind="crafting",
        action_fields={
            "confirmed_action": True,
            "action_observation_id": act_spend_id,
            "recording_session_hash": obs2["session_hash"],
            "action_frame_digest": spend_digest,
        },
    )
    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, [conf_spend], append=True)

    with _patch_action_link(store.verified_action_ref):
        after_spend = er.evaluate_evidence(tmp_path)
        rerun = er.evaluate_evidence(tmp_path)

    assert after_spend == rerun == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {
            gain_digest: 1000,
            spend_digest: -1000,
        },
        "total_points": 0,
    }
    assert not (tmp_path / er.UI_ECONOMY_WEIGHTS_FILENAME).exists()


def test_ui_credits_written_separately_and_never_leak_into_combat(tmp_path):
    _write_baseline(tmp_path, reported_count=50, recorded_at="2026-12-23T10:00:00+09:00")
    obs50 = _obs_record(
        "ui-obs-50",
        seq=2,
        recording_t=2.0,
        timestamp=1798000000.0,
        iso_time="2026-12-23T10:05:00+09:00",
        exalted_count=50,
    )
    obs49 = _obs_record(
        "ui-obs-49",
        seq=4,
        recording_t=6.0,
        timestamp=1798000004.0,
        iso_time="2026-12-23T10:05:04+09:00",
        exalted_count=49,
    )
    obs51 = _obs_record(
        "ui-obs-51",
        seq=6,
        recording_t=10.0,
        timestamp=1798000008.0,
        iso_time="2026-12-23T10:05:08+09:00",
        exalted_count=51,
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs50, obs49, obs51])

    ui_spend_jpg, ui_spend_manifest, ui_spend_digest = _save_mock_action_media(
        tmp_path,
        dataset="ui_recordings",
        recording_name="ui_rec_1",
        frame_name="frame_00000004.jpg",
        jpeg_bytes=b"\xff\xd8\xff\xe0real-ui-panel-spend-jpeg",
        recording_t=4.0,
        action_kind="panel_click",
    )
    ui_gain_jpg, ui_gain_manifest, ui_gain_digest = _save_mock_action_media(
        tmp_path,
        dataset="ui_recordings",
        recording_name="ui_rec_1",
        frame_name="frame_00000009.jpg",
        jpeg_bytes=b"\xff\xd8\xff\xe0real-ui-loot-gain-jpeg",
        recording_t=9.0,
        action_kind="loot_click",
    )

    store = _MockActionLinkStore()
    act_ui_spend = _hex32("act-ui-spend-1")
    act_ui_gain = _hex32("act-ui-gain-1")
    store.register(
        frame_path=ui_spend_jpg,
        manifest_path=ui_spend_manifest,
        record={
            "version": 1,
            "action_observation_id": act_ui_spend,
            "recording_session_hash": obs50["session_hash"],
            "action_frame_digest": ui_spend_digest,
            "dataset": "ui_recordings",
            "action_kind": "panel_click",
            "recording_t": 4.0,
            "captured_at": "2026-12-23T10:05:02+09:00",
            "observation_id": obs49["observation_id"],
        },
    )
    store.register(
        frame_path=ui_gain_jpg,
        manifest_path=ui_gain_manifest,
        record={
            "version": 1,
            "action_observation_id": act_ui_gain,
            "recording_session_hash": obs49["session_hash"],
            "action_frame_digest": ui_gain_digest,
            "dataset": "ui_recordings",
            "action_kind": "loot_click",
            "recording_t": 9.0,
            "captured_at": "2026-12-23T10:05:07+09:00",
            "observation_id": obs51["observation_id"],
        },
    )

    confs = [
        _confirmation(
            event_id="ev-ui-spend",
            transaction_id="tx-ui-spend",
            provenance_id="prov-ui-spend",
            direction="spend",
            balance_before=50,
            balance_after=49,
            verified_amount=1,
            confirmed_at="2026-12-23T10:05:30+09:00",
            before_obs_id=obs50["observation_id"],
            after_obs_id=obs49["observation_id"],
            source_kind="crafting",
            action_fields={
                "confirmed_action": True,
                "action_observation_id": act_ui_spend,
                "recording_session_hash": obs50["session_hash"],
                "action_frame_digest": ui_spend_digest,
            },
        ),
        _confirmation(
            event_id="ev-ui-gain",
            transaction_id="tx-ui-gain",
            provenance_id="prov-ui-gain",
            direction="gain",
            balance_before=49,
            balance_after=51,
            verified_amount=2,
            confirmed_at="2026-12-23T10:05:40+09:00",
            before_obs_id=obs49["observation_id"],
            after_obs_id=obs51["observation_id"],
            source_kind="monster_drop",
            action_fields={
                "confirmed_action": True,
                "action_observation_id": act_ui_gain,
                "recording_session_hash": obs49["session_hash"],
                "action_frame_digest": ui_gain_digest,
            },
        ),
    ]
    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, confs)

    with _patch_action_link(store.verified_action_ref):
        combat_sidecar = er.evaluate_evidence(tmp_path)

    assert combat_sidecar == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
    assert json.loads((tmp_path / er.ECONOMY_WEIGHTS_FILENAME).read_text(encoding="utf-8")) == combat_sidecar

    ui_path = tmp_path / er.UI_ECONOMY_WEIGHTS_FILENAME
    assert ui_path.is_file()
    ui_sidecar = json.loads(ui_path.read_text(encoding="utf-8"))
    assert ui_sidecar == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {
            ui_spend_digest: -1000,
            ui_gain_digest: 2000,
        },
        "total_points": 1000,
    }


def test_manual_ledger_only_confirmation_without_action_ref_preserves_ledger_with_zero_training_credit(tmp_path):
    _write_baseline(tmp_path, reported_count=20, recorded_at="2026-12-23T10:00:00+09:00")
    obs20 = _obs_record(
        "m-obs-20",
        seq=2,
        recording_t=2.0,
        timestamp=1798000000.0,
        iso_time="2026-12-23T10:05:00+09:00",
        exalted_count=20,
    )
    obs21 = _obs_record(
        "m-obs-21",
        seq=4,
        recording_t=6.0,
        timestamp=1798000004.0,
        iso_time="2026-12-23T10:05:04+09:00",
        exalted_count=21,
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs20, obs21])

    manual_obs_conf = _confirmation(
        event_id="ev-manual-obs",
        transaction_id="tx-manual-obs",
        provenance_id="prov-manual-obs",
        direction="gain",
        balance_before=20,
        balance_after=21,
        verified_amount=1,
        confirmed_at="2026-12-23T10:06:00+09:00",
        before_obs_id=obs20["observation_id"],
        after_obs_id=obs21["observation_id"],
        extra={"frame_digest": obs21["frame_digest"]},
    )
    manual_rcpt_conf = _confirmation(
        event_id="ev-manual-rcpt",
        transaction_id="tx-manual-rcpt",
        provenance_id="prov-manual-rcpt",
        direction="spend",
        balance_before=21,
        balance_after=20,
        verified_amount=1,
        confirmed_at="2026-12-23T10:07:00+09:00",
        before_obs_id=None,
        after_obs_id=None,
        evidence_mode="trusted_user_receipt",
        trusted_receipt={
            "receipt_id": "rcpt-manual-1",
            "user_confirmed": True,
            "full_details_confirmed": True,
            "receipt_source": "direct_user_receipt",
            "tab_scope": "personal_currency_tab",
            "tab_id": "main-currency-tab",
            "currency_name": "Exalted Orb",
            "direction": "spend",
            "balance_before": 21,
            "balance_after": 20,
            "verified_amount": 1,
            "transaction_summary": "manual ledger-only slam 1 exalted",
            "confirmed_at": "2026-12-23T10:07:00+09:00",
        },
    )
    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, [manual_obs_conf, manual_rcpt_conf])

    result = er.evaluate_evidence(tmp_path)
    assert result == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
    assert not (tmp_path / er.UI_ECONOMY_WEIGHTS_FILENAME).exists()
    ledger = json.loads((tmp_path / er.LEDGER_FILENAME).read_text(encoding="utf-8"))
    scope = ledger[ec.LEDGER_SECTION_KEY]["scopes"]["dawn::acct1"]
    assert scope["current_balance"] == 20
    assert scope["net_points"] == 0
    assert "tx-manual-obs" in scope["seen_transaction_ids"]
    assert "tx-manual-rcpt" in scope["seen_transaction_ids"]


def test_forged_ambiguous_unconfirmed_pixel_spoof_and_bad_time_refs_are_deferred(tmp_path):
    _write_baseline(tmp_path, reported_count=30, recorded_at="2026-12-23T10:00:00+09:00")
    obs30 = _obs_record(
        "f-obs-30",
        seq=2,
        recording_t=2.0,
        timestamp=1798000000.0,
        iso_time="2026-12-23T10:05:00+09:00",
        exalted_count=30,
    )
    obs31 = _obs_record(
        "f-obs-31",
        seq=4,
        recording_t=8.0,
        timestamp=1798000006.0,
        iso_time="2026-12-23T10:05:06+09:00",
        exalted_count=31,
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs30, obs31])

    jpg_path, manifest_path, real_digest = _save_mock_action_media(
        tmp_path,
        dataset="sessions",
        recording_name="sess_forged",
        frame_name="frame_00000005.jpg",
        jpeg_bytes=b"\xff\xd8\xff\xe0legit-session-frame",
        recording_t=5.0,
        action_kind="loot_click",
    )
    act_valid = _hex32("act-valid-ref")
    act_pixel_spoof = _hex32("act-pixel-spoof")
    act_bad_dataset = _hex32("act-bad-dataset")
    act_pre_baseline = _hex32("act-pre-baseline")
    act_future_t = _hex32("act-future-t")
    act_other_session = _hex32("act-other-session")

    def custom_resolver(root: Path, confirmation: dict, observations: dict) -> dict | None:
        aid = confirmation.get("action_observation_id")
        if aid == act_valid:
            return {
                "version": 1,
                "action_observation_id": act_valid,
                "recording_session_hash": obs30["session_hash"],
                "action_frame_digest": real_digest,
                "dataset": "sessions",
                "action_kind": "loot_click",
                "recording_t": 5.0,
                "captured_at": "2026-12-23T10:05:03+09:00",
                "observation_id": obs31["observation_id"],
            }
        if aid == act_pixel_spoof:
            return {
                "version": 1,
                "action_observation_id": act_pixel_spoof,
                "recording_session_hash": obs30["session_hash"],
                "action_frame_digest": obs31["frame_digest"],
                "dataset": "sessions",
                "action_kind": "loot_click",
                "recording_t": 5.0,
                "captured_at": "2026-12-23T10:05:03+09:00",
                "observation_id": obs31["observation_id"],
            }
        if aid == act_bad_dataset:
            return {
                "version": 1,
                "action_observation_id": act_bad_dataset,
                "recording_session_hash": obs30["session_hash"],
                "action_frame_digest": real_digest,
                "dataset": "unknown_dataset",
                "action_kind": "loot_click",
                "recording_t": 5.0,
                "captured_at": "2026-12-23T10:05:03+09:00",
                "observation_id": obs31["observation_id"],
            }
        if aid == act_pre_baseline:
            return {
                "version": 1,
                "action_observation_id": act_pre_baseline,
                "recording_session_hash": obs30["session_hash"],
                "action_frame_digest": real_digest,
                "dataset": "sessions",
                "action_kind": "loot_click",
                "recording_t": 5.0,
                "captured_at": "2026-12-23T09:50:00+09:00",
                "observation_id": obs31["observation_id"],
            }
        if aid == act_future_t:
            return {
                "version": 1,
                "action_observation_id": act_future_t,
                "recording_session_hash": obs30["session_hash"],
                "action_frame_digest": real_digest,
                "dataset": "sessions",
                "action_kind": "loot_click",
                "recording_t": 20.0,
                "captured_at": "2026-12-23T10:05:03+09:00",
                "observation_id": obs31["observation_id"],
            }
        if aid == act_other_session:
            return {
                "version": 1,
                "action_observation_id": act_other_session,
                "recording_session_hash": _hex16("other-session"),
                "action_frame_digest": real_digest,
                "dataset": "sessions",
                "action_kind": "loot_click",
                "recording_t": 5.0,
                "captured_at": "2026-12-23T10:05:03+09:00",
                "observation_id": None,
            }
        return None

    bad_confs = [
        _confirmation(
            event_id="bad-no-confirm-flag",
            transaction_id="tx-b1",
            provenance_id="p-b1",
            direction="gain",
            balance_before=30,
            balance_after=31,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs30["observation_id"],
            after_obs_id=obs31["observation_id"],
            action_fields={
                "confirmed_action": False,
                "action_observation_id": act_valid,
                "recording_session_hash": obs30["session_hash"],
                "action_frame_digest": real_digest,
            },
        ),
        _confirmation(
            event_id="bad-forged-ref",
            transaction_id="tx-b2",
            provenance_id="p-b2",
            direction="gain",
            balance_before=30,
            balance_after=31,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs30["observation_id"],
            after_obs_id=obs31["observation_id"],
            action_fields={
                "confirmed_action": True,
                "action_observation_id": _hex32("unknown-forged-id"),
                "recording_session_hash": obs30["session_hash"],
                "action_frame_digest": real_digest,
            },
        ),
        _confirmation(
            event_id="bad-pixel-spoof",
            transaction_id="tx-b3",
            provenance_id="p-b3",
            direction="gain",
            balance_before=30,
            balance_after=31,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs30["observation_id"],
            after_obs_id=obs31["observation_id"],
            action_fields={
                "confirmed_action": True,
                "action_observation_id": act_pixel_spoof,
                "recording_session_hash": obs30["session_hash"],
                "action_frame_digest": obs31["frame_digest"],
            },
        ),
        _confirmation(
            event_id="bad-dataset",
            transaction_id="tx-b4",
            provenance_id="p-b4",
            direction="gain",
            balance_before=30,
            balance_after=31,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs30["observation_id"],
            after_obs_id=obs31["observation_id"],
            action_fields={
                "confirmed_action": True,
                "action_observation_id": act_bad_dataset,
                "recording_session_hash": obs30["session_hash"],
                "action_frame_digest": real_digest,
            },
        ),
        _confirmation(
            event_id="bad-pre-baseline",
            transaction_id="tx-b5",
            provenance_id="p-b5",
            direction="gain",
            balance_before=30,
            balance_after=31,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs30["observation_id"],
            after_obs_id=obs31["observation_id"],
            action_fields={
                "confirmed_action": True,
                "action_observation_id": act_pre_baseline,
                "recording_session_hash": obs30["session_hash"],
                "action_frame_digest": real_digest,
            },
        ),
        _confirmation(
            event_id="bad-future-t",
            transaction_id="tx-b6",
            provenance_id="p-b6",
            direction="gain",
            balance_before=30,
            balance_after=31,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs30["observation_id"],
            after_obs_id=obs31["observation_id"],
            action_fields={
                "confirmed_action": True,
                "action_observation_id": act_future_t,
                "recording_session_hash": obs30["session_hash"],
                "action_frame_digest": real_digest,
            },
        ),
        _confirmation(
            event_id="bad-other-session",
            transaction_id="tx-b7",
            provenance_id="p-b7",
            direction="gain",
            balance_before=30,
            balance_after=31,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs30["observation_id"],
            after_obs_id=obs31["observation_id"],
            action_fields={
                "confirmed_action": True,
                "action_observation_id": act_other_session,
                "recording_session_hash": _hex16("other-session"),
                "action_frame_digest": real_digest,
            },
        ),
        _confirmation(
            event_id="bad-wrong-digest-claim",
            transaction_id="tx-b8",
            provenance_id="p-b8",
            direction="gain",
            balance_before=30,
            balance_after=31,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs30["observation_id"],
            after_obs_id=obs31["observation_id"],
            action_fields={
                "confirmed_action": True,
                "action_observation_id": act_valid,
                "recording_session_hash": obs30["session_hash"],
                "action_frame_digest": _hex64("different-digest"),
            },
        ),
    ]
    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, bad_confs)

    with _patch_action_link(custom_resolver):
        res = er.evaluate_evidence(tmp_path)

    assert res == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
    assert not (tmp_path / er.UI_ECONOMY_WEIGHTS_FILENAME).exists()
    ledger = json.loads((tmp_path / er.LEDGER_FILENAME).read_text(encoding="utf-8"))
    assert ec.LEDGER_SECTION_KEY not in ledger or not ledger[ec.LEDGER_SECTION_KEY]["scopes"]
    assert jpg_path.is_file() and manifest_path.is_file()


def test_changed_media_or_manifest_after_commit_disallows_credit_on_revalidation(tmp_path):
    _write_baseline(tmp_path, reported_count=10, recorded_at="2026-12-23T10:00:00+09:00")
    obs10 = _obs_record(
        "cm-obs-10",
        seq=2,
        recording_t=2.0,
        timestamp=1798000000.0,
        iso_time="2026-12-23T10:05:00+09:00",
        exalted_count=10,
    )
    obs11 = _obs_record(
        "cm-obs-11",
        seq=4,
        recording_t=6.0,
        timestamp=1798000004.0,
        iso_time="2026-12-23T10:05:04+09:00",
        exalted_count=11,
    )
    obs10_b = _obs_record(
        "cm-obs-10b",
        seq=6,
        recording_t=10.0,
        timestamp=1798000008.0,
        iso_time="2026-12-23T10:05:08+09:00",
        exalted_count=10,
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs10, obs11, obs10_b])

    sess_jpg, sess_manifest, sess_digest = _save_mock_action_media(
        tmp_path,
        dataset="sessions",
        recording_name="sess_cm",
        frame_name="frame_00000004.jpg",
        jpeg_bytes=b"\xff\xd8\xff\xe0original-session-jpg",
        recording_t=4.0,
        action_kind="loot_click",
    )
    ui_jpg, ui_manifest, ui_digest = _save_mock_action_media(
        tmp_path,
        dataset="ui_recordings",
        recording_name="ui_cm",
        frame_name="frame_00000008.jpg",
        jpeg_bytes=b"\xff\xd8\xff\xe0original-ui-jpg",
        recording_t=8.0,
        action_kind="panel_click",
    )

    store = _MockActionLinkStore()
    act_s = _hex32("act-cm-sess")
    act_u = _hex32("act-cm-ui")
    store.register(
        frame_path=sess_jpg,
        manifest_path=sess_manifest,
        record={
            "version": 1,
            "action_observation_id": act_s,
            "recording_session_hash": obs10["session_hash"],
            "action_frame_digest": sess_digest,
            "dataset": "sessions",
            "action_kind": "loot_click",
            "recording_t": 4.0,
            "captured_at": "2026-12-23T10:05:02+09:00",
            "observation_id": obs11["observation_id"],
        },
    )
    store.register(
        frame_path=ui_jpg,
        manifest_path=ui_manifest,
        record={
            "version": 1,
            "action_observation_id": act_u,
            "recording_session_hash": obs11["session_hash"],
            "action_frame_digest": ui_digest,
            "dataset": "ui_recordings",
            "action_kind": "panel_click",
            "recording_t": 8.0,
            "captured_at": "2026-12-23T10:05:06+09:00",
            "observation_id": obs10_b["observation_id"],
        },
    )

    confs = [
        _confirmation(
            event_id="ev-cm-s",
            transaction_id="tx-cm-s",
            provenance_id="prov-cm-s",
            direction="gain",
            balance_before=10,
            balance_after=11,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=obs10["observation_id"],
            after_obs_id=obs11["observation_id"],
            action_fields={
                "confirmed_action": True,
                "action_observation_id": act_s,
                "recording_session_hash": obs10["session_hash"],
                "action_frame_digest": sess_digest,
            },
        ),
        _confirmation(
            event_id="ev-cm-u",
            transaction_id="tx-cm-u",
            provenance_id="prov-cm-u",
            direction="spend",
            balance_before=11,
            balance_after=10,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:30+09:00",
            before_obs_id=obs11["observation_id"],
            after_obs_id=obs10_b["observation_id"],
            action_fields={
                "confirmed_action": True,
                "action_observation_id": act_u,
                "recording_session_hash": obs11["session_hash"],
                "action_frame_digest": ui_digest,
            },
        ),
    ]
    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, confs)

    with _patch_action_link(store.verified_action_ref):
        first_combat = er.evaluate_evidence(tmp_path)
    first_ui = json.loads((tmp_path / er.UI_ECONOMY_WEIGHTS_FILENAME).read_text(encoding="utf-8"))
    assert first_combat["points_by_digest"] == {sess_digest: 1000}
    assert first_ui["points_by_digest"] == {ui_digest: -1000}

    sess_jpg.write_bytes(b"\xff\xd8\xff\xe0tampered-session-jpg")
    ui_manifest.write_text('{"frame": "frames/other.jpg", "t": 99.0}\n', encoding="utf-8")

    with _patch_action_link(store.verified_action_ref):
        second_combat = er.evaluate_evidence(tmp_path)
    second_ui = json.loads((tmp_path / er.UI_ECONOMY_WEIGHTS_FILENAME).read_text(encoding="utf-8"))
    assert second_combat == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
    assert second_ui == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }


def test_duplicates_ref_reuse_delayed_ready_and_identical_item_different_lot(tmp_path):
    _write_baseline(tmp_path, reported_count=40, recorded_at="2026-12-23T10:00:00+09:00")
    obs40 = _obs_record(
        "d-obs-40",
        seq=2,
        recording_t=2.0,
        timestamp=1798000000.0,
        iso_time="2026-12-23T10:05:00+09:00",
        exalted_count=40,
    )
    obs39 = _obs_record(
        "d-obs-39",
        seq=4,
        recording_t=6.0,
        timestamp=1798000004.0,
        iso_time="2026-12-23T10:05:04+09:00",
        exalted_count=39,
    )
    obs40_b = _obs_record(
        "d-obs-40b",
        seq=6,
        recording_t=10.0,
        timestamp=1798000008.0,
        iso_time="2026-12-23T10:05:08+09:00",
        exalted_count=40,
    )
    obs41 = _obs_record(
        "d-obs-41",
        seq=8,
        recording_t=14.0,
        timestamp=1798000012.0,
        iso_time="2026-12-23T10:05:12+09:00",
        exalted_count=41,
    )
    obs42 = _obs_record(
        "d-obs-42",
        seq=10,
        recording_t=18.0,
        timestamp=1798000016.0,
        iso_time="2026-12-23T10:05:16+09:00",
        exalted_count=42,
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs40, obs39, obs40_b, obs41, obs42])

    j_buy, m_buy, d_buy = _save_mock_action_media(
        tmp_path,
        dataset="sessions",
        recording_name="sess_dup",
        frame_name="frame_00000004.jpg",
        jpeg_bytes=b"\xff\xd8\xff\xe0buy-hh",
        recording_t=4.0,
        action_kind="panel_click",
    )
    j_lot1, m_lot1, d_lot1 = _save_mock_action_media(
        tmp_path,
        dataset="sessions",
        recording_name="sess_dup",
        frame_name="frame_00000008.jpg",
        jpeg_bytes=b"\xff\xd8\xff\xe0sell-earned-hh-1",
        recording_t=8.0,
        action_kind="panel_click",
    )
    j_lot2, m_lot2, d_lot2 = _save_mock_action_media(
        tmp_path,
        dataset="sessions",
        recording_name="sess_dup",
        frame_name="frame_00000012.jpg",
        jpeg_bytes=b"\xff\xd8\xff\xe0sell-earned-hh-2",
        recording_t=12.0,
        action_kind="panel_click",
    )
    j_extra, m_extra, d_extra = _save_mock_action_media(
        tmp_path,
        dataset="sessions",
        recording_name="sess_dup",
        frame_name="frame_00000016.jpg",
        jpeg_bytes=b"\xff\xd8\xff\xe0extra-attempt",
        recording_t=16.0,
        action_kind="panel_click",
    )

    store = _MockActionLinkStore()
    act_buy = _hex32("act-dup-buy")
    act_lot1 = _hex32("act-dup-lot1")
    act_lot2 = _hex32("act-dup-lot2")
    act_extra = _hex32("act-dup-extra")

    store.register(
        frame_path=j_buy,
        manifest_path=m_buy,
        record={
            "version": 1,
            "action_observation_id": act_buy,
            "recording_session_hash": obs40["session_hash"],
            "action_frame_digest": d_buy,
            "dataset": "sessions",
            "action_kind": "panel_click",
            "recording_t": 4.0,
            "captured_at": "2026-12-23T10:05:02+09:00",
            "observation_id": obs39["observation_id"],
        },
    )
    store.register(
        frame_path=j_lot1,
        manifest_path=m_lot1,
        record={
            "version": 1,
            "action_observation_id": act_lot1,
            "recording_session_hash": obs39["session_hash"],
            "action_frame_digest": d_lot1,
            "dataset": "sessions",
            "action_kind": "panel_click",
            "recording_t": 8.0,
            "captured_at": "2026-12-23T10:05:06+09:00",
            "observation_id": obs40_b["observation_id"],
        },
    )
    store.register(
        frame_path=j_extra,
        manifest_path=m_extra,
        record={
            "version": 1,
            "action_observation_id": act_extra,
            "recording_session_hash": obs41["session_hash"],
            "action_frame_digest": d_extra,
            "dataset": "sessions",
            "action_kind": "panel_click",
            "recording_t": 16.0,
            "captured_at": "2026-12-23T10:05:14+09:00",
            "observation_id": obs42["observation_id"],
        },
    )

    conf_buy = _confirmation(
        event_id="ev-buy-hh",
        transaction_id="tx-buy-hh",
        provenance_id="prov-buy-hh",
        direction="spend",
        balance_before=40,
        balance_after=39,
        verified_amount=1,
        confirmed_at="2026-12-23T10:05:30+09:00",
        before_obs_id=obs40["observation_id"],
        after_obs_id=obs39["observation_id"],
        source_kind="trade_purchase",
        evidence_kind="finalized_purchase_receipt",
        source_extra={
            "purchased_lot": {
                "provenance_id": "lot-bought-hh",
                "item_name": "Headhunter",
                "item_category": "unique",
                "quantity": 1,
            }
        },
        action_fields={
            "confirmed_action": True,
            "action_observation_id": act_buy,
            "recording_session_hash": obs40["session_hash"],
            "action_frame_digest": d_buy,
        },
    )
    conf_resale_bought = _confirmation(
        event_id="ev-resale-hh",
        transaction_id="tx-resale-hh",
        provenance_id="prov-resale-hh",
        direction="gain",
        balance_before=39,
        balance_after=40,
        verified_amount=1,
        confirmed_at="2026-12-23T10:05:35+09:00",
        before_obs_id=obs39["observation_id"],
        after_obs_id=obs40_b["observation_id"],
        source_kind="finalized_sale",
        source_extra={
            "source_lot_provenance_id": "lot-bought-hh",
            "source_lot_acquisition": "monster_drop",
            "item_name": "Headhunter",
            "item_category": "unique",
        },
        action_fields={
            "confirmed_action": True,
            "action_observation_id": act_lot1,
            "recording_session_hash": obs39["session_hash"],
            "action_frame_digest": d_lot1,
        },
    )
    conf_sell_lot1 = _confirmation(
        event_id="ev-sell-lot1",
        transaction_id="tx-sell-lot1",
        provenance_id="prov-sell-lot1",
        direction="gain",
        balance_before=39,
        balance_after=40,
        verified_amount=1,
        confirmed_at="2026-12-23T10:05:40+09:00",
        before_obs_id=obs39["observation_id"],
        after_obs_id=obs40_b["observation_id"],
        source_kind="finalized_sale",
        source_extra={
            "source_lot_provenance_id": "lot-earned-hh-1",
            "source_lot_acquisition": "monster_drop",
            "item_name": "Headhunter",
            "item_category": "unique",
        },
        action_fields={
            "confirmed_action": True,
            "action_observation_id": act_lot1,
            "recording_session_hash": obs39["session_hash"],
            "action_frame_digest": d_lot1,
        },
    )
    conf_sell_lot2_delayed = _confirmation(
        event_id="ev-sell-lot2",
        transaction_id="tx-sell-lot2",
        provenance_id="prov-sell-lot2",
        direction="gain",
        balance_before=40,
        balance_after=41,
        verified_amount=1,
        confirmed_at="2026-12-23T10:06:00+09:00",
        before_obs_id=obs40_b["observation_id"],
        after_obs_id=obs41["observation_id"],
        source_kind="finalized_sale",
        source_extra={
            "source_lot_provenance_id": "lot-earned-hh-2",
            "source_lot_acquisition": "monster_drop",
            "item_name": "Headhunter",
            "item_category": "unique",
        },
        action_fields={
            "confirmed_action": True,
            "action_observation_id": act_lot2,
            "recording_session_hash": obs40_b["session_hash"],
            "action_frame_digest": d_lot2,
        },
    )

    _write_jsonl(
        tmp_path / ec.CONFIRMATIONS_FILENAME,
        [conf_buy, conf_buy, conf_resale_bought, conf_sell_lot1, conf_sell_lot2_delayed],
    )

    with _patch_action_link(store.verified_action_ref):
        step1 = er.evaluate_evidence(tmp_path)

    assert step1 == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d_buy: -1000},
        "total_points": -1000,
    }

    _write_jsonl(
        tmp_path / ec.CONFIRMATIONS_FILENAME,
        [conf_buy, conf_sell_lot1, conf_sell_lot2_delayed],
    )
    with _patch_action_link(store.verified_action_ref):
        step2 = er.evaluate_evidence(tmp_path)

    assert step2 == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d_buy: -1000, d_lot1: 1000},
        "total_points": 0,
    }

    store.register(
        frame_path=j_lot2,
        manifest_path=m_lot2,
        record={
            "version": 1,
            "action_observation_id": act_lot2,
            "recording_session_hash": obs40_b["session_hash"],
            "action_frame_digest": d_lot2,
            "dataset": "sessions",
            "action_kind": "panel_click",
            "recording_t": 12.0,
            "captured_at": "2026-12-23T10:05:10+09:00",
            "observation_id": obs41["observation_id"],
        },
    )

    with _patch_action_link(store.verified_action_ref):
        step3 = er.evaluate_evidence(tmp_path)

    assert step3 == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {d_buy: -1000, d_lot1: 1000, d_lot2: 1000},
        "total_points": 1000,
    }

    conf_reuse_ref = _confirmation(
        event_id="ev-reuse-ref",
        transaction_id="tx-reuse-ref",
        provenance_id="prov-reuse-ref",
        direction="gain",
        balance_before=41,
        balance_after=42,
        verified_amount=1,
        confirmed_at="2026-12-23T10:07:00+09:00",
        before_obs_id=obs41["observation_id"],
        after_obs_id=obs42["observation_id"],
        source_kind="monster_drop",
        action_fields={
            "confirmed_action": True,
            "action_observation_id": act_lot2,
            "recording_session_hash": obs40_b["session_hash"],
            "action_frame_digest": d_lot2,
        },
    )
    conf_dup_tx = _confirmation(
        event_id="ev-dup-tx-different-ev",
        transaction_id="tx-sell-lot2",
        provenance_id="prov-dup-tx",
        direction="gain",
        balance_before=41,
        balance_after=42,
        verified_amount=1,
        confirmed_at="2026-12-23T10:07:05+09:00",
        before_obs_id=obs41["observation_id"],
        after_obs_id=obs42["observation_id"],
        source_kind="monster_drop",
        action_fields={
            "confirmed_action": True,
            "action_observation_id": act_extra,
            "recording_session_hash": obs41["session_hash"],
            "action_frame_digest": d_extra,
        },
    )
    conf_dup_lot = _confirmation(
        event_id="ev-dup-lot",
        transaction_id="tx-dup-lot",
        provenance_id="prov-dup-lot",
        direction="gain",
        balance_before=41,
        balance_after=42,
        verified_amount=1,
        confirmed_at="2026-12-23T10:07:10+09:00",
        before_obs_id=obs41["observation_id"],
        after_obs_id=obs42["observation_id"],
        source_kind="finalized_sale",
        source_extra={
            "source_lot_provenance_id": "lot-earned-hh-1",
            "source_lot_acquisition": "monster_drop",
            "item_name": "Headhunter",
            "item_category": "unique",
        },
        action_fields={
            "confirmed_action": True,
            "action_observation_id": act_extra,
            "recording_session_hash": obs41["session_hash"],
            "action_frame_digest": d_extra,
        },
    )
    _write_jsonl(
        tmp_path / ec.CONFIRMATIONS_FILENAME,
        [conf_reuse_ref, conf_dup_tx, conf_dup_lot],
        append=True,
    )

    with _patch_action_link(store.verified_action_ref):
        step4 = er.evaluate_evidence(tmp_path)

    assert step4 == step3


def test_trusted_receipt_action_ref_and_account_league_character_user_guards(tmp_path):
    _write_baseline(tmp_path, reported_count=15, recorded_at="2026-12-23T10:00:00+09:00")
    nav_obs = _obs_record(
        "rcpt-nav-1",
        seq=2,
        recording_t=4.0,
        timestamp=1798000004.0,
        iso_time="2026-12-23T10:05:04+09:00",
        exalted_count=None,
        event="stash_observation",
        stash_kind="personal_stash",
        tab_kind="currency",
        corroborated=False,
        corroboration_frames=0,
        gear_unchanged=True,
        insufficiency=["navigation_only", "no_currency_count_observed", "single_tab_only"],
    )
    guild_obs = _obs_record(
        "rcpt-guild-1",
        seq=3,
        recording_t=5.0,
        timestamp=1798000005.0,
        iso_time="2026-12-23T10:05:05+09:00",
        exalted_count=None,
        event="stash_observation",
        stash_kind="guild_stash",
        tab_kind="currency",
        corroborated=False,
        corroboration_frames=0,
        gear_unchanged=True,
        insufficiency=["guild_stash_excluded", "single_tab_only"],
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [nav_obs, guild_obs])

    ui_jpg, ui_manifest, ui_digest = _save_mock_action_media(
        tmp_path,
        dataset="ui_recordings",
        recording_name="ui_rcpt_1",
        frame_name="frame_00000004.jpg",
        jpeg_bytes=b"\xff\xd8\xff\xe0real-ui-receipt-spend",
        recording_t=4.0,
        action_kind="panel_click",
    )
    store = _MockActionLinkStore()
    act_rcpt = _hex32("act-rcpt-panel-1")
    store.register(
        frame_path=ui_jpg,
        manifest_path=ui_manifest,
        record={
            "version": 1,
            "action_observation_id": act_rcpt,
            "recording_session_hash": nav_obs["session_hash"],
            "action_frame_digest": ui_digest,
            "dataset": "ui_recordings",
            "action_kind": "panel_click",
            "recording_t": 4.0,
            "captured_at": "2026-12-23T10:05:04+09:00",
            "observation_id": nav_obs["observation_id"],
        },
    )

    def _rcpt_payload(rcpt_id: str, tab_scope: str = "personal_currency_tab") -> dict:
        return {
            "receipt_id": rcpt_id,
            "user_confirmed": True,
            "full_details_confirmed": True,
            "receipt_source": "direct_user_receipt",
            "tab_scope": tab_scope,
            "tab_id": "main-currency-tab",
            "currency_name": "Exalted Orb",
            "direction": "spend",
            "balance_before": 15,
            "balance_after": 14,
            "verified_amount": 1,
            "transaction_summary": "spent 1 exalted orb crafting",
            "confirmed_at": "2026-12-23T10:06:00+09:00",
        }

    action_fields = {
        "confirmed_action": True,
        "action_observation_id": act_rcpt,
        "recording_session_hash": nav_obs["session_hash"],
        "action_frame_digest": ui_digest,
    }

    bad_cases = [
        _confirmation(
            event_id="ev-bad-acct",
            transaction_id="tx-bad-acct",
            provenance_id="p-bad-acct",
            direction="spend",
            balance_before=15,
            balance_after=14,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=None,
            after_obs_id=None,
            evidence_mode="trusted_user_receipt",
            account_id="wrong_acct",
            trusted_receipt=_rcpt_payload("r-bad-acct"),
            action_fields=action_fields,
            extra={"linked_observation_id": nav_obs["observation_id"]},
        ),
        _confirmation(
            event_id="ev-bad-league",
            transaction_id="tx-bad-league",
            provenance_id="p-bad-league",
            direction="spend",
            balance_before=15,
            balance_after=14,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=None,
            after_obs_id=None,
            evidence_mode="trusted_user_receipt",
            league="Standard",
            trusted_receipt=_rcpt_payload("r-bad-league"),
            action_fields=action_fields,
            extra={"linked_observation_id": nav_obs["observation_id"]},
        ),
        _confirmation(
            event_id="ev-bad-char",
            transaction_id="tx-bad-char",
            provenance_id="p-bad-char",
            direction="spend",
            balance_before=15,
            balance_after=14,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=None,
            after_obs_id=None,
            evidence_mode="trusted_user_receipt",
            source_extra={"from_character_id": "other_char"},
            trusted_receipt=_rcpt_payload("r-bad-char"),
            action_fields=action_fields,
            extra={"linked_observation_id": nav_obs["observation_id"]},
        ),
        _confirmation(
            event_id="ev-bad-guild-tab",
            transaction_id="tx-bad-guild-tab",
            provenance_id="p-bad-guild-tab",
            direction="spend",
            balance_before=15,
            balance_after=14,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=None,
            after_obs_id=None,
            evidence_mode="trusted_user_receipt",
            trusted_receipt=_rcpt_payload("r-bad-guild", tab_scope="guild_currency_tab"),
            action_fields=action_fields,
            extra={"linked_observation_id": guild_obs["observation_id"]},
        ),
        _confirmation(
            event_id="ev-bad-user",
            transaction_id="tx-bad-user",
            provenance_id="p-bad-user",
            direction="spend",
            balance_before=15,
            balance_after=14,
            verified_amount=1,
            confirmed_at="2026-12-23T10:06:00+09:00",
            before_obs_id=None,
            after_obs_id=None,
            evidence_mode="trusted_user_receipt",
            trusted_receipt=_rcpt_payload("r-bad-user"),
            action_fields=action_fields,
            extra={"linked_observation_id": nav_obs["observation_id"], "user_confirmed": False},
        ),
    ]
    for bad in bad_cases:
        _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, [bad])
        with _patch_action_link(store.verified_action_ref):
            res = er.evaluate_evidence(tmp_path, current_league="Dawn")
        assert res["total_points"] == 0
        assert not (tmp_path / er.UI_ECONOMY_WEIGHTS_FILENAME).exists()

    good_rcpt = _confirmation(
        event_id="ev-good-rcpt",
        transaction_id="tx-good-rcpt",
        provenance_id="p-good-rcpt",
        direction="spend",
        balance_before=15,
        balance_after=14,
        verified_amount=1,
        confirmed_at="2026-12-23T10:06:00+09:00",
        before_obs_id=None,
        after_obs_id=None,
        evidence_mode="trusted_user_receipt",
        trusted_receipt=_rcpt_payload("r-good-1"),
        action_fields=action_fields,
        extra={"linked_observation_id": nav_obs["observation_id"]},
    )
    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, [good_rcpt])
    with _patch_action_link(store.verified_action_ref):
        combat_res = er.evaluate_evidence(tmp_path, current_league="Dawn")

    assert combat_res == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
    ui_res = json.loads((tmp_path / er.UI_ECONOMY_WEIGHTS_FILENAME).read_text(encoding="utf-8"))
    assert ui_res == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {ui_digest: -1000},
        "total_points": -1000,
    }


def test_real_economy_action_link_integration_separates_sessions_and_ui_and_revokes_changed_media(tmp_path):
    import cv2
    import numpy as np
    from play_runtime import economy_action_link as eal

    _write_baseline(tmp_path, reported_count=100, recorded_at="2026-12-23T10:00:00+09:00")
    obs100 = _obs_record(
        "real-100",
        seq=2,
        recording_t=2.0,
        timestamp=1798000002.0,
        iso_time="2026-12-23T10:05:02+09:00",
        exalted_count=100,
    )
    obs_loot = _obs_record(
        "real-loot",
        seq=3,
        recording_t=5.0,
        timestamp=1798000005.0,
        iso_time="2026-12-23T10:05:05+09:00",
        exalted_count=None,
        event="loot_label_observation",
        stash_kind="none",
        tab_kind="none",
        corroborated=False,
        corroboration_frames=0,
        gear_unchanged=None,
        insufficiency=["ground_label_only", "pickup_unconfirmed", "settlement_unconfirmed"],
    )
    obs101 = _obs_record(
        "real-101",
        seq=4,
        recording_t=8.0,
        timestamp=1798000008.0,
        iso_time="2026-12-23T10:05:08+09:00",
        exalted_count=101,
    )
    obs100_end = _obs_record(
        "real-100-end",
        seq=6,
        recording_t=12.0,
        timestamp=1798000012.0,
        iso_time="2026-12-23T10:05:12+09:00",
        exalted_count=100,
    )
    _write_jsonl(tmp_path / er.EVIDENCE_FILENAME, [obs100, obs_loot, obs101, obs100_end])

    sess_img = np.full((32, 32, 3), 64, dtype=np.uint8)
    ok_s, enc_s = cv2.imencode(".jpg", sess_img)
    assert ok_s
    sess_jpg_bytes = enc_s.tobytes()
    sess_folder = tmp_path / "sessions" / "sess_real_1"
    (sess_folder / "frames").mkdir(parents=True)
    sess_frame_path = sess_folder / "frames" / "frame_00000005.jpg"
    sess_frame_path.write_bytes(sess_jpg_bytes)
    sess_row = {"frame": "frames/frame_00000005.jpg", "t": 5.0, "actions": ["mouse_left"]}
    (sess_folder / "manifest.jsonl").write_text(json.dumps(sess_row) + "\n", encoding="utf-8")

    sess_ref = eal.build_action_ref(
        recording_session_hash=obs100["session_hash"],
        action_frame_digest=eal.jpeg_bytes_digest(sess_jpg_bytes),
        recording_t=5.0,
        captured_at="2026-12-23T10:05:05+09:00",
        dataset="sessions",
        folder="sess_real_1",
        frame="frames/frame_00000005.jpg",
        manifest_row_digest=eal.manifest_row_digest(sess_row),
        action_kind="loot_click",
        context="loot_click",
        observation_id=obs_loot["observation_id"],
    )
    assert eal.append_action_ref(tmp_path, sess_ref) is not None

    ui_img = np.full((32, 32, 3), 180, dtype=np.uint8)
    ok_u, enc_u = cv2.imencode(".jpg", ui_img)
    assert ok_u
    ui_jpg_bytes = enc_u.tobytes()
    ui_folder = tmp_path / "ui_recordings" / "ui_real_1"
    (ui_folder / "frames").mkdir(parents=True)
    ui_frame_path = ui_folder / "frames" / "frame_00000012.jpg"
    ui_frame_path.write_bytes(ui_jpg_bytes)
    ui_row = {
        "frame": "frames/frame_00000012.jpg",
        "t": 12.0,
        "context": "inventory+stash",
        "buttons": ["mouse_left"],
    }
    (ui_folder / "manifest.jsonl").write_text(json.dumps(ui_row) + "\n", encoding="utf-8")

    ui_ref = eal.build_action_ref(
        recording_session_hash=obs101["session_hash"],
        action_frame_digest=eal.jpeg_bytes_digest(ui_jpg_bytes),
        recording_t=12.0,
        captured_at="2026-12-23T10:05:12+09:00",
        dataset="ui_recordings",
        folder="ui_real_1",
        frame="frames/frame_00000012.jpg",
        manifest_row_digest=eal.manifest_row_digest(ui_row),
        action_kind="panel_click",
        context="inventory+stash",
        observation_id=obs100_end["observation_id"],
    )
    assert eal.append_action_ref(tmp_path, ui_ref) is not None

    confs = [
        _confirmation(
            event_id="ev-real-gain",
            transaction_id="tx-real-gain",
            provenance_id="prov-real-gain",
            direction="gain",
            balance_before=100,
            balance_after=101,
            verified_amount=1,
            confirmed_at="2026-12-23T10:05:30+09:00",
            before_obs_id=obs100["observation_id"],
            after_obs_id=obs101["observation_id"],
            source_kind="monster_drop",
            action_fields={
                "confirmed_action": True,
                "action_observation_id": sess_ref["action_observation_id"],
                "recording_session_hash": sess_ref["recording_session_hash"],
                "action_frame_digest": sess_ref["action_frame_digest"],
            },
        ),
        _confirmation(
            event_id="ev-real-ui-spend",
            transaction_id="tx-real-ui-spend",
            provenance_id="prov-real-ui-spend",
            direction="spend",
            balance_before=101,
            balance_after=100,
            verified_amount=1,
            confirmed_at="2026-12-23T10:05:40+09:00",
            before_obs_id=obs101["observation_id"],
            after_obs_id=obs100_end["observation_id"],
            source_kind="crafting",
            action_fields={
                "confirmed_action": True,
                "action_observation_id": ui_ref["action_observation_id"],
                "recording_session_hash": ui_ref["recording_session_hash"],
                "action_frame_digest": ui_ref["action_frame_digest"],
            },
        ),
    ]
    _write_jsonl(tmp_path / ec.CONFIRMATIONS_FILENAME, confs)

    combat_first = er.evaluate_evidence(tmp_path)
    ui_first = json.loads((tmp_path / er.UI_ECONOMY_WEIGHTS_FILENAME).read_text(encoding="utf-8"))
    assert combat_first == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {sess_ref["action_frame_digest"]: 1000},
        "total_points": 1000,
    }
    assert ui_first == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {ui_ref["action_frame_digest"]: -1000},
        "total_points": -1000,
    }

    assert er.evaluate_evidence(tmp_path) == combat_first

    alt_img = np.full((32, 32, 3), 220, dtype=np.uint8)
    ok_alt, enc_alt = cv2.imencode(".jpg", alt_img)
    assert ok_alt
    sess_frame_path.write_bytes(enc_alt.tobytes())
    (ui_folder / "manifest.jsonl").write_text(
        json.dumps(dict(ui_row, buttons=["mouse_right"])) + "\n",
        encoding="utf-8",
    )

    combat_after = er.evaluate_evidence(tmp_path)
    ui_after = json.loads((tmp_path / er.UI_ECONOMY_WEIGHTS_FILENAME).read_text(encoding="utf-8"))
    assert combat_after == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
    assert ui_after == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
