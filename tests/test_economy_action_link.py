from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from play_runtime import demo_recording as demo
from play_runtime import economy_action_link as eal
from play_runtime import economy_evidence as econ


def _make_frame(seed: int = 120) -> np.ndarray:
    frame = np.full((576, 960, 3), seed, dtype=np.uint8)
    frame[180:220, 480:560] = ((seed * 3) % 255, (seed * 5) % 255, (seed * 7) % 255)
    return frame


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _hex64(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _hex16(label: str) -> str:
    return _hex64(label)[:16]


def _write_ui_frame(
    root: Path,
    folder_name: str,
    frame_idx: int,
    frame: np.ndarray,
    *,
    t: float,
    buttons: list[str],
    context: list[str],
    ctrl: bool = False,
    cursor: list[float] | None = None,
    label_xywh: list[int] | None = None,
) -> tuple[Path, dict, bytes, str]:
    folder = root / "ui_recordings" / folder_name
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    masked = frame.copy()
    masked[:96] = 0
    masked[:245, :190] = 0
    masked[245:, :448] = 0
    masked[96:230, 800:] = 0
    ok, jpg = cv2.imencode(".jpg", masked)
    assert ok
    jpg_bytes = jpg.tobytes()
    rel = f"frames/{frame_idx:08d}.jpg"
    frame_path = folder / rel
    frame_path.write_bytes(jpg_bytes)
    row: dict = {
        "t": t,
        "cursor": cursor if cursor is not None else [0.78, 0.52],
        "buttons": buttons,
        "ctrl": ctrl,
        "frame": rel,
        "context": context,
    }
    if label_xywh is not None:
        row["label_xywh"] = label_xywh
    with (folder / "manifest.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")
    return frame_path, row, jpg_bytes, hashlib.sha256(jpg_bytes).hexdigest()


def _write_session_frame(
    root: Path,
    folder_name: str,
    frame_idx: int,
    frame: np.ndarray,
    *,
    t: float,
    actions: list[str],
    segment: int = 0,
) -> tuple[Path, dict, bytes, str]:
    folder = root / "sessions" / folder_name
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    masked = frame.copy()
    masked[245:, :435] = 0
    ok, jpg = cv2.imencode(".jpg", masked, [cv2.IMWRITE_JPEG_QUALITY, 82])
    assert ok
    jpg_bytes = jpg.tobytes()
    rel = f"frames/frame_{frame_idx:08d}.jpg"
    frame_path = folder / rel
    frame_path.write_bytes(jpg_bytes)
    row = {
        "segment": segment,
        "frame": rel,
        "t": t,
        "actions": actions,
        "cursor": [0.55, 0.45],
    }
    with (folder / "manifest.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")
    return frame_path, row, jpg_bytes, hashlib.sha256(jpg_bytes).hexdigest()


def _obs_row(
    obs_id: str,
    *,
    session_hash: str,
    seq: int,
    recording_t: float,
    iso_time: str,
    event: str = "currency_observation",
    tab_hash: str | None = None,
    stash_kind: str = "personal_stash",
    tab_kind: str = "currency",
    currency: str = "exalted",
    exalted_count: int | None = 10,
    corroborated: bool = True,
    corroboration_frames: int = 2,
    gear_unchanged: bool | None = True,
    insufficiency: list[str] | None = None,
    frame_digest: str | None = None,
    loot_category: str = "none",
) -> dict:
    if insufficiency is None:
        insufficiency = ["single_tab_only", "unobserved_provenance"]
        if not corroborated:
            insufficiency.extend(["single_stack_only", "uncorroborated_single_read"])
    digest = frame_digest or _hex64(f"masked-{obs_id}")
    return {
        "schema_version": 1,
        "event_id": obs_id,
        "transaction_id": obs_id,
        "timestamp": 1798000000.0 + recording_t,
        "time": iso_time,
        "recording_t": round(float(recording_t), 3),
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
        "loot_category": loot_category,
        "currency": currency,
        "currency_name": "Exalted Orb" if currency == "exalted" else None,
        "observed_count": exalted_count,
        "exalted_count": exalted_count if currency == "exalted" else None,
        "observed_delta": None,
        "exalted_delta": None,
        "corroborated": corroborated,
        "observation_corroborated": corroborated,
        "corroboration_frames": corroboration_frames,
        "verified": False,
        "total_inventory_verified": False,
        "scope": "single_tab" if corroborated and tab_kind == "currency" else "ground_label_only",
        "provenance": "unobserved",
        "insufficiency": list(insufficiency),
        "evidence": {
            "source_kind": "manual_recording_readonly",
            "ocr_ambiguous": not corroborated,
            "partial_ocr": True,
        },
        "snapshot": None if stash_kind == "none" else {
            "all_tabs_confirmed": False,
            "single_tab_only": True,
            "observed_tab_kind": tab_kind,
            "observed_tabs_count": 1,
        },
        "counts": {"bag_occupied_cells": 4, "bag_free_cells": 56, "observed_tabs_count": 1},
        "gear_unchanged": gear_unchanged,
        "frame_hash": digest[:16],
        "frame_digest": digest,
        "evidence_crop": None,
        "evidence_crop_hash": None,
        "linked_observation_id": None,
    }


def _make_confirmation(
    ref: dict,
    *,
    before_id: str | None = None,
    after_id: str | None = None,
    linked_id: str | None = None,
    evidence_mode: str = "personal_tab_observations",
    direction: str = "gain",
    source_kind: str = "monster_drop",
    confirmed_at: str = "2026-12-23T10:06:00+09:00",
    balance_before: int = 10,
    balance_after: int = 11,
    verified_amount: int = 1,
    trusted_receipt: dict | None = None,
    extra: dict | None = None,
) -> dict:
    payload: dict = {
        "schema_version": 1,
        "event_id": "ev-1",
        "transaction_id": "tx-1",
        "confirmation_source": "direct_user_confirmation",
        "user_confirmed": True,
        "permission_granted": True,
        "confirmed_action": True,
        "confirmed_at": confirmed_at,
        "evidence_mode": evidence_mode,
        "currency_name": "Exalted Orb",
        "direction": direction,
        "balance_before": balance_before,
        "balance_after": balance_after,
        "verified_amount": verified_amount,
        "action_observation_id": ref["action_observation_id"],
        "recording_session_hash": ref["recording_session_hash"],
        "action_frame_digest": ref["action_frame_digest"],
        "before_observation_id": before_id,
        "after_observation_id": after_id,
        "source_provenance": {
            "provenance_id": "prov-1",
            "kind": source_kind,
        },
        "final_evidence": {
            "evidence_id": "fe-1",
            "finalized": True,
            "user_confirmed": True,
            "confirmed_at": confirmed_at,
            "currency_name": "Exalted Orb",
            "amount": verified_amount,
        },
    }
    if linked_id is not None:
        payload["linked_observation_id"] = linked_id
    if trusted_receipt is not None:
        payload["trusted_receipt"] = trusted_receipt
    if extra:
        payload.update(extra)
    return payload


def _build_valid_panel_fixture(tmp_path: Path):
    session_hash = _hex16("sess-panel-1")
    tab_hash = _hex16(f"{session_hash}:화폐")
    folder_name = "a" * 32
    f_before = _make_frame(110)
    f_click = _make_frame(125)
    f_after = _make_frame(140)
    _write_ui_frame(tmp_path, folder_name, 0, f_before, t=1.0, buttons=[], context=["inventory", "stash"])
    frame_path, row_click, jpg_bytes, jpg_digest = _write_ui_frame(
        tmp_path, folder_name, 1, f_click, t=2.0, buttons=["mouse_left"], context=["inventory", "stash"]
    )
    _write_ui_frame(tmp_path, folder_name, 2, f_after, t=2.5, buttons=[], context=["inventory", "stash"])

    masked_hash = econ.frame_fingerprint(f_click)
    assert masked_hash != jpg_digest

    obs_before = _obs_row(
        _hex16("obs-before"),
        session_hash=session_hash,
        seq=2,
        recording_t=1.0,
        iso_time="2026-12-23T10:05:01+09:00",
        tab_hash=tab_hash,
        exalted_count=10,
        corroborated=True,
        corroboration_frames=2,
    )
    obs_click = _obs_row(
        _hex16("obs-click"),
        session_hash=session_hash,
        seq=3,
        recording_t=2.0,
        iso_time="2026-12-23T10:05:02+09:00",
        tab_hash=tab_hash,
        exalted_count=11,
        corroborated=False,
        corroboration_frames=1,
        frame_digest=masked_hash,
    )
    obs_after = _obs_row(
        _hex16("obs-after"),
        session_hash=session_hash,
        seq=4,
        recording_t=2.5,
        iso_time="2026-12-23T10:05:02.500+09:00",
        tab_hash=tab_hash,
        exalted_count=11,
        corroborated=True,
        corroboration_frames=2,
    )
    observations = {
        obs_before["observation_id"]: obs_before,
        obs_click["observation_id"]: obs_click,
        obs_after["observation_id"]: obs_after,
    }
    ref = eal.build_action_ref(
        recording_session_hash=session_hash,
        action_frame_digest=jpg_digest,
        recording_t=2.0,
        captured_at="2026-12-23T10:05:02+09:00",
        dataset="ui_recordings",
        folder=folder_name,
        frame="frames/00000001.jpg",
        manifest_row_digest=eal.manifest_row_digest(row_click),
        action_kind="panel_click",
        context="inventory+stash",
        observation_id=obs_click["observation_id"],
    )
    saved = eal.append_action_ref(tmp_path, ref)
    assert saved is not None
    conf = _make_confirmation(
        saved,
        before_id=obs_before["observation_id"],
        after_id=obs_after["observation_id"],
        direction="gain",
        source_kind="finalized_sale",
    )
    return {
        "ref": saved,
        "conf": conf,
        "observations": observations,
        "obs_before": obs_before,
        "obs_click": obs_click,
        "obs_after": obs_after,
        "frame_path": frame_path,
        "manifest_path": tmp_path / "ui_recordings" / folder_name / "manifest.jsonl",
        "masked_hash": masked_hash,
        "jpg_digest": jpg_digest,
        "folder_name": folder_name,
    }


def test_end_to_end_demo_recorder_panel_click_and_loot_click_verify_exact_jpeg_bytes(tmp_path):
    frames = [_make_frame(110 + i * 5) for i in range(8)]
    step = {"n": 0}
    panel_seq = {
        1: ["inventory", "stash"],
        2: ["inventory", "stash"],
        3: [],
        4: [],
        5: ["inventory", "stash"],
        6: ["inventory", "stash"],
        7: ["inventory", "stash"],
    }
    cursor_seq = {
        1: (760, 360),
        2: (760, 360),
        3: (500, 265),
        4: (500, 265),
        5: (760, 360),
        6: (760, 360),
        7: (760, 360),
    }

    class ScriptedSource:
        def start(self):
            pass

        def close(self):
            pass

        def read(self, **kwargs):
            step["n"] += 1
            n = step["n"]
            if n > 7:
                return dict(ok=False, error="NO_FRESH_FRAME"), None
            cx, cy = cursor_seq[n]
            return (
                dict(
                    ok=True,
                    gameHwnd=7,
                    cropFallback=False,
                    cropX=0,
                    cropY=0,
                    cropWidth=960,
                    cropHeight=576,
                    cursorX=cx,
                    cursorY=cy,
                    captureStart=float(n),
                ),
                frames[n - 1].copy(),
            )

    bot = Mock()
    bot.detect_ground_loot_label_candidates_bgr.return_value = [(480, 260, 70, 16)]

    def fake_analyzer(kind, cur_frame, prev_frame, panels, box):
        if kind == "loot":
            return {"ocr_rows": [{"text": "엑잘티드 오브"}], "crop_box": box}
        frame_idx = (int(cur_frame[0, 0, 0]) - 110) // 5 + 1
        count = 10 if frame_idx <= 2 else 11
        bag_occ = 5 if frame_idx <= 4 else 4
        return {
            "stash_kind": "personal_stash",
            "raw_tab_name": "화폐",
            "observed_tabs_count": 1,
            "currency_read": ("엑잘티드 오브", count),
            "bag_occupied": bag_occ,
            "bag_free": 60 - bag_occ,
            "changed_stack_count": 1 if frame_idx == 5 else 0,
            "gear_unchanged": True,
            "gold_observed": None,
            "crop_box": (220, 130, 110, 80),
        }

    def make_collector(root):
        return econ.EconomyEvidenceCollector(
            root,
            analyzer=fake_analyzer,
            panel_interval_sec=0.0,
            loot_interval_sec=0.0,
            session_id="recorder-e2e-session",
        )

    rec = demo.DemoRecorder(tmp_path)
    flag = tmp_path / "stop.flag"
    flag.write_text("ok", encoding="utf-8")
    baseline = demo._flags([flag])

    def down(code):
        if code != 1:
            return False
        return step["n"] in (5, 6)

    def target_fn(t):
        return t if step["n"] < 7 else None

    def human_screen(_bot, _frame):
        return panel_seq.get(step["n"], [])

    with patch.object(demo, "_verify"), \
            patch.object(demo, "GameFrames", return_value=ScriptedSource()), \
            patch.object(demo, "_target", side_effect=target_fn), \
            patch.object(demo, "_client", return_value=(0, 0, 960, 576)), \
            patch.object(demo, "_human_screen", side_effect=human_screen), \
            patch.object(demo, "_down", side_effect=down), \
            patch.object(demo, "EconomyEvidenceCollector", side_effect=make_collector):
        orig_pub = rec._publish

        def stop_on_pause(stage, reason="", *args, **kwargs):
            orig_pub(stage, reason, *args, **kwargs)
            if stage == "paused" and reason == "focus_lost":
                rec._stop.set()

        with patch.object(rec, "_publish", side_effect=stop_on_pause):
            rec._run(bot, [flag], baseline, {1: "mouse_left"}, (7, 1, 2))

    ev_rows = _read_jsonl(tmp_path / econ.EVIDENCE_FILENAME)
    ref_rows = _read_jsonl(tmp_path / eal.ACTION_REFS_FILENAME)
    assert len(ev_rows) >= 4
    assert len(ref_rows) == 1
    ref = ref_rows[0]
    assert ref["version"] == 1
    assert ref["action_kind"] == "panel_click"
    assert ref["dataset"] == "ui_recordings"
    assert ref["context"] == "inventory+stash"
    assert ref["recording_session_hash"] == ev_rows[0]["session_hash"]

    jpg_path = tmp_path / ref["dataset"] / ref["folder"] / ref["frame"]
    assert jpg_path.is_file()
    actual_sha = hashlib.sha256(jpg_path.read_bytes()).hexdigest()
    assert ref["action_frame_digest"] == actual_sha

    obs_by_id = {r["observation_id"]: r for r in ev_rows}
    ref_obs = obs_by_id[ref["observation_id"]]
    assert ref_obs["frame_digest"] != actual_sha

    before_obs = [r for r in ev_rows if r["event"] == "currency_observation" and r["exalted_count"] == 10 and r["corroborated"]][-1]
    after_obs = [r for r in ev_rows if r["event"] == "currency_observation" and r["exalted_count"] == 11 and r["corroborated"]][-1]

    conf = _make_confirmation(
        ref,
        before_id=before_obs["observation_id"],
        after_id=after_obs["observation_id"],
        confirmed_at=after_obs["time"],
        direction="gain",
        source_kind="finalized_sale",
        balance_before=10,
        balance_after=11,
        verified_amount=1,
    )
    verified = eal.verified_action_ref(tmp_path, conf, obs_by_id)
    assert verified is not None
    assert verified["action_frame_digest"] == actual_sha
    assert verified["action_observation_id"] == ref["action_observation_id"]

    assert eal.verified_action_ref(tmp_path, conf, obs_by_id) is not None
    assert eal.verified_action_ref(tmp_path, conf, obs_by_id, seen_action_ids={ref["action_observation_id"]}) is None
    assert eal.verified_action_ref(tmp_path, conf, obs_by_id, seen_action_digests={actual_sha}) is None

    dumped = (tmp_path / eal.ACTION_REFS_FILENAME).read_text(encoding="utf-8")
    for forbidden in ("cursor", "buttons", "label_xywh", "raw_text", "account_id", "엑잘티드", "화폐"):
        assert forbidden not in dumped


def test_end_to_end_demo_recorder_loot_click_and_rejects_holds_and_navigation(tmp_path):
    frame = _make_frame(135)
    calls = {"n": 0}

    class LootSource:
        def start(self):
            pass

        def close(self):
            pass

        def read(self, **kwargs):
            calls["n"] += 1
            if calls["n"] > 4:
                return dict(ok=False, error="NO_FRESH_FRAME"), None
            return (
                dict(
                    ok=True,
                    gameHwnd=7,
                    cropFallback=False,
                    cropX=0,
                    cropY=0,
                    cropWidth=960,
                    cropHeight=576,
                    cursorX=500,
                    cursorY=265,
                    captureStart=float(calls["n"]),
                ),
                frame.copy(),
            )

    bot = Mock()
    bot.detect_ground_loot_label_candidates_bgr.return_value = [(480, 260, 70, 16)]

    def fake_analyzer(kind, cur_frame, prev_frame, panels, box):
        return {"ocr_rows": [{"text": "엑잘티드 오브"}], "crop_box": box}

    def make_collector(root):
        return econ.EconomyEvidenceCollector(
            root,
            analyzer=fake_analyzer,
            panel_interval_sec=0.0,
            loot_interval_sec=0.0,
            session_id="loot-e2e-session",
        )

    rec = demo.DemoRecorder(tmp_path)
    flag = tmp_path / "stop.flag"
    flag.write_text("ok", encoding="utf-8")
    baseline = demo._flags([flag])

    def down(code):
        return code == 1 and calls["n"] in (2, 3)

    def target_fn(t):
        return t if calls["n"] < 4 else None

    with patch.object(demo, "_verify"), \
            patch.object(demo, "GameFrames", return_value=LootSource()), \
            patch.object(demo, "_target", side_effect=target_fn), \
            patch.object(demo, "_client", return_value=(0, 0, 960, 576)), \
            patch.object(demo, "_human_screen", return_value=[]), \
            patch.object(demo, "_down", side_effect=down), \
            patch.object(demo, "EconomyEvidenceCollector", side_effect=make_collector):
        orig_pub = rec._publish

        def stop_on_pause(stage, reason="", *args, **kwargs):
            orig_pub(stage, reason, *args, **kwargs)
            if stage == "paused" and reason == "focus_lost":
                rec._stop.set()

        with patch.object(rec, "_publish", side_effect=stop_on_pause):
            rec._run(bot, [flag], baseline, {1: "mouse_left"}, (7, 1, 2))

    ev_rows = _read_jsonl(tmp_path / econ.EVIDENCE_FILENAME)
    ref_rows = _read_jsonl(tmp_path / eal.ACTION_REFS_FILENAME)
    assert len(ev_rows) == 1
    assert len(ref_rows) == 1
    ref = ref_rows[0]
    assert ref["action_kind"] == "loot_click"
    assert ref["context"] == "loot_click"
    assert ref["observation_id"] == ev_rows[0]["observation_id"]
    jpg_path = tmp_path / ref["dataset"] / ref["folder"] / ref["frame"]
    assert ref["action_frame_digest"] == hashlib.sha256(jpg_path.read_bytes()).hexdigest()

    nav_collector = econ.EconomyEvidenceCollector(
        tmp_path,
        analyzer=lambda *a, **k: {
            "stash_kind": "personal_stash",
            "raw_tab_name": "화폐",
            "observed_tabs_count": 1,
            "currency_read": None,
            "bag_occupied": 5,
            "bag_free": 55,
            "changed_stack_count": 0,
            "gear_unchanged": True,
            "gold_observed": None,
            "crop_box": None,
        },
        panel_interval_sec=0.0,
    )
    nav_collector.observe_panel(
        frame,
        9.0,
        ["inventory", "stash"],
        action_meta={
            "dataset": "ui_recordings",
            "folder": ref["folder"],
            "frame": "frames/00000099.jpg",
            "action_frame_digest": _hex64("nav-only-frame"),
            "manifest_row_digest": _hex64("nav-only-row"),
            "action_kind": "panel_click",
            "context": "inventory+stash",
            "recording_t": 9.0,
        },
    )
    nav_collector.close(timeout=1.0)
    assert len(_read_jsonl(tmp_path / eal.ACTION_REFS_FILENAME)) == 1


def test_rejects_masked_pixel_hash_tampered_jpeg_and_tampered_manifest(tmp_path):
    fx = _build_valid_panel_fixture(tmp_path)
    assert eal.verified_action_ref(tmp_path, fx["conf"], fx["observations"]) is not None

    masked_conf = dict(fx["conf"], action_frame_digest=fx["masked_hash"])
    assert eal.verified_action_ref(tmp_path, masked_conf, fx["observations"]) is None

    raw_ref_path = tmp_path / eal.ACTION_REFS_FILENAME
    orig_refs_text = raw_ref_path.read_text(encoding="utf-8")
    tampered_ref = dict(fx["ref"], action_frame_digest=fx["masked_hash"])
    raw_ref_path.write_text(json.dumps(tampered_ref) + "\n", encoding="utf-8")
    assert eal.verified_action_ref(tmp_path, masked_conf, fx["observations"]) is None
    raw_ref_path.write_text(orig_refs_text, encoding="utf-8")

    orig_jpg = fx["frame_path"].read_bytes()
    fx["frame_path"].write_bytes(orig_jpg[:-2] + b"\x00\x00")
    assert eal.verified_action_ref(tmp_path, fx["conf"], fx["observations"]) is None

    fake_raw_pixels = _make_frame(125).tobytes()
    fake_digest = hashlib.sha256(fake_raw_pixels).hexdigest()
    fx["frame_path"].write_bytes(fake_raw_pixels)
    fake_ref = dict(fx["ref"], action_frame_digest=fake_digest)
    raw_ref_path.write_text(json.dumps(fake_ref) + "\n", encoding="utf-8")
    assert eal.verified_action_ref(tmp_path, dict(fx["conf"], action_frame_digest=fake_digest), fx["observations"]) is None

    fx["frame_path"].write_bytes(orig_jpg)
    raw_ref_path.write_text(orig_refs_text, encoding="utf-8")
    assert eal.verified_action_ref(tmp_path, fx["conf"], fx["observations"]) is not None

    orig_manifest = fx["manifest_path"].read_text(encoding="utf-8")
    lines = orig_manifest.splitlines()
    tampered_row = json.loads(lines[1])
    tampered_row["ctrl"] = True
    lines[1] = json.dumps(tampered_row)
    fx["manifest_path"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert eal.verified_action_ref(tmp_path, fx["conf"], fx["observations"]) is None

    fx["manifest_path"].write_text(orig_manifest, encoding="utf-8")
    assert eal.verified_action_ref(tmp_path, fx["conf"], fx["observations"]) is not None


def test_rejects_heldout_sessions_and_heldout_ui_recordings(tmp_path):
    fx = _build_valid_panel_fixture(tmp_path)
    assert eal.verified_action_ref(tmp_path, fx["conf"], fx["observations"]) is not None

    frozen_dir = tmp_path / "frozen_exam"
    frozen_dir.mkdir(parents=True)
    frozen_index = {
        "version": 1,
        "exam_recordings": [fx["folder_name"]],
        "excluded_image_hashes": [fx["jpg_digest"]],
        "files": {f"{fx['folder_name']}/frames/00000001.jpg": fx["jpg_digest"]},
    }
    (frozen_dir / "index.json").write_text(json.dumps(frozen_index), encoding="utf-8")
    assert eal.verified_action_ref(tmp_path, fx["conf"], fx["observations"]) is None

    (frozen_dir / "index.json").write_text("{corrupt", encoding="utf-8")
    assert eal.verified_action_ref(tmp_path, fx["conf"], fx["observations"]) is None
    (frozen_dir / "index.json").unlink()
    frozen_dir.rmdir()
    assert eal.verified_action_ref(tmp_path, fx["conf"], fx["observations"]) is not None

    sess_root = tmp_path / "sess_case"
    sess_root.mkdir()
    sess_hash = _hex16("sess-heldout")
    tab_hash = _hex16(f"{sess_hash}:화폐")
    sess_folder = "b" * 32
    f0 = _make_frame(95)
    f1 = _make_frame(105)
    _write_session_frame(sess_root, sess_folder, 0, f0, t=1.0, actions=[])
    _, row1, _, jpg1_digest = _write_session_frame(sess_root, sess_folder, 1, f1, t=2.0, actions=["mouse_left"])

    obs_b = _obs_row(_hex16("sb"), session_hash=sess_hash, seq=1, recording_t=1.0, iso_time="2026-12-23T10:05:01+09:00", tab_hash=tab_hash, exalted_count=5)
    obs_c = _obs_row(_hex16("sc"), session_hash=sess_hash, seq=2, recording_t=2.0, iso_time="2026-12-23T10:05:02+09:00", tab_hash=tab_hash, exalted_count=6, corroborated=False, corroboration_frames=1)
    obs_a = _obs_row(_hex16("sa"), session_hash=sess_hash, seq=3, recording_t=2.5, iso_time="2026-12-23T10:05:02.500+09:00", tab_hash=tab_hash, exalted_count=6)
    obs_map = {r["observation_id"]: r for r in (obs_b, obs_c, obs_a)}
    sref = eal.build_action_ref(
        recording_session_hash=sess_hash,
        action_frame_digest=jpg1_digest,
        recording_t=2.0,
        captured_at="2026-12-23T10:05:02+09:00",
        dataset="sessions",
        folder=sess_folder,
        frame="frames/frame_00000001.jpg",
        manifest_row_digest=eal.manifest_row_digest(row1),
        action_kind="panel_click",
        context="inventory+stash",
        observation_id=obs_c["observation_id"],
    )
    assert eal.append_action_ref(sess_root, sref) is not None
    sconf = _make_confirmation(
        sref,
        before_id=obs_b["observation_id"],
        after_id=obs_a["observation_id"],
        direction="gain",
        source_kind="finalized_sale",
        balance_before=5,
        balance_after=6,
    )
    assert eal.verified_action_ref(sess_root, sconf, obs_map) is not None

    exam_dir = sess_root / "vision_exam"
    exam_sess = exam_dir / "sessions" / sess_folder / "frames"
    exam_sess.mkdir(parents=True)
    (exam_sess / "frame_00000001.jpg").write_bytes((sess_root / "sessions" / sess_folder / "frames" / "frame_00000001.jpg").read_bytes())
    (exam_sess / "frame_00000000.jpg").write_bytes((sess_root / "sessions" / sess_folder / "frames" / "frame_00000000.jpg").read_bytes())
    (exam_dir / "sessions" / sess_folder / "manifest.jsonl").write_bytes((sess_root / "sessions" / sess_folder / "manifest.jsonl").read_bytes())
    from play_runtime import vision_exam
    idx = vision_exam._scan(exam_dir / "sessions", [sess_folder])
    (exam_dir / "index.json").write_text(json.dumps(idx), encoding="utf-8")
    assert eal.verified_action_ref(sess_root, sconf, obs_map) is None


def test_trusted_receipt_mode_and_rejections_for_auto_confirm_stale_wrong_session_tab_order(tmp_path):
    fx = _build_valid_panel_fixture(tmp_path)

    receipt = {
        "receipt_id": "rcpt-1",
        "user_confirmed": True,
        "full_details_confirmed": True,
        "receipt_source": "direct_user_receipt",
        "tab_scope": "personal_currency_tab",
        "tab_id": "tab-currency-1",
        "currency_name": "Exalted Orb",
        "direction": "gain",
        "balance_before": 10,
        "balance_after": 11,
        "verified_amount": 1,
        "transaction_summary": "Sold crafted item for 1 Exalted Orb",
        "confirmed_at": "2026-12-23T10:05:30+09:00",
    }
    receipt_conf = _make_confirmation(
        fx["ref"],
        before_id=None,
        after_id=None,
        linked_id=fx["obs_after"]["observation_id"],
        evidence_mode="trusted_user_receipt",
        direction="gain",
        source_kind="finalized_sale",
        trusted_receipt=receipt,
    )
    assert eal.verified_action_ref(tmp_path, receipt_conf, fx["observations"]) is not None

    bad_receipt_conf = dict(receipt_conf, linked_observation_id=None)
    assert eal.verified_action_ref(tmp_path, bad_receipt_conf, fx["observations"]) is None

    for bad_update in (
        {"confirmed_action": False},
        {"confirmed_action": 1},
        {"user_confirmed": False},
        {"permission_granted": False},
        {"auto_confirmed": True},
        {"auto_scored": True},
        {"is_withdrawal": True},
        {"is_internal_transfer": True},
        {"stale": True},
        {"transaction_id": ""},
        {"recording_session_hash": _hex16("other-session")},
        {"action_observation_id": "f" * 32},
        {"confirmed_at": "2026-12-23T10:04:00+09:00"},
        {"confirmed_at": "2026-12-25T10:06:00+09:00"},
        {"source_provenance": {"provenance_id": "p-bad", "kind": "redeposit"}},
    ):
        bad_conf = dict(fx["conf"])
        bad_conf.update(bad_update)
        assert eal.verified_action_ref(tmp_path, bad_conf, fx["observations"]) is None, f"should reject {bad_update}"

    wrong_tab_obs = dict(fx["observations"])
    wrong_tab_obs[fx["obs_click"]["observation_id"]] = dict(fx["obs_click"], tab_hash=_hex16("other-tab"))
    assert eal.verified_action_ref(tmp_path, fx["conf"], wrong_tab_obs) is None

    wrong_order_obs = dict(fx["observations"])
    wrong_order_obs[fx["obs_before"]["observation_id"]] = dict(fx["obs_before"], seq=3, recording_t=2.1)
    assert eal.verified_action_ref(tmp_path, fx["conf"], wrong_order_obs) is None

    wrong_session_obs = dict(fx["observations"])
    wrong_session_obs[fx["obs_after"]["observation_id"]] = dict(fx["obs_after"], session_hash=_hex16("foreign-sess"))
    assert eal.verified_action_ref(tmp_path, fx["conf"], wrong_session_obs) is None

    conflicted_obs = dict(fx["observations"])
    conflicted_obs[fx["obs_click"]["observation_id"]] = None
    assert eal.verified_action_ref(tmp_path, fx["conf"], conflicted_obs) is None


def test_rejects_holds_idle_movement_navigation_only_ambiguous_and_path_traversal(tmp_path):
    session_hash = _hex16("sess-guards")
    tab_hash = _hex16(f"{session_hash}:화폐")

    folder_hold = "c" * 32
    _write_ui_frame(tmp_path, folder_hold, 0, _make_frame(101), t=1.9, buttons=["mouse_left"], context=["inventory", "stash"])
    _, row_hold, _, digest_hold = _write_ui_frame(tmp_path, folder_hold, 1, _make_frame(102), t=2.0, buttons=["mouse_left"], context=["inventory", "stash"])

    folder_idle = "d" * 32
    _, row_idle, _, digest_idle = _write_ui_frame(tmp_path, folder_idle, 0, _make_frame(103), t=2.0, buttons=[], context=["inventory", "stash"])

    folder_move = "e" * 32
    _, row_move, _, digest_move = _write_session_frame(tmp_path, folder_move, 0, _make_frame(104), t=2.0, actions=["move_up", "mouse_left"])

    obs_b = _obs_row(_hex16("gb"), session_hash=session_hash, seq=1, recording_t=1.0, iso_time="2026-12-23T10:05:01+09:00", tab_hash=tab_hash, exalted_count=10)
    obs_c = _obs_row(_hex16("gc"), session_hash=session_hash, seq=2, recording_t=2.0, iso_time="2026-12-23T10:05:02+09:00", tab_hash=tab_hash, exalted_count=11, corroborated=False, corroboration_frames=1)
    obs_a = _obs_row(_hex16("ga"), session_hash=session_hash, seq=3, recording_t=2.5, iso_time="2026-12-23T10:05:02.500+09:00", tab_hash=tab_hash, exalted_count=11)
    obs_map = {r["observation_id"]: r for r in (obs_b, obs_c, obs_a)}

    for label, ds, folder, frame_rel, row_obj, dig in (
        ("hold", "ui_recordings", folder_hold, "frames/00000001.jpg", row_hold, digest_hold),
        ("idle", "ui_recordings", folder_idle, "frames/00000000.jpg", row_idle, digest_idle),
        ("move", "sessions", folder_move, "frames/frame_00000000.jpg", row_move, digest_move),
    ):
        case_root = tmp_path / f"case_{label}"
        case_root.mkdir()
        src_ds = tmp_path / ds / folder
        dst_ds = case_root / ds / folder
        dst_ds.parent.mkdir(parents=True, exist_ok=True)
        os.rename(src_ds, dst_ds)
        ref = eal.build_action_ref(
            recording_session_hash=session_hash,
            action_frame_digest=dig,
            recording_t=2.0,
            captured_at="2026-12-23T10:05:02+09:00",
            dataset=ds,
            folder=folder,
            frame=frame_rel,
            manifest_row_digest=eal.manifest_row_digest(row_obj),
            action_kind="panel_click",
            context="inventory+stash",
            observation_id=obs_c["observation_id"],
        )
        assert eal.append_action_ref(case_root, ref) is not None
        conf = _make_confirmation(ref, before_id=obs_b["observation_id"], after_id=obs_a["observation_id"])
        assert eal.verified_action_ref(case_root, conf, obs_map) is None, f"should reject {label}"

    fx = _build_valid_panel_fixture(tmp_path / "ambig_root")
    ambig_root = tmp_path / "ambig_root"
    assert eal.verified_action_ref(ambig_root, fx["conf"], fx["observations"]) is not None

    ref_path = ambig_root / eal.ACTION_REFS_FILENAME
    dup_ref = dict(fx["ref"], action_observation_id="1" * 32)
    with ref_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dup_ref) + "\n")
    assert eal.verified_action_ref(ambig_root, fx["conf"], fx["observations"]) is None

    trav_ref = dict(fx["ref"], folder="..\\outside")
    ref_path.write_text(json.dumps(trav_ref) + "\n", encoding="utf-8")
    assert eal.verified_action_ref(ambig_root, fx["conf"], fx["observations"]) is None

    trav_frame_ref = dict(fx["ref"], frame="frames/../../secret.jpg")
    ref_path.write_text(json.dumps(trav_frame_ref) + "\n", encoding="utf-8")
    assert eal.verified_action_ref(ambig_root, fx["conf"], fx["observations"]) is None

    nav_obs = dict(fx["obs_click"], event="stash_observation", insufficiency=["navigation_only", "single_tab_only"])
    nav_map = dict(fx["observations"])
    nav_map[fx["obs_click"]["observation_id"]] = nav_obs
    ref_path.write_text(json.dumps(fx["ref"]) + "\n", encoding="utf-8")
    assert eal.verified_action_ref(ambig_root, fx["conf"], nav_map) is None


def test_atomic_bounded_append_dedup_and_no_forbidden_imports_or_calls(tmp_path):
    session_hash = _hex16("bounded-sess")
    for idx in range(6):
        ref = eal.build_action_ref(
            recording_session_hash=session_hash,
            action_frame_digest=_hex64(f"jpg-{idx}"),
            recording_t=float(idx + 1),
            captured_at="2026-12-23T10:05:00+09:00",
            dataset="ui_recordings",
            folder="a" * 32,
            frame=f"frames/{idx:08d}.jpg",
            manifest_row_digest=_hex64(f"row-{idx}"),
            action_kind="panel_click",
            context="inventory+stash",
            observation_id=_hex16(f"obs-{idx}"),
        )
        assert eal.append_action_ref(tmp_path, ref, max_rows=3) is not None

    rows = _read_jsonl(tmp_path / eal.ACTION_REFS_FILENAME)
    assert len(rows) == 3
    assert [r["frame"] for r in rows] == ["frames/00000003.jpg", "frames/00000004.jpg", "frames/00000005.jpg"]

    conflict = dict(rows[-1], action_observation_id="9" * 32)
    assert eal.append_action_ref(tmp_path, conflict, max_rows=3) is None


def test_loot_click_verification_rejects_spend_and_non_exalted_and_v2_heldout(tmp_path):
    session_hash = _hex16("loot-verify-sess")
    tab_hash = _hex16(f"{session_hash}:화폐")
    folder = "f" * 32
    f_before = _make_frame(112)
    f_loot = _make_frame(128)
    _write_ui_frame(tmp_path, folder, 0, f_before, t=1.5, buttons=[], context=["loot_before"])
    _, row_loot, _, loot_digest = _write_ui_frame(
        tmp_path,
        folder,
        1,
        f_loot,
        t=2.0,
        buttons=["mouse_left"],
        context=["loot_click"],
        label_xywh=[480, 260, 70, 16],
    )

    obs_before = _obs_row(
        _hex16("lb"),
        session_hash=session_hash,
        seq=1,
        recording_t=1.0,
        iso_time="2026-12-23T10:05:01+09:00",
        tab_hash=tab_hash,
        exalted_count=10,
    )
    obs_loot = _obs_row(
        _hex16("ll"),
        session_hash=session_hash,
        seq=2,
        recording_t=2.0,
        iso_time="2026-12-23T10:05:02+09:00",
        event="loot_label_observation",
        tab_hash=None,
        stash_kind="none",
        tab_kind="none",
        currency="exalted",
        exalted_count=None,
        corroborated=False,
        corroboration_frames=0,
        gear_unchanged=None,
        insufficiency=["ground_label_only", "pickup_unconfirmed", "settlement_unconfirmed"],
        loot_category="currency",
    )
    obs_after = _obs_row(
        _hex16("la"),
        session_hash=session_hash,
        seq=3,
        recording_t=4.0,
        iso_time="2026-12-23T10:05:04+09:00",
        tab_hash=tab_hash,
        exalted_count=11,
    )
    obs_map = {r["observation_id"]: r for r in (obs_before, obs_loot, obs_after)}

    ref = eal.build_action_ref(
        recording_session_hash=session_hash,
        action_frame_digest=loot_digest,
        recording_t=2.0,
        captured_at="2026-12-23T10:05:02+09:00",
        dataset="ui_recordings",
        folder=folder,
        frame="frames/00000001.jpg",
        manifest_row_digest=eal.manifest_row_digest(row_loot),
        action_kind="loot_click",
        context="loot_click",
        observation_id=obs_loot["observation_id"],
    )
    assert eal.append_action_ref(tmp_path, ref) is not None

    conf_gain = _make_confirmation(
        ref,
        before_id=obs_before["observation_id"],
        after_id=obs_after["observation_id"],
        direction="gain",
        source_kind="monster_drop",
    )
    verified = eal.verified_action_ref(tmp_path, conf_gain, obs_map)
    assert verified is not None
    assert verified["action_kind"] == "loot_click"
    assert verified["action_frame_digest"] == loot_digest

    conf_spend = _make_confirmation(
        ref,
        before_id=obs_before["observation_id"],
        after_id=obs_after["observation_id"],
        direction="spend",
        source_kind="crafting",
        balance_before=10,
        balance_after=11,
    )
    assert eal.verified_action_ref(tmp_path, conf_spend, obs_map) is None

    non_exalted_map = dict(obs_map)
    non_exalted_map[obs_loot["observation_id"]] = dict(obs_loot, currency="divine")
    assert eal.verified_action_ref(tmp_path, conf_gain, non_exalted_map) is None

    colliding_pixel_map = dict(obs_map)
    colliding_pixel_map[obs_loot["observation_id"]] = dict(obs_loot, frame_digest=loot_digest)
    assert eal.verified_action_ref(tmp_path, conf_gain, colliding_pixel_map) is None

    v2_dir = tmp_path / "vision_exam_v2"
    v2_dir.mkdir(parents=True)
    part_dir = v2_dir / "part0" / "frames"
    part_dir.mkdir(parents=True)
    _, _, _, _ = _write_session_frame(tmp_path, "dummy_v2", 0, _make_frame(99), t=1.0, actions=["dodge"])
    (part_dir / "frame_00000000.jpg").write_bytes((tmp_path / "sessions" / "dummy_v2" / "frames" / "frame_00000000.jpg").read_bytes())
    (v2_dir / "part0" / "manifest.jsonl").write_bytes((tmp_path / "sessions" / "dummy_v2" / "manifest.jsonl").read_bytes())
    from play_runtime import vision_exam, vision_exam_v2
    part_index = vision_exam._scan(v2_dir, ["part0"])
    state = {
        "parts": [
            {
                "name": "part0",
                "events": 1,
                "methods": {"roll": 1, "walk": 0, "escape_shot": 0},
                "excluded": [loot_digest],
                "index": part_index,
            }
        ]
    }
    vision_exam_v2._write(
        v2_dir / "selection.json",
        {"state": state, "sha256": vision_exam._digest(vision_exam_v2._encode(state))},
    )
    assert eal.verified_action_ref(tmp_path, conf_gain, obs_map) is None


def test_economy_action_link_has_no_forbidden_imports_or_calls():

    source_path = Path(eal.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    forbidden_modules = {
        "urllib", "requests", "http", "socket", "ctypes", "pyperclip",
        "pyautogui", "pynput", "win32api", "win32gui", "win32con", "win32clipboard",
    }
    forbidden_names = {
        "SendInput", "mouse_event", "keybd_event", "SetCursorPos",
        "call_worker", "urlopen", "OpenClipboard", "GetClipboardData",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_modules
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            assert mod not in forbidden_modules
            assert not (node.module or "").endswith("computer")
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden_names
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_names
