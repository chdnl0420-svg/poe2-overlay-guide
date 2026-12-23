from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import threading
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

try:
    import torch
except ImportError:
    torch = None

from play_runtime import demo_recording as demo
from play_runtime import economy_action_link as eal
from play_runtime import economy_evidence as econ
from play_runtime import exalted_confirmations as ec
from play_runtime import exalted_rewards as er
from play_runtime import vision_companions as companions


_NEED_TORCH = pytest.mark.skipif(
    torch is None,
    reason="requires local torch environment",
)


def _textured_frame(seed: int, *, accent: tuple[int, int, int] = (70, 140, 210)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = rng.integers(20, 75, size=(576, 960, 3), dtype=np.uint8)
    frame[140:230, 500:780] = accent
    frame[280:460, 520:880] = (
        int((accent[0] + seed * 7) % 200) + 30,
        int((accent[1] + seed * 11) % 200) + 30,
        int((accent[2] + seed * 13) % 200) + 30,
    )
    frame[260:276, 480:550] = (40, 225, 240)
    return frame


def _encode_jpg(frame: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict], *, append: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _write_baseline(
    root: Path,
    *,
    reported_count: int,
    recorded_at: str,
    account: str = "acct1",
    league: str = "Dawn",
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


def _write_background_ui_recordings(training_root: Path) -> None:
    rec_root = training_root / "ui_recordings"
    rec_root.mkdir(parents=True, exist_ok=True)
    seed = 5000
    for idx, folder_name in enumerate(("bg_inv_alpha", "bg_inv_beta")):
        folder = rec_root / folder_name
        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for step in range(3):
            frame = _textured_frame(seed, accent=(45 + idx * 40, 90 + step * 25, 160))
            seed += 1
            rel = f"frames/{step:08d}.jpg"
            (folder / rel).write_bytes(_encode_jpg(frame))
            rows.append(
                {
                    "t": 1.0 + idx * 10.0 + step * 0.2,
                    "cursor": [0.72 + step * 0.02, 0.45],
                    "buttons": [],
                    "ctrl": False,
                    "frame": rel,
                    "context": ["inventory"],
                }
            )
        _write_jsonl(folder / "manifest.jsonl", rows)


def _setup_isolated_companion_env(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("POE2_COMPANION_DEVICE", "cpu")
    base = tmp_path / "Poe2Guide"
    py = base / "detector-lab/.venv/Scripts/pythonw.exe"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_bytes(b"")
    torch_init = base / "detector-lab/.venv/Lib/site-packages/torch/__init__.py"
    torch_init.parent.mkdir(parents=True, exist_ok=True)
    torch_init.write_text("", encoding="utf-8")
    tv_init = base / "vision-policy/packages/torchvision/__init__.py"
    tv_init.parent.mkdir(parents=True, exist_ok=True)
    tv_init.write_text("", encoding="utf-8")
    training = base / "training"
    training.mkdir(parents=True, exist_ok=True)
    sess = training / "sessions" / "sess_idle_01"
    sess.mkdir(parents=True, exist_ok=True)
    (sess / "manifest.jsonl").write_text('{"t":1.0}\n', encoding="utf-8")
    monkeypatch.setattr(companions.sys, "platform", "win32")
    return training


def _make_confirmation(
    *,
    event_id: str,
    transaction_id: str,
    provenance_id: str,
    direction: str,
    balance_before: int,
    balance_after: int,
    verified_amount: int,
    confirmed_at: str,
    before_obs_id: str,
    after_obs_id: str,
    ref: dict,
    source_kind: str,
    evidence_kind: str,
    account_id: str = "acct1",
    league: str = "Dawn",
    character_id: str = "ranger_a",
    source_extra: dict | None = None,
    action_overrides: dict | None = None,
) -> dict:
    src = {"provenance_id": provenance_id, "kind": source_kind}
    if source_extra:
        src.update(source_extra)
    fe = {
        "evidence_id": f"fe-{event_id}",
        "evidence_kind": evidence_kind,
        "finalized": True,
        "user_confirmed": True,
        "confirmed_at": confirmed_at,
        "currency_name": "Exalted Orb",
        "amount": verified_amount,
    }
    if direction == "spend":
        fe["consumed"] = True
        fe["is_withdrawal"] = False
    else:
        fe["is_redeposit"] = False
        fe["from_own_stash"] = False
        fe["from_other_character"] = False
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
        "evidence_mode": "personal_tab_observations",
        "currency_name": "Exalted Orb",
        "direction": direction,
        "balance_before": balance_before,
        "balance_after": balance_after,
        "verified_amount": verified_amount,
        "before_observation_id": before_obs_id,
        "after_observation_id": after_obs_id,
        "confirmed_action": True,
        "action_observation_id": ref["action_observation_id"],
        "recording_session_hash": ref["recording_session_hash"],
        "action_frame_digest": ref["action_frame_digest"],
        "source_provenance": src,
        "final_evidence": fe,
    }
    if action_overrides:
        payload.update(action_overrides)
    return payload


def _drain_collector(collector: econ.EconomyEvidenceCollector) -> None:
    collector._queue.join()
    collector.close(timeout=5.0)
    assert collector.error_count == 0


def _capture_loot_gain_session(
    training_root: Path,
    *,
    session_id: str = "e2e-loot-session-1",
    before_count: int = 10,
    after_count: int = 12,
    loot_text: str = "Exalted Orb",
) -> dict:
    panel_counts = iter([before_count, before_count, after_count, after_count])

    def analyzer(kind, frame, prev_frame, panels, box):
        if kind == "loot":
            return {
                "ocr_rows": [{"text": loot_text, "x": 4, "y": 2, "w": 60, "h": 12}],
                "crop_box": box,
            }
        count = next(panel_counts)
        return {
            "stash_kind": "personal_stash",
            "raw_tab_name": "화폐",
            "observed_tabs_count": 1,
            "currency_read": ("Exalted Orb", count),
            "bag_occupied": 4,
            "bag_free": 56,
            "changed_stack_count": 0,
            "gear_unchanged": True,
            "gold_observed": None,
            "crop_box": None,
        }

    ui = demo._FutureUI(training_root)
    bot = Mock()
    bot.detect_ground_loot_label_candidates_bgr.return_value = [(480, 260, 70, 16)]
    noop = Mock()
    collector = econ.EconomyEvidenceCollector(
        training_root,
        analyzer=analyzer,
        panel_interval_sec=0.0,
        loot_interval_sec=0.0,
        session_id=session_id,
    )

    f_before_1 = _textured_frame(101, accent=(90, 130, 200))
    f_before_2 = _textured_frame(102, accent=(95, 135, 205))
    f_loot_before = _textured_frame(103, accent=(50, 90, 120))
    f_loot_click = _textured_frame(104, accent=(55, 95, 130))
    f_loot_after = _textured_frame(105, accent=(60, 100, 140))
    f_after_1 = _textured_frame(106, accent=(100, 145, 210))
    f_after_2 = _textured_frame(107, accent=(105, 150, 215))

    ui.sample(bot, f_before_1, 10.0, [0.74, 0.45], [], False, ["inventory", "stash"], noop)
    assert ui.last_saved_action is None
    assert collector.observe_panel(f_before_1, 10.0, ["inventory", "stash"], action_meta=ui.last_saved_action)

    ui.sample(bot, f_before_2, 10.3, [0.74, 0.46], [], False, ["inventory", "stash"], noop)
    assert ui.last_saved_action is None
    assert collector.observe_panel(f_before_2, 10.3, ["inventory", "stash"], action_meta=ui.last_saved_action)

    ui.sample(bot, f_loot_before, 10.9, [0.50, 0.46], [], False, [], noop)
    assert ui.last_saved_action is None

    ui.sample(bot, f_loot_click, 11.0, [515.0 / 960.0, 268.0 / 576.0], ["mouse_left"], False, [], noop)
    saved_action = ui.last_saved_action
    assert saved_action is not None
    assert ui.last_loot_box == (480, 260, 70, 16)
    assert collector.observe_loot(f_loot_click, 11.0, ui.last_loot_box, action_meta=saved_action)

    ui.sample(bot, f_loot_after, 11.1, [515.0 / 960.0, 268.0 / 576.0], [], False, [], noop)

    ui.sample(bot, f_after_1, 12.0, [0.74, 0.47], [], False, ["inventory", "stash"], noop)
    assert collector.observe_panel(f_after_1, 12.0, ["inventory", "stash"], action_meta=ui.last_saved_action)

    ui.sample(bot, f_after_2, 12.3, [0.74, 0.48], [], False, ["inventory", "stash"], noop)
    assert collector.observe_panel(f_after_2, 12.3, ["inventory", "stash"], action_meta=ui.last_saved_action)

    _drain_collector(collector)

    evidence_rows = _read_jsonl(training_root / econ.EVIDENCE_FILENAME)
    corr_rows = [
        r for r in evidence_rows
        if r.get("event") == "currency_observation"
        and r.get("session_hash") == collector.session_hash
        and r.get("corroborated") is True
    ]
    before_obs = next(r for r in corr_rows if r.get("exalted_count") == before_count)
    after_obs = next(r for r in corr_rows if r.get("exalted_count") == after_count)
    refs = _read_jsonl(training_root / eal.ACTION_REFS_FILENAME)
    action_path = training_root / saved_action["dataset"] / saved_action["folder"] / saved_action["frame"]
    stored_bytes = action_path.read_bytes()
    stored_sha256 = hashlib.sha256(stored_bytes).hexdigest()
    masked_pixel_sha256 = econ.frame_fingerprint(f_loot_click)

    return {
        "session_hash": collector.session_hash,
        "ui_folder": ui.folder,
        "action_path": action_path,
        "stored_sha256": stored_sha256,
        "masked_pixel_sha256": masked_pixel_sha256,
        "before_obs": before_obs,
        "after_obs": after_obs,
        "evidence_rows": evidence_rows,
        "refs": refs,
        "ref": refs[-1] if refs else None,
    }


def _capture_panel_click_session(
    training_root: Path,
    *,
    session_id: str = "e2e-panel-session-1",
    before_count: int = 10,
    after_count: int = 9,
    stash_kind: str = "personal_stash",
    gear_unchanged: bool = True,
) -> dict:
    panel_steps = iter([
        (before_count, True, "personal_stash"),
        (before_count, True, "personal_stash"),
        (after_count, gear_unchanged, stash_kind),
        (after_count, True, "personal_stash"),
    ])

    def analyzer(kind, frame, prev_frame, panels, box):
        count, gear_ok, s_kind = next(panel_steps)
        return {
            "stash_kind": s_kind,
            "raw_tab_name": "화폐",
            "observed_tabs_count": 1,
            "currency_read": ("Exalted Orb", count),
            "bag_occupied": 4,
            "bag_free": 56,
            "changed_stack_count": 0,
            "gear_unchanged": gear_ok,
            "gold_observed": None,
            "crop_box": None,
        }

    ui = demo._FutureUI(training_root)
    bot = Mock()
    noop = Mock()
    collector = econ.EconomyEvidenceCollector(
        training_root,
        analyzer=analyzer,
        panel_interval_sec=0.0,
        loot_interval_sec=0.0,
        session_id=session_id,
    )

    f_before_1 = _textured_frame(201, accent=(120, 90, 200))
    f_before_2 = _textured_frame(202, accent=(125, 95, 205))
    f_click = _textured_frame(203, accent=(180, 120, 60))
    f_after = _textured_frame(204, accent=(130, 100, 210))

    ui.sample(bot, f_before_1, 20.0, [0.76, 0.45], [], False, ["inventory", "stash"], noop)
    assert collector.observe_panel(f_before_1, 20.0, ["inventory", "stash"], action_meta=ui.last_saved_action)

    ui.sample(bot, f_before_2, 20.3, [0.76, 0.46], [], False, ["inventory", "stash"], noop)
    assert collector.observe_panel(f_before_2, 20.3, ["inventory", "stash"], action_meta=ui.last_saved_action)

    ui.sample(bot, f_click, 21.0, [0.78, 0.50], ["mouse_left"], False, ["inventory", "stash"], noop)
    saved_action = ui.last_saved_action
    assert saved_action is not None
    assert saved_action["action_kind"] == "panel_click"
    assert collector.observe_panel(f_click, 21.0, ["inventory", "stash"], action_meta=saved_action)

    ui.sample(bot, f_after, 21.4, [0.78, 0.50], [], False, ["inventory", "stash"], noop)
    assert collector.observe_panel(f_after, 21.4, ["inventory", "stash"], action_meta=ui.last_saved_action)

    _drain_collector(collector)

    evidence_rows = _read_jsonl(training_root / econ.EVIDENCE_FILENAME)
    corr_rows = [
        r for r in evidence_rows
        if r.get("event") == "currency_observation"
        and r.get("session_hash") == collector.session_hash
        and r.get("corroborated") is True
    ]
    before_obs = next(r for r in corr_rows if r.get("exalted_count") == before_count)
    after_obs = next((r for r in corr_rows if r.get("exalted_count") == after_count), None)
    refs = _read_jsonl(training_root / eal.ACTION_REFS_FILENAME)
    action_path = training_root / saved_action["dataset"] / saved_action["folder"] / saved_action["frame"]
    stored_sha256 = hashlib.sha256(action_path.read_bytes()).hexdigest()
    masked_pixel_sha256 = econ.frame_fingerprint(f_click)

    return {
        "session_hash": collector.session_hash,
        "ui_folder": ui.folder,
        "action_path": action_path,
        "stored_sha256": stored_sha256,
        "masked_pixel_sha256": masked_pixel_sha256,
        "before_obs": before_obs,
        "after_obs": after_obs,
        "evidence_rows": evidence_rows,
        "refs": refs,
        "ref": refs[-1] if refs else None,
    }


@_NEED_TORCH
def test_e2e_genuine_loot_click_delayed_confirmation_ui_outcome_once_and_companion_rerun(tmp_path, monkeypatch):
    from play_runtime import vision_policy
    from play_runtime import vision_ui_exam as uie

    training_root = _setup_isolated_companion_env(tmp_path, monkeypatch)
    baseline_time = (datetime.now().astimezone() - timedelta(minutes=10)).isoformat(timespec="seconds")
    _write_baseline(training_root, reported_count=10, recorded_at=baseline_time)
    _write_background_ui_recordings(training_root)

    captured = _capture_loot_gain_session(training_root, before_count=10, after_count=12)
    ref = captured["ref"]
    assert ref is not None
    assert ref["dataset"] == "ui_recordings"
    assert ref["action_kind"] == "loot_click"
    assert ref["action_frame_digest"] == captured["stored_sha256"]
    assert captured["stored_sha256"] != captured["masked_pixel_sha256"]

    initial_combat = er.evaluate_evidence(training_root, current_league="Dawn")
    assert initial_combat == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
    assert not (training_root / er.UI_ECONOMY_WEIGHTS_FILENAME).exists()

    worker_calls: list[str] = []

    def real_ui_worker(script: Path, root: Path, task_out: Path, cancel, *, device="cpu", timeout=180.0):
        worker_calls.append(script.name)
        if script.name == "vision_ui_exam.py":
            uie.run(root, task_out, device="cpu")
            return {"ok": True}
        task_out.mkdir(parents=True, exist_ok=True)
        (task_out / "report.json").write_text(
            json.dumps({"status": "insufficient", "independent_recordings": 1}),
            encoding="utf-8",
        )
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", real_ui_worker)

    first_run = companions.run_companions(training_root, threading.Event(), device="cpu")
    assert worker_calls == ["vision_ui_exam.py", "vision_nav_exam.py", "vision_quest_exam.py"]
    assert first_run["ui"]["status"] == "ran"
    ui_out = Path(first_run["ui"]["out"])
    summary_before = json.loads((ui_out / "summary.json").read_text(encoding="utf-8"))
    assert summary_before["economy"]["applied_events"] == 0
    assert summary_before["economy"]["net_points"] == 0

    worker_calls.clear()
    second_run = companions.run_companions(training_root, threading.Event(), device="cpu")
    assert worker_calls == []
    assert second_run["ui"]["status"] == "reused"
    assert second_run["navigation"]["status"] == "reused"
    assert second_run["quest"]["status"] == "reused"

    confirmed_at = (
        datetime.fromisoformat(captured["after_obs"]["time"]) + timedelta(seconds=5)
    ).isoformat(timespec="seconds")
    confirmation = _make_confirmation(
        event_id="ev-loot-gain-1",
        transaction_id="tx-loot-gain-1",
        provenance_id="prov-loot-gain-1",
        direction="gain",
        balance_before=10,
        balance_after=12,
        verified_amount=2,
        confirmed_at=confirmed_at,
        before_obs_id=captured["before_obs"]["observation_id"],
        after_obs_id=captured["after_obs"]["observation_id"],
        ref=ref,
        source_kind="monster_drop",
        evidence_kind="earned_drop_receipt",
    )
    obs_by_id = {r["observation_id"]: r for r in captured["evidence_rows"] if "observation_id" in r}
    verified_ref = eal.verified_action_ref(training_root, confirmation, obs_by_id)
    assert verified_ref is not None
    assert verified_ref["action_frame_digest"] == captured["stored_sha256"]
    assert verified_ref["action_frame_digest"] != captured["masked_pixel_sha256"]

    _write_jsonl(training_root / ec.CONFIRMATIONS_FILENAME, [confirmation])
    combat_sidecar = er.evaluate_evidence(training_root, current_league="Dawn")
    assert combat_sidecar == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {},
        "total_points": 0,
    }
    assert vision_policy._economy_weights(training_root) == {}

    ui_sidecar_path = training_root / er.UI_ECONOMY_WEIGHTS_FILENAME
    ui_sidecar = json.loads(ui_sidecar_path.read_text(encoding="utf-8"))
    assert ui_sidecar == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {captured["stored_sha256"]: 2000},
        "total_points": 2000,
    }
    assert captured["masked_pixel_sha256"] not in ui_sidecar["points_by_digest"]

    worker_calls.clear()
    after_confirm = companions.run_companions(training_root, threading.Event(), device="cpu")
    assert worker_calls == ["vision_ui_exam.py"]
    assert after_confirm["ui"]["status"] == "ran"
    assert after_confirm["navigation"]["status"] == "reused"
    assert after_confirm["quest"]["status"] == "reused"

    summary_after = json.loads((ui_out / "summary.json").read_text(encoding="utf-8"))
    assert summary_after["economy"]["sidecar_status"] == "valid"
    assert summary_after["economy"]["applied_events"] == 1
    assert summary_after["economy"]["positive_events"] == 1
    assert summary_after["economy"]["negative_events"] == 0
    assert summary_after["economy"]["net_points"] == 2000
    assert summary_after["economy"]["applied_digests"] == [captured["stored_sha256"]]
    assert summary_after["economy"]["scored_digests"] == [captured["stored_sha256"]]
    assert summary_after["economy"]["rejected_stale"] == 0

    worker_calls.clear()
    recheck_companions = companions.run_companions(training_root, threading.Event(), device="cpu")
    assert worker_calls == []
    assert recheck_companions["ui"]["status"] == "reused"

    repeat_summary = uie.run(training_root / "ui_recordings", ui_out, device="cpu")
    assert repeat_summary["economy"]["applied_events"] == 0
    assert repeat_summary["economy"]["net_points"] == 0
    assert repeat_summary["economy"]["rejected_stale"] == 1
    assert repeat_summary["economy"]["applied_digests"] == []
    assert repeat_summary["economy"]["scored_digests"] == [captured["stored_sha256"]]


@_NEED_TORCH
def test_e2e_genuine_panel_click_signed_spend_and_no_combat_leakage(tmp_path, monkeypatch):
    from play_runtime import vision_policy
    from play_runtime import vision_ui_exam as uie

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    training_root = tmp_path / "training"
    training_root.mkdir(parents=True)
    baseline_time = (datetime.now().astimezone() - timedelta(minutes=10)).isoformat(timespec="seconds")
    _write_baseline(training_root, reported_count=10, recorded_at=baseline_time)
    _write_background_ui_recordings(training_root)

    captured = _capture_panel_click_session(training_root, before_count=10, after_count=9)
    ref = captured["ref"]
    assert ref is not None
    assert ref["action_kind"] == "panel_click"
    assert ref["action_frame_digest"] == captured["stored_sha256"]
    assert captured["stored_sha256"] != captured["masked_pixel_sha256"]

    confirmed_at = (
        datetime.fromisoformat(captured["after_obs"]["time"]) + timedelta(seconds=5)
    ).isoformat(timespec="seconds")
    confirmation = _make_confirmation(
        event_id="ev-panel-spend-1",
        transaction_id="tx-panel-spend-1",
        provenance_id="prov-panel-spend-1",
        direction="spend",
        balance_before=10,
        balance_after=9,
        verified_amount=1,
        confirmed_at=confirmed_at,
        before_obs_id=captured["before_obs"]["observation_id"],
        after_obs_id=captured["after_obs"]["observation_id"],
        ref=ref,
        source_kind="crafting",
        evidence_kind="finalized_consumption",
    )
    _write_jsonl(training_root / ec.CONFIRMATIONS_FILENAME, [confirmation])

    combat_sidecar = er.evaluate_evidence(training_root, current_league="Dawn")
    assert combat_sidecar["points_by_digest"] == {}
    assert combat_sidecar["total_points"] == 0
    assert vision_policy._economy_weights(training_root) == {}

    ui_sidecar = json.loads((training_root / er.UI_ECONOMY_WEIGHTS_FILENAME).read_text(encoding="utf-8"))
    assert ui_sidecar == {
        "version": 1,
        "points_per_exalted": 1000,
        "points_by_digest": {captured["stored_sha256"]: -1000},
        "total_points": -1000,
    }

    ui_out = tmp_path / "ui_out"
    first = uie.run(training_root / "ui_recordings", ui_out, device="cpu")
    assert first["economy"]["applied_events"] == 1
    assert first["economy"]["negative_events"] == 1
    assert first["economy"]["net_points"] == -1000
    assert first["economy"]["applied_digests"] == [captured["stored_sha256"]]

    second = uie.run(training_root / "ui_recordings", ui_out, device="cpu")
    assert second["economy"]["applied_events"] == 0
    assert second["economy"]["net_points"] == 0
    assert second["economy"]["rejected_stale"] == 1


def test_e2e_tampered_image_blocks_initial_and_revokes_prior_attribution(tmp_path):
    root_before = tmp_path / "tamper_before"
    root_before.mkdir()
    baseline_time = (datetime.now().astimezone() - timedelta(minutes=10)).isoformat(timespec="seconds")
    _write_baseline(root_before, reported_count=10, recorded_at=baseline_time)

    cap1 = _capture_loot_gain_session(root_before, session_id="sess-tamper-1", before_count=10, after_count=11)
    tampered_bytes = _encode_jpg(_textured_frame(999, accent=(240, 20, 20)))
    assert hashlib.sha256(tampered_bytes).hexdigest() != cap1["stored_sha256"]
    cap1["action_path"].write_bytes(tampered_bytes)
    tampered_sha256 = hashlib.sha256(tampered_bytes).hexdigest()

    confirmed_at = (
        datetime.fromisoformat(cap1["after_obs"]["time"]) + timedelta(seconds=5)
    ).isoformat(timespec="seconds")
    conf1 = _make_confirmation(
        event_id="ev-tamper-1",
        transaction_id="tx-tamper-1",
        provenance_id="prov-tamper-1",
        direction="gain",
        balance_before=10,
        balance_after=11,
        verified_amount=1,
        confirmed_at=confirmed_at,
        before_obs_id=cap1["before_obs"]["observation_id"],
        after_obs_id=cap1["after_obs"]["observation_id"],
        ref=cap1["ref"],
        source_kind="monster_drop",
        evidence_kind="earned_drop_receipt",
    )
    conf1_rehashed = _make_confirmation(
        event_id="ev-tamper-1b",
        transaction_id="tx-tamper-1b",
        provenance_id="prov-tamper-1b",
        direction="gain",
        balance_before=10,
        balance_after=11,
        verified_amount=1,
        confirmed_at=confirmed_at,
        before_obs_id=cap1["before_obs"]["observation_id"],
        after_obs_id=cap1["after_obs"]["observation_id"],
        ref=cap1["ref"],
        source_kind="monster_drop",
        evidence_kind="earned_drop_receipt",
        action_overrides={"action_frame_digest": tampered_sha256},
    )
    obs1 = {r["observation_id"]: r for r in cap1["evidence_rows"] if "observation_id" in r}
    assert eal.verified_action_ref(root_before, conf1, obs1) is None
    assert eal.verified_action_ref(root_before, conf1_rehashed, obs1) is None

    _write_jsonl(root_before / ec.CONFIRMATIONS_FILENAME, [conf1, conf1_rehashed])
    combat1 = er.evaluate_evidence(root_before, current_league="Dawn")
    assert combat1["points_by_digest"] == {}
    assert combat1["total_points"] == 0
    assert not (root_before / er.UI_ECONOMY_WEIGHTS_FILENAME).exists()

    root_after = tmp_path / "tamper_after"
    root_after.mkdir()
    _write_baseline(root_after, reported_count=10, recorded_at=baseline_time)
    cap2 = _capture_loot_gain_session(root_after, session_id="sess-tamper-2", before_count=10, after_count=11)
    confirmed_at2 = (
        datetime.fromisoformat(cap2["after_obs"]["time"]) + timedelta(seconds=5)
    ).isoformat(timespec="seconds")
    conf2 = _make_confirmation(
        event_id="ev-tamper-2",
        transaction_id="tx-tamper-2",
        provenance_id="prov-tamper-2",
        direction="gain",
        balance_before=10,
        balance_after=11,
        verified_amount=1,
        confirmed_at=confirmed_at2,
        before_obs_id=cap2["before_obs"]["observation_id"],
        after_obs_id=cap2["after_obs"]["observation_id"],
        ref=cap2["ref"],
        source_kind="monster_drop",
        evidence_kind="earned_drop_receipt",
    )
    _write_jsonl(root_after / ec.CONFIRMATIONS_FILENAME, [conf2])
    er.evaluate_evidence(root_after, current_league="Dawn")
    ui_sidecar_path = root_after / er.UI_ECONOMY_WEIGHTS_FILENAME
    assert json.loads(ui_sidecar_path.read_text(encoding="utf-8"))["points_by_digest"] == {
        cap2["stored_sha256"]: 1000
    }

    cap2["action_path"].write_bytes(tampered_bytes)
    er.evaluate_evidence(root_after, current_league="Dawn")
    revoked = json.loads(ui_sidecar_path.read_text(encoding="utf-8"))
    assert revoked["points_by_digest"] == {}
    assert revoked["total_points"] == 0


def test_e2e_masked_pixel_hash_and_unrelated_actions_cannot_create_attribution(tmp_path):
    baseline_time = (datetime.now().astimezone() - timedelta(minutes=10)).isoformat(timespec="seconds")

    root_masked = tmp_path / "masked_hash"
    root_masked.mkdir()
    _write_baseline(root_masked, reported_count=10, recorded_at=baseline_time)
    cap = _capture_loot_gain_session(root_masked, session_id="sess-masked", before_count=10, after_count=11)
    confirmed_at = (
        datetime.fromisoformat(cap["after_obs"]["time"]) + timedelta(seconds=5)
    ).isoformat(timespec="seconds")
    conf_masked = _make_confirmation(
        event_id="ev-masked-1",
        transaction_id="tx-masked-1",
        provenance_id="prov-masked-1",
        direction="gain",
        balance_before=10,
        balance_after=11,
        verified_amount=1,
        confirmed_at=confirmed_at,
        before_obs_id=cap["before_obs"]["observation_id"],
        after_obs_id=cap["after_obs"]["observation_id"],
        ref=cap["ref"],
        source_kind="monster_drop",
        evidence_kind="earned_drop_receipt",
        action_overrides={"action_frame_digest": cap["masked_pixel_sha256"]},
    )
    _write_jsonl(root_masked / ec.CONFIRMATIONS_FILENAME, [conf_masked])
    combat = er.evaluate_evidence(root_masked, current_league="Dawn")
    assert combat["points_by_digest"] == {}
    assert not (root_masked / er.UI_ECONOMY_WEIGHTS_FILENAME).exists()

    root_unrelated = tmp_path / "unrelated_actions"
    root_unrelated.mkdir()
    ui = demo._FutureUI(root_unrelated)
    bot = Mock()
    noop = Mock()
    f1 = _textured_frame(301)
    f2 = _textured_frame(302)
    f3 = _textured_frame(303)
    ui.sample(bot, f1, 1.0, [0.75, 0.45], [], False, ["inventory", "stash"], noop)
    assert ui.last_saved_action is None
    ui.sample(bot, f2, 1.1, [0.75, 0.45], ["mouse_left"], False, ["inventory", "stash"], noop)
    assert ui.last_saved_action is not None
    ui.sample(bot, f3, 1.2, [0.75, 0.45], ["mouse_left"], False, ["inventory", "stash"], noop)
    assert ui.last_saved_action is None

    root_chaos = tmp_path / "non_exalted_loot"
    root_chaos.mkdir()
    cap_chaos = _capture_loot_gain_session(
        root_chaos,
        session_id="sess-chaos",
        before_count=10,
        after_count=11,
        loot_text="Chaos Orb",
    )
    assert cap_chaos["refs"] == []

    root_guild = tmp_path / "guild_click"
    root_guild.mkdir()
    cap_guild = _capture_panel_click_session(
        root_guild,
        session_id="sess-guild",
        before_count=10,
        after_count=9,
        stash_kind="guild_stash",
    )
    assert cap_guild["refs"] == []

    root_wrong_dir = tmp_path / "loot_with_spend"
    root_wrong_dir.mkdir()
    _write_baseline(root_wrong_dir, reported_count=10, recorded_at=baseline_time)
    cap_wd = _capture_loot_gain_session(root_wrong_dir, session_id="sess-wd", before_count=10, after_count=9)
    conf_wd = _make_confirmation(
        event_id="ev-wd-1",
        transaction_id="tx-wd-1",
        provenance_id="prov-wd-1",
        direction="spend",
        balance_before=10,
        balance_after=9,
        verified_amount=1,
        confirmed_at=(datetime.fromisoformat(cap_wd["after_obs"]["time"]) + timedelta(seconds=5)).isoformat(timespec="seconds"),
        before_obs_id=cap_wd["before_obs"]["observation_id"],
        after_obs_id=cap_wd["after_obs"]["observation_id"],
        ref=cap_wd["ref"],
        source_kind="crafting",
        evidence_kind="finalized_consumption",
    )
    _write_jsonl(root_wrong_dir / ec.CONFIRMATIONS_FILENAME, [conf_wd])
    er.evaluate_evidence(root_wrong_dir, current_league="Dawn")
    assert not (root_wrong_dir / er.UI_ECONOMY_WEIGHTS_FILENAME).exists()

    root_oow = tmp_path / "out_of_window_click"
    root_oow.mkdir()
    _write_baseline(root_oow, reported_count=10, recorded_at=baseline_time)
    oow_counts = iter([10, 10, 11, 11])

    def oow_analyzer(kind, frame, prev_frame, panels, box):
        if kind == "loot":
            return {
                "ocr_rows": [{"text": "Exalted Orb", "x": 4, "y": 2, "w": 60, "h": 12}],
                "crop_box": box,
            }
        return {
            "stash_kind": "personal_stash",
            "raw_tab_name": "화폐",
            "observed_tabs_count": 1,
            "currency_read": ("Exalted Orb", next(oow_counts)),
            "bag_occupied": 4,
            "bag_free": 56,
            "changed_stack_count": 0,
            "gear_unchanged": True,
            "gold_observed": None,
            "crop_box": None,
        }

    oow_ui = demo._FutureUI(root_oow)
    oow_bot = Mock()
    oow_bot.detect_ground_loot_label_candidates_bgr.return_value = [(480, 260, 70, 16)]
    oow_collector = econ.EconomyEvidenceCollector(
        root_oow,
        analyzer=oow_analyzer,
        panel_interval_sec=0.0,
        loot_interval_sec=0.0,
        session_id="sess-oow",
    )
    for idx, t_val in enumerate((10.0, 10.3, 11.0, 11.3)):
        fr = _textured_frame(410 + idx)
        oow_ui.sample(oow_bot, fr, t_val, [0.75, 0.45], [], False, ["inventory", "stash"], noop)
        assert oow_collector.observe_panel(fr, t_val, ["inventory", "stash"], action_meta=oow_ui.last_saved_action)
    fr_late_before = _textured_frame(420)
    fr_late_click = _textured_frame(421)
    oow_ui.sample(oow_bot, fr_late_before, 12.9, [0.50, 0.46], [], False, [], noop)
    oow_ui.sample(oow_bot, fr_late_click, 13.0, [515.0 / 960.0, 268.0 / 576.0], ["mouse_left"], False, [], noop)
    assert oow_ui.last_saved_action is not None
    assert oow_collector.observe_loot(fr_late_click, 13.0, oow_ui.last_loot_box, action_meta=oow_ui.last_saved_action)
    _drain_collector(oow_collector)

    oow_ev = _read_jsonl(root_oow / econ.EVIDENCE_FILENAME)
    oow_corr = [r for r in oow_ev if r.get("event") == "currency_observation" and r.get("corroborated") is True]
    oow_before = next(r for r in oow_corr if r.get("exalted_count") == 10)
    oow_after = next(r for r in oow_corr if r.get("exalted_count") == 11)
    oow_ref = _read_jsonl(root_oow / eal.ACTION_REFS_FILENAME)[-1]
    conf_oow = _make_confirmation(
        event_id="ev-oow-1",
        transaction_id="tx-oow-1",
        provenance_id="prov-oow-1",
        direction="gain",
        balance_before=10,
        balance_after=11,
        verified_amount=1,
        confirmed_at=(datetime.fromisoformat(oow_ref["captured_at"]) + timedelta(seconds=5)).isoformat(timespec="seconds"),
        before_obs_id=oow_before["observation_id"],
        after_obs_id=oow_after["observation_id"],
        ref=oow_ref,
        source_kind="monster_drop",
        evidence_kind="earned_drop_receipt",
    )
    _write_jsonl(root_oow / ec.CONFIRMATIONS_FILENAME, [conf_oow])
    combat_oow = er.evaluate_evidence(root_oow, current_league="Dawn")
    assert combat_oow["points_by_digest"] == {}
    assert not (root_oow / er.UI_ECONOMY_WEIGHTS_FILENAME).exists()


def test_e2e_cross_session_and_identity_mismatches_cannot_create_attribution(tmp_path):
    baseline_time = (datetime.now().astimezone() - timedelta(minutes=10)).isoformat(timespec="seconds")

    root_cross = tmp_path / "cross_session"
    root_cross.mkdir()
    _write_baseline(root_cross, reported_count=10, recorded_at=baseline_time)
    cap_a = _capture_loot_gain_session(root_cross, session_id="sess-alpha", before_count=10, after_count=11)
    cap_b = _capture_loot_gain_session(root_cross, session_id="sess-beta", before_count=10, after_count=11)
    assert cap_a["session_hash"] != cap_b["session_hash"]

    confirmed_at = (
        datetime.fromisoformat(cap_b["after_obs"]["time"]) + timedelta(seconds=5)
    ).isoformat(timespec="seconds")
    conf_cross_a_hash = _make_confirmation(
        event_id="ev-cross-1",
        transaction_id="tx-cross-1",
        provenance_id="prov-cross-1",
        direction="gain",
        balance_before=10,
        balance_after=11,
        verified_amount=1,
        confirmed_at=confirmed_at,
        before_obs_id=cap_b["before_obs"]["observation_id"],
        after_obs_id=cap_b["after_obs"]["observation_id"],
        ref=cap_a["ref"],
        source_kind="monster_drop",
        evidence_kind="earned_drop_receipt",
    )
    conf_cross_b_hash = _make_confirmation(
        event_id="ev-cross-2",
        transaction_id="tx-cross-2",
        provenance_id="prov-cross-2",
        direction="gain",
        balance_before=10,
        balance_after=11,
        verified_amount=1,
        confirmed_at=confirmed_at,
        before_obs_id=cap_b["before_obs"]["observation_id"],
        after_obs_id=cap_b["after_obs"]["observation_id"],
        ref=cap_a["ref"],
        source_kind="monster_drop",
        evidence_kind="earned_drop_receipt",
        action_overrides={"recording_session_hash": cap_b["session_hash"]},
    )
    _write_jsonl(root_cross / ec.CONFIRMATIONS_FILENAME, [conf_cross_a_hash, conf_cross_b_hash])
    combat_cross = er.evaluate_evidence(root_cross, current_league="Dawn")
    assert combat_cross["points_by_digest"] == {}
    assert combat_cross["total_points"] == 0
    assert not (root_cross / er.UI_ECONOMY_WEIGHTS_FILENAME).exists()

    root_identity = tmp_path / "identity_mismatch"
    root_identity.mkdir()
    _write_baseline(root_identity, reported_count=10, recorded_at=baseline_time, account="acct1", league="Dawn")
    cap_id = _capture_loot_gain_session(root_identity, session_id="sess-identity", before_count=10, after_count=11)
    id_confirmed_at = (
        datetime.fromisoformat(cap_id["after_obs"]["time"]) + timedelta(seconds=5)
    ).isoformat(timespec="seconds")

    wrong_league = _make_confirmation(
        event_id="ev-id-league",
        transaction_id="tx-id-league",
        provenance_id="prov-id-league",
        direction="gain",
        balance_before=10,
        balance_after=11,
        verified_amount=1,
        confirmed_at=id_confirmed_at,
        before_obs_id=cap_id["before_obs"]["observation_id"],
        after_obs_id=cap_id["after_obs"]["observation_id"],
        ref=cap_id["ref"],
        source_kind="monster_drop",
        evidence_kind="earned_drop_receipt",
        league="Standard",
    )
    wrong_account = _make_confirmation(
        event_id="ev-id-acct",
        transaction_id="tx-id-acct",
        provenance_id="prov-id-acct",
        direction="gain",
        balance_before=10,
        balance_after=11,
        verified_amount=1,
        confirmed_at=id_confirmed_at,
        before_obs_id=cap_id["before_obs"]["observation_id"],
        after_obs_id=cap_id["after_obs"]["observation_id"],
        ref=cap_id["ref"],
        source_kind="monster_drop",
        evidence_kind="earned_drop_receipt",
        account_id="acct_other",
    )
    wrong_character = _make_confirmation(
        event_id="ev-id-char",
        transaction_id="tx-id-char",
        provenance_id="prov-id-char",
        direction="gain",
        balance_before=10,
        balance_after=11,
        verified_amount=1,
        confirmed_at=id_confirmed_at,
        before_obs_id=cap_id["before_obs"]["observation_id"],
        after_obs_id=cap_id["after_obs"]["observation_id"],
        ref=cap_id["ref"],
        source_kind="monster_drop",
        evidence_kind="earned_drop_receipt",
        character_id="ranger_a",
        source_extra={"from_character_id": "alt_char"},
    )
    _write_jsonl(
        root_identity / ec.CONFIRMATIONS_FILENAME,
        [wrong_league, wrong_account, wrong_character],
    )
    combat_id = er.evaluate_evidence(root_identity, current_league="Dawn")
    assert combat_id["points_by_digest"] == {}
    assert combat_id["total_points"] == 0
    assert not (root_identity / er.UI_ECONOMY_WEIGHTS_FILENAME).exists()
