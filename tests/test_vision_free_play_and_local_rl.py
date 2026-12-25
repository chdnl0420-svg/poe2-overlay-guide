import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from play_runtime import vision_live_training, vision_local_judge, vision_ranged, vision_session


def _dummy_frame(value: int = 40) -> np.ndarray:
    return np.full((576, 960, 3), value, dtype=np.uint8)


def _dummy_bot(*, forbidden: bool = False, waypoint: bool = False, hud: bool = True):
    mask = np.zeros((576, 960), dtype=np.bool_)
    if forbidden:
        mask[:, :] = True
    wp_mask = np.zeros((576, 960), dtype=np.bool_)
    if waypoint:
        wp_mask[:, :] = True
    zones = SimpleNamespace(forbidden=mask, waypoint_mask=wp_mask, attack_mask=None)
    return SimpleNamespace(
        is_active_ingame_hud_bgr=lambda frame: hud,
        estimate_hp_mp_ratio_bgr=lambda frame: (0.95, 0.85),
        detect_any_ui_panel_open_bgr=lambda frame: False,
        build_interaction_zones_bgr=lambda frame: zones,
        ground_label_at=lambda frame, pt: False,
        waypoint_destination=lambda frame, pt: False,
    )


def _write_pending_batch(root: Path, name: str, rows: list[tuple[dict, np.ndarray, np.ndarray]]) -> None:
    folder = root / "vision_pending" / name
    frames = folder / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    hashes = {}
    lines = []
    for idx, (row, before, after) in enumerate(rows):
        b_name = f"frame_{idx:08d}.jpg"
        a_name = f"after_{idx:08d}.jpg"
        _, b_jpg = cv2.imencode(".jpg", before)
        _, a_jpg = cv2.imencode(".jpg", after)
        b_bytes = b_jpg.tobytes()
        a_bytes = a_jpg.tobytes()
        (frames / b_name).write_bytes(b_bytes)
        (frames / a_name).write_bytes(a_bytes)
        hashes[b_name] = hashlib.sha256(b_bytes).hexdigest()
        hashes[a_name] = hashlib.sha256(a_bytes).hexdigest()
        entry = dict(row, frame=f"frames/{b_name}", after=f"frames/{a_name}")
        lines.append(json.dumps(entry))
    (folder / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf8")
    (folder / "closed.flag").write_text(json.dumps(hashes), encoding="ascii")


def test_right_attack_gate_allows_immediate_safe_attack_and_keeps_safety_blocks(monkeypatch):
    monkeypatch.setattr(vision_ranged, "check_screen_safe", lambda frame, bot, panel_veto=None: (True, ""))
    gate = vision_ranged.RightAttackGate()
    frame = _dummy_frame()
    bot = _dummy_bot()
    bindings = {2: "mouse_right", ord("D"): "move_right"}
    shot1 = {
        "ok": True,
        "cropFallback": False,
        "frameId": 1,
        "captureStart": 100.0,
        "client": (0, 0, 960, 576),
        "gameHwnd": 1234,
    }
    pred1 = {"keys": ["mouse_right", "move_right"], "cursor": [0.70, 0.45], "confidence": 0.90}
    out1 = gate.evaluate(pred1, shot=shot1, frame=frame, bindings=bindings, bot=bot, now=100.05, expected_hwnd=1234)
    assert out1.permit is not None
    assert out1.primed is False
    assert out1.veto is False

    # Aim shift > 16px on next frame should still be permitted immediately
    shot2 = dict(shot1, frameId=2, captureStart=100.15)
    pred2 = {"keys": ["mouse_right", "move_right"], "cursor": [0.78, 0.55], "confidence": 0.90}
    out2 = gate.evaluate(pred2, shot=shot2, frame=frame, bindings=bindings, bot=bot, now=100.20, expected_hwnd=1234)
    assert out2.permit is not None
    assert out2.primed is False

    # Safety zones (forbidden / waypoint) must still veto
    out_forbidden = gate.evaluate(
        pred1,
        shot=shot1,
        frame=frame,
        bindings=bindings,
        bot=_dummy_bot(forbidden=True),
        now=100.05,
        expected_hwnd=1234,
    )
    assert out_forbidden.permit is None
    assert out_forbidden.veto is True
    assert out_forbidden.reason == "aim_forbidden_zone"

    out_waypoint = gate.evaluate(
        pred1,
        shot=shot1,
        frame=frame,
        bindings=bindings,
        bot=_dummy_bot(waypoint=True),
        now=100.05,
        expected_hwnd=1234,
    )
    assert out_waypoint.permit is None
    assert out_waypoint.veto is True
    assert out_waypoint.reason == "aim_waypoint_zone"


def test_click_gate_allows_free_play_without_over_gating():
    gate = vision_session._ClickGate()
    sig = vision_session._frame_visual_sig(_dummy_frame(50))

    # First right click, aim shift, and static repeats must all pass
    assert gate.evaluate("mouse_right", (500, 300), frame_sig=sig) == (True, "")
    assert gate.evaluate("mouse_right", (620, 380), frame_sig=sig) == (True, "")
    for _ in range(8):
        assert gate.evaluate("mouse_right", (620, 380), frame_sig=sig) == (True, "")

    # Left click also passes without 2-frame confirmation or static lock
    assert gate.evaluate("mouse_left", (520, 320), frame_sig=sig) == (True, "")
    assert gate.evaluate("mouse_left", (520, 320), frame_sig=sig) == (True, "")


def test_local_judge_scores_hits_not_unverified_evasion_and_feeds_live_trainer(tmp_path: Path):
    root = tmp_path
    (root / "vision_auto.enabled").write_text("", encoding="ascii")

    # Create out-of-order UUID batches: batch_z has earlier timestamps than batch_a
    # so unsorted iteration would have tripped guarded_reward's monotonic last_t check.
    before = _dummy_frame(40)
    after_moved = _dummy_frame(90)
    after_same = _dummy_frame(40)


    def target(step):
        frame = _dummy_frame(0)
        frame[16:24, 381:421] = 255
        frame[32:40, 317:573 - 16 * step] = (0, 0, 240)
        return frame

    batch_a_rows = [
        ({"t": 200.0 + i * 4.0, "segment": 2, "actions": ["attack"], "cursor": [0.6, 0.5]}, target(i + 4), target(i + 5))
        for i in range(4)
    ]
    batch_z_rows = [
        ({"t": 100.0 + i * 4.0, "segment": 1, "actions": ["attack"], "cursor": [0.4, 0.5]}, target(i), target(i + 1))
        for i in range(4)
    ]
    batch_plain_move_rows = [
        ({"t": 300.0 + i * 4.0, "segment": 3, "actions": ["move_right"], "cursor": [0.6, 0.5]}, before, after_moved)
        for i in range(2)
    ]
    batch_stagnant_rows = [
        ({"t": 350.0, "segment": 4, "actions": ["dodge"], "cursor": [0.5, 0.4]}, before, after_same),
        ({"t": 354.0, "segment": 4, "actions": ["dodge"], "cursor": [0.5, 0.4]}, before, after_moved),
    ]
    for row, first, last in batch_plain_move_rows + batch_stagnant_rows:
        result = vision_local_judge.judge_pair_local(first, last, row, {})
        assert result["outcome"] == "unknown"
        assert result["reward"] is None

    _write_pending_batch(root, "aaa_later", batch_a_rows)
    _write_pending_batch(root, "zzz_earlier", batch_z_rows)
    _write_pending_batch(root, "bbb_plain_move", batch_plain_move_rows)
    _write_pending_batch(root, "mmm_stagnant", batch_stagnant_rows)

    cancel = threading.Event()
    res = vision_local_judge.judge_pending_local(root, cancel)
    assert res["judged"] == 12
    assert res["accepted"] == 8
    assert res["uncertain"] == 4

    # Verify LiveTrainer._training_snapshot sees the newly published local feedback samples
    snapshot = vision_live_training._training_snapshot(root, min_samples=8, cancel=cancel)
    assert snapshot is not None
    assert any(k.startswith("vision_feedback/local_") for k in snapshot)
