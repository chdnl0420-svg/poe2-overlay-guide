from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from play_runtime import vision_town_control as vtc


def _make_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(30, 220, size=(576, 960, 3), dtype=np.uint8)


def _write_log(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _log_line(ts: float, message: str) -> str:
    stamp = datetime.fromtimestamp(ts).strftime("%Y/%m/%d %H:%M:%S")
    return f"{stamp} 12345678 abc [INFO KakaoClient 1234] : {message}"


def _create_verified_artifact(
    artifact_dir: Path,
    *,
    status: str = "evaluated",
    passed: bool = True,
    disjoint_sessions: bool = True,
    disjoint_hashes: bool = True,
    heldout_n: int = 120,
    tamper_model: bool = False,
    exam_id: str | None = None,
    override_sha: str | None = None,
) -> tuple[Path, str, str]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.pt"
    model_bytes = b"mock-town-policy-weights-v1"
    model_path.write_bytes(model_bytes)
    actual_sha = hashlib.sha256(model_bytes).hexdigest()
    if tamper_model:
        model_path.write_bytes(b"tampered-weights")
    resolved_exam_id = exam_id or hashlib.sha256(b"independent-town-exam-v1").hexdigest()
    payload = {
        "version": 1,
        "status": status,
        "passed": passed,
        "exam_id": resolved_exam_id,
        "model_path": str(model_path),
        "model_sha256": override_sha or actual_sha,
        "splits": {
            "disjoint_by_complete_sessions": disjoint_sessions,
            "disjoint_frame_hashes_verified": disjoint_hashes,
        },
        "heldout": {
            "independent": True,
            "passed": passed,
            "n": heldout_n,
            "accuracy": 0.92,
        },
    }
    (artifact_dir / "evaluation.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    return artifact_dir, actual_sha, resolved_exam_id


class _FakeHeaders:
    def __init__(self, panels: set[str] | None = None):
        self.visible_panels = set(panels or ())


def _make_goal(
    *,
    zone: str = "지구라트 야영지",
    target: str = "밀림 유적",
    quest_target: str = "실버피스트",
    observed_at: float = 1_700_000_000.0,
    version: int = 1,
    extra: dict | None = None,
) -> dict:
    data = {
        "version": version,
        "zone": zone,
        "target": target,
        "quest_target": quest_target,
        "observed_at": observed_at,
    }
    if extra:
        data.update(extra)
    return data


def _build_gate(
    tmp_path: Path,
    *,
    now: float = 1_700_000_000.0,
    log_lines: list[str] | None = None,
    goal: dict | None = None,
    goal_fn=None,
    infer_fn=None,
    waypoint_name_fn=None,
    waypoint_map_fn=None,
    checkpoint_map_fn=None,
    detect_headers_fn=None,
    ocr_reader_fn=None,
    prohibited_ui_fn=None,
    artifact_kwargs: dict | None = None,
    config: vtc.TownControlConfig | None = None,
):
    artifact_dir, sha, exam_id = _create_verified_artifact(
        tmp_path / "town_artifacts",
        **(artifact_kwargs or {}),
    )
    log_path = _write_log(
        tmp_path / "KakaoClient.txt",
        log_lines if log_lines is not None else [_log_line(now - 5.0, "지구라트 야영지에 진입했습니다.")],
    )
    root = tmp_path / "runtime_root"
    root.mkdir(parents=True, exist_ok=True)
    default_goal = _make_goal(observed_at=now - 2.0) if goal is None else goal

    def _default_goal_fn(r, *, log_zone, now):
        return default_goal

    def _default_infer(adir, frame_bgr, current_zone, target_zone, *, kind):
        if kind == "town_move":
            return {
                "kind": "town_move",
                "zone": current_zone,
                "target": target_zone,
                "actions": ["move_up", "move_right"],
                "cursor": None,
                "confidence": 0.91,
            }
        if kind == "waypoint_open":
            return {
                "kind": "waypoint_open",
                "zone": current_zone,
                "target": target_zone,
                "actions": ["mouse_left"],
                "cursor": [400 / 960.0, 250 / 576.0],
                "confidence": 0.92,
            }
        return {
            "kind": "waypoint_select",
            "zone": current_zone,
            "target": target_zone,
            "actions": ["mouse_left"],
            "cursor": [320 / 960.0, 260 / 576.0],
            "confidence": 0.95,
        }

    gate = vtc.TownDecisionGate(
        root=root,
        artifact_dir=artifact_dir,
        log_path=log_path,
        config=config,
        infer_fn=infer_fn or _default_infer,
        read_goal_fn=goal_fn or _default_goal_fn,
        waypoint_name_fn=waypoint_name_fn or (lambda frame: None),
        waypoint_map_fn=waypoint_map_fn or (lambda frame: False),
        checkpoint_map_fn=checkpoint_map_fn or (lambda frame: False),
        detect_headers_fn=detect_headers_fn or (lambda frame: _FakeHeaders()),
        ocr_reader_fn=ocr_reader_fn or (lambda patch: []),
        prohibited_ui_fn=prohibited_ui_fn or (lambda frame: ()),
    )
    return gate, log_path, artifact_dir, sha, exam_id


def test_default_town_artifact_dir_uses_localappdata(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    target = tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "town"
    target.mkdir(parents=True)
    resolved = vtc.default_town_artifact_dir()
    assert resolved == target.resolve()


def test_lazy_imports_and_no_ui_model_or_bot_dependency():
    forbidden = {
        "play_runtime.vision_ui_exam",
        "play_runtime.vision_policy",
        "play_runtime.poe2_local_reflex_bot",
    }
    source = Path(vtc.__file__).read_text(encoding="utf-8")
    for mod in forbidden:
        short = mod.split(".")[-1]
        assert short not in source


def test_lazy_import_mocked_concurrent_modules(tmp_path: Path, monkeypatch):
    now = 1_700_000_000.0
    artifact_dir, _, _ = _create_verified_artifact(tmp_path / "town_art")
    log_path = _write_log(
        tmp_path / "KakaoClient.txt",
        [_log_line(now - 3.0, "클리어펠 야영지에 진입했습니다.")],
    )
    root = tmp_path / "root"
    root.mkdir()
    calls = {"goal": [], "infer": []}

    fake_goal_mod = types.ModuleType("play_runtime.vision_town_goal")

    def fake_read_goal(r, *, log_zone, now):
        calls["goal"].append((r, log_zone, now))
        return _make_goal(zone="클리어펠 야영지", target="클리어펠", quest_target="베이라", observed_at=now - 1.0)

    fake_goal_mod.read_goal = fake_read_goal

    fake_exam_mod = types.ModuleType("play_runtime.vision_town_exam")

    def fake_infer(adir, frame_bgr, current_zone, target_zone, *, kind):
        calls["infer"].append((adir, current_zone, target_zone, kind))
        return {
            "kind": kind,
            "zone": current_zone,
            "target": target_zone,
            "actions": ["move_left"],
            "cursor": None,
            "confidence": 0.90,
        }

    fake_exam_mod.infer = fake_infer

    monkeypatch.setitem(sys.modules, "play_runtime.vision_town_goal", fake_goal_mod)
    monkeypatch.setitem(sys.modules, "play_runtime.vision_town_exam", fake_exam_mod)

    gate = vtc.TownDecisionGate(
        root=root,
        artifact_dir=artifact_dir,
        log_path=log_path,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: _FakeHeaders(),
        prohibited_ui_fn=lambda f: (),
    )
    d1 = gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.1, now=now)
    assert d1.allow is False and d1.primed is True
    d2 = gate.decide(frame_bgr=_make_frame(2), frame_id=2, captured_at=now + 0.05, now=now + 0.1)
    assert d2.allow is True
    assert d2.kind == "town_move"
    assert d2.actions == ("move_left",)
    assert len(calls["goal"]) == 2
    assert len(calls["infer"]) == 2


def test_missing_concurrent_module_fails_closed(tmp_path: Path, monkeypatch):
    now = 1_700_000_000.0
    artifact_dir, _, _ = _create_verified_artifact(tmp_path / "town_art")
    log_path = _write_log(
        tmp_path / "KakaoClient.txt",
        [_log_line(now - 3.0, "지구라트 야영지에 진입했습니다.")],
    )
    monkeypatch.setitem(sys.modules, "play_runtime.vision_town_goal", None)
    gate = vtc.TownDecisionGate(
        root=tmp_path,
        artifact_dir=artifact_dir,
        log_path=log_path,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: _FakeHeaders(),
        prohibited_ui_fn=lambda f: (),
    )
    d = gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.05, now=now)
    assert d.allow is False
    assert d.reason == "goal_module_unavailable"
    assert d.diagnostic


def test_log_preconditions_reject_stale_non_town_disconnect_and_party_join(tmp_path: Path):
    now = 1_700_000_000.0

    gate_stale, _, _, _, _ = _build_gate(
        tmp_path / "stale",
        now=now,
        log_lines=[_log_line(now - 3600.0, "지구라트 야영지에 진입했습니다.")],
    )
    d_stale = gate_stale.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.1, now=now)
    assert d_stale.allow is False
    assert d_stale.reason == "zone_log_stale"

    gate_field, _, _, _, _ = _build_gate(
        tmp_path / "field",
        now=now,
        log_lines=[_log_line(now - 5.0, "오검 마을에 진입했습니다.")],
        goal=_make_goal(zone="오검 마을", target="오검 저택", observed_at=now - 1.0),
    )
    d_field = gate_field.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.1, now=now)
    assert d_field.allow is False
    assert d_field.reason == "not_in_town"

    gate_disc, _, _, _, _ = _build_gate(
        tmp_path / "disc",
        now=now,
        log_lines=[
            _log_line(now - 10.0, "지구라트 야영지에 진입했습니다."),
            f"{datetime.fromtimestamp(now - 2.0).strftime('%Y/%m/%d %H:%M:%S')} 123 [INFO KakaoClient 1] [SCENE] Set Source [LoginState]",
        ],
    )
    d_disc = gate_disc.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.1, now=now)
    assert d_disc.allow is False
    assert d_disc.reason == "zone_log_missing"

    gate_party, _, _, _, _ = _build_gate(
        tmp_path / "party",
        now=now,
        log_lines=[
            _log_line(now - 10.0, "지구라트 야영지에 진입했습니다."),
            _log_line(now - 2.0, "파티원님이 밀림 유적에 진입했습니다."),
        ],
    )
    d_party = gate_party.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.1, now=now)
    assert d_party.primed is True
    assert d_party.current_zone == "지구라트 야영지"


@pytest.mark.parametrize(
    "goal_override,expected_reason",
    [
        (None, "goal_missing"),
        ({"version": 2, "zone": "지구라트 야영지", "target": "밀림 유적", "quest_target": "실버피스트", "observed_at": 1_700_000_000.0}, "goal_invalid"),
        ({"version": 1, "zone": "클리어펠 야영지", "target": "밀림 유적", "quest_target": "실버피스트", "observed_at": 1_700_000_000.0}, "goal_zone_mismatch"),
        ({"version": 1, "zone": "지구라트 야영지", "target": "밀림 유적 / 독액 지하실", "quest_target": "실버피스트", "observed_at": 1_700_000_000.0}, "goal_ambiguous"),
        ({"version": 1, "zone": "지구라트 야영지", "target": "밀림 유적", "quest_target": "실버피스트", "observed_at": 1_699_999_900.0}, "goal_stale"),
        ({"version": 1, "zone": "지구라트 야영지", "target": "밀림 유적", "quest_target": "", "observed_at": 1_700_000_000.0}, "goal_invalid"),
        ({"version": 1, "zone": "지구라트 야영지", "target": "지구라트 야영지", "quest_target": "정비", "observed_at": 1_700_000_000.0}, "already_at_target"),
        ({"version": 1, "zone": "지구라트 야영지", "target": "알수없는구역", "quest_target": "보스", "observed_at": 1_700_000_000.0}, "goal_unknown_target"),
        ({"version": 1, "zone": "지구라트 야영지", "target": "밀림 유적", "quest_target": "실버피스트", "observed_at": 1_700_000_000.0, "ambiguous": True}, "goal_ambiguous"),
    ],
)
def test_goal_validation_rejects_stale_or_ambiguous_goals(tmp_path: Path, goal_override, expected_reason):
    now = 1_700_000_000.0
    gate, _, _, _, _ = _build_gate(
        tmp_path,
        now=now,
        goal_fn=lambda r, *, log_zone, now: goal_override,
    )
    d = gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.1, now=now)
    assert d.allow is False
    assert d.reason == expected_reason
    assert d.diagnostic


@pytest.mark.parametrize(
    "artifact_kwargs,expected_reason",
    [
        ({"status": "failed", "passed": False}, "eval_unverified"),
        ({"passed": False}, "eval_unverified"),
        ({"disjoint_sessions": False}, "eval_unverified"),
        ({"disjoint_hashes": False}, "eval_unverified"),
        ({"heldout_n": 0}, "eval_unverified"),
        ({"tamper_model": True}, "model_hash_mismatch"),
        ({"override_sha": "0" * 64}, "model_hash_mismatch"),
    ],
)
def test_artifact_and_heldout_evaluation_verification(tmp_path: Path, artifact_kwargs, expected_reason):
    now = 1_700_000_000.0
    infer_called = []
    gate, _, _, _, _ = _build_gate(
        tmp_path,
        now=now,
        artifact_kwargs=artifact_kwargs,
        infer_fn=lambda *a, **kw: infer_called.append(True) or None,
    )
    d = gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.1, now=now)
    assert d.allow is False
    assert d.reason == expected_reason
    assert infer_called == []


def test_infer_metadata_mismatch_rejected(tmp_path: Path):
    now = 1_700_000_000.0

    def bad_meta_infer(adir, frame_bgr, current_zone, target_zone, *, kind):
        return {
            "kind": kind,
            "zone": current_zone,
            "target": target_zone,
            "actions": ["move_up"],
            "cursor": None,
            "confidence": 0.95,
            "model_sha256": "f" * 64,
        }

    gate, _, _, _, _ = _build_gate(tmp_path, now=now, infer_fn=bad_meta_infer)
    d = gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.1, now=now)
    assert d.allow is False
    assert d.reason == "infer_model_mismatch"


def test_town_move_wasd_only_two_distinct_frames_and_immediate_revalidation(tmp_path: Path):
    now = 1_700_000_000.0
    gate, _, _, _, _ = _build_gate(tmp_path, now=now)

    f1 = _make_frame(10)
    d1 = gate.decide(frame_bgr=f1, frame_id=10, captured_at=now - 0.05, now=now)
    assert d1.allow is False
    assert d1.primed is True
    assert d1.reason == "awaiting_second_frame"

    d_dup_pixels = gate.decide(frame_bgr=f1.copy(), frame_id=11, captured_at=now + 0.05, now=now + 0.1)
    assert d_dup_pixels.allow is False
    assert d_dup_pixels.reason == "duplicate_frame"

    f2 = _make_frame(11)
    d2 = gate.decide(frame_bgr=f2, frame_id=12, captured_at=now + 0.15, now=now + 0.2)
    assert d2.allow is True
    assert d2.kind == "town_move"
    assert d2.actions == ("move_right", "move_up") or set(d2.actions) == {"move_up", "move_right"}
    assert d2.cursor is None
    assert d2.decision_id

    ack_before_reval = gate.acknowledge(d2, dispatched=True, now=now + 0.22)
    assert ack_before_reval.allow is False
    assert ack_before_reval.reason == "revalidation_required"

    reval_same_id = gate.validate(d2, frame_bgr=f2, frame_id=12, captured_at=now + 0.22, now=now + 0.25)
    assert reval_same_id.allow is False
    assert reval_same_id.reason == "revalidation_frame_not_fresh"

    f3 = _make_frame(12)
    reval_ok = gate.validate(d2, frame_bgr=f3, frame_id=13, captured_at=now + 0.24, now=now + 0.25)
    assert reval_ok.allow is True
    assert reval_ok.decision_id == d2.decision_id

    ack_ok = gate.acknowledge(d2, dispatched=True, now=now + 0.26)
    assert ack_ok.reason == "acknowledged"

    replay = gate.validate(d2, frame_bgr=_make_frame(13), frame_id=14, captured_at=now + 0.28, now=now + 0.3)
    assert replay.allow is False
    assert replay.reason == "decision_unknown_or_consumed"


@pytest.mark.parametrize(
    "bad_actions",
    [
        ["mouse_left"],
        ["move_up", "move_down"],
        ["move_left", "move_right"],
        ["move_up", "dodge"],
        ["skill_1"],
        [],
    ],
)
def test_town_move_rejects_non_wasd_or_conflicting_actions(tmp_path: Path, bad_actions):
    now = 1_700_000_000.0
    gate, _, _, _, _ = _build_gate(
        tmp_path,
        now=now,
        infer_fn=lambda adir, frame_bgr, current_zone, target_zone, *, kind: {
            "kind": "town_move",
            "zone": current_zone,
            "target": target_zone,
            "actions": bad_actions,
            "cursor": None,
            "confidence": 0.95,
        },
    )
    d = gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.05, now=now)
    assert d.allow is False
    assert d.reason == "invalid_town_move_actions"


def test_waypoint_open_requires_farm_travel_waypoint_name_and_blocks_checkpoint(tmp_path: Path):
    now = 1_700_000_000.0
    wp_point = {"pt": (400, 250)}
    checkpoint_flag = {"open": False}
    ocr_rows = {"rows": []}

    gate, _, _, _, _ = _build_gate(
        tmp_path,
        now=now,
        waypoint_name_fn=lambda frame: wp_point["pt"],
        checkpoint_map_fn=lambda frame: checkpoint_flag["open"],
        ocr_reader_fn=lambda patch: list(ocr_rows["rows"]),
        infer_fn=lambda adir, frame_bgr, current_zone, target_zone, *, kind: {
            "kind": kind,
            "zone": current_zone,
            "target": target_zone,
            "actions": ["mouse_left"],
            "cursor": [405 / 960.0, 252 / 576.0],
            "confidence": 0.93,
        },
    )

    ocr_rows["rows"] = [{"text": "체크포인트", "x": 10, "y": 10, "w": 40, "h": 12}]
    d_cp = gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.05, now=now)
    assert d_cp.allow is False
    assert d_cp.reason == "checkpoint_forbidden"

    ocr_rows["rows"] = []
    wp_point["pt"] = (720, 400)
    d_far = gate.decide(frame_bgr=_make_frame(2), frame_id=2, captured_at=now + 0.05, now=now + 0.1)
    assert d_far.allow is False
    assert d_far.reason == "waypoint_location_mismatch"

    wp_point["pt"] = (400, 250)
    d1 = gate.decide(frame_bgr=_make_frame(3), frame_id=3, captured_at=now + 0.15, now=now + 0.2)
    assert d1.allow is False and d1.primed is True
    d2 = gate.decide(frame_bgr=_make_frame(4), frame_id=4, captured_at=now + 0.25, now=now + 0.3)
    assert d2.allow is True
    assert d2.kind == "waypoint_open"
    assert d2.actions == ("mouse_left",)
    assert d2.verified_px == (400, 250)

    wp_point["pt"] = None
    reval_gone = gate.validate(d2, frame_bgr=_make_frame(5), frame_id=5, captured_at=now + 0.35, now=now + 0.36)
    assert reval_gone.allow is False
    assert reval_gone.reason == "waypoint_not_confirmed"

    wp_point["pt"] = (400, 250)
    d3 = gate.decide(frame_bgr=_make_frame(6), frame_id=6, captured_at=now + 0.45, now=now + 0.5)
    assert d3.primed is True
    d4 = gate.decide(frame_bgr=_make_frame(7), frame_id=7, captured_at=now + 0.55, now=now + 0.6)
    assert d4.allow is True
    v_ok = gate.validate(d4, frame_bgr=_make_frame(8), frame_id=8, captured_at=now + 0.65, now=now + 0.66)
    assert v_ok.allow is True
    gate.acknowledge(d4, dispatched=True, now=now + 0.67)

    d_locked = gate.decide(frame_bgr=_make_frame(9), frame_id=9, captured_at=now + 0.85, now=now + 0.9)
    assert d_locked.allow is False
    assert d_locked.reason == "click_lockout"


def test_waypoint_select_requires_waypoint_map_no_overlap_and_verified_korean_ocr(tmp_path: Path):
    now = 1_700_000_000.0
    ui_state = {"wp_map": True, "headers": {"waypoint"}, "extra_ui": ()}
    ocr_state = {"rows": [{"text": "밀림 유적", "x": 110, "y": 95, "w": 60, "h": 14}]}

    gate, log_path, _, _, _ = _build_gate(
        tmp_path,
        now=now,
        waypoint_map_fn=lambda f: ui_state["wp_map"],
        detect_headers_fn=lambda f: _FakeHeaders(ui_state["headers"]),
        prohibited_ui_fn=lambda f: ui_state["extra_ui"],
        ocr_reader_fn=lambda patch: list(ocr_state["rows"]),
        infer_fn=lambda adir, frame_bgr, current_zone, target_zone, *, kind: {
            "kind": "waypoint_select",
            "zone": current_zone,
            "target": target_zone,
            "actions": ["mouse_left"],
            "cursor": [320 / 960.0, 260 / 576.0],
            "confidence": 0.96,
        },
    )

    ui_state["headers"] = {"waypoint", "inventory"}
    d_overlap = gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.05, now=now)
    assert d_overlap.allow is False
    assert d_overlap.reason == "prohibited_ui_overlap"

    ui_state["headers"] = {"waypoint"}
    for forbidden_panel in ("equipment", "vendor", "stash", "trade", "logout", "settings"):
        ui_state["extra_ui"] = (forbidden_panel,)
        d_forb = gate.decide(frame_bgr=_make_frame(2), frame_id=2, captured_at=now + 0.05, now=now + 0.1)
        assert d_forb.allow is False
        assert d_forb.reason in ("prohibited_ui_open", "prohibited_ui_overlap")
    ui_state["extra_ui"] = ()

    ocr_state["rows"] = [{"text": "독액 지하실", "x": 110, "y": 95, "w": 60, "h": 14}]
    d_wrong_ocr = gate.decide(frame_bgr=_make_frame(3), frame_id=3, captured_at=now + 0.15, now=now + 0.2)
    assert d_wrong_ocr.allow is False
    assert d_wrong_ocr.reason == "waypoint_target_ocr_unverified"

    ocr_state["rows"] = [{"text": "밀림 유적", "x": 110, "y": 95, "w": 60, "h": 14}]
    d1 = gate.decide(frame_bgr=_make_frame(4), frame_id=4, captured_at=now + 0.25, now=now + 0.3)
    assert d1.allow is False and d1.primed is True
    d2 = gate.decide(frame_bgr=_make_frame(5), frame_id=5, captured_at=now + 0.35, now=now + 0.4)
    assert d2.allow is True
    assert d2.kind == "waypoint_select"
    assert d2.actions == ("mouse_left",)
    assert d2.target_px == (320, 260)

    v_ok = gate.validate(d2, frame_bgr=_make_frame(6), frame_id=6, captured_at=now + 0.45, now=now + 0.46)
    assert v_ok.allow is True
    ack = gate.acknowledge(d2, dispatched=True, now=now + 0.47)
    assert ack.state == vtc.TownState.AWAITING_TRANSITION

    d_wait = gate.decide(frame_bgr=_make_frame(7), frame_id=7, captured_at=now + 1.0, now=now + 1.1)
    assert d_wait.allow is False
    assert d_wait.state == vtc.TownState.AWAITING_TRANSITION
    assert d_wait.reason == "awaiting_area_transition"

    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(_log_line(now + 1.5, "밀림 유적에 진입했습니다.") + "\n")

    d_done = gate.decide(frame_bgr=_make_frame(8), frame_id=8, captured_at=now + 1.9, now=now + 2.0)
    assert d_done.allow is False
    assert d_done.completed is True
    assert d_done.state == vtc.TownState.TRANSITION_CONFIRMED
    assert d_done.reason == "area_transition_confirmed"


def test_unexpected_zone_after_select_holds_with_korean_diagnostic(tmp_path: Path):
    now = 1_700_000_000.0
    gate, log_path, _, _, _ = _build_gate(
        tmp_path,
        now=now,
        waypoint_map_fn=lambda f: True,
        detect_headers_fn=lambda f: _FakeHeaders({"waypoint"}),
        ocr_reader_fn=lambda patch: [{"text": "밀림 유적", "x": 110, "y": 95, "w": 60, "h": 14}],
    )
    gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.05, now=now)
    d2 = gate.decide(frame_bgr=_make_frame(2), frame_id=2, captured_at=now + 0.05, now=now + 0.1)
    assert d2.allow is True
    assert gate.validate(d2, frame_bgr=_make_frame(3), frame_id=3, captured_at=now + 0.12, now=now + 0.15).allow is True
    gate.acknowledge(d2, dispatched=True, now=now + 0.16)

    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(_log_line(now + 1.0, "독액 지하실에 진입했습니다.") + "\n")

    d_unexp = gate.decide(frame_bgr=_make_frame(4), frame_id=4, captured_at=now + 1.4, now=now + 1.5)
    assert d_unexp.allow is False
    assert d_unexp.state == vtc.TownState.HOLD_UNEXPECTED_ZONE
    assert d_unexp.reason == "unexpected_zone"
    assert "독액 지하실" in d_unexp.diagnostic
    assert "밀림 유적" in d_unexp.diagnostic


def test_transition_timeout_holds_with_korean_diagnostic(tmp_path: Path):
    now = 1_700_000_000.0
    cfg = vtc.TownControlConfig(transition_timeout_sec=3.0)
    gate, _, _, _, _ = _build_gate(
        tmp_path,
        now=now,
        config=cfg,
        waypoint_map_fn=lambda f: True,
        detect_headers_fn=lambda f: _FakeHeaders({"waypoint"}),
        ocr_reader_fn=lambda patch: [{"text": "밀림 유적", "x": 110, "y": 95, "w": 60, "h": 14}],
    )
    gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.05, now=now)
    d2 = gate.decide(frame_bgr=_make_frame(2), frame_id=2, captured_at=now + 0.05, now=now + 0.1)
    assert gate.validate(d2, frame_bgr=_make_frame(3), frame_id=3, captured_at=now + 0.12, now=now + 0.15).allow is True
    gate.acknowledge(d2, dispatched=True, now=now + 0.16)

    d_to = gate.decide(frame_bgr=_make_frame(4), frame_id=4, captured_at=now + 4.0, now=now + 4.1)
    assert d_to.allow is False
    assert d_to.state == vtc.TownState.HOLD_TIMEOUT
    assert d_to.reason == "transition_timeout"
    assert "제한 시간" in d_to.diagnostic


def test_user_stop_and_reset_are_preserved(tmp_path: Path):
    now = 1_700_000_000.0
    gate, _, _, _, _ = _build_gate(tmp_path, now=now)

    gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.05, now=now)
    d2 = gate.decide(frame_bgr=_make_frame(2), frame_id=2, captured_at=now + 0.05, now=now + 0.1)
    assert d2.allow is True

    gate.stop()
    assert gate.is_stopped is True

    v_stopped = gate.validate(d2, frame_bgr=_make_frame(3), frame_id=3, captured_at=now + 0.15, now=now + 0.2)
    assert v_stopped.allow is False
    assert v_stopped.state == vtc.TownState.STOPPED
    assert v_stopped.reason == "user_stopped"

    d_still_stopped = gate.decide(frame_bgr=_make_frame(4), frame_id=4, captured_at=now + 0.25, now=now + 0.3)
    assert d_still_stopped.allow is False
    assert d_still_stopped.state == vtc.TownState.STOPPED
    assert d_still_stopped.reason == "user_stopped"

    gate.reset()
    assert gate.is_stopped is False
    d_after_reset = gate.decide(frame_bgr=_make_frame(5), frame_id=5, captured_at=now + 0.35, now=now + 0.4)
    assert d_after_reset.primed is True
    assert d_after_reset.state == vtc.TownState.TOWN_MOVE


def test_bounded_move_steps_timeout_holds(tmp_path: Path):
    now = 1_700_000_000.0
    cfg = vtc.TownControlConfig(max_move_steps=1)
    gate, _, _, _, _ = _build_gate(tmp_path, now=now, config=cfg)

    gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.05, now=now)
    d2 = gate.decide(frame_bgr=_make_frame(2), frame_id=2, captured_at=now + 0.05, now=now + 0.1)
    assert d2.allow is True
    assert gate.validate(d2, frame_bgr=_make_frame(3), frame_id=3, captured_at=now + 0.12, now=now + 0.15).allow is True
    gate.acknowledge(d2, dispatched=True, now=now + 0.16)

    d_bound = gate.decide(frame_bgr=_make_frame(4), frame_id=4, captured_at=now + 0.25, now=now + 0.3)
    assert d_bound.allow is False
    assert d_bound.state == vtc.TownState.HOLD_TIMEOUT
    assert d_bound.reason == "town_move_limit_exceeded"


def test_full_three_stage_town_sequence_and_lockout_consistency(tmp_path: Path):
    now = 1_700_000_000.0
    world = {"wp_point": None, "wp_map": False, "headers": set(), "ocr": []}
    cfg = vtc.TownControlConfig(click_lockout_sec=1.0, select_lockout_sec=5.0)
    gate, log_path, _, _, _ = _build_gate(
        tmp_path,
        now=now,
        config=cfg,
        waypoint_name_fn=lambda f: world["wp_point"],
        waypoint_map_fn=lambda f: world["wp_map"],
        detect_headers_fn=lambda f: _FakeHeaders(world["headers"]),
        ocr_reader_fn=lambda patch: list(world["ocr"]),
    )

    gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.05, now=now)
    mv = gate.decide(frame_bgr=_make_frame(2), frame_id=2, captured_at=now + 0.05, now=now + 0.1)
    assert mv.allow is True and mv.kind == "town_move"
    assert gate.validate(mv, frame_bgr=_make_frame(3), frame_id=3, captured_at=now + 0.12, now=now + 0.15).allow is True
    gate.acknowledge(mv, dispatched=True, now=now + 0.16)

    world["wp_point"] = (400, 250)
    gate.decide(frame_bgr=_make_frame(4), frame_id=4, captured_at=now + 0.25, now=now + 0.3)
    op = gate.decide(frame_bgr=_make_frame(5), frame_id=5, captured_at=now + 0.35, now=now + 0.4)
    assert op.allow is True and op.kind == "waypoint_open"
    assert gate.validate(op, frame_bgr=_make_frame(6), frame_id=6, captured_at=now + 0.42, now=now + 0.45).allow is True
    gate.acknowledge(op, dispatched=True, now=now + 0.5)

    world["wp_point"] = None
    world["wp_map"] = True
    world["headers"] = {"waypoint"}
    world["ocr"] = [{"text": "밀림 유적", "x": 110, "y": 95, "w": 60, "h": 14}]

    d_lock = gate.decide(frame_bgr=_make_frame(7), frame_id=7, captured_at=now + 0.9, now=now + 1.0)
    assert d_lock.allow is False and d_lock.reason == "click_lockout"

    gate.decide(frame_bgr=_make_frame(8), frame_id=8, captured_at=now + 1.6, now=now + 1.7)
    sel = gate.decide(frame_bgr=_make_frame(9), frame_id=9, captured_at=now + 1.75, now=now + 1.8)
    assert sel.allow is True and sel.kind == "waypoint_select"
    assert gate.validate(sel, frame_bgr=_make_frame(10), frame_id=10, captured_at=now + 1.85, now=now + 1.9).allow is True
    gate.acknowledge(sel, dispatched=True, now=now + 1.95)
    assert gate.state == vtc.TownState.AWAITING_TRANSITION

    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(_log_line(now + 2.5, "밀림 유적에 진입했습니다.") + "\n")

    done = gate.decide(frame_bgr=_make_frame(11), frame_id=11, captured_at=now + 2.8, now=now + 2.9)
    assert done.allow is False and done.completed is True and done.state == vtc.TownState.TRANSITION_CONFIRMED


def test_waypoint_select_rejects_closer_competing_zone_and_prohibited_ocr(tmp_path: Path):
    now = 1_700_000_000.0
    ocr_state = {
        "rows": [
            {"text": "독액 지하실", "x": 190, "y": 200, "w": 50, "h": 14},
            {"text": "밀림 유적", "x": 45, "y": 25, "w": 50, "h": 14},
        ]
    }
    gate, _, _, _, _ = _build_gate(
        tmp_path,
        now=now,
        waypoint_map_fn=lambda f: True,
        detect_headers_fn=lambda f: _FakeHeaders({"waypoint"}),
        ocr_reader_fn=lambda patch: list(ocr_state["rows"]),
    )
    d_ambig = gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.05, now=now)
    assert d_ambig.allow is False
    assert d_ambig.reason == "waypoint_target_ocr_ambiguous"

    ocr_state["rows"] = [{"text": "보관함", "x": 180, "y": 190, "w": 40, "h": 14}]
    d_proh = gate.decide(frame_bgr=_make_frame(2), frame_id=2, captured_at=now + 0.05, now=now + 0.1)
    assert d_proh.allow is False
    assert d_proh.reason == "prohibited_ui_overlap"


def test_artifact_relative_and_outside_model_path(tmp_path: Path):
    art_rel = tmp_path / "rel_art"
    art_rel.mkdir()
    model = art_rel / "model.pt"
    model.write_bytes(b"rel-weights")
    sha = hashlib.sha256(b"rel-weights").hexdigest()
    exam_id = hashlib.sha256(b"rel-exam").hexdigest()
    (art_rel / "evaluation.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "passed": True,
                "exam_id": exam_id,
                "model_path": "model.pt",
                "model_sha256": sha,
                "splits": {"disjoint_by_complete_sessions": True, "disjoint_frame_hashes_verified": True},
                "heldout": {"independent": True, "passed": True, "n": 50},
            }
        ),
        encoding="utf-8",
    )
    res_ok = vtc.verify_town_artifact(art_rel)
    assert res_ok.ok is True

    outside_model = tmp_path / "outside.pt"
    outside_model.write_bytes(b"outside-weights")
    art_bad = tmp_path / "bad_art"
    art_bad.mkdir()
    (art_bad / "evaluation.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "passed": True,
                "exam_id": exam_id,
                "model_path": str(outside_model),
                "model_sha256": hashlib.sha256(b"outside-weights").hexdigest(),
                "splits": {"disjoint_by_complete_sessions": True, "disjoint_frame_hashes_verified": True},
                "heldout": {"independent": True, "passed": True, "n": 50},
            }
        ),
        encoding="utf-8",
    )
    res_bad = vtc.verify_town_artifact(art_bad)
    assert res_bad.ok is False
    assert res_bad.reason == "model_path_outside_artifact"


def test_waypoint_open_timeout_and_abort_acknowledge_and_stopped_arg(tmp_path: Path):
    now = 1_700_000_000.0
    cfg = vtc.TownControlConfig(
        click_lockout_sec=0.5,
        waypoint_open_timeout_sec=1.0,
        max_waypoint_open_attempts=1,
    )
    gate, _, _, _, _ = _build_gate(
        tmp_path,
        now=now,
        config=cfg,
        waypoint_name_fn=lambda f: (400, 250),
        infer_fn=lambda adir, frame_bgr, current_zone, target_zone, *, kind: {
            "kind": kind,
            "zone": current_zone,
            "target": target_zone,
            "actions": ["mouse_left"],
            "cursor": [400 / 960.0, 250 / 576.0],
            "confidence": 0.94,
        },
    )
    gate.decide(frame_bgr=_make_frame(1), frame_id=1, captured_at=now - 0.05, now=now)
    d2 = gate.decide(frame_bgr=_make_frame(2), frame_id=2, captured_at=now + 0.05, now=now + 0.1)
    assert d2.allow is True
    abort = gate.acknowledge(d2, dispatched=False, now=now + 0.12, error="cancelled")
    assert abort.reason == "dispatch_aborted"

    gate.decide(frame_bgr=_make_frame(3), frame_id=3, captured_at=now + 0.2, now=now + 0.25)
    d4 = gate.decide(frame_bgr=_make_frame(4), frame_id=4, captured_at=now + 0.3, now=now + 0.35)
    assert d4.allow is True
    assert gate.validate(d4, frame_bgr=_make_frame(5), frame_id=5, captured_at=now + 0.38, now=now + 0.4).allow is True
    gate.acknowledge(d4, dispatched=True, now=now + 0.42)

    d_to = gate.decide(frame_bgr=_make_frame(6), frame_id=6, captured_at=now + 1.5, now=now + 1.6)
    assert d_to.allow is False
    assert d_to.state == vtc.TownState.HOLD_TIMEOUT
    assert d_to.reason == "waypoint_open_timeout"

    gate.reset()
    d_stop = gate.decide(frame_bgr=_make_frame(7), frame_id=7, captured_at=now + 1.7, now=now + 1.8, stopped=True)
    assert d_stop.allow is False
    assert d_stop.state == vtc.TownState.STOPPED
    assert gate.is_stopped is True

