from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from play_runtime import vision_town_control as vtc
from play_runtime import vision_town_exam as vte
from play_runtime import vision_town_goal as vtg
from tests.test_vision_town_exam import (
    _build_proven_route_rows,
    _hex32,
    _make_town_frame,
    _write_town_session,
)


class _FakeHeaders:
    def __init__(self, panels: set[str] | None = None):
        self.visible_panels = set(panels or ())


def _log_line(ts: float, message: str) -> str:
    stamp = datetime.fromtimestamp(ts).strftime("%Y/%m/%d %H:%M:%S")
    return f"{stamp} 12345678 abc [INFO KakaoClient 1234] : {message}"


def _write_log(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _populate_end_to_end_ready_routes(rec_root: Path) -> None:
    rec_root.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        sid = _hex32(f"contract-routeA-{i}")
        rows = _build_proven_route_rows(
            sid,
            "클리어펠 야영지",
            "진흙 토굴",
            variant=i + 1,
            start_t=10.0 + i * 5.0,
            start_utc_ms=1760000000000 + i * 10000,
            route_offset=0,
            open_cursor=(0.68, 0.34),
            select_cursor=(0.76, 0.42),
            quest_target="포식자",
        )
        _write_town_session(rec_root, sid, rows)

    for i in range(3):
        sid = _hex32(f"contract-routeB-{i}")
        rows = _build_proven_route_rows(
            sid,
            "클리어펠 야영지",
            "오검 농지",
            variant=20 + i,
            start_t=50.0 + i * 5.0,
            start_utc_ms=1760000100000 + i * 10000,
            route_offset=1,
            open_cursor=(0.64, 0.36),
            select_cursor=(0.82, 0.58),
        )
        _write_town_session(rec_root, sid, rows)


def _train_real_ready_artifact(tmp_path: Path) -> tuple[Path, Path, dict]:
    train_root = tmp_path / "training"
    _populate_end_to_end_ready_routes(train_root / "town_recordings")
    out_dir = tmp_path / "town_out"
    summary = vte.run(train_root, out_dir, "cpu")
    assert summary["status"] == "ready"
    assert summary["passed"] is True
    assert summary["allow_actions"] is True
    return train_root, out_dir, summary


@pytest.fixture(scope="module")
def _ready_artifact_template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    base = tmp_path_factory.mktemp("real_ready_template")
    _, out_dir, summary = _train_real_ready_artifact(base)
    return out_dir, summary


def _clone_ready_artifact(template: tuple[Path, dict], dest_parent: Path) -> tuple[Path, dict]:
    src_dir, summary = template
    dst_dir = dest_parent / "town_out"
    shutil.copytree(src_dir, dst_dir)
    return dst_dir, summary


def _publish_real_goal(
    root: Path,
    *,
    zone: str,
    target: str,
    quest_target: str,
    observed_at: float,
) -> dict:
    published = vtg.publish_goal(
        root,
        {
            "version": 1,
            "zone": zone,
            "target": target,
            "quest_target": quest_target,
            "observed_at": observed_at,
        },
    )
    assert published is not None
    return published


def _rewrite_eval(artifact_dir: Path, mutator) -> dict:
    eval_path = artifact_dir / "evaluation.json"
    doc = json.loads(eval_path.read_text(encoding="utf-8"))
    mutator(doc)
    eval_path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return doc


def _rewrite_inference_and_rehash(artifact_dir: Path, mutator) -> dict:
    inf_path = artifact_dir / "inference.json"
    doc = json.loads(inf_path.read_text(encoding="utf-8"))
    mutator(doc)
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf-8")
    inf_path.write_bytes(raw)
    new_sha = hashlib.sha256(raw).hexdigest()
    _rewrite_eval(artifact_dir, lambda ev: ev.__setitem__("model_sha256", new_sha))
    return doc


def test_real_exam_ready_artifact_verifies_and_drives_full_gate_cycle(tmp_path: Path, _ready_artifact_template):
    out_dir, summary = _clone_ready_artifact(_ready_artifact_template, tmp_path)

    ver = vtc.verify_town_artifact(out_dir)
    assert ver.ok is True, f"verify_town_artifact failed: {ver}"
    assert ver.artifact_dir == out_dir.resolve()
    assert ver.model_path == (out_dir / "inference.json").resolve()
    assert ver.model_sha256 == summary["model_sha256"]
    assert ver.exam_id == summary["exam_id"]
    assert ver.reason == ""
    assert ver.diagnostic == ""

    now = 1_700_000_000.0
    goal_root = tmp_path / "goal_root"
    _publish_real_goal(
        goal_root,
        zone="클리어펠 야영지",
        target="진흙 토굴",
        quest_target="포식자",
        observed_at=now - 1.0,
    )
    log_path = _write_log(
        tmp_path / "KakaoClient.txt",
        [_log_line(now - 5.0, "클리어펠 야영지에 진입했습니다.")],
    )

    open_px = (round(0.68 * 960), round(0.34 * 576))
    select_px = (round(0.76 * 960), round(0.42 * 576))
    world = {"wp_point": None, "wp_map": False, "headers": set(), "ocr": []}

    gate = vtc.TownDecisionGate(
        root=goal_root,
        artifact_dir=out_dir,
        log_path=log_path,
        config=vtc.TownControlConfig(click_lockout_sec=1.0, select_lockout_sec=5.0),
        waypoint_name_fn=lambda f: world["wp_point"],
        waypoint_map_fn=lambda f: world["wp_map"],
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: _FakeHeaders(world["headers"]),
        ocr_reader_fn=lambda patch: list(world["ocr"]),
        prohibited_ui_fn=lambda f: (),
    )

    f_move_1 = _make_town_frame(1, variant=91, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")
    f_move_2 = _make_town_frame(1, variant=92, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")
    f_move_3 = _make_town_frame(1, variant=93, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")

    d1 = gate.decide(frame_bgr=f_move_1, frame_id=1, captured_at=now - 0.05, now=now)
    assert d1.allow is False and d1.primed is True and d1.reason == "awaiting_second_frame"
    assert d1.model_sha256 == summary["model_sha256"]
    assert d1.exam_id == summary["exam_id"]

    d2 = gate.decide(frame_bgr=f_move_2, frame_id=2, captured_at=now + 0.05, now=now + 0.1)
    assert d2.allow is True
    assert d2.kind == "town_move"
    assert d2.actions == ("move_up",)
    assert d2.cursor is None
    assert d2.current_zone == "클리어펠 야영지"
    assert d2.target_zone == "진흙 토굴"
    assert d2.model_sha256 == summary["model_sha256"]
    assert d2.exam_id == summary["exam_id"]

    v_move = gate.validate(d2, frame_bgr=f_move_3, frame_id=3, captured_at=now + 0.12, now=now + 0.15)
    assert v_move.allow is True and v_move.decision_id == d2.decision_id
    ack_move = gate.acknowledge(d2, dispatched=True, now=now + 0.16)
    assert ack_move.reason == "acknowledged"

    world["wp_point"] = open_px
    f_open_1 = _make_town_frame(4, variant=91, marker_xy=open_px, color=(250, 180, 40), shape="box")
    f_open_2 = _make_town_frame(4, variant=92, marker_xy=open_px, color=(250, 180, 40), shape="box")
    f_open_3 = _make_town_frame(4, variant=93, marker_xy=open_px, color=(250, 180, 40), shape="box")

    d_op1 = gate.decide(frame_bgr=f_open_1, frame_id=4, captured_at=now + 0.25, now=now + 0.3)
    assert d_op1.allow is False and d_op1.primed is True
    d_op2 = gate.decide(frame_bgr=f_open_2, frame_id=5, captured_at=now + 0.35, now=now + 0.4)
    assert d_op2.allow is True
    assert d_op2.kind == "waypoint_open"
    assert d_op2.actions == ("mouse_left",)
    assert d_op2.verified_px == open_px

    v_op = gate.validate(d_op2, frame_bgr=f_open_3, frame_id=6, captured_at=now + 0.42, now=now + 0.45)
    assert v_op.allow is True
    ack_op = gate.acknowledge(d_op2, dispatched=True, now=now + 0.5)
    assert ack_op.state == vtc.TownState.AWAITING_WAYPOINT_MAP

    world["wp_point"] = None
    world["wp_map"] = True
    world["headers"] = {"waypoint"}
    world["ocr"] = [{"text": "진흙 토굴", "x": 170, "y": 195, "w": 60, "h": 14}]

    f_sel_1 = _make_town_frame(5, variant=91, marker_xy=select_px, color=(50, 240, 140), shape="circle")
    f_sel_2 = _make_town_frame(5, variant=92, marker_xy=select_px, color=(50, 240, 140), shape="circle")
    f_sel_3 = _make_town_frame(5, variant=93, marker_xy=select_px, color=(50, 240, 140), shape="circle")

    d_sel1 = gate.decide(frame_bgr=f_sel_1, frame_id=7, captured_at=now + 1.6, now=now + 1.65)
    assert d_sel1.allow is False and d_sel1.primed is True
    d_sel2 = gate.decide(frame_bgr=f_sel_2, frame_id=8, captured_at=now + 1.7, now=now + 1.75)
    assert d_sel2.allow is True
    assert d_sel2.kind == "waypoint_select"
    assert d_sel2.actions == ("mouse_left",)
    assert d_sel2.target_px is not None
    assert abs(d_sel2.target_px[0] - select_px[0]) <= 24
    assert abs(d_sel2.target_px[1] - select_px[1]) <= 24

    v_sel = gate.validate(d_sel2, frame_bgr=f_sel_3, frame_id=9, captured_at=now + 1.78, now=now + 1.8)
    assert v_sel.allow is True
    ack_sel = gate.acknowledge(d_sel2, dispatched=True, now=now + 1.85)
    assert ack_sel.state == vtc.TownState.AWAITING_TRANSITION

    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(_log_line(now + 2.2, "진흙 토굴에 진입했습니다.") + "\n")

    d_done = gate.decide(frame_bgr=f_sel_3, frame_id=10, captured_at=now + 2.5, now=now + 2.6)
    assert d_done.allow is False
    assert d_done.completed is True
    assert d_done.state == vtc.TownState.TRANSITION_CONFIRMED
    assert d_done.reason == "area_transition_confirmed"
    assert "진흙 토굴" in d_done.diagnostic


def test_real_exam_unapproved_route_and_waiting_artifact_honor_diagnosis(tmp_path: Path, _ready_artifact_template):
    out_dir, _ = _clone_ready_artifact(_ready_artifact_template, tmp_path)
    now = 1_700_000_000.0
    goal_root = tmp_path / "goal_unapproved"
    _publish_real_goal(
        goal_root,
        zone="클리어펠 야영지",
        target="붉은 골짜기",
        quest_target="룬 제단",
        observed_at=now - 1.0,
    )
    log_path = _write_log(
        tmp_path / "KakaoClient.txt",
        [_log_line(now - 5.0, "클리어펠 야영지에 진입했습니다.")],
    )
    gate = vtc.TownDecisionGate(
        root=goal_root,
        artifact_dir=out_dir,
        log_path=log_path,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: _FakeHeaders(),
        prohibited_ui_fn=lambda f: (),
    )
    f_move = _make_town_frame(1, variant=95, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")
    d_abstain = gate.decide(frame_bgr=f_move, frame_id=1, captured_at=now - 0.05, now=now)
    assert d_abstain.allow is False
    assert d_abstain.reason == "infer_abstain"
    assert d_abstain.diagnostic

    wait_root = tmp_path / "empty_training"
    (wait_root / "town_recordings").mkdir(parents=True)
    wait_out = tmp_path / "waiting_out"
    wait_summary = vte.run(wait_root, wait_out, "cpu")
    assert wait_summary["status"] == "waiting"
    assert wait_summary["allow_actions"] is False

    ver_wait = vtc.verify_town_artifact(wait_out)
    assert ver_wait.ok is False
    assert ver_wait.reason == "eval_unverified"
    assert ver_wait.diagnostic

    gate_wait = vtc.TownDecisionGate(
        root=goal_root,
        artifact_dir=wait_out,
        log_path=log_path,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: _FakeHeaders(),
        prohibited_ui_fn=lambda f: (),
    )
    _publish_real_goal(
        goal_root,
        zone="클리어펠 야영지",
        target="진흙 토굴",
        quest_target="포식자",
        observed_at=now - 1.0,
    )
    d_wait = gate_wait.decide(frame_bgr=f_move, frame_id=1, captured_at=now - 0.05, now=now)
    assert d_wait.allow is False
    assert d_wait.reason == "eval_unverified"
    assert d_wait.diagnostic


def test_partially_approved_real_artifact_allows_approved_kind_and_blocks_unapproved(tmp_path: Path):
    coord_root = tmp_path / "coord_training"
    coord_rec = coord_root / "town_recordings"
    coord_rec.mkdir(parents=True)
    coord_out = tmp_path / "coord_out"
    for i in range(4):
        sid = _hex32(f"partial-{i}")
        sel_cursor = (0.76, 0.42) if i % 2 == 0 else (0.52, 0.72)
        rows = _build_proven_route_rows(
            sid,
            "클리어펠 야영지",
            "진흙 토굴",
            variant=i + 1,
            select_cursor=sel_cursor,
        )
        same_sel_img = _make_town_frame(5, variant=200 + i, marker_xy=(700, 300), color=(50, 240, 140), shape="circle")
        rows[-2] = (rows[-2][0], same_sel_img)
        _write_town_session(coord_rec, sid, rows)

    summary = vte.run(coord_root, coord_out, "cpu")
    assert summary["status"] == "ready"
    assert summary["metrics_by_kind"]["town_move"]["approved"] is True
    assert summary["metrics_by_kind"]["waypoint_select"]["approved"] is False

    ver = vtc.verify_town_artifact(coord_out)
    assert ver.ok is True

    now = 1_700_000_000.0
    goal_root = tmp_path / "goal_partial"
    _publish_real_goal(
        goal_root,
        zone="클리어펠 야영지",
        target="진흙 토굴",
        quest_target="포식자",
        observed_at=now - 1.0,
    )
    log_path = _write_log(
        tmp_path / "KakaoClient.txt",
        [_log_line(now - 5.0, "클리어펠 야영지에 진입했습니다.")],
    )
    gate = vtc.TownDecisionGate(
        root=goal_root,
        artifact_dir=coord_out,
        log_path=log_path,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: True,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: _FakeHeaders({"waypoint"}),
        ocr_reader_fn=lambda patch: [{"text": "진흙 토굴", "x": 170, "y": 195, "w": 60, "h": 14}],
        prohibited_ui_fn=lambda f: (),
    )
    q_sel = _make_town_frame(5, variant=200, marker_xy=(700, 300), color=(50, 240, 140), shape="circle")
    d_sel = gate.decide(frame_bgr=q_sel, frame_id=1, captured_at=now - 0.05, now=now)
    assert d_sel.allow is False
    assert d_sel.reason == "infer_abstain"


@pytest.mark.parametrize(
    "case_name,mutator,expected_reason",
    [
        ("missing_allow_actions", lambda ev: ev.pop("allow_actions", None), "eval_unverified"),
        ("false_allow_actions", lambda ev: ev.__setitem__("allow_actions", False), "eval_unverified"),
        ("truthy_int_allow_actions", lambda ev: ev.__setitem__("allow_actions", 1), "eval_unverified"),
        ("missing_passed", lambda ev: ev.pop("passed", None), "eval_unverified"),
        ("false_passed", lambda ev: ev.__setitem__("passed", False), "eval_unverified"),
        ("heldout_not_independent", lambda ev: ev["heldout"].__setitem__("independent", False), "eval_unverified"),
        ("heldout_independent_none", lambda ev: ev["heldout"].__setitem__("independent", None), "eval_unverified"),
        ("heldout_not_disjoint", lambda ev: ev["heldout"].__setitem__("disjoint", False), "eval_unverified"),
        ("heldout_disjoint_missing", lambda ev: ev["heldout"].pop("disjoint", None), "eval_unverified"),
        ("heldout_not_passed", lambda ev: ev["heldout"].__setitem__("passed", False), "eval_unverified"),
        ("heldout_zero_samples", lambda ev: ev["heldout"].__setitem__("samples", 0) or ev.__setitem__("exam_frames", 0), "eval_unverified"),
        ("leakage_overlap", lambda ev: ev["leakage_check"].__setitem__("train_exam_overlap", 1), "eval_unverified"),
        ("leakage_used_heldout", lambda ev: ev["leakage_check"].__setitem__("used_fixed_heldouts_for_training", True), "eval_unverified"),
        (
            "splits_session_overlap",
            lambda ev: ev["splits"]["train_sessions"].append(ev["splits"]["exam_sessions"][0]),
            "eval_unverified",
        ),
        ("missing_exam_id", lambda ev: ev.__setitem__("exam_id", None), "eval_unverified"),
        ("bad_exam_id", lambda ev: ev.__setitem__("exam_id", "not-hex"), "eval_unverified"),
        ("conflicting_nested_exam_id", lambda ev: ev["heldout"].__setitem__("exam_id", "a" * 64), "eval_unverified"),
        ("missing_approved_routes", lambda ev: ev.pop("approved_routes", None), "eval_unverified"),
        ("empty_approved_routes", lambda ev: ev.__setitem__("approved_routes", []), "eval_unverified"),
        ("non_list_approved_routes", lambda ev: ev.__setitem__("approved_routes", "클리어펠 야영지→진흙 토굴"), "eval_unverified"),
        ("non_dict_route_entry", lambda ev: ev.__setitem__("approved_routes", ["bad"]), "eval_unverified"),
        (
            "invalid_route_kind",
            lambda ev: ev.__setitem__("approved_routes", [{"kind": "area_transition", "zone": "클리어펠 야영지", "target": "진흙 토굴"}]),
            "eval_unverified",
        ),
        (
            "empty_route_target",
            lambda ev: ev.__setitem__("approved_routes", [{"kind": "town_move", "zone": "클리어펠 야영지", "target": ""}]),
            "eval_unverified",
        ),
        (
            "same_zone_and_target",
            lambda ev: ev.__setitem__("approved_routes", [{"kind": "town_move", "zone": "클리어펠 야영지", "target": "클리어펠 야영지"}]),
            "eval_unverified",
        ),
        (
            "padded_route_zone",
            lambda ev: ev.__setitem__("approved_routes", [{"kind": "town_move", "zone": " 클리어펠 야영지", "target": "진흙 토굴"}]),
            "eval_unverified",
        ),
        (
            "ambiguous_route_target",
            lambda ev: ev.__setitem__("approved_routes", [{"kind": "town_move", "zone": "클리어펠 야영지", "target": "진흙 토굴 / 오검 농지"}]),
            "eval_unverified",
        ),
        (
            "route_not_approved_in_metrics",
            lambda ev: ev["metrics_by_route"]["클리어펠 야영지\u2192진흙 토굴"]["by_kind"]["town_move"].__setitem__("approved", False),
            "eval_unverified",
        ),
        (
            "kind_not_approved_in_metrics",
            lambda ev: ev["metrics_by_kind"]["town_move"].__setitem__("approved", False),
            "eval_unverified",
        ),
        ("missing_model_sha", lambda ev: ev.pop("model_sha256", None), "model_hash_missing"),
        ("relative_escape_model_path", lambda ev: ev.__setitem__("model_path", "../inference.json"), "model_path_outside_artifact"),
    ],
)
def test_fail_closed_on_eval_contract_violations(tmp_path: Path, _ready_artifact_template, case_name: str, mutator, expected_reason: str):
    out_dir, _ = _clone_ready_artifact(_ready_artifact_template, tmp_path)
    _rewrite_eval(out_dir, mutator)
    res = vtc.verify_town_artifact(out_dir)
    assert res.ok is False, f"{case_name} unexpectedly passed: {res}"
    assert res.reason == expected_reason
    assert res.diagnostic


@pytest.mark.parametrize(
    "case_name,mutator,expected_reason",
    [
        ("inf_allow_actions_false", lambda inf: inf.__setitem__("allow_actions", False), "eval_unverified"),
        ("inf_allow_actions_missing", lambda inf: inf.pop("allow_actions", None), "eval_unverified"),
        ("inf_status_waiting", lambda inf: inf.__setitem__("status", "waiting"), "eval_unverified"),
        ("inf_exam_id_mismatch", lambda inf: inf.__setitem__("exam_id", "0" * 64), "eval_unverified"),
        ("inf_empty_buckets", lambda inf: inf.__setitem__("buckets", {}), "eval_unverified"),
        ("inf_malformed_approved_routes", lambda inf: inf.__setitem__("approved_routes", [{"kind": "bad", "zone": "a", "target": "b"}]), "eval_unverified"),
    ],
)
def test_fail_closed_on_rehashed_inference_json_tampering(tmp_path: Path, _ready_artifact_template, case_name: str, mutator, expected_reason: str):
    out_dir, _ = _clone_ready_artifact(_ready_artifact_template, tmp_path)
    _rewrite_inference_and_rehash(out_dir, mutator)
    res = vtc.verify_town_artifact(out_dir)
    assert res.ok is False, f"{case_name} unexpectedly passed: {res}"
    assert res.reason == expected_reason
    assert res.diagnostic


@pytest.mark.parametrize(
    "raw_inf",
    [
        b'{"status": "ready", "status": "ready"}',
        b'{"status": "ready", "score": NaN}',
        b"{corrupt",
    ],
)
def test_fail_closed_on_corrupt_rehashed_inference_json(tmp_path: Path, _ready_artifact_template, raw_inf: bytes):
    out_dir, _ = _clone_ready_artifact(_ready_artifact_template, tmp_path)
    (out_dir / "inference.json").write_bytes(raw_inf)
    new_sha = hashlib.sha256(raw_inf).hexdigest()
    _rewrite_eval(out_dir, lambda ev: ev.__setitem__("model_sha256", new_sha))
    res = vtc.verify_town_artifact(out_dir)
    assert res.ok is False
    assert res.reason == "eval_corrupt"
    assert res.diagnostic


def test_tampered_inference_bytes_and_town_exam_index_fail_closed_and_invalidate_cache(tmp_path: Path, _ready_artifact_template):
    out_dir, _ = _clone_ready_artifact(_ready_artifact_template, tmp_path)
    now = 1_700_000_000.0
    goal_root = tmp_path / "goal_root"
    _publish_real_goal(
        goal_root,
        zone="클리어펠 야영지",
        target="진흙 토굴",
        quest_target="포식자",
        observed_at=now - 1.0,
    )
    log_path = _write_log(
        tmp_path / "KakaoClient.txt",
        [_log_line(now - 5.0, "클리어펠 야영지에 진입했습니다.")],
    )
    gate = vtc.TownDecisionGate(
        root=goal_root,
        artifact_dir=out_dir,
        log_path=log_path,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: _FakeHeaders(),
        prohibited_ui_fn=lambda f: (),
    )
    f1 = _make_town_frame(1, variant=91, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")
    f2 = _make_town_frame(1, variant=92, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")

    d1 = gate.decide(frame_bgr=f1, frame_id=1, captured_at=now - 0.05, now=now)
    assert d1.primed is True

    inf_path = out_dir / "inference.json"
    orig_inf = inf_path.read_bytes()
    inf_path.write_bytes(orig_inf + b" ")
    d_tampered = gate.decide(frame_bgr=f2, frame_id=2, captured_at=now + 0.05, now=now + 0.1)
    assert d_tampered.allow is False
    assert d_tampered.reason == "model_hash_mismatch"

    inf_path.write_bytes(orig_inf)
    idx_path = out_dir / "town_exam" / "index.json"
    idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
    idx_doc["exam_id"] = "b" * 64
    idx_path.write_text(json.dumps(idx_doc, ensure_ascii=False), encoding="utf-8")
    d_bad_exam = gate.decide(frame_bgr=f2, frame_id=3, captured_at=now + 0.15, now=now + 0.2)
    assert d_bad_exam.allow is False
    assert d_bad_exam.reason == "eval_unverified"


def test_per_call_root_and_log_path_context_preserved_across_validate_and_acknowledge(tmp_path: Path, _ready_artifact_template):
    out_dir, _ = _clone_ready_artifact(_ready_artifact_template, tmp_path)
    now = 1_700_000_000.0
    goal_root = tmp_path / "per_call_goal_root"
    _publish_real_goal(
        goal_root,
        zone="클리어펠 야영지",
        target="진흙 토굴",
        quest_target="포식자",
        observed_at=now - 1.0,
    )
    log_path = _write_log(
        tmp_path / "KakaoClient.txt",
        [_log_line(now - 5.0, "클리어펠 야영지에 입장했습니다.")],
    )
    gate = vtc.TownDecisionGate(
        root=None,
        artifact_dir=out_dir,
        log_path=None,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: _FakeHeaders(),
        prohibited_ui_fn=lambda f: (),
    )
    f1 = _make_town_frame(1, variant=91, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")
    f2 = _make_town_frame(1, variant=92, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")
    f3 = _make_town_frame(1, variant=93, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")

    d1 = gate.decide(frame_bgr=f1, frame_id=0, captured_at=now - 0.05, now=now, root=goal_root, log_path=log_path)
    assert d1.primed is True
    assert d1.frame_id == 0

    d2 = gate.decide(frame_bgr=f2, frame_id=1, captured_at=now + 0.05, now=now + 0.1, root=goal_root, log_path=log_path)
    assert d2.allow is True
    assert d2.frame_id == 1

    v = gate.validate(d2, frame_bgr=f3, frame_id=2, captured_at=now + 0.12, now=now + 0.15)
    assert v.allow is True
    assert v.frame_id == 2

    ack = gate.acknowledge(d2, dispatched=True, now=now + 0.16)
    assert ack.reason == "acknowledged"


def test_log_zone_observation_alias_canonicalized_for_real_read_goal(tmp_path: Path, _ready_artifact_template):
    out_dir, _ = _clone_ready_artifact(_ready_artifact_template, tmp_path)
    now = 1_700_000_000.0
    goal_root = tmp_path / "alias_goal_root"
    _publish_real_goal(
        goal_root,
        zone="클리어펠 야영지",
        target="진흙 토굴",
        quest_target="포식자",
        observed_at=now - 1.0,
    )
    gate = vtc.TownDecisionGate(
        root=goal_root,
        artifact_dir=out_dir,
        log_zone_fn=lambda cur_now: vtc.LogZoneObservation(
            zone="Clearfell Encampment",
            observed_at=cur_now - 2.0,
            offset=10,
        ),
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: _FakeHeaders(),
        prohibited_ui_fn=lambda f: (),
    )
    f1 = _make_town_frame(1, variant=91, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")
    d1 = gate.decide(frame_bgr=f1, frame_id=1, captured_at=now - 0.05, now=now)
    assert d1.primed is True
    assert d1.current_zone == "클리어펠 야영지"
    assert (goal_root / vtg.TOWN_GOAL_FILENAME).is_file()


def test_clock_and_id_edge_cases_fail_closed_without_crashing(tmp_path: Path, _ready_artifact_template):
    out_dir, _ = _clone_ready_artifact(_ready_artifact_template, tmp_path)
    now = 1_700_000_000.0
    goal_root = tmp_path / "clock_goal_root"
    _publish_real_goal(
        goal_root,
        zone="클리어펠 야영지",
        target="진흙 토굴",
        quest_target="포식자",
        observed_at=now - 1.0,
    )
    log_path = _write_log(
        tmp_path / "KakaoClient.txt",
        [_log_line(now - 5.0, "클리어펠 야영지에 진입했습니다.")],
    )
    gate = vtc.TownDecisionGate(
        root=goal_root,
        artifact_dir=out_dir,
        log_path=log_path,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: _FakeHeaders(),
        prohibited_ui_fn=lambda f: (),
    )
    f1 = _make_town_frame(1, variant=91, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")
    f2 = _make_town_frame(1, variant=92, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")
    f3 = _make_town_frame(1, variant=93, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")

    d_neg_id = gate.decide(frame_bgr=f1, frame_id=-1, captured_at=now - 0.05, now=now)
    assert d_neg_id.allow is False and d_neg_id.reason == "invalid_frame_meta"

    d_bool_id = gate.decide(frame_bgr=f1, frame_id=True, captured_at=now - 0.05, now=now)
    assert d_bool_id.allow is False and d_bool_id.reason == "invalid_frame_meta"

    d_nan_now = gate.decide(frame_bgr=f1, frame_id=1, captured_at=now - 0.05, now=float("nan"))
    assert d_nan_now.allow is False and d_nan_now.reason == "invalid_frame_meta"

    d_zero_now = gate.decide(frame_bgr=f1, frame_id=1, captured_at=0.0, now=0.0)
    assert d_zero_now.allow is False and d_zero_now.reason == "invalid_frame_meta"

    d_mixed_clock = gate.decide(frame_bgr=f1, frame_id=1, captured_at=120.0, now=now)
    assert d_mixed_clock.allow is False and d_mixed_clock.reason == "frame_stale"

    d_mono_now = gate.decide(frame_bgr=f1, frame_id=1, captured_at=119.95, now=120.0)
    assert d_mono_now.allow is False and d_mono_now.reason == "zone_log_future"

    d_hi = gate.decide(frame_bgr=f1, frame_id=10, captured_at=now - 0.05, now=now)
    assert d_hi.primed is True
    d_lo = gate.decide(frame_bgr=f2, frame_id=5, captured_at=now + 0.05, now=now + 0.1)
    assert d_lo.allow is False and d_lo.reason == "duplicate_frame"

    d_ok = gate.decide(frame_bgr=f2, frame_id=11, captured_at=now + 0.05, now=now + 0.1)
    assert d_ok.allow is True
    v_rewind = gate.validate(d_ok, frame_bgr=f3, frame_id=12, captured_at=now - 10.05, now=now - 10.0)
    assert v_rewind.allow is False and v_rewind.reason == "decision_expired"

    gate_log_fn = vtc.TownDecisionGate(
        root=goal_root,
        artifact_dir=out_dir,
        log_zone_fn=lambda cur_now: vtc.LogZoneObservation(
            zone="클리어펠 야영지",
            observed_at=now - 2.0,
            offset=1,
        ),
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: _FakeHeaders(),
        prohibited_ui_fn=lambda f: (),
    )
    d_fn_nan = gate_log_fn.decide(frame_bgr=f1, frame_id=1, captured_at=now - 0.05, now=float("nan"))
    assert d_fn_nan.allow is False and d_fn_nan.reason == "invalid_frame_meta"


def test_old_mocked_fixture_compatibility_and_new_fail_closed_guards(tmp_path: Path):
    art_ok = tmp_path / "legacy_ok"
    art_ok.mkdir()
    model = art_ok / "model.pt"
    model.write_bytes(b"legacy-weights")
    sha = hashlib.sha256(b"legacy-weights").hexdigest()
    exam_id = hashlib.sha256(b"legacy-exam").hexdigest()
    base_payload = {
        "version": 1,
        "status": "evaluated",
        "passed": True,
        "exam_id": exam_id,
        "model_path": "model.pt",
        "model_sha256": sha,
        "splits": {
            "disjoint_by_complete_sessions": True,
            "disjoint_frame_hashes_verified": True,
        },
        "heldout": {
            "independent": True,
            "passed": True,
            "n": 80,
        },
    }
    (art_ok / "evaluation.json").write_text(json.dumps(base_payload), encoding="utf-8")
    assert vtc.verify_town_artifact(art_ok).ok is True

    art_false_allow = tmp_path / "legacy_false_allow"
    art_false_allow.mkdir()
    (art_false_allow / "model.pt").write_bytes(b"legacy-weights")
    bad_allow = dict(base_payload, allow_actions=False)
    (art_false_allow / "evaluation.json").write_text(json.dumps(bad_allow), encoding="utf-8")
    assert vtc.verify_town_artifact(art_false_allow).ok is False

    art_bad_route = tmp_path / "legacy_bad_route"
    art_bad_route.mkdir()
    (art_bad_route / "model.pt").write_bytes(b"legacy-weights")
    bad_route = dict(base_payload, approved_routes=[{"kind": "town_move", "zone": "클리어펠 야영지", "target": ""}])
    (art_bad_route / "evaluation.json").write_text(json.dumps(bad_route), encoding="utf-8")
    assert vtc.verify_town_artifact(art_bad_route).ok is False


def test_relative_artifact_dir_and_chat_spoof_zone_log_protection(tmp_path: Path, monkeypatch, _ready_artifact_template):
    out_dir, _ = _clone_ready_artifact(_ready_artifact_template, tmp_path)
    monkeypatch.chdir(tmp_path)
    rel_res = vtc.verify_town_artifact(Path(out_dir.name))
    assert rel_res.ok is True
    assert rel_res.artifact_dir == out_dir.resolve()

    now = 1_700_000_000.0
    spoof_log = _write_log(
        tmp_path / "spoof.txt",
        [
            _log_line(now - 10.0, "아르듀라 카라반으로 진입했습니다."),
            _log_line(now - 2.0, "#FakeUser: 클리어펠 야영지에 진입했습니다."),
        ],
    )
    obs, reason, _ = vtc.read_recent_zone_from_log(spoof_log, now=now)
    assert reason == ""
    assert obs is not None
    assert obs.zone == "아르듀라 카라반"


def test_awaiting_transition_preserves_per_call_log_path_and_handles_invalid_clock(tmp_path: Path, _ready_artifact_template):
    out_dir, _ = _clone_ready_artifact(_ready_artifact_template, tmp_path)
    now = 1_700_000_000.0
    goal_root = tmp_path / "trans_goal_root"
    _publish_real_goal(
        goal_root,
        zone="클리어펠 야영지",
        target="진흙 토굴",
        quest_target="포식자",
        observed_at=now - 1.0,
    )
    log_path = _write_log(
        tmp_path / "KakaoClient.txt",
        [_log_line(now - 5.0, "클리어펠 야영지에 진입했습니다.")],
    )
    select_px = (round(0.76 * 960), round(0.42 * 576))
    gate = vtc.TownDecisionGate(
        root=None,
        artifact_dir=out_dir,
        log_path=None,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: True,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: _FakeHeaders({"waypoint"}),
        ocr_reader_fn=lambda patch: [{"text": "진흙 토굴", "x": 170, "y": 195, "w": 60, "h": 14}],
        prohibited_ui_fn=lambda f: (),
    )
    f1 = _make_town_frame(5, variant=91, marker_xy=select_px, color=(50, 240, 140), shape="circle")
    f2 = _make_town_frame(5, variant=92, marker_xy=select_px, color=(50, 240, 140), shape="circle")
    f3 = _make_town_frame(5, variant=93, marker_xy=select_px, color=(50, 240, 140), shape="circle")

    gate.decide(frame_bgr=f1, frame_id=1, captured_at=now - 0.05, now=now, root=goal_root, log_path=log_path)
    d_sel = gate.decide(frame_bgr=f2, frame_id=2, captured_at=now + 0.05, now=now + 0.1, root=goal_root, log_path=log_path)
    assert d_sel.allow is True
    assert gate.validate(d_sel, frame_bgr=f3, frame_id=3, captured_at=now + 0.12, now=now + 0.15).allow is True
    ack = gate.acknowledge(d_sel, dispatched=True, now=now + 0.16)
    assert ack.state == vtc.TownState.AWAITING_TRANSITION

    d_nan = gate.decide(frame_bgr=f3, frame_id=4, captured_at=now + 0.2, now=float("nan"))
    assert d_nan.allow is False and d_nan.reason == "invalid_clock"

    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(_log_line(now + 1.0, "진흙 토굴에 진입했습니다.") + "\n")

    d_done = gate.decide(frame_bgr=f3, frame_id=5, captured_at=now + 1.2, now=now + 1.25)
    assert d_done.allow is False
    assert d_done.completed is True
    assert d_done.state == vtc.TownState.TRANSITION_CONFIRMED
    assert d_done.reason == "area_transition_confirmed"
