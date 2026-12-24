import json
from pathlib import Path

from play_runtime import vision_town_goal as vtg


def test_ensure_auto_town_goal_falls_back_to_recent_field_and_clears_on_arrival(tmp_path):
    root = tmp_path / "training"
    root.mkdir()
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(
        "\n".join(
            [
                "2026/12/24 11:00:00 100 [INFO KakaoClient 1] : 고대 유적에 진입했습니다.",
                "2026/12/24 11:05:00 200 [INFO KakaoClient 1] : 성소 은신처에 진입했습니다.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    now = 1_798_051_000.0
    # 1) In hideout without town_goal.json -> auto-creates goal targeting recent hunting field
    goal = vtg.ensure_auto_town_goal(
        root,
        current_zone="성소 은신처",
        log_path=log_path,
        now=now,
    )
    assert goal is not None
    assert goal["zone"] == "성소 은신처"
    assert goal["target"] == "고대 유적"
    assert goal["quest_target"] == "고대 유적"
    goal_file = root / vtg.TOWN_GOAL_FILENAME
    assert goal_file.is_file()
    assert vtg.read_goal(root, log_zone="성소 은신처", now=now + 1.0) == goal

    # 2) Arrived at target hunting field -> auto-clears town_goal.json
    cleared = vtg.ensure_auto_town_goal(
        root,
        current_zone="고대 유적",
        log_path=log_path,
        now=now + 5.0,
    )
    assert cleared is None
    assert not goal_file.exists()


def test_ensure_auto_town_goal_prefers_quest_target_over_log_fallback(tmp_path):
    root = tmp_path / "training"
    root.mkdir()
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(
        "\n".join(
            [
                "2026/12/24 11:00:00 100 [INFO KakaoClient 1] : 잊힌 동굴에 진입했습니다.",
                "2026/12/24 11:05:00 200 [INFO KakaoClient 1] : 클리어펠 야영지에 진입했습니다.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    zones = [
        {"name_ko": "클리어펠 야영지", "is_town": True, "connected_zones": ["클리어펠"]},
        {"name_ko": "클리어펠", "is_town": False, "connected_zones": ["클리어펠 야영지", "잊힌 동굴"]},
        {"name_ko": "잊힌 동굴", "is_town": False, "connected_zones": ["클리어펠"]},
    ]
    quests = [{"objective": "클리어펠로 이동하여 적 처치"}]
    now = 1_798_051_100.0

    goal = vtg.ensure_auto_town_goal(
        root,
        current_zone="클리어펠 야영지",
        log_path=log_path,
        quests=quests,
        zones=zones,
        now=now,
    )
    assert goal is not None
    assert goal["zone"] == "클리어펠 야영지"
    assert goal["target"] == "클리어펠"
    assert goal["quest_target"] == "클리어펠"


def test_latest_field_zone_skips_unknown_and_null_system_scenes(tmp_path):
    root = tmp_path / "training"
    root.mkdir()
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(
        "\n".join(
            [
                "2026/12/24 11:00:00 100 [INFO KakaoClient 1] : 붉은 협곡에 진입했습니다.",
                "2026/12/24 11:01:00 110 [INFO KakaoClient 1] [SCENE] Set Source [(null)]",
                "2026/12/24 11:02:00 120 [INFO KakaoClient 1] [SCENE] Set Source [(unknown)]",
                "2026/12/24 11:03:00 130 [INFO KakaoClient 1] : (unknown)에 진입했습니다.",
                "2026/12/24 11:04:00 140 [INFO KakaoClient 1] : 성소 은신처에 진입했습니다.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    now = 1_798_051_200.0
    goal = vtg.ensure_auto_town_goal(
        root,
        current_zone="성소 은신처",
        log_path=log_path,
        now=now,
    )
    assert goal is not None
    assert goal["zone"] == "성소 은신처"
    assert goal["target"] == "붉은 협곡"
    assert goal["quest_target"] == "붉은 협곡"


def test_town_control_gate_accepts_hideout_auto_goal_for_known_field(tmp_path):
    from play_runtime import vision_town_control as vtc

    root = tmp_path / "training"
    root.mkdir()
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(
        "\n".join(
            [
                "2026/12/24 11:00:00 100 [INFO KakaoClient 1] : 항만에 진입했습니다.",
                "2026/12/24 11:05:00 200 [INFO KakaoClient 1] : 성소 은신처에 진입했습니다.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    now = 1_798_051_300.0
    goal = vtg.ensure_auto_town_goal(
        root,
        current_zone="성소 은신처",
        log_path=log_path,
        now=now,
    )
    assert goal is not None
    assert goal["zone"] == "성소 은신처"
    assert goal["target"] == "항만"

    gate = vtc.TownDecisionGate(root=root, log_path=log_path)
    resolved, err_code, _ = gate._read_and_validate_goal(
        root=root,
        current_zone="성소 은신처",
        now=now + 1.0,
    )
    assert err_code == ""
    assert resolved is not None
    assert resolved[0] == "항만"


def test_vision_session_recovery_uses_real_point_and_plan_without_undefined_symbol():
    import ast
    import numpy as np
    from play_runtime import vision_actions as va

    session_src = (
        Path(__file__).resolve().parent.parent / "play_runtime" / "vision_session.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(session_src)
    undef = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id == "_point_or_reason"
    ]
    assert undef == []

    # Verify real _point / _plan / extract_bounds_recovery_walk pipeline end-to-end
    frame = np.random.default_rng(7).integers(20, 220, size=(576, 960, 3), dtype=np.uint8)
    shot = {"client": (0, 0, 960, 576)}
    bindings = {
        1: "mouse_left",
        ord("W"): "move_up",
        ord("S"): "move_down",
        ord("A"): "move_left",
        ord("D"): "move_right",
    }
    pred = {"keys": ["mouse_left"], "cursor": [0.82, 0.28], "confidence": 0.91}
    rec_pred = va.extract_bounds_recovery_walk(pred, shot, frame, bindings)
    assert rec_pred is not None
    rec_point = va._point(rec_pred, shot, frame)
    assert isinstance(rec_point, dict) and "x" in rec_point and "y" in rec_point
    rec_plan = va._plan(rec_pred["keys"], bindings, rec_point)
    assert rec_plan and all(call[0] == "walk_pulse" for call in rec_plan)


def _setup_hideout_goal(tmp_path, target="항만", now=None):
    import time
    if now is None:
        now = time.time()
    root = tmp_path / "training"
    root.mkdir(exist_ok=True)
    log_path = tmp_path / "KakaoClient.txt"
    ts1 = time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(now - 10.0))
    ts2 = time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(now - 2.0))
    log_path.write_text(
        "\n".join(
            [
                f"{ts1} 100 [INFO KakaoClient 1] : {target}에 진입했습니다.",
                f"{ts2} 200 [INFO KakaoClient 1] : 성소 은신처에 진입했습니다.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    goal = vtg.ensure_auto_town_goal(root, current_zone="성소 은신처", log_path=log_path, now=now)
    assert goal is not None
    return root, log_path, now


def test_local_waypoint_fallback_opens_waypoint_in_hideout_without_model(tmp_path):
    import numpy as np
    from play_runtime import vision_town_control as vtc

    root, log_path, now = _setup_hideout_goal(tmp_path)
    frame = np.random.default_rng(7).integers(20, 220, size=(576, 960, 3), dtype=np.uint8)
    gate = vtc.TownDecisionGate(
        root=root,
        artifact_dir=tmp_path / "missing_town_model",
        log_path=log_path,
        allow_local_waypoint_fallback=True,
        waypoint_name_fn=lambda f: (459, 144),
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: [],
        prohibited_ui_fn=lambda f: False,
    )
    # 1st frame primes pair, 2nd frame issues waypoint_open
    d1 = gate.decide(frame_bgr=frame, frame_id=1, captured_at=now + 1.0, now=now + 1.05)
    assert d1.allow is False and d1.primed is True
    frame2 = frame.copy()
    frame2[0, 0] ^= 1
    d2 = gate.decide(frame_bgr=frame2, frame_id=2, captured_at=now + 1.1, now=now + 1.15)
    assert d2.allow is True
    assert d2.kind == "waypoint_open"
    assert d2.actions == ("mouse_left",)
    v = gate.validate(d2, frame_bgr=frame2, frame_id=3, captured_at=now + 1.2, now=now + 1.25)
    assert v.allow is True


def test_local_waypoint_fallback_scans_without_timeout_when_waypoint_not_visible(tmp_path):
    import numpy as np
    from play_runtime import vision_town_control as vtc

    root, log_path, now = _setup_hideout_goal(tmp_path)
    frame = np.random.default_rng(7).integers(20, 220, size=(576, 960, 3), dtype=np.uint8)
    gate = vtc.TownDecisionGate(
        root=root,
        artifact_dir=tmp_path / "missing_town_model",
        log_path=log_path,
        allow_local_waypoint_fallback=True,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: [],
        prohibited_ui_fn=lambda f: False,
    )
    d = gate.decide(frame_bgr=frame, frame_id=1, captured_at=now + 1.0, now=now + 1.05)
    assert d.allow is False
    assert d.reason == "local_waypoint_scanning"
    assert d.state == vtc.TownState.IDLE


def test_local_waypoint_fallback_selects_verified_field_when_endgame_target_not_on_map(tmp_path):
    import numpy as np
    from play_runtime import vision_town_control as vtc

    root, log_path, now = _setup_hideout_goal(tmp_path, target="항만")
    frame = np.random.default_rng(7).integers(20, 220, size=(576, 960, 3), dtype=np.uint8)
    ocr_rows = [{"text": "오리아스 광장", "x": 300, "y": 200, "w": 80, "h": 20}]
    gate = vtc.TownDecisionGate(
        root=root,
        artifact_dir=tmp_path / "missing_town_model",
        log_path=log_path,
        allow_local_waypoint_fallback=True,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: True,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: [{"panel": "waypoint", "text": "거점", "x": 100, "y": 40, "w": 40, "h": 20}],
        ocr_reader_fn=lambda f: ocr_rows,
        prohibited_ui_fn=lambda f: False,
    )
    d1 = gate.decide(frame_bgr=frame, frame_id=1, captured_at=now + 1.0, now=now + 1.05)
    assert d1.allow is False and d1.primed is True
    frame2 = frame.copy()
    frame2[0, 0] ^= 1
    d2 = gate.decide(frame_bgr=frame2, frame_id=2, captured_at=now + 1.1, now=now + 1.15)
    assert d2.allow is True
    assert d2.kind == "waypoint_select"
    assert d2.actions == ("mouse_left",)
    v = gate.validate(d2, frame_bgr=frame2, frame_id=3, captured_at=now + 1.2, now=now + 1.25)
    assert v.allow is True


def test_default_town_gate_strict_contract_unchanged_without_fallback(tmp_path):
    import numpy as np
    from play_runtime import vision_town_control as vtc

    root, log_path, now = _setup_hideout_goal(tmp_path)
    frame = np.random.default_rng(7).integers(20, 220, size=(576, 960, 3), dtype=np.uint8)
    gate = vtc.TownDecisionGate(
        root=root,
        artifact_dir=tmp_path / "missing_town_model",
        log_path=log_path,
        # default allow_local_waypoint_fallback=False
    )
    d = gate.decide(frame_bgr=frame, frame_id=1, captured_at=now + 1.0, now=now + 1.05)
    assert d.allow is False
    assert d.reason in ("not_in_town", "model_missing", "artifact_dir_invalid")


def test_local_fallback_zone_recovers_from_stale_or_missing_zone_log(tmp_path):
    import time
    import numpy as np
    from play_runtime import vision_town_control as vtc

    now = time.time()
    root = tmp_path / "training"
    root.mkdir()
    # Log file with no zone lines in tail (simulates 4MB+ debug log after 2.5h in hideout)
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text("2026/12/24 13:00:00 100 [INFO KakaoClient 1] debug line only\n" * 20, encoding="utf-8")
    vtg.publish_goal(
        root,
        {
            "version": 1,
            "zone": "성소 은신처",
            "target": "항만",
            "quest_target": "항만",
            "observed_at": now,
        },
    )
    frame = np.random.default_rng(11).integers(20, 220, size=(576, 960, 3), dtype=np.uint8)
    frame2 = frame.copy()
    frame2[0, 0] ^= 1

    gate = vtc.TownDecisionGate(
        root=root,
        artifact_dir=tmp_path / "missing_town_model",
        log_path=log_path,
        allow_local_waypoint_fallback=True,
        waypoint_name_fn=lambda f: (459, 144),
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: [],
        prohibited_ui_fn=lambda f: False,
    )
    # Without fallback_zone -> stays zone_log_missing
    d_miss = gate.decide(frame_bgr=frame, frame_id=1, captured_at=now + 1.0, now=now + 1.05)
    assert d_miss.allow is False
    assert d_miss.reason == "zone_log_missing"

    # With fallback_zone="성소 은신처" -> primes, issues waypoint_open, and passes validate()
    d1 = gate.decide(
        frame_bgr=frame, frame_id=2, captured_at=now + 1.1, now=now + 1.15, fallback_zone="성소 은신처"
    )
    assert d1.allow is False and d1.primed is True
    d2 = gate.decide(
        frame_bgr=frame2, frame_id=3, captured_at=now + 1.2, now=now + 1.25, fallback_zone="성소 은신처"
    )
    assert d2.allow is True and d2.kind == "waypoint_open"
    v = gate.validate(
        d2, frame_bgr=frame2, frame_id=4, captured_at=now + 1.3, now=now + 1.35, fallback_zone="성소 은신처"
    )
    assert v.allow is True


def test_farm_travel_waypoint_name_blue_pillar_fallback(monkeypatch):
    import cv2
    import numpy as np
    from play_runtime import farm_travel, poe2_quest_goal_matcher

    # Create synthetic frame with a blue pillar (HSV ~ (110, 200, 230)) and blended waypoint template
    frame = np.full((576, 960, 3), 30, dtype=np.uint8)
    pillar_hsv = np.full((85, 45, 3), (110, 200, 230), dtype=np.uint8)
    pillar_bgr = cv2.cvtColor(pillar_hsv, cv2.COLOR_HSV2BGR)
    frame[180:265, 680:725] = pillar_bgr

    tpl = np.zeros((16, 32), dtype=np.uint8)
    tpl[4:12, 6:26] = 220
    tpl[2:14, 14:18] = 255
    # Blend template onto frame above the pillar (score ~0.7+ on local template match)
    patch = cv2.cvtColor(tpl, cv2.COLOR_GRAY2BGR)
    frame[170:186, 686:718] = (0.65 * patch + 0.35 * frame[170:186, 686:718]).astype(np.uint8)

    monkeypatch.setattr(farm_travel, "_match_local_labels", lambda f: (None, []))
    monkeypatch.setattr(poe2_quest_goal_matcher, "_label_features", lambda: {"waypoint": tpl})
    monkeypatch.setattr(farm_travel, "passive_text", lambda f: [])

    pt = farm_travel.waypoint_name(frame)
    assert pt is not None
    assert 670 <= pt[0] <= 730
    assert 160 <= pt[1] <= 200


def test_zone_tracker_exposes_zone_name_and_kind_from_user_state(tmp_path, monkeypatch):
    import json
    from play_runtime import vision_session as vs

    appdata = tmp_path / "appdata"
    state_dir = appdata / "Poe2Guide"
    state_dir.mkdir(parents=True)
    (state_dir / "user_state.json").write_text(
        json.dumps({"current_zone": "성소 은신처"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("APPDATA", str(appdata))
    tracker = vs._ZoneTracker(root=tmp_path / "training")
    kind, _ = tracker.poll(force=True)
    assert kind == "hideout"
    assert tracker.zone_kind == "hideout"
    assert tracker.zone_name == "성소 은신처"


def test_hub_explore_walk_prediction_rotates_8_directions_walk_only():
    import numpy as np
    from play_runtime import vision_actions as va
    from play_runtime import vision_session as vs

    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    shot = {"client": (0, 0, 960, 576)}
    bindings = {
        1: "mouse_left",
        ord("W"): "move_up",
        ord("S"): "move_down",
        ord("A"): "move_left",
        ord("D"): "move_right",
    }
    seen = set()
    for idx in range(len(vs._HUB_EXPLORE_DIRECTIONS)):
        pred = vs._hub_explore_walk_prediction(idx)
        seen.add(tuple(pred["keys"]))
        assert va.is_walk_only(pred["keys"])
        pt = va._point(pred, shot, frame)
        assert pt is not None
        plan = va._plan(pred["keys"], bindings, pt)
        assert plan and all(call[0] == "walk_pulse" for call in plan)
    assert len(seen) == 8


def test_should_hub_explore_walk_triggers_on_wall_stall_even_with_non_empty_keys():
    from play_runtime import vision_session as vs

    # Triggers on wall stall, oscillation, or scan_frames >= 10
    assert vs._should_hub_explore_walk(
        zone_kind="hideout",
        has_active_town_goal=True,
        hub_empty_streak=0,
        static_streak=10,
    ) is True
    assert vs._should_hub_explore_walk(
        zone_kind="hideout",
        has_active_town_goal=True,
        hub_empty_streak=0,
        static_streak=0,
        scan_frames=10,
    ) is True
    assert vs._should_hub_explore_walk(
        zone_kind="hideout",
        has_active_town_goal=True,
        hub_empty_streak=0,
        static_streak=0,
        oscillations=4,
    ) is True
    # Latched explore stays active even when static_streak drops back to 0
    assert vs._should_hub_explore_walk(
        zone_kind="hideout",
        has_active_town_goal=True,
        hub_empty_streak=0,
        static_streak=0,
        hub_explore_active=True,
    ) is True
    assert vs._should_hub_explore_walk(
        zone_kind="hideout",
        has_active_town_goal=False,
        hub_empty_streak=10,
        static_streak=20,
        hub_explore_active=True,
    ) is False

    # Open corridor holds for 2.8s; wall stall (static_streak >= 5) turns early after 0.7s
    idx, rot = vs._advance_hub_explore_dir(0, 0.0, 100.0, interval=2.8, static_streak=0)
    assert (idx, rot) == (0, 100.0)
    idx, rot = vs._advance_hub_explore_dir(idx, rot, 102.7, interval=2.8, static_streak=0)
    assert (idx, rot) == (0, 100.0)
    idx, rot = vs._advance_hub_explore_dir(idx, rot, 102.81, interval=2.8, static_streak=0)
    assert (idx, rot) == (1, 102.81)
    # Wall hit before 0.7s does not spin; after 0.7s turns immediately
    idx, rot = vs._advance_hub_explore_dir(idx, rot, 103.2, interval=2.8, static_streak=5)
    assert (idx, rot) == (1, 102.81)
    idx, rot = vs._advance_hub_explore_dir(idx, rot, 103.52, interval=2.8, static_streak=5)
    assert (idx, rot) == (2, 103.52)


def test_local_waypoint_decide_avoids_duplicate_waypoint_and_ocr_calls(tmp_path):
    import numpy as np
    from play_runtime import vision_town_control as vtc

    root, log_path, now = _setup_hideout_goal(tmp_path, target="항만")
    frame = np.random.default_rng(13).integers(20, 220, size=(576, 960, 3), dtype=np.uint8)
    wp_calls = []
    ocr_calls = []

    def count_wp(f):
        wp_calls.append(1)
        return (459, 144)

    def count_ocr(f):
        ocr_calls.append(1)
        return [{"text": "오리아스 광장", "x": 300, "y": 200, "w": 80, "h": 20}]

    # 1) waypoint_open: waypoint_name_fn called once per decide(), not twice
    gate_open = vtc.TownDecisionGate(
        root=root,
        artifact_dir=tmp_path / "missing_town_model",
        log_path=log_path,
        allow_local_waypoint_fallback=True,
        waypoint_name_fn=count_wp,
        waypoint_map_fn=lambda f: False,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: [],
        ocr_reader_fn=lambda f: [],
        prohibited_ui_fn=lambda f: False,
    )
    gate_open.decide(frame_bgr=frame, frame_id=1, captured_at=now + 1.0, now=now + 1.05)
    assert len(wp_calls) == 1

    # 2) waypoint_select: ocr_reader_fn called once per decide(), not twice
    gate_sel = vtc.TownDecisionGate(
        root=root,
        artifact_dir=tmp_path / "missing_town_model",
        log_path=log_path,
        allow_local_waypoint_fallback=True,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: True,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: [{"panel": "waypoint", "text": "거점", "x": 100, "y": 40, "w": 40, "h": 20}],
        ocr_reader_fn=count_ocr,
        prohibited_ui_fn=lambda f: False,
    )
    gate_sel.decide(frame_bgr=frame, frame_id=1, captured_at=now + 1.0, now=now + 1.05)
    assert len(ocr_calls) == 1


def test_capture_ok_strict_default_and_relaxed_town_max_age():
    import time
    import pytest
    from play_runtime import vision_session as vs

    now = time.monotonic()
    shot = {
        "ok": True,
        "gameHwnd": 1234,
        "cropFallback": False,
        "captureStart": now - 0.45,
    }
    # Strict default (0.16s) rejects 0.45s age
    with pytest.raises(vs._Stop) as exc_info:
        vs._capture_ok(shot, 1234, None)
    assert exc_info.value.code == "capture_stale"

    # Relaxed town revalidation max_age=1.5s accepts 0.45s age after local OCR
    vs._capture_ok(shot, 1234, None, max_age=1.5)


def test_write_json_retry_refreshes_heartbeat_files_for_town_allow(tmp_path):
    import json
    import os
    import threading
    import time
    from types import SimpleNamespace
    from play_runtime import vision_session as vs

    status_path = tmp_path / "status.json"
    stream_path = tmp_path / "stream_status.json"
    old_ts = time.time() - 2.0
    base_payload = {
        "pid": os.getpid(),
        "running": True,
        "frameId": 42,
        "updatedAt": old_ts,
        "ts": old_ts,
    }

    def write_json(path, data):
        path.write_text(json.dumps(data), encoding="utf-8")
        return True

    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    bot = SimpleNamespace(write_json_safe=write_json)
    write_json(status_path, base_payload)
    write_json(stream_path, base_payload)
    # Stale (>1.25s) before refresh
    assert vs._healthy(read_json, status_path, os.getpid(), "updatedAt") is False
    assert vs._healthy(read_json, stream_path, os.getpid(), "ts") is False

    cancel = threading.Event()
    for path, stamp, err_code in (
        (status_path, "updatedAt", "status_unhealthy"),
        (stream_path, "ts", "stream_status_unhealthy"),
    ):
        refreshed = dict(read_json(path))
        refreshed[stamp] = time.time()
        vs._write_json_retry(
            bot,
            path,
            refreshed,
            cancel,
            code=f"{err_code}_write_failed",
            message="세션 상태 파일 갱신에 실패해 복구합니다.",
            category="worker",
            stop_label="연습 AI 중지",
            mode_label="연습 AI",
        )
        assert vs._healthy(read_json, path, os.getpid(), stamp) is True
        assert read_json(path)["frameId"] == 42


def test_non_zone_scene_filters_act6_and_endgame():
    from play_runtime import vision_session as vs
    from play_runtime import vision_town_control as vtc

    for non_zone in ("6장", "1장", "Act 6", "엔드게임", "endgame", "(unknown)", "loading"):
        assert vtc._NON_ZONE_SCENE_RE.match(non_zone) is not None
        assert vs._ZONE_NON_AREA_RE.fullmatch(non_zone) is not None
    assert vtc._NON_ZONE_SCENE_RE.match("성소 은신처") is None
    assert vs._ZONE_NON_AREA_RE.fullmatch("성소 은신처") is None


def test_waypoint_blue_nodes_detection_hover_cycle_and_snap(tmp_path):
    import cv2
    import numpy as np
    from play_runtime import vision_town_control as vtc

    frame = np.full((576, 960, 3), 20, dtype=np.uint8)
    orb_bgr = cv2.cvtColor(np.full((12, 12, 3), (105, 200, 220), dtype=np.uint8), cv2.COLOR_HSV2BGR)
    # 2 valid orbs inside map area + 1 near 7-tab close button (750, 25) that must be excluded
    frame[220:232, 310:322] = orb_bgr
    frame[300:312, 500:512] = orb_bgr
    frame[20:32, 745:757] = orb_bgr

    nodes = vtc.find_waypoint_blue_nodes(frame)
    assert len(nodes) == 2
    assert abs(nodes[0][0] - 316) <= 2 and abs(nodes[0][1] - 226) <= 2
    assert abs(nodes[1][0] - 506) <= 2 and abs(nodes[1][1] - 306) <= 2

    root, log_path, now = _setup_hideout_goal(tmp_path, target="항만")
    gate = vtc.TownDecisionGate(
        root=root,
        artifact_dir=tmp_path / "missing_town_model",
        log_path=log_path,
        allow_local_waypoint_fallback=True,
        ocr_reader_fn=lambda f: [{"text": "오리아스 광장", "x": 280, "y": 170, "w": 80, "h": 20}],
    )
    # Hover cycles with default now_mono=None (exercises time.monotonic()) and explicit now_mono
    h0 = gate.next_local_waypoint_hover_px(frame)
    assert h0 == nodes[0]
    gate._local_hover_idx = 0
    gate._local_hover_last_mono = 0.0
    h1 = gate.next_local_waypoint_hover_px(frame, now_mono=10.0)
    assert h1 == nodes[0]
    assert gate.next_local_waypoint_hover_px(frame, now_mono=10.5) is None
    h2 = gate.next_local_waypoint_hover_px(frame, now_mono=10.85)
    assert h2 == nodes[1]

    # _find_local_waypoint_select snaps tooltip OCR (320, 180) to blue orb (316, 226)
    found = gate._find_local_waypoint_select(frame, "항만")
    assert found is not None
    fx, fy, eff_target, _ = found
    assert eff_target == "오리아스 광장"
    assert (fx, fy) == nodes[0]


def test_zone_tracker_ignores_act6_set_source_and_preserves_hideout(tmp_path):
    import time
    from play_runtime import vision_session as vs

    now = time.time()
    ts1 = time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(now - 5.0))
    ts2 = time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(now - 1.0))
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(
        "\n".join(
            [
                f"{ts1} 100 a1b2c3d4 [INFO Client 4321] : 성소 은신처에 진입했습니다.",
                f"{ts2} 200 a1b2c3d4 [INFO Client 4321] [SCENE] Set Source [6장]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert vs._extract_verified_area_transition("[SCENE] Set Source [6장]") is None

    tracker = vs._ZoneTracker(root=tmp_path / "training", log_path=log_path)
    tracker.bind_target(4321, process_create_time=now - 60.0)
    kind, _ = tracker.poll(force=True)
    assert kind == "hideout"
    assert tracker.zone_kind == "hideout"
    assert tracker.zone_name == "성소 은신처"
    assert tracker.log_zone_name == "성소 은신처"


def test_panels_waypoint_map_recognizes_7tab_close_button_with_shift(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import panels, poe2_quest_goal_matcher as pqm
    import ui_header_detector

    class FakeOcr:
        def __init__(self, lang):
            pass

        def recognize_bgr(self, img, upscale=3):
            return [{"text": "순간이동"}]

        def close(self):
            pass

    monkeypatch.setattr(pqm, "PersistentWinRtOcr", FakeOcr)
    monkeypatch.setattr(
        ui_header_detector,
        "detect_ui_headers",
        lambda frame: SimpleNamespace(visible_panels=set()),
    )

    # Normal hideout frame without red X close button -> False
    plain = np.full((576, 960, 3), 25, dtype=np.uint8)
    assert panels.waypoint_map(plain) is False

    # 7-tab waypoint close button centered at actual GameFrames (600, 14) and legacy (750, 23)
    for cx, cy in ((600, 14), (600, 15), (750, 21), (750, 23), (750, 25)):
        frame = np.full((576, 960, 3), 25, dtype=np.uint8)
        frame[cy - 4 : cy + 5, cx - 4 : cx + 5] = (20, 40, 200)
        assert panels.waypoint_map(frame) is True


def test_zone_tracker_recovers_hideout_after_600kb_chat_padding(tmp_path):
    import time
    from play_runtime import vision_session as vs

    now = time.time()
    ts1 = time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(now - 30.0))
    ts2 = time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(now - 2.0))
    log_path = tmp_path / "KakaoClient.txt"
    pad_line = f"{ts2} 200 a1b2c3d4 [INFO Client 4321] # global chat noise " + ("x" * 100) + "\n"
    # Exceed 512KB initial tail so expanded 4MB scan is exercised
    content = f"{ts1} 100 a1b2c3d4 [INFO Client 4321] : 성소 은신처에 진입했습니다.\n" + (pad_line * 4200)
    assert len(content.encode("utf-8")) > 524_288
    log_path.write_text(content, encoding="utf-8")

    tracker = vs._ZoneTracker(root=tmp_path / "training", log_path=log_path)
    tracker.bind_target(4321, process_create_time=now - 120.0)
    kind, _ = tracker.poll(force=True)
    assert kind == "hideout"
    assert tracker.zone_name == "성소 은신처"


def test_panels_7tab_ocr_typo_tolerance_for_waypoint_title(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import panels, poe2_quest_goal_matcher as pqm
    import ui_header_detector

    class TypoOcr:
        def __init__(self, lang):
            pass

        def recognize_bgr(self, img, upscale=3):
            return [{"text": "순간이등"}]

        def close(self):
            pass

    monkeypatch.setattr(pqm, "PersistentWinRtOcr", TypoOcr)
    monkeypatch.setattr(
        ui_header_detector,
        "detect_ui_headers",
        lambda frame: SimpleNamespace(visible_panels=set()),
    )
    frame = np.full((576, 960, 3), 25, dtype=np.uint8)
    frame[10:19, 596:605] = (20, 40, 200)
    assert panels.waypoint_map(frame) is True


def test_ensure_auto_town_goal_refreshes_observed_at_after_15s(tmp_path):
    root, log_path, now = _setup_hideout_goal(tmp_path, target="항만")
    # Before 15s: keeps original observed_at
    g1 = vtg.ensure_auto_town_goal(root, current_zone="성소 은신처", log_path=log_path, now=now + 10.0)
    assert g1 is not None and g1["observed_at"] == now
    # After 15s (e.g. 20s): refreshes observed_at so TownControlConfig(30s) never hits goal_stale
    g2 = vtg.ensure_auto_town_goal(root, current_zone="성소 은신처", log_path=log_path, now=now + 20.0)
    assert g2 is not None and g2["observed_at"] == now + 20.0
    assert g2["target"] == "항만"


def test_act6_field_zones_select_and_validate_while_hideout_excluded(tmp_path):
    import numpy as np
    from play_runtime import vision_town_control as vtc

    assert vtc.canonical_zone_name("오리아나의 꿈") == "오리아나의 꿈"
    assert vtc.canonical_zone_name("타락한광야") == "타락한 광야"
    assert vtc.is_verified_town("성소 은신처") is True
    assert vtc.is_verified_town("타락한 광야") is False

    root, log_path, now = _setup_hideout_goal(tmp_path, target="항만")
    frame = np.random.default_rng(21).integers(20, 220, size=(576, 960, 3), dtype=np.uint8)
    frame2 = frame.copy()
    frame2[0, 0] ^= 1

    # Hideout tooltip must NOT be selected as a hunting field
    gate_skip = vtc.TownDecisionGate(
        root=root,
        artifact_dir=tmp_path / "missing_town_model",
        log_path=log_path,
        allow_local_waypoint_fallback=True,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: True,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: [{"panel": "waypoint", "text": "거점", "x": 100, "y": 40, "w": 40, "h": 20}],
        ocr_reader_fn=lambda f: [{"text": "성소 은신처", "x": 300, "y": 200, "w": 80, "h": 20}],
        prohibited_ui_fn=lambda f: False,
    )
    d_skip = gate_skip.decide(frame_bgr=frame, frame_id=1, captured_at=now + 1.0, now=now + 1.05)
    assert d_skip.allow is False and d_skip.reason == "local_waypoint_ocr_waiting"

    # Act 6 field ("타락한 광야") selects, primes, and passes validate()
    gate_ok = vtc.TownDecisionGate(
        root=root,
        artifact_dir=tmp_path / "missing_town_model",
        log_path=log_path,
        allow_local_waypoint_fallback=True,
        waypoint_name_fn=lambda f: None,
        waypoint_map_fn=lambda f: True,
        checkpoint_map_fn=lambda f: False,
        detect_headers_fn=lambda f: [{"panel": "waypoint", "text": "거점", "x": 100, "y": 40, "w": 40, "h": 20}],
        ocr_reader_fn=lambda f: [{"text": "타락한광야", "x": 300, "y": 200, "w": 80, "h": 20}],
        prohibited_ui_fn=lambda f: False,
    )
    d1 = gate_ok.decide(frame_bgr=frame, frame_id=1, captured_at=now + 1.0, now=now + 1.05)
    assert d1.allow is False and d1.primed is True
    d2 = gate_ok.decide(frame_bgr=frame2, frame_id=2, captured_at=now + 1.1, now=now + 1.15)
    assert d2.allow is True and d2.kind == "waypoint_select" and d2.target_zone == "타락한 광야"
    v = gate_ok.validate(d2, frame_bgr=frame2, frame_id=3, captured_at=now + 1.2, now=now + 1.25)
    assert v.allow is True


def test_read_recent_zone_parses_scene_and_loading_screen_and_ignores_act6(tmp_path):
    import time
    from play_runtime import vision_town_control as vtc

    now = time.time()
    ts1 = time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(now - 4.0))
    ts2 = time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(now - 2.0))
    ts3 = time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(now - 1.0))
    log_path = tmp_path / "KakaoClient.txt"
    log_path.write_text(
        "\n".join(
            [
                f"{ts1} 100 a1b2 [INFO Client 199076] [SCENE] Set Source [도리아니의 꿈]",
                f"{ts2} 200 a1b2 [INFO Client 199076] [LOADING SCREEN] (도리아니의 꿈) Duration = 1.54242 seconds",
                f"{ts3} 300 a1b2 [INFO Client 199076] [SCENE] Set Source [6장]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    obs, reason, _ = vtc.read_recent_zone_from_log(log_path, now=now)
    assert reason == ""
    assert obs is not None
    assert obs.zone == "도리아니의 꿈"


def test_should_field_explore_walk_requires_10_empty_frames_and_only_in_field():
    from play_runtime import vision_session as vs

    # Below 10 empty frames -> False (preserves short empty_keys behavior)
    assert vs._should_field_explore_walk(zone_kind="combat", field_empty_streak=9) is False
    assert vs._should_field_explore_walk(zone_kind="field", field_empty_streak=9) is False
    # >= 10 empty frames in hunting field -> True
    assert vs._should_field_explore_walk(zone_kind="combat", field_empty_streak=10) is True
    assert vs._should_field_explore_walk(zone_kind="field", field_empty_streak=15) is True
    # Never triggers in hideout or town
    assert vs._should_field_explore_walk(zone_kind="hideout", field_empty_streak=20) is False
    assert vs._should_field_explore_walk(zone_kind="town", field_empty_streak=20) is False


def test_revive_point_from_overlay_detects_death_banner_and_button(monkeypatch):
    import numpy as np
    from play_runtime import panels, poe2_checkpoint as ckpt, poe2_local_reflex_bot as bot

    frame = np.full((576, 960, 3), 20, dtype=np.uint8)
    # Red death banner inside [384:410, 423:539]
    frame[388:404, 440:520] = (10, 10, 200)
    monkeypatch.setattr(bot, "estimate_hp_mp_ratio_bgr", lambda f: (0.0, 0.5))
    monkeypatch.setattr(
        panels,
        "passive_text",
        lambda crop: [
            {"text": "사망했습니다", "x": 25, "y": 10, "w": 90, "h": 18},
            {"text": "체크포인트에서 부활", "x": 48, "y": 50, "w": 66, "h": 8},
        ],
    )
    pt = ckpt.revive_point_from_overlay(frame)
    assert pt is not None
    assert 450 <= pt[0] <= 530
    assert 415 <= pt[1] <= 445


def test_revive_branch_uses_rev_sample_not_unbound_sample():
    src = (
        Path(__file__).resolve().parent.parent / "play_runtime" / "vision_session.py"
    ).read_text(encoding="utf-8")
    idx = src.index('diag.record_gate("revive_click")')
    snippet = src[max(0, idx - 2500) : idx + 80]
    assert "rev_sample = dict(" in snippet
    assert "dict(rev_sample, updatedAt=now_hb)" in snippet
    assert "dict(rev_sample, ts=now_hb)" in snippet
    assert "verify_worker_and_read_seq(require_unchanged=True)" in snippet
    assert "dict(sample," not in snippet


def test_revive_point_from_overlay_falls_back_below_death_banner_when_button_ocr_mangled(monkeypatch):
    import numpy as np
    from play_runtime import panels, poe2_checkpoint as ckpt, poe2_local_reflex_bot as bot

    frame = np.full((576, 960, 3), 20, dtype=np.uint8)
    frame[388:404, 440:520] = (10, 10, 200)
    monkeypatch.setattr(bot, "estimate_hp_mp_ratio_bgr", lambda f: (0.0, 0.9))
    monkeypatch.setattr(
        panels,
        "passive_text",
        lambda crop: [
            {"text": "사망했습니다", "x": 25, "y": 10, "w": 91, "h": 18},
            {"text": "제크로tl트에Å| 부할", "x": 48, "y": 50, "w": 66, "h": 8},
        ],
    )
    pt = ckpt.revive_point_from_overlay(frame)
    assert pt is not None
    assert 450 <= pt[0] <= 530
    assert 418 <= pt[1] <= 442


def test_revive_point_from_overlay_scales_to_input_image_resolution(monkeypatch):
    import numpy as np
    from play_runtime import panels, poe2_checkpoint as ckpt, poe2_local_reflex_bot as bot

    # 2x resolution image (1920x1152) should return coordinates in 1920x1152 space (matching _button_point)
    frame = np.full((1152, 1920, 3), 20, dtype=np.uint8)
    frame[776:808, 880:1040] = (10, 10, 200)
    monkeypatch.setattr(bot, "estimate_hp_mp_ratio_bgr", lambda f: (0.0, 0.9))
    monkeypatch.setattr(
        panels,
        "passive_text",
        lambda crop: [
            {"text": "사망했습니다", "x": 25, "y": 10, "w": 91, "h": 18},
            {"text": "체크포인트에서 부활", "x": 48, "y": 50, "w": 66, "h": 8},
        ],
    )
    pt = ckpt.revive_point_from_overlay(frame)
    assert pt is not None
    assert 900 <= pt[0] <= 1060
    assert 830 <= pt[1] <= 890


def test_field_explore_walk_breaks_static_deadlock_and_confirmed_tracks_moving_target():
    from play_runtime import vision_session as vs

    # Static streak >= 14 in field (e.g., repeated aim_forbidden_zone near checkpoint) triggers WASD escape
    assert vs._should_field_explore_walk(zone_kind="field", field_empty_streak=0, static_streak=14) is True
    assert vs._should_field_explore_walk(zone_kind="field", field_empty_streak=0, static_streak=13) is False
    assert vs._should_field_explore_walk(zone_kind="hideout", field_empty_streak=0, static_streak=50) is False

    # _confirmed allows 24px moving-monster tracking while still rejecting 40px aim jump
    assert vs._confirmed((480, 200), (504, 200)) is True
    assert vs._confirmed((480, 200), (520, 200)) is False






















