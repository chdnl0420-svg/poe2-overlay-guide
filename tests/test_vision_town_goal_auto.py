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
    frame = np.zeros((576, 960, 3), dtype=np.uint8)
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



