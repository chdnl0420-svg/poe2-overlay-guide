import json
from pathlib import Path

from play_runtime import recording_sources as rs


def _make_jpg(path: Path, payload: bytes = b"JPG"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_normalize_row_maps_ui_buttons_and_preserves_town_activity_actions():
    ui_row = {
        "t": 10.5,
        "cursor": [0.5, 0.4],
        "buttons": ["mouse_left", "mouse_right"],
        "ctrl": True,
        "frame": "frames/00000000.jpg",
        "context": ["inventory"],
    }
    norm_ui = rs.normalize_manifest_row(ui_row, source_kind="ui_recordings")
    assert norm_ui is not None
    assert norm_ui["actions"] == ["mouse_left", "mouse_right"]
    assert norm_ui["cursor"] == [0.5, 0.4]
    assert norm_ui["frame"] == "frames/00000000.jpg"
    assert norm_ui["source_kind"] == "ui_recordings"

    town_row = {
        "t": 20.0,
        "cursor": [0.6, 0.6],
        "actions": ["move_down", "move_right"],
        "frame": "frames/00000001.jpg",
        "zone": "은신처",
    }
    norm_town = rs.normalize_manifest_row(town_row, source_kind="town_recordings")
    assert norm_town is not None
    assert norm_town["actions"] == ["move_down", "move_right"]
    assert norm_town["source_kind"] == "town_recordings"


def test_stage_unified_sessions_combines_all_three_sources_and_chunks_large_activity(tmp_path):
    train_root = tmp_path / "training"
    # 1. ui_recordings (2 frames)
    ui_dir = train_root / "ui_recordings" / "ui_01"
    _make_jpg(ui_dir / "frames" / "00000000.jpg")
    _make_jpg(ui_dir / "frames" / "00000001.jpg")
    (ui_dir / "manifest.jsonl").write_text(
        "\n".join([
            json.dumps({"t": 1.0, "cursor": [0.4, 0.5], "buttons": ["mouse_left"], "ctrl": False, "frame": "frames/00000000.jpg"}),
            json.dumps({"t": 1.2, "cursor": [0.4, 0.5], "buttons": [], "ctrl": False, "frame": "frames/00000001.jpg"}),
        ]) + "\n",
        encoding="utf-8",
    )

    # 2. town_recordings (2 frames)
    town_dir = train_root / "town_recordings" / "town_01"
    _make_jpg(town_dir / "frames" / "00000001.jpg")
    _make_jpg(town_dir / "frames" / "00000002.jpg")
    (town_dir / "manifest.jsonl").write_text(
        "\n".join([
            json.dumps({"t": 2.0, "cursor": [0.5, 0.5], "actions": ["move_down"], "frame": "frames/00000001.jpg"}),
            json.dumps({"t": 2.2, "cursor": [0.5, 0.5], "actions": ["move_left"], "frame": "frames/00000002.jpg"}),
        ]) + "\n",
        encoding="utf-8",
    )

    # 3. activity_recordings (5 frames -> chunked into 3 sessions with max_frames_per_session=2)
    act_dir = train_root / "activity_recordings" / "act_01"
    act_rows = []
    for i in range(5):
        fn = f"frames/{i:08d}.jpg"
        _make_jpg(act_dir / fn)
        act_rows.append(json.dumps({"t": 3.0 + i * 0.1, "cursor": [0.5, 0.5], "actions": ["mouse_right"], "frame": fn}))
    (act_dir / "manifest.jsonl").write_text("\n".join(act_rows) + "\n", encoding="utf-8")

    out_sessions = tmp_path / "staged" / "sessions"
    summary = rs.stage_extra_recordings(
        train_root,
        out_sessions,
        max_frames_per_session=2,
    )

    assert summary["by_source"]["ui_recordings"]["frames"] == 2
    assert summary["by_source"]["town_recordings"]["frames"] == 2
    assert summary["by_source"]["activity_recordings"]["frames"] == 5
    assert summary["by_source"]["activity_recordings"]["staged_sessions"] == 3
    assert summary["total_frames"] == 9
    assert summary["total_staged_sessions"] == 5

    # Verify every staged session has valid manifest.jsonl + linked frame files
    staged_dirs = sorted(out_sessions.iterdir())
    assert len(staged_dirs) == 5
    for sd in staged_dirs:
        m = sd / "manifest.jsonl"
        assert m.is_file()
        for ln in m.read_text("utf-8").splitlines():
            row = json.loads(ln)
            assert "actions" in row and isinstance(row["actions"], list)
            assert (sd / row["frame"]).is_file()


def test_vision_bridge_auto_stages_extra_recordings_idempotently_and_safely(tmp_path):
    from play_runtime import vision_bridge as vb

    train_root = tmp_path / "training"
    ui_dir = train_root / "ui_recordings" / "ui_a"
    _make_jpg(ui_dir / "frames" / "00000000.jpg")
    (ui_dir / "manifest.jsonl").write_text(
        json.dumps({"t": 1.0, "cursor": [0.5, 0.5], "buttons": ["mouse_left"], "frame": "frames/00000000.jpg"}) + "\n",
        encoding="utf-8",
    )

    vb._stage_extra_recordings_safe(train_root)
    vb._stage_extra_recordings_safe(train_root)  # idempotent 2nd call
    staged = train_root / "sessions" / "ui_ui_a" / "manifest.jsonl"
    assert staged.is_file()
    rows = [json.loads(ln) for ln in staged.read_text("utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1 and rows[0]["actions"] == ["mouse_left"]

    # Non-existent or invalid root must never raise and break training
    vb._stage_extra_recordings_safe(tmp_path / "missing_root")

