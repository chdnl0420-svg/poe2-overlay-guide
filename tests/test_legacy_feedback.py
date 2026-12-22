from unittest.mock import Mock, patch
import json
import cv2
import numpy as np

from play_runtime.legacy_feedback import acknowledged, Legacy


def active_bot():
    bot = Mock()
    bot.PAUSE_FLAG.exists.return_value = bot.STOP_FLAG.exists.return_value = False
    bot.game_window_matches.return_value = True
    bot._is_town_or_camp_zone.return_value = False
    bot.is_town_or_ui_safe_pause.return_value = False
    return bot


def test_only_returned_verified_keys():
    bindings = {87: "move_up"}
    params = dict(direction="up")
    for reply in ({}, dict(ok=False, keys="W"), dict(ok=True),
                  dict(ok=True, keys="A"), dict(ok=True, keys="W", pause=True),
                  dict(ok=True, keys="W", noOp=True), dict(ok=True, keys="W", accepted=False)):
        assert not acknowledged("walk_pulse", params, reply, bindings)
    assert acknowledged("walk_pulse", params, dict(ok=True, keys="W"), bindings) == ["move_up"]
    assert not acknowledged("click", dict(button="right"), dict(ok=True), bindings)


def test_separate_closed_segments(tmp_path):
    (tmp_path / "vision_auto.enabled").touch()
    bot = Mock()
    (tmp_path / "vision_judge.enabled").touch()
    frame = np.full((576, 960, 3), 100, np.uint8)
    with patch.object(Legacy, "limit", 1), patch.object(Legacy, "prepare", side_effect=lambda f,a,c:(f,a,c)):
        sink = Legacy(tmp_path, bot)
        for t in (1, 2):
            sink.offer(frame, t, t+.1, ["move_up"])
            sink.offer(frame, t+.4)
        sink.close()
    folders = list((tmp_path / "vision_pending").glob("legacy_*"))
    assert len(folders) == 2
    for folder in folders:
        assert (folder / "closed.flag").exists()
        row = json.loads((folder / "manifest.jsonl").read_text())
        assert "reward" not in row and row["actions"] == ["move_up"]
        for key in ("frame", "after"):
            assert (folder / row[key]).is_file()
    assert not (tmp_path / "vision_feedback").exists()


def test_failed_receipt_and_missing_after(tmp_path):
    (tmp_path / "vision_auto.enabled").touch()
    (tmp_path / "vision_judge.enabled").touch()
    frame = np.full((576, 960, 3), 100, np.uint8)
    payload = ({"gameHwnd": 1}, frame)
    with patch("play_runtime.demo_recording._client", return_value=(0, 0, 960, 576)), \
            patch("play_runtime.demo_recording._crop", return_value=(frame, None)), \
            patch("play_runtime.demo_recording._check_screen") as check, \
            patch("play_runtime.demo_recording._load_bindings", return_value={87: "move_up"}):
        sink = Legacy(tmp_path, active_bot())
        for t, error in ((1, "failed"), (2, None)):
            receipt = ("walk_pulse", dict(direction="up"), dict(ok=True, keys="W", error=error))
            sink.offer(payload, t, t+.1, receipt)
            if error:
                sink.offer(payload, t+.4)
        sink.close()
        assert check.call_count == 2
    assert not list(tmp_path.rglob("*.jpg"))


def test_legacy_walk_at_60fps(tmp_path):
    for marker in ("vision_auto.enabled", "vision_judge.enabled"):
        (tmp_path / marker).touch()
    status = dict(ok=True, channelHeld=False, moveHeld=False, iceHeld=False,
                  userInputSeq=7, userMouseTouchSeq=12)
    shot = dict(ok=True, gameHwnd=1, cropX=0, cropY=0, cropWidth=960,
                cropHeight=576, cursorX=480, cursorY=288)
    before = np.full((576, 960, 3), 100, np.uint8)
    after = np.full_like(before, 180)
    reply = dict(ok=True, keys="W", iceHeld=False)
    with patch("play_runtime.demo_recording._client", return_value=(0, 0, 960, 576)), \
            patch("play_runtime.demo_recording._check_screen") as check, \
            patch("play_runtime.demo_recording._load_bindings", return_value={87: "move_up"}), \
            patch("play_runtime.legacy_feedback.time") as clock:
        sink = Legacy(tmp_path, active_bot())
        sink.offer = Mock(wraps=sink.offer)
        try:
            for i in range(61):
                sink.tick()
                t = 10. if not i else 10.15 + i / 60
                shot.update(captureStart=t, scanTime=t+.005)
                clock.monotonic.return_value = t+.01 if i else 10.15
                if not i:
                    sink.dispatched = t+.02
                    sink.armed = True
                    sink.received("walk_pulse", dict(direction="up", holdMs=120), reply)
                sink.observe(shot, after if i else before, "field", "instance", status,
                             {"live": {}}, None if i else reply)
            assert sink.offer.call_count == 2
            assert sink.offer.call_args.args[1] - 10.15 >= .25
        finally:
            sink.close()
        assert check.call_count == 2
    folder, = tmp_path.glob("vision_pending/legacy_*")
    assert (folder / "closed.flag").is_file()
    row = json.loads((folder / "manifest.jsonl").read_text())
    assert row["actions"] == ["move_up"] and row["t"] == 10.
    for key, value in (("frame", 100), ("after", 180)):
        pixels = cv2.imdecode(np.fromfile(folder / row[key], np.uint8), cv2.IMREAD_COLOR)
        assert not pixels[256:, :432].any()
        assert abs(int(pixels[100, 500, 0]) - value) <= 2


def test_unchanged_screen_still_needs_api(tmp_path):
    (tmp_path / "vision_auto.enabled").touch()
    (tmp_path / "vision_judge.enabled").touch()
    frame = np.full((576, 960, 3), 100, np.uint8)
    with patch.object(Legacy, "prepare", side_effect=lambda f, a, c: (f, a, c)):
        sink = Legacy(tmp_path, Mock())
        for t in (1, 2):
            sink.offer(frame, t, t+.1, ["mouse_right"], [.4, .4])
            sink.offer(frame, t+.4)
        sink.close()
    manifest, = tmp_path.glob("vision_pending/*/manifest.jsonl")
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["segment"] != rows[1]["segment"]
    assert all("reward" not in row for row in rows)
