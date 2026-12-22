from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from play_runtime import poe2_local_reflex_bot as bot


@pytest.fixture
def wire(monkeypatch, tmp_path):
    for name in ("STOP_FLAG", "PAUSE_FLAG"):
        monkeypatch.setattr(bot, name, tmp_path / name)
    clock = SimpleNamespace(now=10.)
    monkeypatch.setattr(bot, "time", SimpleNamespace(
        time=lambda: 100., monotonic=lambda: clock.now,
        sleep=lambda delay: setattr(clock, "now", clock.now + delay)))
    monkeypatch.setattr(bot, "read_json_safe", lambda path: {"live": {}})
    monkeypatch.setattr(bot, "game_window_matches", lambda shot: True)
    monkeypatch.setattr(bot, "load_tools_state", lambda: dict(auto_attack=True, auto_move=True))
    monkeypatch.setattr(bot, "check_all_modules_ready", lambda tools: (True, ""))
    monkeypatch.setattr(bot, "log_event", Mock())
    monkeypatch.setattr(bot, "call_worker", Mock(side_effect=AssertionError("unexpected input")))
    monkeypatch.setattr(bot, "capture_game_frame", Mock(side_effect=AssertionError("extra capture")))
    monkeypatch.setattr(bot, "smooth_move_cursor", lambda *a, **kw: None)

    def fire(worker, x, y, **kw):
        clock.now = 11.
        return worker("click", dict(x=x, y=y, button="right"))

    monkeypatch.setattr(bot, "aim_and_fire_target", fire)
    shot = dict(ok=True, frameId=4, imageWidth=960, imageHeight=576, cropWidth=960, cropHeight=576)
    frame = np.zeros((576, 960, 3), np.uint8)
    scan = Mock()

    def send(kind, sample=False):
        analysis = SimpleNamespace(attack_scan=scan, danger=None,
                                   map_targets=SimpleNamespace(enabled=sample))
        box = dict(kind=kind, markLocked=kind == "hover") if kind else None
        return bot.send_frame_input(shot, frame, (260, 205), "RMB" if kind else "Space",
                                    box, 100., {}, Mock(), analysis, Mock(dodge_key="Space"))

    return send, scan, (dict(shot, frameId=6), frame, frame, "UI_PAUSE")


@pytest.mark.parametrize("kind", ["motion", "hover", "hp_bar"])
def test_post_aim_capture_only(wire, kind):
    send, scan, paused = wire

    def capture(previous_id, timeout, *, after=None):
        assert previous_id == 4 and timeout == .23
        assert after >= 11.018
        return paused

    scan.next_attack_frame.side_effect = capture
    assert send(kind, sample=kind == "hp_bar") == {"ok": False, "pause": "UI_PAUSE"}


@pytest.mark.parametrize("kind", ["motion", "hp_bar", None])
def test_timeout_skips_input_and_sync_capture(wire, kind):
    send, scan, _ = wire
    scan.next_attack_frame.return_value = None
    assert send(kind)["error"] == "SCAN_FRAME_TIMEOUT"
    assert scan.next_attack_frame.call_args_list[0].kwargs["timeout"] == (.23 if kind == "motion" else .045)
    bot.log_event.assert_called()


def test_roll_retry_still_checks_pause(wire):
    send, scan, paused = wire
    scan.next_attack_frame.side_effect = [None, paused]
    assert send(None)["pause"] == "UI_PAUSE"
    assert [c.kwargs["timeout"] for c in scan.next_attack_frame.call_args_list] == [.045, 0]
