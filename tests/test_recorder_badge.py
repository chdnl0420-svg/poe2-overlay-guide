import ctypes
from ctypes import wintypes
from unittest.mock import Mock

from play_runtime import demo_recording
from play_runtime.learning_page import _Progress, _RecorderBadge


def test_badge_bottom_center_tracks_physical_resize_at_negative_origin(monkeypatch):
    target = (42, 7)
    monkeypatch.setattr(demo_recording, "_target", lambda _: target)
    monkeypatch.setattr(demo_recording, "_client", Mock(side_effect=[
        (-1600, -100, 1600, 900), (-1600, -100, 1200, 800)]))
    windows = Mock()
    monkeypatch.setattr(ctypes, "windll", windows, raising=False)
    user = windows.user32
    user.GetWindowLongW.return_value = 0x08000000
    user.GetForegroundWindow.return_value = target[0]
    sizes = iter([(200, 40), (300, 50)])

    def get_rect(handle, pointer):
        width, height = next(sizes)
        rect = ctypes.cast(pointer, ctypes.POINTER(wintypes.RECT)).contents
        rect.left, rect.top = 30, 20
        rect.right, rect.bottom = 30 + width, 20 + height
        return True

    user.GetWindowRect.side_effect = get_rect
    badge = Mock()
    badge.winId.return_value = 99
    for counts in ("1", "1000"):
        _RecorderBadge.present(badge, target, "Recording", counts, "red")
    assert [call.args[2:] for call in user.SetWindowPos.call_args_list] == [
        (-900, 748, 0, 0, 0x0011), (-1150, 638, 0, 0, 0x0011)]


def test_only_frame_progress_is_live():
    progress = _Progress(10)
    state = dict(running=True, stage="recording", frames=0, events=0)
    assert progress.read(state, 10)[0] == "시작 중"
    state["frames"] = 5
    assert progress.read(state, 11)[0] == "녹화 중"
    state["events"] = 4
    assert progress.read(state, 13)[0] == "녹화 중"
    assert progress.read(state, 13.1)[0] == "진행 멈춤"
    state["frames"] += 1
    assert progress.read(state, 14)[0] == "녹화 중"


def test_pause_requires_fresh_frame_and_stop_overrides_counts():
    progress = _Progress(0)
    state = dict(running=True, stage="paused", frames=12, events=2)
    assert progress.read(state, 1)[0] == "일시 정지"
    state["stage"] = "recording"
    assert progress.read(state, 2)[0] != "녹화 중"
    state["frames"] += 1
    assert progress.read(state, 3)[0] == "녹화 중"
    state["running"] = False
    assert progress.read(state, 4)[0] == "녹화 종료"
