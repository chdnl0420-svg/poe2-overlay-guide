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


def test_saved_activity_and_activity_ui_drive_live_progress_without_gameplay_changes():
    progress = _Progress(0)
    state = dict(
        running=True,
        stage="recording",
        reason="",
        frames=0,
        events=0,
        ui_frames=0,
        activity_frames=0,
        activity_ui_frames=0,
    )
    assert progress.read(state, 0.5)[0] == "시작 중"

    # Saved activity increases while gameplay frames/events remain 0 -> live recording, no false stall
    state["activity_frames"] = 1
    assert progress.read(state, 1.5)[0] == "녹화 중"
    assert progress.live and not progress.ui_only

    # Continuous incoming activity across 60s window never triggers false stall
    for sec in range(3, 60, 2):
        state["activity_frames"] += 1
        title, detail = progress.read(state, float(sec))
        assert title == "녹화 중"
        assert "프레임 변화 없음" not in detail
        assert progress.live and not progress.ui_only

    # Saved activity_ui_frames increases -> UI recording mode
    state["activity_frames"] += 1
    state["activity_ui_frames"] = 1
    title, detail = progress.read(state, 61.0)
    assert title == "UI 녹화 중"
    assert progress.live and progress.ui_only
    assert "프레임 변화 없음" not in detail

    # Real stale stream (>2s with no saved frame/activity increase while stage=recording)
    # remains separate stale-stream diagnostic and must not present as idle
    title, detail = progress.read(state, 63.5)
    assert title == "진행 멈춤"
    assert "프레임 변화 없음" in detail
    assert "유휴" not in title and "유휴" not in detail
    assert "idle" not in title.lower() and "idle" not in detail.lower()
    assert not progress.live


def test_idle_pause_and_protection_waits_stay_distinct_and_non_stalled():
    progress = _Progress(0)
    state = dict(
        running=True,
        stage="recording",
        reason="",
        frames=3,
        events=1,
        activity_frames=3,
        activity_ui_frames=0,
    )
    assert progress.read(state, 1.0)[0] == "녹화 중"

    for reason, expected_title in (
        ("idle", "일시 정지"),
        ("focus_lost", "일시 정지"),
        ("unsafe_screen", "일시 정지"),
        ("menu_or_edit", "일시 정지"),
        ("frame_timeout", "일시 정지"),
        ("rearming", "게임 화면 전환 확인 중"),
    ):
        state.update(stage="paused", reason=reason)
        title, detail = progress.read(state, 20.0)
        assert title == expected_title
        assert not progress.live
        assert "프레임 변화 없음" not in detail

    # Resuming from pause requires a fresh saved frame/activity before showing live
    state.update(stage="recording", reason="")
    title, detail = progress.read(state, 20.5)
    assert title == "시작 중"
    assert "프레임 변화 없음" not in detail

    state["activity_frames"] += 1
    state["activity_ui_frames"] += 1
    assert progress.read(state, 21.0)[0] == "UI 녹화 중"
    assert progress.live and progress.ui_only


def test_progress_ignores_negative_or_invalid_activity_counters():
    progress = _Progress(0)
    state = dict(
        running=True,
        stage="recording",
        reason="",
        frames=-5,
        ui_frames="bad",
        activity_frames=-1,
        activity_ui_frames=True,
    )
    assert progress.read(state, 1.0)[0] == "시작 중"
    assert not progress.live
    assert progress.frames == 0
    assert progress.activity_frames == 0
    assert progress.activity_ui_frames == 0

