from play_runtime.learning_page import _Progress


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
