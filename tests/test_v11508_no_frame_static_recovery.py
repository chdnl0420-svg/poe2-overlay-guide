import numpy as np


class _Clock:
    def __init__(self, start=1000.0):
        self.now = float(start)

    def __call__(self):
        return self.now

    def advance(self, sec):
        self.now += float(sec)


def _still_frame(seed=7):
    rng = np.random.default_rng(seed)
    return rng.integers(30, 180, size=(576, 960, 3), dtype=np.uint8)


def test_v11508_no_frame_timeout_recovers_on_static_hideout_frames_without_motion():
    from play_runtime.vision_liveness import (
        LivenessConfig,
        LivenessState,
        VisionLiveness,
        Win32ProbeResult,
    )

    mono = _Clock(1000.0)
    probe = lambda hwnd, pid, ct=None: Win32ProbeResult(True, True, False, "")
    cfg = LivenessConfig(
        frozen_screen_sec=4.0,
        no_frame_timeout_sec=2.0,
        recovery_moving_frames=3,
        recovery_min_span_sec=0.35,
        recovery_os_polls=2,
        recovery_os_poll_interval_sec=0.15,
    )
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path_resolver=lambda: None,
        mono_clock=mono,
        win32_probe=probe,
    )

    still = _still_frame()
    s0 = gate.observe(still, 1, mono.now)
    assert s0.allow_play is True

    mono.advance(2.5)
    s_to = gate.preflight()
    assert s_to.state == LivenessState.NO_FRAME
    assert s_to.reason_code == "frame_timeout"
    assert s_to.allow_play is False

    mono.advance(0.1)
    s_nf = gate.observe(None, None, None)
    assert s_nf.state == LivenessState.NO_FRAME

    snaps = []
    cid = 2
    for _ in range(8):
        mono.advance(0.2)
        cid += 1
        snaps.append(gate.observe(still, cid, mono.now))

    assert any(s.allow_play for s in snaps)
    final = snaps[-1]
    assert final.state in (LivenessState.HEALTHY, LivenessState.HEALTHY_IDLE)
    assert final.allow_play is True
    assert final.counters["recoveries_completed"] >= 1


def test_v11508_frozen_or_hung_still_requires_motion_even_after_no_frame():
    from play_runtime.vision_liveness import (
        LivenessConfig,
        LivenessState,
        VisionLiveness,
        Win32ProbeResult,
    )

    mono = _Clock(1000.0)
    hung = [False]
    probe = lambda hwnd, pid, ct=None: Win32ProbeResult(True, True, hung[0], "")
    cfg = LivenessConfig(
        frozen_screen_sec=2.0,
        no_frame_timeout_sec=5.0,
        recovery_moving_frames=3,
        recovery_min_span_sec=0.35,
        recovery_os_polls=2,
        recovery_os_poll_interval_sec=0.15,
    )
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path_resolver=lambda: None,
        mono_clock=mono,
        win32_probe=probe,
    )

    still = _still_frame(seed=11)
    gate.observe(still, 1, mono.now)
    mono.advance(2.5)
    s_frz = gate.observe(still, 1, mono.now)
    assert s_frz.state == LivenessState.FROZEN_SCREEN

    mono.advance(0.2)
    gate.observe(None, None, None)

    for step in range(5):
        mono.advance(0.25)
        s = gate.observe(still, 10 + step, mono.now)
        assert s.state == LivenessState.NO_FRAME
        assert s.allow_play is False

    for step in range(4):
        mono.advance(0.25)
        s = gate.observe(_still_frame(seed=20 + step), 20 + step, mono.now)
    assert s.state == LivenessState.HEALTHY
    assert s.allow_play is True

    hung[0] = True
    mono.advance(0.2)
    assert gate.preflight().state == LivenessState.GAME_HUNG
    hung[0] = False
    frozen_world = _still_frame(seed=23)
    for step in range(5):
        mono.advance(0.25)
        s_after_hung = gate.observe(frozen_world, 30 + step, mono.now)
        assert s_after_hung.state == LivenessState.GAME_HUNG
        assert s_after_hung.allow_play is False

    for step in range(4):
        mono.advance(0.25)
        s_rec = gate.observe(_still_frame(seed=40 + step), 40 + step, mono.now)
    assert s_rec.state == LivenessState.HEALTHY
    assert s_rec.allow_play is True

    mono.advance(2.5)
    gate.preflight()
    mono.advance(0.2)
    s_stale = gate.observe(_still_frame(seed=43), 43, mono.now)
    assert s_stale.state == LivenessState.FROZEN_SCREEN
    assert s_stale.allow_play is False
    for step in range(5):
        mono.advance(0.25)
        s_blocked = gate.observe(_still_frame(seed=43), 50 + step, mono.now)
        assert s_blocked.allow_play is False
