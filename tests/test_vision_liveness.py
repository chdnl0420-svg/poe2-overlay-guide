from __future__ import annotations

import ast
from datetime import datetime
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime.vision_liveness import (
    BLOCKED_STATES,
    DefaultWin32Probe,
    HEALTHY_STATES,
    LivenessConfig,
    LivenessSnapshot,
    LivenessState,
    VisionLiveness,
    Win32ProbeResult,
)


def _make_world_frame(seed: int = 0, *, shift: int = 0, hud_noise: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(30, 180, size=(72, 120, 3), dtype=np.uint8)
    if shift:
        base = np.roll(base, shift=shift, axis=1)
    frame = np.repeat(np.repeat(base, 8, axis=0), 8, axis=1)
    if hud_noise:
        hud_rng = np.random.default_rng(hud_noise)
        frame[:68, :] = hud_rng.integers(0, 255, size=(68, 960, 3), dtype=np.uint8)
        frame[440:, :] = hud_rng.integers(0, 255, size=(136, 960, 3), dtype=np.uint8)
        frame[:250, 715:] = hud_rng.integers(0, 255, size=(250, 245, 3), dtype=np.uint8)
        frame[245:, :435] = hud_rng.integers(0, 255, size=(331, 435, 3), dtype=np.uint8)
        frame[:125, :300] = hud_rng.integers(0, 255, size=(125, 300, 3), dtype=np.uint8)
    return frame


def _with_ambient_shimmer(frame: np.ndarray, step: int) -> np.ndarray:
    out = frame.copy()
    x = 500 + (step % 6) * 12
    y = 200 + (step % 3) * 12
    delta = 24 if (step % 2 == 0) else -24
    patch = out[y : y + 36, x : x + 48].astype(np.int16) + delta
    out[y : y + 36, x : x + 48] = np.clip(patch, 0, 255).astype(np.uint8)
    return out


class _FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += dt
        return self.now


class _FakeWin32Probe:
    def __init__(self, *, hung: bool = False, hwnd_ok: bool = True, pid_ok: bool = True):
        self.hung = hung
        self.hwnd_ok = hwnd_ok
        self.pid_ok = pid_ok
        self.calls: list[tuple[int, int, float | None]] = []

    def __call__(
        self, hwnd: int, pid: int, process_create_time: float | None = None
    ) -> Win32ProbeResult:
        self.calls.append((hwnd, pid, process_create_time))
        if not self.hwnd_ok:
            return Win32ProbeResult(hwnd_verified=False, pid_verified=False, os_hung=None)
        if not self.pid_ok:
            return Win32ProbeResult(hwnd_verified=True, pid_verified=False, os_hung=None)
        return Win32ProbeResult(hwnd_verified=True, pid_verified=True, os_hung=self.hung)


def _local_epoch(year: int, month: int, day: int, hour: int, minute: int, second: int) -> float:
    return datetime(year, month, day, hour, minute, second).timestamp()


def _log_line(ts_str: str, level: str, client: str, pid: int, body: str) -> str:
    return f"{ts_str} 123456789 9abcdef0 [{level} {client} {pid}] {body}\n"


def test_default_win32_probe_nonblocking_and_pid_verified():
    calls = []

    class FakeUser32:
        def IsWindow(self, hwnd):
            calls.append(("IsWindow", int(hwnd.value)))
            return 1

        def GetWindowThreadProcessId(self, hwnd, pid_ptr):
            calls.append(("GetWindowThreadProcessId", int(hwnd.value)))
            pid_ptr._obj.value = 17904
            return 42

        def IsHungAppWindow(self, hwnd):
            calls.append(("IsHungAppWindow", int(hwnd.value)))
            return 1

    probe = DefaultWin32Probe(user32=FakeUser32(), create_time_fn=lambda p: 500.0 if p == 17904 else None)
    res = probe(101, 17904, 500.0)
    assert res == Win32ProbeResult(hwnd_verified=True, pid_verified=True, os_hung=True)
    assert [name for name, _ in calls] == ["IsWindow", "GetWindowThreadProcessId", "IsHungAppWindow"]


def test_default_win32_probe_skips_hung_poll_on_pid_or_hwnd_or_create_time_mismatch():
    hung_called = []

    class FakeUser32:
        def __init__(self, *, valid=1, owner_pid=17904):
            self.valid = valid
            self.owner_pid = owner_pid

        def IsWindow(self, hwnd):
            return self.valid

        def GetWindowThreadProcessId(self, hwnd, pid_ptr):
            pid_ptr._obj.value = self.owner_pid
            return 77

        def IsHungAppWindow(self, hwnd):
            hung_called.append(True)
            return 0

    invalid_res = DefaultWin32Probe(user32=FakeUser32(valid=0))(101, 17904, 500.0)
    assert invalid_res.hwnd_verified is False
    assert invalid_res.pid_verified is False
    assert invalid_res.os_hung is None

    mismatch_res = DefaultWin32Probe(user32=FakeUser32(owner_pid=56456))(101, 17904, 500.0)
    assert mismatch_res.hwnd_verified is True
    assert mismatch_res.pid_verified is False
    assert mismatch_res.os_hung is None

    reuse_res = DefaultWin32Probe(
        user32=FakeUser32(owner_pid=17904),
        create_time_fn=lambda p: 999.0,
    )(101, 17904, 500.0)
    assert reuse_res.pid_verified is False
    assert reuse_res.os_hung is None
    assert hung_called == []


def test_module_contains_no_forbidden_blocking_win32_or_active_calls():
    import play_runtime.vision_liveness as mod

    source = Path(mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {
        "SendMessage",
        "SendMessageW",
        "SendMessageA",
        "SendMessageTimeout",
        "SendMessageTimeoutW",
        "AttachThreadInput",
        "SetForegroundWindow",
        "GetWindowText",
        "GetWindowTextW",
        "SendInput",
        "keybd_event",
        "mouse_event",
        "Popen",
        "run",
    }
    found_attrs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            found_attrs.add(node.attr)
        elif isinstance(node, ast.Name):
            found_attrs.add(node.id)
    assert found_attrs.isdisjoint(forbidden)


def test_preflight_blocks_immediately_on_hung_os_and_deadlock_log(tmp_path):
    log_file = tmp_path / "KakaoClient.txt"
    log_file.write_text(
        _log_line("2026/12/23 18:10:00", "CRIT", "KakaoClient", 56456, "Deadlock detected with timeout 15000ms running graph nodes MsgProc")
        + _log_line("2026/12/23 18:10:15", "INFO", "KakaoClient", 56456, "Recovered from deadlock")
        + _log_line("2026/12/23 18:21:25", "CRIT", "KakaoClient", 17904, "Deadlock detected with timeout 15000ms running graph nodes MsgProc"),
        encoding="utf-8",
    )
    mono = _FakeClock(1000.0)
    wall = _FakeClock(_local_epoch(2026, 12, 23, 18, 21, 35))
    probe = _FakeWin32Probe(hung=False)

    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        process_create_time=_local_epoch(2026, 12, 23, 18, 15, 0),
        log_path=log_file,
        mono_clock=mono,
        wall_clock=wall,
        win32_probe=probe,
    )
    snap = gate.preflight()
    assert isinstance(snap, LivenessSnapshot)
    assert snap.state == LivenessState.GAME_HUNG
    assert snap.allow_play is False
    assert snap.blocked is True
    assert snap.safe_for_window_calls is False
    assert snap.reason_code == "client_deadlock_log"
    assert snap.evidence["deadlock_log_active"] is True
    assert snap.evidence["deadlock_timeout_ms"] == 15000
    assert snap.counters["deadlock_events"] == 1
    assert snap.counters["log_other_pid_ignored"] == 2


def test_preflight_ignores_prior_pid_deadlock_when_current_pid_is_healthy(tmp_path):
    log_file = tmp_path / "KakaoClient.txt"
    log_file.write_text(
        _log_line("2026/12/23 18:21:20", "CRIT", "KakaoClient", 56456, "Deadlock detected with timeout 15000ms running graph nodes MsgProc"),
        encoding="utf-8",
    )
    mono = _FakeClock(1000.0)
    wall = _FakeClock(_local_epoch(2026, 12, 23, 18, 21, 30))
    probe = _FakeWin32Probe(hung=False)

    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        process_create_time=_local_epoch(2026, 12, 23, 18, 20, 0),
        log_path=log_file,
        mono_clock=mono,
        wall_clock=wall,
        win32_probe=probe,
    )
    snap = gate.preflight()
    assert snap.state == LivenessState.NO_FRAME
    assert snap.allow_play is False
    assert snap.safe_for_window_calls is True
    assert snap.evidence["deadlock_log_active"] is False
    assert snap.counters["log_other_pid_ignored"] == 1


def test_preflight_ignores_stale_initial_history_and_pre_process_deadlock(tmp_path):
    log_file = tmp_path / "KakaoClient.txt"
    log_file.write_text(
        _log_line("2026/12/23 17:00:00", "CRIT", "Client", 17904, "Deadlock detected with timeout 15000ms running graph nodes MsgProc")
        + _log_line("2026/12/23 18:19:00", "CRIT", "Client", 17904, "Deadlock detected with timeout 15000ms running graph nodes MsgProc"),
        encoding="utf-8",
    )
    mono = _FakeClock(1000.0)
    wall = _FakeClock(_local_epoch(2026, 12, 23, 18, 21, 30))
    probe = _FakeWin32Probe(hung=False)

    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        process_create_time=_local_epoch(2026, 12, 23, 18, 20, 0),
        log_path=log_file,
        mono_clock=mono,
        wall_clock=wall,
        win32_probe=probe,
    )
    snap = gate.preflight()
    assert snap.state == LivenessState.NO_FRAME
    assert snap.safe_for_window_calls is True
    assert snap.evidence["deadlock_log_active"] is False
    assert snap.counters["log_stale_ignored"] == 2


def test_unknown_or_missing_log_path_never_fails():
    mono = _FakeClock(1000.0)
    wall = _FakeClock(1_798_000_000.0)
    probe = _FakeWin32Probe(hung=False)

    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        log_path=Path("Z:/nonexistent_dir_12345/KakaoClient.txt"),
        mono_clock=mono,
        wall_clock=wall,
        win32_probe=probe,
    )
    snap = gate.preflight()
    assert snap.safe_for_window_calls is True
    assert snap.evidence["log_status"] in ("missing", "unavailable")

    frame1 = _make_world_frame(seed=1)
    s1 = gate.observe(frame1, 1, mono.now)
    assert s1.state == LivenessState.HEALTHY_IDLE
    assert s1.allow_play is True


def test_log_target_bounded_initial_tail_incremental_and_rollover(tmp_path):
    log_file = tmp_path / "KakaoClient.txt"
    old_deadlock = _log_line(
        "2026/12/23 18:21:20", "CRIT", "KakaoClient", 17904, "Deadlock detected with timeout 15000ms running graph nodes MsgProc"
    )
    filler = ("2026/12/23 18:21:21 1 2 [INFO KakaoClient 17904] [SCENE] tick\n") * 200
    log_file.write_text(old_deadlock + filler, encoding="utf-8")

    mono = _FakeClock(1000.0)
    wall = _FakeClock(_local_epoch(2026, 12, 23, 18, 21, 25))
    probe = _FakeWin32Probe(hung=False)
    cfg = LivenessConfig(log_initial_tail_bytes=1024, log_poll_interval_sec=0.1)

    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path=log_file,
        mono_clock=mono,
        wall_clock=wall,
        win32_probe=probe,
    )
    snap0 = gate.preflight()
    assert snap0.evidence["deadlock_log_active"] is False

    partial_a = "2026/12/23 18:21:26 1 2 [CRIT KakaoClient 17904] Deadlock detected "
    partial_b = "with timeout 15000ms running graph nodes MsgProc\n"
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(partial_a)
    mono.advance(0.2)
    wall.advance(1.0)
    snap1 = gate.preflight()
    assert snap1.evidence["deadlock_log_active"] is False

    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(partial_b)
    mono.advance(0.2)
    wall.advance(0.2)
    snap2 = gate.preflight()
    assert snap2.state == LivenessState.GAME_HUNG
    assert snap2.evidence["deadlock_log_active"] is True
    assert snap2.counters["deadlock_events"] == 1

    log_file.write_text(
        _log_line("2026/12/23 18:21:30", "INFO", "KakaoClient", 17904, "Recovered from deadlock"),
        encoding="utf-8",
    )
    mono.advance(0.2)
    wall.advance(4.0)
    snap3 = gate.preflight()
    assert snap3.counters["log_rollovers"] >= 1
    assert snap3.counters["deadlock_recoveries"] == 1
    assert snap3.evidence["deadlock_log_active"] is False


def test_chat_and_account_text_never_enter_diagnostics_or_spoof_events(tmp_path):
    log_file = tmp_path / "KakaoClient.txt"
    log_file.write_text(
        _log_line("2026/12/23 18:21:24", "INFO", "KakaoClient", 17904, "@From SecretBuyerAccount: Deadlock detected with timeout 15000ms")
        + _log_line("2026/12/23 18:21:24", "INFO", "KakaoClient", 17904, "#GlobalPlayer: Recovered from deadlock")
        + _log_line("2026/12/23 18:21:25", "INFO", "KakaoClient", 17904, ": MySecretCharName has entered Clearfell")
        + _log_line("2026/12/23 18:21:25", "INFO", "KakaoClient", 17904, "$Trader99: WTB Headhunter 100 div"),
        encoding="utf-8",
    )
    mono = _FakeClock(1000.0)
    wall = _FakeClock(_local_epoch(2026, 12, 23, 18, 21, 26))
    probe = _FakeWin32Probe(hung=False)

    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        log_path=log_file,
        mono_clock=mono,
        wall_clock=wall,
        win32_probe=probe,
    )
    snap = gate.preflight()
    assert snap.evidence["deadlock_log_active"] is False
    assert snap.counters["deadlock_events"] == 0
    assert snap.counters["deadlock_recoveries"] == 0
    serialized = json.dumps(snap.to_dict(), ensure_ascii=False)
    for secret in ("SecretBuyerAccount", "GlobalPlayer", "MySecretCharName", "Trader99", "Headhunter"):
        assert secret not in serialized


def test_unchanged_world_becomes_frozen_screen_even_with_new_capture_ids_and_hud_changes():
    mono = _FakeClock(1000.0)
    probe = _FakeWin32Probe(hung=False)
    cfg = LivenessConfig(frozen_screen_sec=3.0, idle_after_sec=0.5)
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path_resolver=lambda: None,
        mono_clock=mono,
        win32_probe=probe,
    )

    base = _make_world_frame(seed=10, hud_noise=1)
    s0 = gate.observe(base, 1, mono.now)
    assert s0.state == LivenessState.HEALTHY_IDLE
    assert s0.allow_play is True

    for i in range(1, 6):
        mono.advance(0.5)
        hud_mutated = _make_world_frame(seed=10, hud_noise=100 + i)
        snap = gate.observe(hud_mutated, 1 + i, mono.now)
        assert snap.state == LivenessState.HEALTHY_IDLE
        assert snap.allow_play is True
        assert snap.evidence["capture_id_advanced"] is True

    mono.advance(0.5)
    frozen_snap = gate.observe(_make_world_frame(seed=10, hud_noise=999), 99, mono.now)
    assert frozen_snap.state == LivenessState.FROZEN_SCREEN
    assert frozen_snap.allow_play is False
    assert frozen_snap.reason_code == "frozen_world"
    assert frozen_snap.evidence["unchanged_world_sec"] >= 3.0
    assert frozen_snap.counters["transitions_frozen_screen"] == 1


def test_slow_map_glow_needs_cumulative_change_and_stops_without_it():
    mono = _FakeClock(1000.)
    gate = VisionLiveness(hwnd=777,pid=17904,config=LivenessConfig(frozen_screen_sec=2.),
                          log_path_resolver=lambda:None,mono_clock=mono,win32_probe=_FakeWin32Probe())
    for i in range(140):
        frame = np.full((576,960,3),40,np.uint8)
        frame[160:320,320:625] = 40 + i
        snap = gate.observe(frame, i, mono.advance(.05))
        assert snap.allow_play
    for i in range(140,225):
        snap = gate.observe(frame, i, mono.advance(.05))
    assert snap.state == LivenessState.FROZEN_SCREEN
    assert not snap.allow_play


def test_stale_duplicate_capture_id_or_time_becomes_frozen_screen():
    mono = _FakeClock(1000.0)
    probe = _FakeWin32Probe(hung=False)
    cfg = LivenessConfig(frozen_screen_sec=2.0, idle_after_sec=0.5)
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path_resolver=lambda: None,
        mono_clock=mono,
        win32_probe=probe,
    )

    frame_a = _make_world_frame(seed=1)
    gate.observe(frame_a, 10, 1000.0)

    for step in range(1, 5):
        mono.advance(0.5)
        snap = gate.observe(_make_world_frame(seed=1 + step), 10, 1000.0)

    assert snap.state == LivenessState.FROZEN_SCREEN
    assert snap.allow_play is False
    assert snap.reason_code in ("stale_capture_id", "stale_capture_time")
    assert snap.counters["frames_duplicate_id"] == 4
    assert snap.counters["frames_stale_time"] == 4


def test_healthy_idle_with_subtle_ambient_shimmer_does_not_false_freeze():
    mono = _FakeClock(1000.0)
    probe = _FakeWin32Probe(hung=False)
    cfg = LivenessConfig(frozen_screen_sec=2.0, idle_after_sec=0.5)
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path_resolver=lambda: None,
        mono_clock=mono,
        win32_probe=probe,
    )

    base = _make_world_frame(seed=42)
    gate.observe(base, 1, mono.now)

    for step in range(1, 12):
        mono.advance(0.5)
        shimmer = _with_ambient_shimmer(base, step)
        snap = gate.observe(shimmer, 1 + step, mono.now)
        assert snap.state == LivenessState.HEALTHY_IDLE
        assert snap.allow_play is True
        assert snap.evidence["unchanged_world_sec"] == 0.0


def test_no_frame_on_none_invalid_and_preflight_timeout():
    mono = _FakeClock(1000.0)
    probe = _FakeWin32Probe(hung=False)
    cfg = LivenessConfig(no_frame_timeout_sec=2.0)
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path_resolver=lambda: None,
        mono_clock=mono,
        win32_probe=probe,
    )

    s_none = gate.observe(None, 1, mono.now)
    assert s_none.state == LivenessState.NO_FRAME
    assert s_none.allow_play is False
    assert s_none.counters["frames_invalid"] == 1

    s_bad = gate.observe(np.zeros((10, 10), dtype=np.float32), 2, mono.now)
    assert s_bad.state == LivenessState.NO_FRAME
    assert s_bad.allow_play is False
    assert s_bad.counters["frames_invalid"] == 2

    mono.advance(0.5)
    s_ok = gate.observe(_make_world_frame(seed=1), 3, mono.now)
    assert s_ok.allow_play is True

    mono.advance(2.5)
    s_timeout = gate.preflight()
    assert s_timeout.state == LivenessState.NO_FRAME
    assert s_timeout.allow_play is False
    assert s_timeout.reason_code == "frame_timeout"


def test_recovery_from_frozen_requires_distinct_moving_frames_and_rejects_pingpong_and_focus():
    mono = _FakeClock(1000.0)
    probe = _FakeWin32Probe(hung=False)
    cfg = LivenessConfig(
        frozen_screen_sec=2.0,
        recovery_moving_frames=3,
        recovery_min_span_sec=0.4,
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

    still = _make_world_frame(seed=7)
    gate.observe(still, 1, mono.now)
    mono.advance(2.5)
    s_frozen = gate.observe(still, 2, mono.now)
    assert s_frozen.state == LivenessState.FROZEN_SCREEN
    assert s_frozen.allow_play is False

    gate.on_focus_change(False)
    gate.on_focus_change(True)
    gate.on_recording_change("rec_99")
    gate.reset_capture_stream()
    gate.bind_target(777, 17904)
    assert gate.snapshot().state == LivenessState.FROZEN_SCREEN
    assert gate.snapshot().allow_play is False

    frame_a = _make_world_frame(seed=7, shift=10)
    frame_b = _make_world_frame(seed=7, shift=25)
    cid = 10
    for frame in (frame_a, frame_b, frame_a, frame_b, frame_a):
        mono.advance(0.25)
        cid += 1
        snap = gate.observe(frame, cid, mono.now)
        assert snap.state == LivenessState.RECOVERING
        assert snap.allow_play is False
        assert snap.evidence["recovery_moving_streak"] <= 2

    mono.advance(0.25)
    cid += 1
    frame_c = _make_world_frame(seed=7, shift=45)
    s_resumed = gate.observe(frame_c, cid, mono.now)
    assert s_resumed.state == LivenessState.HEALTHY
    assert s_resumed.allow_play is True
    assert s_resumed.counters["recoveries_completed"] == 1


def test_deadlock_log_respected_until_recovery_log_or_reliable_independent_proof(tmp_path):
    log_file = tmp_path / "KakaoClient.txt"
    log_file.write_text(
        _log_line("2026/12/23 18:21:25", "CRIT", "KakaoClient", 17904, "Deadlock detected with timeout 15000ms running graph nodes MsgProc"),
        encoding="utf-8",
    )
    mono = _FakeClock(1000.0)
    wall = _FakeClock(_local_epoch(2026, 12, 23, 18, 21, 28))
    probe = _FakeWin32Probe(hung=False)
    cfg = LivenessConfig(
        recovery_moving_frames=3,
        recovery_min_span_sec=0.3,
        recovery_os_polls=2,
        deadlock_independent_moving_frames=5,
        deadlock_independent_min_sec=2.0,
        deadlock_independent_os_polls=3,
        recovery_os_poll_interval_sec=0.15,
        log_poll_interval_sec=0.1,
    )
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        process_create_time=_local_epoch(2026, 12, 23, 18, 10, 0),
        config=cfg,
        log_path=log_file,
        mono_clock=mono,
        wall_clock=wall,
        win32_probe=probe,
    )

    assert gate.preflight().state == LivenessState.GAME_HUNG

    for step in range(1, 6):
        mono.advance(0.4)
        wall.advance(0.4)
        snap = gate.observe(_make_world_frame(seed=step * 10), step, mono.now)
        assert snap.allow_play is False
        assert snap.state in (LivenessState.GAME_HUNG, LivenessState.RECOVERING)

    mono.advance(0.8)
    wall.advance(0.8)
    snap_ok = gate.observe(_make_world_frame(seed=60), 6, mono.now)
    assert snap_ok.state == LivenessState.HEALTHY
    assert snap_ok.allow_play is True
    assert snap_ok.evidence["deadlock_log_active"] is False
    assert snap_ok.evidence["deadlock_recovery_proof"] == "independent_motion_proof"


def test_deadlock_log_recovery_event_still_requires_verified_moving_frames(tmp_path):
    log_file = tmp_path / "KakaoClient.txt"
    log_file.write_text(
        _log_line("2026/12/23 18:21:25", "CRIT", "KakaoClient", 17904, "Deadlock detected with timeout 15000ms running graph nodes MsgProc"),
        encoding="utf-8",
    )
    mono = _FakeClock(1000.0)
    wall = _FakeClock(_local_epoch(2026, 12, 23, 18, 21, 28))
    probe = _FakeWin32Probe(hung=True)
    cfg = LivenessConfig(
        recovery_moving_frames=3,
        recovery_min_span_sec=0.3,
        recovery_os_polls=2,
        recovery_os_poll_interval_sec=0.1,
        log_poll_interval_sec=0.1,
    )
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path=log_file,
        mono_clock=mono,
        wall_clock=wall,
        win32_probe=probe,
    )
    assert gate.preflight().state == LivenessState.GAME_HUNG

    probe.hung = False
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(_log_line("2026/12/23 18:21:35", "INFO", "KakaoClient", 17904, "Recovered from deadlock"))
    mono.advance(0.2)
    wall.advance(7.0)

    s_pre = gate.preflight()
    assert s_pre.state == LivenessState.RECOVERING
    assert s_pre.allow_play is False
    assert s_pre.safe_for_window_calls is True
    assert s_pre.evidence["deadlock_recovery_proof"] == "log_recovered"

    for i in range(1, 4):
        mono.advance(0.2)
        wall.advance(0.2)
        s = gate.observe(_make_world_frame(seed=100 + i), i, mono.now)
        assert s.state == LivenessState.RECOVERING
        assert s.allow_play is False

    mono.advance(0.2)
    wall.advance(0.2)
    s_final = gate.observe(_make_world_frame(seed=104), 4, mono.now)
    assert s_final.state == LivenessState.HEALTHY
    assert s_final.allow_play is True


def test_wall_clock_jump_does_not_corrupt_monotonic_liveness_timers():
    mono = _FakeClock(5000.0)
    wall = _FakeClock(1_798_000_000.0)
    probe = _FakeWin32Probe(hung=False)
    cfg = LivenessConfig(frozen_screen_sec=3.0)
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path_resolver=lambda: None,
        mono_clock=mono,
        wall_clock=wall,
        win32_probe=probe,
    )
    still = _make_world_frame(seed=9)
    gate.observe(still, 1, mono.now)

    wall.advance(-3600.0)
    mono.advance(1.5)
    s1 = gate.observe(still, 2, mono.now)
    assert s1.state == LivenessState.HEALTHY_IDLE

    wall.advance(7200.0)
    mono.advance(1.6)
    s2 = gate.observe(still, 3, mono.now)
    assert s2.state == LivenessState.FROZEN_SCREEN
    assert s2.allow_play is False


def test_rebind_new_pid_clears_old_pid_deadlock_state(tmp_path):
    log_file = tmp_path / "KakaoClient.txt"
    log_file.write_text(
        _log_line("2026/12/23 18:21:25", "CRIT", "KakaoClient", 17904, "Deadlock detected with timeout 15000ms running graph nodes MsgProc"),
        encoding="utf-8",
    )
    mono = _FakeClock(1000.0)
    wall = _FakeClock(_local_epoch(2026, 12, 23, 18, 21, 28))
    probe = _FakeWin32Probe(hung=False)
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        log_path=log_file,
        mono_clock=mono,
        wall_clock=wall,
        win32_probe=probe,
    )
    assert gate.preflight().state == LivenessState.GAME_HUNG

    gate.bind_target(888, 22222, _local_epoch(2026, 12, 23, 18, 21, 29))
    snap = gate.preflight()
    assert snap.state == LivenessState.NO_FRAME
    assert snap.safe_for_window_calls is True
    assert snap.evidence["deadlock_log_active"] is False


def test_state_partition_and_low_cost_sampling_budget():
    assert BLOCKED_STATES | HEALTHY_STATES == set(LivenessState)
    assert BLOCKED_STATES.isdisjoint(HEALTHY_STATES)

    mono = _FakeClock(1000.0)
    probe = _FakeWin32Probe(hung=False)
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        log_path_resolver=lambda: None,
        mono_clock=mono,
        win32_probe=probe,
    )
    frames = [_make_world_frame(seed=i) for i in range(5)]

    t0 = time.perf_counter()
    for i in range(60):
        mono.advance(0.05)
        gate.observe(frames[i % len(frames)], i + 1, mono.now)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.2


def test_new_deadlock_or_os_hang_mid_recovery_resets_progress(tmp_path):
    log_file = tmp_path / "KakaoClient.txt"
    log_file.write_text(
        _log_line("2026/12/23 18:21:25", "CRIT", "KakaoClient", 17904, "Deadlock detected with timeout 15000ms running graph nodes MsgProc")
        + _log_line("2026/12/23 18:21:30", "INFO", "KakaoClient", 17904, "Recovered from deadlock"),
        encoding="utf-8",
    )
    mono = _FakeClock(1000.0)
    wall = _FakeClock(_local_epoch(2026, 12, 23, 18, 21, 32))
    probe = _FakeWin32Probe(hung=False)
    cfg = LivenessConfig(
        frozen_screen_sec=1.0,
        recovery_moving_frames=3,
        recovery_min_span_sec=0.3,
        recovery_os_polls=2,
        recovery_os_poll_interval_sec=0.1,
        log_poll_interval_sec=0.1,
    )
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path=log_file,
        mono_clock=mono,
        wall_clock=wall,
        win32_probe=probe,
    )
    s0 = gate.preflight()
    assert s0.safe_for_window_calls is True
    assert s0.evidence["deadlock_log_active"] is False
    assert s0.evidence["deadlock_recovery_proof"] == "log_recovered"

    still = _make_world_frame(seed=5)
    gate.observe(still, 1, mono.now)
    mono.advance(1.5)
    wall.advance(1.5)
    assert gate.observe(still, 2, mono.now).state == LivenessState.FROZEN_SCREEN

    mono.advance(0.2)
    wall.advance(0.2)
    r1 = gate.observe(_make_world_frame(seed=11), 3, mono.now)
    assert r1.state == LivenessState.RECOVERING
    assert r1.evidence["recovery_moving_streak"] == 1

    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(
            _log_line("2026/12/23 18:21:34", "CRIT", "KakaoClient", 17904, "Deadlock detected with timeout 15000ms running graph nodes MsgProc")
        )
    mono.advance(0.2)
    wall.advance(0.2)
    s_hung = gate.observe(_make_world_frame(seed=12), 4, mono.now)
    assert s_hung.state == LivenessState.GAME_HUNG
    assert s_hung.evidence["deadlock_log_active"] is True
    assert s_hung.evidence["recovery_moving_streak"] == 0
    assert s_hung.evidence["recovery_os_ok_streak"] == 0

    probe.hung = True
    mono.advance(0.2)
    wall.advance(0.2)
    s_os = gate.observe(_make_world_frame(seed=13), 5, mono.now)
    assert s_os.state == LivenessState.GAME_HUNG
    assert s_os.evidence["recovery_moving_streak"] == 0
    assert s_os.evidence["recovery_os_ok_streak"] == 0


def test_unbound_target_and_fast_burst_recovery_guard(tmp_path):
    mono = _FakeClock(1000.0)
    probe = _FakeWin32Probe(hung=False)
    unbound = VisionLiveness(log_path_resolver=lambda: None, mono_clock=mono, win32_probe=probe)
    s_unb = unbound.preflight()
    assert s_unb.state == LivenessState.NO_FRAME
    assert s_unb.allow_play is False
    assert s_unb.safe_for_window_calls is False
    assert s_unb.reason_code == "target_unbound"

    cfg = LivenessConfig(
        frozen_screen_sec=1.0,
        recovery_moving_frames=3,
        recovery_min_span_sec=0.5,
        recovery_os_polls=2,
        recovery_os_poll_interval_sec=0.05,
    )
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path=tmp_path,
        mono_clock=mono,
        win32_probe=probe,
    )
    still = _make_world_frame(seed=3)
    gate.observe(still, 1, mono.now)
    mono.advance(1.2)
    s_frz = gate.observe(still, 2, mono.now)
    assert s_frz.state == LivenessState.FROZEN_SCREEN
    assert s_frz.evidence["log_status"] == "unavailable"

    for i in range(3):
        mono.advance(0.06)
        s_fast = gate.observe(_make_world_frame(seed=20 + i), 3 + i, mono.now)
        assert s_fast.state == LivenessState.RECOVERING
        assert s_fast.allow_play is False

    mono.advance(0.45)
    s_done = gate.observe(_make_world_frame(seed=25), 10, mono.now)
    assert s_done.state == LivenessState.HEALTHY
    assert s_done.allow_play is True


def test_extra_exclude_rects_and_default_user_state_log_resolver(tmp_path, monkeypatch):
    log_file = tmp_path / "KakaoClient.txt"
    log_file.write_text(
        _log_line("2026/12/23 18:21:25", "CRIT", "KakaoClient", 17904, "Deadlock detected with timeout 15000ms running graph nodes MsgProc"),
        encoding="utf-8",
    )
    appdata = tmp_path / "appdata"
    state_dir = appdata / "Poe2Guide"
    state_dir.mkdir(parents=True)
    (state_dir / "user_state.json").write_text(
        json.dumps({"log_path": str(log_file)}),
        encoding="utf-8",
    )
    monkeypatch.setenv("APPDATA", str(appdata))

    mono = _FakeClock(1000.0)
    wall = _FakeClock(_local_epoch(2026, 12, 23, 18, 21, 30))
    probe = _FakeWin32Probe(hung=False)
    gate = VisionLiveness(hwnd=777, pid=17904, mono_clock=mono, wall_clock=wall, win32_probe=probe)
    snap = gate.preflight()
    assert snap.state == LivenessState.GAME_HUNG
    assert snap.evidence["log_status"] == "ok"

    cfg = LivenessConfig(
        frozen_screen_sec=1.0,
        extra_exclude_rects=((0.40, 0.25, 0.65, 0.55),),
    )
    gate2 = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path_resolver=lambda: None,
        mono_clock=mono,
        win32_probe=probe,
    )
    base = _make_world_frame(seed=15)
    gate2.observe(base, 1, mono.now)
    mono.advance(1.2)
    overlay_mutated = base.copy()
    overlay_mutated[160:300, 400:600] = 255
    s_ov = gate2.observe(overlay_mutated, 2, mono.now)
    assert s_ov.state == LivenessState.FROZEN_SCREEN
    assert s_ov.allow_play is False


def test_preflight_preserves_frozen_screen_and_probe_error_fails_closed():
    import re

    token_re = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
    mono = _FakeClock(1000.0)
    probe = _FakeWin32Probe(hung=False)
    cfg = LivenessConfig(frozen_screen_sec=1.0, no_frame_timeout_sec=5.0)
    gate = VisionLiveness(
        hwnd=777,
        pid=17904,
        config=cfg,
        log_path_resolver=lambda: None,
        mono_clock=mono,
        win32_probe=probe,
    )
    still = _make_world_frame(seed=33)
    gate.observe(still, 1, mono.now)
    mono.advance(1.2)
    s_frz = gate.observe(still, 2, mono.now)
    assert s_frz.state == LivenessState.FROZEN_SCREEN
    assert token_re.fullmatch(s_frz.reason_code)

    mono.advance(0.2)
    s_pre = gate.preflight()
    assert s_pre.state == LivenessState.FROZEN_SCREEN
    assert s_pre.allow_play is False
    assert s_pre.safe_for_window_calls is True
    assert token_re.fullmatch(s_pre.reason_code)

    class BrokenUser32:
        def IsWindow(self, hwnd):
            raise RuntimeError("boom")

    err_res = DefaultWin32Probe(user32=BrokenUser32())(777, 17904, 1.0)
    assert err_res.hwnd_verified is False
    assert err_res.pid_verified is False
    assert err_res.os_hung is None
    assert err_res.error == "os_probe_error"
    assert token_re.fullmatch(err_res.error)
