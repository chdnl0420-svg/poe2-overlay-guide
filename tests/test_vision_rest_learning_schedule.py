from __future__ import annotations

import random

from play_runtime.vision_session import RestLearningScheduler


def test_rest_scheduler_play_and_rest_window_bounds() -> None:
    rng = random.Random(42)
    for _ in range(30):
        sched = RestLearningScheduler(now=1000.0, rng=rng)
        snap = sched.snapshot(now=1000.0)
        assert snap["resting"] is False
        assert snap["learning_during_rest"] is False
        assert 3000 <= snap["play_window_sec"] <= 4200
        assert 3000 <= snap["next_rest_in_sec"] <= 4200

        # Jump past play window -> enters rest (300~600s)
        t_rest = 1000.0 + snap["play_window_sec"] + 1.0
        rest_snap = sched.tick(now=t_rest, safe_to_rest=True)
        assert rest_snap["resting"] is True
        assert rest_snap["learning_during_rest"] is True
        assert 300 <= rest_snap["rest_window_sec"] <= 600
        assert rest_snap["rest_cycle_count"] == 1


def test_rest_scheduler_callbacks_grace_and_auto_resume() -> None:
    events: list[tuple[str, int]] = []
    sched = RestLearningScheduler(
        min_play_sec=3000,
        max_play_sec=4200,
        min_rest_sec=300,
        max_rest_sec=600,
        grace_sec=120,
        now=0.0,
        rng=random.Random(7),
        on_rest_start=lambda s: events.append(("start", s["rest_cycle_count"])),
        on_rest_end=lambda s: events.append(("end", s["rest_cycle_count"])),
    )
    play_sec = sched.play_window_sec
    assert 3000 <= play_sec <= 4200

    # 1) Play time reached during unsafe combat -> waits in grace period (no sudden death!)
    s_grace = sched.tick(now=float(play_sec + 10), safe_to_rest=False)
    assert s_grace["resting"] is False
    assert s_grace["grace_waiting"] is True
    assert events == []

    # 2) Safe state reached -> immediately enters rest + triggers learning callback
    s_rest = sched.tick(now=float(play_sec + 15), safe_to_rest=True)
    assert s_rest["resting"] is True
    assert s_rest["learning_during_rest"] is True
    assert 300 <= s_rest["rest_window_sec"] <= 600
    assert events == [("start", 1)]

    # 3) Mid-rest -> stays resting & learning
    rest_sec = s_rest["rest_window_sec"]
    s_mid = sched.tick(now=float(play_sec + 15 + rest_sec // 2), safe_to_rest=True)
    assert s_mid["resting"] is True
    assert s_mid["rest_remaining_sec"] > 0

    # 4) Rest finishes -> stops rest learning, auto-resumes play, picks new 50~70min window!
    s_resume = sched.tick(now=float(play_sec + 15 + rest_sec + 1), safe_to_rest=True)
    assert s_resume["resting"] is False
    assert s_resume["learning_during_rest"] is False
    assert 3000 <= s_resume["next_rest_in_sec"] <= 4200
    assert events == [("start", 1), ("end", 1)]


def test_v11501_session_diag_rest_flushes_status_and_learning_page_reports_resting_stage(tmp_path) -> None:
    import json
    from types import SimpleNamespace
    from play_runtime.learning_page import LearningPage
    from play_runtime.vision_session import _SessionDiag

    diag = _SessionDiag(tmp_path, preview=False, practice=True)
    try:
        diag.stage("running", "플레이 실행")
        diag.mark_running()
        diag.record_rest_schedule({"resting": True, "rest_remaining_sec": 420, "rest_cycle_count": 1}, flush=True)
        disk = json.loads((tmp_path / "vision_session_status.json").read_text(encoding="utf-8"))
        assert disk["state"] == "waiting"
        assert disk["reason_code"] == "rest_learning"
        assert disk["rest_schedule"]["resting"] is True
        assert disk["rest_schedule"]["rest_remaining_sec"] == 420

        stub = SimpleNamespace(
            root=tmp_path,
            _recording=False,
            _job="vision_play",
            _play_practice=True,
            _cancel=SimpleNamespace(is_set=lambda: False),
            _performance_exam={},
            _vision_play_state=lambda: (True, True, False, True),
            _vision_model_snapshot=lambda: ((0, 0, 0, "a" * 64),),
            is_playing=lambda: True,
            is_training=lambda: False,
            _read_report=lambda p: json.loads(p.read_text(encoding="utf-8")),
            _safe_int=LearningPage._safe_int,
            _safe_int_map=LearningPage._safe_int_map,
            _empty_practice_counters=LearningPage._empty_practice_counters,
            _sanitize_diag_token=LearningPage._sanitize_diag_token,
        )
        vp = LearningPage.vision_practice_status(stub)
        assert set(vp.keys()) == {
            "active",
            "practice_ready",
            "performance_exam",
            "model_sha256",
            "recording",
            "training",
            "stage",
            "counters",
            "reason",
        }
        assert vp["stage"] == "resting"
        assert vp["reason"] == "rest_420s"

        diag.record_rest_schedule({"resting": False, "rest_remaining_sec": 0, "rest_cycle_count": 1}, flush=True)
        disk2 = json.loads((tmp_path / "vision_session_status.json").read_text(encoding="utf-8"))
        assert disk2["state"] == "running"
        assert disk2["reason_code"] == ""

        diag.record_rest_schedule({"resting": True, "rest_remaining_sec": -12, "rest_cycle_count": 2}, flush=True)
        vp_neg = LearningPage.vision_practice_status(stub)
        assert vp_neg["stage"] == "resting" and vp_neg["reason"] == "rest_0s"

        diag.finish("stopped", "done")
        diag.record_rest_schedule({"resting": True, "rest_remaining_sec": 120}, flush=True)
        disk3 = json.loads((tmp_path / "vision_session_status.json").read_text(encoding="utf-8"))
        assert disk3["state"] == "stopped"
    finally:
        diag.finish("stopped", "done")


def test_v11501_stall_watchdog_dumps_thread_stacks_and_skips_scheduled_rest(tmp_path) -> None:
    import threading
    from play_runtime.vision_session import _SessionDiag, _SessionStallWatchdog

    now = [100.0]
    stalls: list[tuple[float, int, object]] = []
    cancel = threading.Event()
    diag = _SessionDiag(tmp_path, preview=False, practice=True)
    try:
        wd = _SessionStallWatchdog(
            root_dir=tmp_path,
            diag=diag,
            cancel=cancel,
            stall_sec=20.0,
            clock=lambda: now[0],
            on_stall=lambda idle, seq, tok: stalls.append((idle, seq, tok)),
            active=False,
        )
        now[0] = 150.0
        assert wd.check() is False

        wd.touch(resting=True, active=True)
        now[0] = 200.0
        assert wd.check() is False
        assert wd.stall_events == 0

        tok = object()
        seq = wd.touch(resting=False, active=True, token=tok)
        assert wd.is_current(seq) is True
        now[0] = 219.0
        assert wd.check() is False

        now[0] = 221.0
        assert wd.check() is True
        assert wd.check() is False
        assert wd.stall_events == 1
        assert len(stalls) == 1 and stalls[0][0] >= 20.0 and stalls[0][1] == seq and stalls[0][2] is tok
        trace_log = (tmp_path / "vision_stall_traces.log").read_text(encoding="utf-8")
        assert "STALLED_MAIN_THREAD" in trace_log
        assert diag.gate_reasons.get("session_thread_stall") == 1

        new_seq = wd.touch(resting=False, active=True)
        assert wd.is_current(seq) is False
        assert wd.is_current(new_seq) is True
    finally:
        diag.finish("stopped", "done")
