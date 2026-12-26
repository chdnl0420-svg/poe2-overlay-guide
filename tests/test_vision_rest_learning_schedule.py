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
