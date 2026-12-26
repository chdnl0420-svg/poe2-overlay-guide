from unittest.mock import Mock

import numpy as np
import pytest

ZONE = dict(zone_key="a", zone_kind="field")


@pytest.fixture
def exam(monkeypatch):
    from play_runtime import vision_performance_walk as walk
    from play_runtime.vision_move_rl import _FrameAnalysis, _TranslationCheck

    def analyze(i):
        gray = np.full((96, 160), 100 + i, np.float32)
        gray[48:64, 70:90] += 40 * (i % 2)
        return _FrameAnalysis(True, gray, None, np.full((8, 8), i * .2))

    monkeypatch.setattr(walk, "_analyze_frame", analyze)
    monkeypatch.setattr(walk, "_measure_coherent_translation",
                        lambda a, b: _TranslationCheck(True, 0, 10, 10, .8, False))
    collector = Mock()
    owner = walk.WalkExam(collector)
    owner.ack(0, direction="up", seq=1, now=0, **ZONE)
    return owner, collector


def test_inflight_capture_is_ignored_without_ending_trial(exam):
    owner, collector = exam
    owner.observe(99, now=-.03, **ZONE)
    collector.observe_move_outcome.assert_not_called()
    owner.ack(0, direction="up", seq=2, now=.25, **ZONE)
    owner.observe(99, now=.22, **ZONE)
    collector.observe_move_outcome.assert_not_called()
    owner.observe(1, now=.4, **ZONE)
    owner.ack(1, direction="up", seq=3, now=.57, **ZONE)
    owner.observe(99, now=.54, **ZONE)
    owner.observe(2, now=.75, **ZONE)
    collector.note_move_action_acked.assert_called_once()
    collector.observe_move_outcome.assert_called_once()
    assert collector.observe_move_outcome.call_args.kwargs["reward_reason"] == "verified_progress"
    assert owner.stats["pre_ack_frames"] == 3
    assert owner.stats["verified_progress"] == 1


def test_old_frame_must_not_hide_zone_change_or_large_clock_reversal(exam):
    owner, collector = exam
    owner.observe(1, now=-.01, zone_key="new", zone_kind="field")
    assert collector.observe_move_outcome.call_args.kwargs["interrupted"]
    owner.ack(0, direction="up", seq=2, now=6., **ZONE)
    owner.observe(1, now=5., **ZONE)
    assert collector.observe_move_outcome.call_count == 2
    assert owner.stats["clock_reversal"] == 1


def test_walk_cadence(exam):
    owner, c = exam
    owner.observe(1, now=.3, **ZONE)
    owner.ack(1, direction="up", seq=2, now=.3, **ZONE)
    c.observe_move_outcome.assert_not_called()
    owner.observe(2, now=.6, **ZONE)
    owner.ack(2, direction="up", seq=3, now=.7, **ZONE)
    c.note_move_action_acked.assert_called_once()
    c.observe_move_outcome.assert_called_once()
    assert c.observe_move_outcome.call_args.kwargs["reward_reason"] == "verified_progress"


@pytest.mark.parametrize("frames", [(1, 1), (1, 0), (2, 4), (1, 100)])
def test_walk_reject(exam, frames):
    owner, c = exam
    for i, frame in enumerate(frames):
        owner.observe(frame, now=.3 + i * .3, **ZONE)
    owner.interrupt()
    c.observe_move_outcome.assert_called_once()
    assert c.observe_move_outcome.call_args.kwargs["interrupted"]


def test_walk_blocked(exam, monkeypatch):
    from play_runtime import vision_performance_walk as walk
    from play_runtime.vision_move_rl import _TranslationCheck
    owner, c = exam
    monkeypatch.setattr(walk, "_measure_coherent_translation",
                        lambda a, b: _TranslationCheck(False, 0, 0, 0, .9, False))
    for i in range(1, 6):
        owner.observe(i * .01, now=i * .5, **ZONE)
        owner.ack(i * .01, direction="up", seq=i + 1, now=i * .5, **ZONE)
    c.observe_move_outcome.assert_not_called()
    for i in range(6, 9):
        owner.observe(i * .01, now=i * .5, **ZONE)
        owner.ack(i * .01, direction="up", seq=i + 1, now=i * .5, **ZONE)
    c.observe_move_outcome.assert_called_once()
    assert c.observe_move_outcome.call_args.kwargs["reward_reason"] == "repeated_blocked_stuck"


def test_walk_unknown_then_recover(exam, monkeypatch):
    from play_runtime import vision_performance_walk as walk
    from play_runtime.vision_move_rl import _TranslationCheck
    owner, c = exam
    with monkeypatch.context() as m:
        m.setattr(walk, "_measure_coherent_translation",
                  lambda a, b: _TranslationCheck(False, 0, 0, 0, 0, False))
        owner.observe(1, now=.2, **ZONE)
    owner.observe(2, now=.4, **ZONE)
    c.observe_move_outcome.assert_not_called()
    owner.observe(3, now=.6, **ZONE)
    assert c.observe_move_outcome.call_args.kwargs["reward_reason"] == "verified_progress"


@pytest.mark.parametrize("zone,now", [("a", 4), ("b", .4)])
def test_walk_guard(exam, zone, now):
    owner, c = exam
    owner.observe(1, now=.2, **ZONE)
    owner.observe(2, now=now, zone_key=zone, zone_kind="field")
    assert c.observe_move_outcome.call_args.kwargs["interrupted"]


@pytest.mark.parametrize("mode", ["turn", "keep", "late_noise", "replay", "gap", "duplicate"])
def test_stationary_window(exam, monkeypatch, mode):
    from play_runtime import vision_performance_walk as walk
    from play_runtime.vision_move_rl import _TranslationCheck, _FrameAnalysis
    owner, c = exam
    analyze = walk._analyze_frame
    monkeypatch.setattr(walk, "_analyze_frame", lambda i:
                        analyze(i) if i >= 0 else _FrameAnalysis(False, None, None, None))
    monkeypatch.setattr(walk, "_measure_coherent_translation",
                        lambda a, b: _TranslationCheck(False, 0, 0, 0, .9, False))
    for i in range(1, 17):
        frame = i * .005
        if i == 2 or (mode == "late_noise" and i == 13):
            frame = -1
        if mode == "duplicate":
            frame = .01
        if mode != "gap" or i < 6 or i >= 14:
            owner.observe(frame, now=i / 4, **ZONE)
        if i < 16:
            if mode == "replay" and i > 6:
                c.observe_move_outcome.assert_called_once()
            else:
                c.observe_move_outcome.assert_not_called()
            if i % 3 == 0:
                owner.ack(frame, direction="left" if mode == "turn" and i % 2 else "up",
                          seq=1 if mode == "replay" else i, now=i / 4, **ZONE)
    c.observe_move_outcome.assert_called_once()
    expected = "repeated_blocked_stuck" if mode in ("turn", "keep") else None
    assert c.observe_move_outcome.call_args.kwargs["reward_reason"] == expected


def test_turns_and_backtracking(exam, monkeypatch):
    from play_runtime import vision_performance_walk as walk
    from play_runtime.vision_move_rl import _TranslationCheck
    owner, c = exam
    for i, (direction, x, y) in enumerate([
        ("up", 0, 10), ("down", 0, -10), ("left", 10, 0), ("up", 0, 10),
        ("left", 10, 0),
    ], 1):
        c.observe_move_outcome.assert_not_called()
        owner.ack(i - 1, direction=direction, seq=i + 1, now=i * .3 - .1, **ZONE)
        monkeypatch.setattr(walk, "_measure_coherent_translation",
                            lambda a, b: _TranslationCheck(True, x, y, 10, .8, False))
        owner.observe(i, now=i * .3, **ZONE)
    c.note_move_action_acked.assert_called_once()
    assert c.observe_move_outcome.call_args.kwargs["reward_reason"] == "verified_progress"


def test_walk_masked_replay():
    import os
    from pathlib import Path
    import cv2
    from play_runtime.vision_performance_walk import WalkExam

    if "WALK_PENDING" not in os.environ:
        pytest.skip("offline replay directory not supplied")
    root = Path(os.environ["WALK_PENDING"])
    sessions = sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    for latest in sessions:
        if len(list((latest / "frames").glob("after_*.jpg"))) >= 8:
            break
    files = sorted((latest / "frames").glob("after_*.jpg"))[-16:]
    assert len(files) >= 8
    c = Mock()
    owner = WalkExam(c)
    for i, path in enumerate(files):
        frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        assert frame is not None
        owner.observe(frame, now=i * .25, **ZONE)
        owner.ack(frame, direction="up", seq=i, now=i * .25, **ZONE)
    owner.interrupt()
    assert c.observe_move_outcome.call_count == c.note_move_action_acked.call_count <= 1
    print(len(files), c.note_move_action_acked.call_count, c.observe_move_outcome.call_args)
