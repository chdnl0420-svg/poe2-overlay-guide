import json
import sys
import threading
import types
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from play_runtime import vision_judge as judge


def _valid_frame(value):
    frame = np.full((576, 960, 3), value, np.uint8)
    frame[240:, :448] = 0
    frame[494:549, 869:922] = (240, 10, 10)
    frame[-20::2, 448:652] = 255
    return frame


def _write_batch(root, rows):
    folder = root / "vision_pending" / "absent_guard"
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    for marker in ("vision_auto.enabled", "vision_judge.enabled"):
        (root / marker).touch()
    (folder / "closed.flag").touch()
    lines = []
    for idx, spec in enumerate(rows):
        before_rel = f"frames/frame_{idx:08d}.jpg"
        after_rel = f"frames/after_{idx:08d}.jpg"
        (folder / before_rel).write_bytes(cv2.imencode(".jpg", _valid_frame(80 + idx * 10))[1].tobytes())
        (folder / after_rel).write_bytes(cv2.imencode(".jpg", _valid_frame(95 + idx * 10))[1].tobytes())
        row = dict(frame=before_rel, after=after_rel, segment=1, t=float(idx + 1))
        row.update(spec)
        lines.append(json.dumps(row))
    (folder / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf8")
    return folder


@pytest.mark.parametrize("outcome", ["success", "failure", "unknown"])
@pytest.mark.parametrize("strength", [1, 2, 3])
@pytest.mark.parametrize(
    ("category", "evasion"),
    [
        ("attack", None),
        ("dodge", "roll"),
        ("move up", "walk"),
        ("idle_attack", None),
    ],
)
def test_call_reward_guard_returns_none_when_module_missing(
    monkeypatch, category, evasion, outcome, strength
):
    monkeypatch.setitem(sys.modules, "play_runtime.vision_reward_guard", None)
    state = {}
    reward = judge._call_reward_guard(
        state,
        category=category,
        outcome=outcome,
        strength=strength,
        t=1.0,
        before_bar=None,
        after_bar=None,
        evasion=evasion,
    )
    assert reward is None
    assert state == {}


@pytest.mark.parametrize("outcome", ["success", "failure", "unknown"])
def test_call_reward_guard_returns_none_when_attr_is_none(monkeypatch, outcome):
    monkeypatch.setattr(judge, "guarded_reward", None)
    state = {}
    reward = judge._call_reward_guard(
        state,
        category="dodge",
        outcome=outcome,
        strength=3,
        t=2.0,
        before_bar=None,
        after_bar=None,
        evasion="roll",
    )
    assert reward is None
    assert state == {}


@pytest.mark.parametrize("outcome", ["success", "failure", "unknown"])
def test_call_reward_guard_returns_none_when_module_attr_is_none(monkeypatch, outcome):
    mod = types.ModuleType("play_runtime.vision_reward_guard")
    mod.guarded_reward = None
    monkeypatch.setitem(sys.modules, "play_runtime.vision_reward_guard", mod)
    state = {}
    reward = judge._call_reward_guard(
        state,
        category="dodge",
        outcome=outcome,
        strength=2,
        t=3.0,
        before_bar=None,
        after_bar=None,
        evasion="roll",
    )
    assert reward is None
    assert state == {}


def test_call_reward_guard_preserves_direct_monkeypatch(monkeypatch):
    calls = []

    def fake_guard(state, **kwargs):
        calls.append(kwargs)
        state["seen"] = True
        return -0.5

    monkeypatch.setattr(judge, "guarded_reward", fake_guard)
    state = {}
    reward = judge._call_reward_guard(
        state,
        category="dodge",
        outcome="failure",
        strength=2,
        t=4.0,
        before_bar=None,
        after_bar=None,
        evasion="roll",
    )
    assert reward == -0.5
    assert state == {"seen": True}
    assert len(calls) == 1


def test_call_reward_guard_preserves_mocked_module(monkeypatch):
    calls = []

    def module_guard(state, **kwargs):
        calls.append(kwargs)
        state["mod"] = True
        return 0.75

    mod = types.ModuleType("play_runtime.vision_reward_guard")
    mod.guarded_reward = module_guard
    monkeypatch.setitem(sys.modules, "play_runtime.vision_reward_guard", mod)
    state = {}
    reward = judge._call_reward_guard(
        state,
        category="dodge",
        outcome="success",
        strength=3,
        t=5.0,
        before_bar=None,
        after_bar=None,
        evasion="roll",
    )
    assert reward == 0.75
    assert state == {"mod": True}
    assert len(calls) == 1


def test_judge_pending_emits_no_rewards_when_guard_missing(tmp_path, monkeypatch):
    _write_batch(
        tmp_path,
        [
            dict(actions=["dodge"], cursor=None),
            dict(actions=["move_up"], cursor=None),
            dict(actions=[], cursor=None, opportunity="idle_attack"),
        ],
    )
    monkeypatch.setitem(sys.modules, "play_runtime.vision_reward_guard", None)
    with patch.object(judge.boss_review, "api_key", return_value="mock"), \
            patch.object(judge, "_panel", return_value=False), \
            patch.object(
                judge,
                "_request",
                side_effect=[
                    ("success", 3, "roll"),
                    ("failure", 2, "walk"),
                    ("failure", 3, "none"),
                ],
            ) as req:
        res = judge.judge_pending(tmp_path, threading.Event(), lambda _: None)

    assert req.call_count == 3
    assert res == dict(judged=3, accepted=0, unknown=3, failed=0, pending=0)
    assert not (tmp_path / "vision_feedback").exists()
