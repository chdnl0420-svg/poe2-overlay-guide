from unittest.mock import Mock
from types import SimpleNamespace

import pytest

from play_runtime import vision_session as vs


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("case", ["ok", "owner", "seq", "skipped", "attack", "mixed", "keep", "redirect", "failed", "stale"])
def test_shared_walk_ack(fallback, case):
    exam = Mock()
    wire = vs._WalkWire(exam)
    frame = object()
    actions = SimpleNamespace(owner="a" * 32, last_hold_was_keep=case == "keep")
    keys = ["move_up", "move_left"]
    base = {"keys": [] if fallback else keys}
    pred = {"keys": keys} if fallback else base
    candidate = dict(pred=pred, keys=keys, dir="up+left") if fallback else None
    if case == "redirect":
        base = {"keys": ["mouse_left"]}
    params = dict(owner=actions.owner, seq=3, direction="up+left", attack="", leaseMs=350)
    result = dict(params, ok=True)
    result.update({"owner": "b" * 32} if case == "owner" else
                  {"seq": 4} if case == "seq" else
                  {"attack": "right"} if case == "attack" else
                  {"skipped": True} if case == "skipped" else {})
    for _ in range(2):
        wire.begin(frame, "map", "field", 1., base)
        if case != 'keep':
            wire.record("vision_hold", params, result, 1.5 if case == "stale" else 1.1)
        if case == "mixed":
            wire.record("press_key", {}, {}, 1.1)
        wire.finish(actions, pred, candidate, case != "failed")
    assert exam.ack.call_count == int(case == "ok")
    if case == "ok":
        exam.ack.assert_called_once_with(frame, direction="up+left", zone_key="map",
                                         zone_kind="field", seq=3, now=1.1)


def test_validated_screen_is_sampled_before_renewing_walk():
    exam = Mock()
    wire = vs._WalkWire(exam)
    base = {"keys": ["move_right"]}
    actions = SimpleNamespace(owner="a" * 32, last_hold_was_keep=False)
    params = dict(owner=actions.owner, seq=7, direction="right", attack="", leaseMs=350)
    wire.begin("older", "map", "field", 1., base)
    wire.record("vision_hold", params, dict(params, ok=True), 1.28)
    wire.finish(actions, base, None, True, validated=("fresh", 1.22))
    assert [call[0] for call in exam.method_calls][-2:] == ["observe", "ack"]
    exam.observe.assert_called_with("fresh", zone_key="map", zone_kind="field", now=1.22)
    exam.ack.assert_called_once_with("fresh", direction="right", zone_key="map",
                                     zone_kind="field", seq=7, now=1.28)


def test_interrupt_discards_echo_and_process_change_resets_history():
    exam = Mock()
    wire = vs._WalkWire(exam)
    pred = {"keys": ["move_up"]}
    wire.begin(object(), "map", "field", 1., pred, (1, 2))
    exam.reset_mock()
    wire.interrupt()
    wire.finish(Mock(), pred, None, True)
    exam.ack.assert_not_called()
    frame = object()
    wire.begin(frame, "map", "field", 2., pred, (1, 3))
    assert exam.interrupt.call_count == 2
    exam.observe.assert_called_once_with(frame, zone_key="map", zone_kind="field", now=2.)
