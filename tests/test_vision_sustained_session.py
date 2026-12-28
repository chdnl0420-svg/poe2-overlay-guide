import threading
from unittest.mock import Mock

import pytest

from play_runtime import vision_session as session


_OWNER = "0123456789abcdef0123456789abcdef"


@pytest.mark.parametrize(
    "direction",
    ["", "up", "down", "left", "right", "up+left", "up+right", "down+left", "down+right"],
)
@pytest.mark.parametrize("attack", ["", "right", "channel:Q", "channel:R", "channel:5", "channel:0"])
def test_dispatch_vision_hold_accepts_valid_contract(monkeypatch, direction, attack):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    params = {
        "direction": direction,
        "attack": attack,
        "leaseMs": 350,
        "seq": 1,
        "owner": _OWNER,
    }
    call = Mock(return_value={"ok": True, "direction": direction, "attack": attack, "seq": 1})
    lost = threading.Event()
    res = session._dispatch(call, lost, "vision_hold", params)
    assert res["ok"] is True
    assert not lost.is_set()
    call.assert_called_once_with("vision_hold", params)


@pytest.mark.parametrize(
    "override",
    [
        {"direction": "up+down"},
        {"direction": "left+right"},
        {"direction": "invalid"},
        {"attack": "left"},
        {"attack": "ctrl"},
        {"attack": "channel:q"},
        {"attack": "channel:F1"},
        {"leaseMs": 99},
        {"leaseMs": 1001},
        {"leaseMs": True},
        {"seq": 0},
        {"seq": -1},
        {"seq": True},
        {"owner": "abc"},
        {"owner": _OWNER.upper()},
        {"extra": 1},
    ],
)
def test_dispatch_vision_hold_rejects_invalid_params(monkeypatch, override):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    params = {
        "direction": "up",
        "attack": "right",
        "leaseMs": 350,
        "seq": 1,
        "owner": _OWNER,
    }
    params.update(override)
    call = Mock()
    lost = threading.Event()
    with pytest.raises(session._Stop):
        session._dispatch(call, lost, "vision_hold", params)
    assert lost.is_set()
    call.assert_not_called()


@pytest.mark.parametrize(
    "bad_resp",
    [
        {"ok": True},
        {"ok": True, "direction": "down", "attack": "right", "seq": 1},
        {"ok": True, "direction": "up", "attack": "", "seq": 1},
        {"ok": True, "direction": "up", "attack": "right", "seq": 2},
        {"ok": True, "direction": "up", "attack": "right", "seq": True},
        {"ok": False, "direction": "up", "attack": "right", "seq": 1},
    ],
)
def test_dispatch_vision_hold_rejects_mismatched_worker_response(monkeypatch, bad_resp):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    params = {
        "direction": "up",
        "attack": "right",
        "leaseMs": 350,
        "seq": 1,
        "owner": _OWNER,
    }
    call = Mock(return_value=bad_resp)
    lost = threading.Event()
    with pytest.raises(session._Stop):
        session._dispatch(call, lost, "vision_hold", params)
    assert lost.is_set()


def test_dispatch_vision_release_strict_allowlist(monkeypatch):
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    call = Mock(return_value={"ok": True})
    lost = threading.Event()
    valid = {"owner": _OWNER, "seq": 3}
    assert session._dispatch(call, lost, "vision_release", valid)["ok"] is True
    assert not lost.is_set()

    for bad in (
        {"owner": _OWNER},
        {"seq": 3},
        {"owner": _OWNER, "seq": 0},
        {"owner": _OWNER, "seq": True},
        {"owner": _OWNER.upper(), "seq": 3},
        {"owner": _OWNER, "seq": 3, "extra": True},
    ):
        bad_lost = threading.Event()
        bad_call = Mock()
        with pytest.raises(session._Stop):
            session._dispatch(bad_call, bad_lost, "vision_release", bad)
        assert bad_lost.is_set()
        bad_call.assert_not_called()


def test_hands_off_allows_own_right_only_when_permitted_never_left_or_ctrl(monkeypatch):
    monkeypatch.setattr(session.demo, "_down", lambda vk: vk == 2)
    with pytest.raises(session._Stop):
        session._hands_off()
    session._hands_off(allow_right=True)

    for forbidden_vk in (1, 4, 5, 6, 16, 17, 18, 91, 92, 162, 163):
        monkeypatch.setattr(session.demo, "_down", lambda vk, f=forbidden_vk: vk == f)
        with pytest.raises(session._Stop):
            session._hands_off(allow_right=True)
