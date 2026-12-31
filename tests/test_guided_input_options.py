import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_open_uses_only_unambiguous_options_binding():
    from play_runtime.input_options import options_key
    cfg = "[GENERAL]\nuser_input_mode=mouse_and_keyboard\nlast_selected_KBM_input_mode=mouse_and_keyboard\n[ACTION_KEYS]\nopen_options=79\n"
    assert options_key(cfg) == "O"
    for bad in (cfg + "use_bound_skill1=79\n",cfg.replace("79","27"), cfg.replace("79","79 2"),
                cfg.replace("79","13"),cfg.replace("open_options","use_bound_skill1"),cfg+"open_options=82\n"):
        assert options_key(bad) is None


def test_settings_method_is_one_shot_and_requires_confirmed_fresh_intent(monkeypatch):
    from play_runtime import input_options
    fake = SimpleNamespace(_job=None, _closing=False, _recording=False, _cancel=Mock(), block_play=lambda:False,
                           _consume_mcp_request=Mock(return_value=True), _launch=Mock(), _reset_cancel=Mock())
    payload = dict(confirmed=True, request_id="a"*32, step="open", issued_at=time.time())
    for changes in (dict(confirmed=1),dict(issued_at=1),dict(request_id=""),dict(step="click"),dict(x=3)):
        assert "error" in input_options.request(fake,dict(payload,**changes))
    fake._job = "vision_play"
    assert "error" in input_options.request(fake,payload)
    fake._job = None
    fake._launch.assert_not_called()
    assert input_options.request(fake,payload)["accepted"]
    fake._launch.assert_called_once()
    fake._consume_mcp_request.return_value = False
    assert "error" in input_options.request(fake,payload)


def test_only_options_key_when_world_and_no_ui(monkeypatch):
    import numpy as np
    from play_runtime import input_options as setup, vision_score_scene as scene
    frame = np.zeros((576, 960, 3), np.uint8)
    monkeypatch.setattr(setup.demo, "_panel_hud", lambda a:True)
    monkeypatch.setattr(setup.demo, "_chat", lambda a:False)
    monkeypatch.setattr(setup.demo, "_pause_menu", lambda a:False)
    assert setup.can_open(frame)
    for module, name in ((scene, "_covered_world"),(scene, "_confirmation_visible"),
                         (scene, "_is_inventory_panel_open"),(setup.demo, "_chat"),(setup.demo, "_pause_menu")):
        with monkeypatch.context() as m:
            m.setattr(module, name, lambda a:True)
            assert not setup.can_open(frame)
    monkeypatch.setattr(setup.demo, "_panel_hud", lambda a:False)
    assert not setup.can_open(frame)


def test_rejects_user_input_new_stop_and_other_session(tmp_path):
    from play_runtime.input_options import verified_worker
    session = SimpleNamespace(worker=SimpleNamespace(pid=22, poll=lambda:None))
    current = dict(ok=True, pid=22, emergencyStopped=False, userInputSeq=4, userMouseTouchSeq=7)
    assert verified_worker(session, current, None) == (4,7)
    for update in (dict(pid=23), dict(emergencyStopped=True), dict(userInputSeq=5), dict(userMouseTouchSeq=8),
                   dict(nativeFatal=True),dict(pendingReleases=1),dict(ok=False)):
        with pytest.raises(RuntimeError):
            verified_worker(session,dict(current,**update),(4,7))


def test_settings_never_clear_nonempty_or_new_stop_file(tmp_path):
    from play_runtime.input_options import prepare_flags
    from play_runtime.demo_recording import _flags
    flag = tmp_path / "reflex_stop.flag"
    flag.write_text("EMERGENCY")
    with pytest.raises(RuntimeError):
        prepare_flags((flag,), _flags((flag,)))
    assert flag.read_text() == "EMERGENCY"
    flag.write_bytes(b"")
    with pytest.raises(RuntimeError):
        prepare_flags((flag,), [None])
    assert flag.exists()
    prepare_flags((flag,), _flags((flag,)))
    assert not flag.exists()


def test_stop_appearing_at_claim_is_preserved(tmp_path, monkeypatch):
    from play_runtime import input_options as setup
    f = tmp_path / "reflex_stop.flag"
    f.touch()
    initial = setup.demo._flags((f,))
    rename = type(f).rename
    def signal(path, dest):
        if path == f:
            f.write_bytes(b"EMERGENCY")
        return rename(path, dest)
    monkeypatch.setattr(type(f), "rename", signal)
    with pytest.raises(RuntimeError):
        setup.prepare_flags((f,), initial)
    assert f.read_bytes() == b"EMERGENCY"
