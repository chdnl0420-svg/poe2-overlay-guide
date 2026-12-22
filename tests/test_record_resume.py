from unittest.mock import Mock

import pytest

from play_runtime import demo_recording as demo
from play_runtime.learning_page import LearningPage


def test_crash_shutdown_and_explicit_stop(tmp_path):
    recorder = demo.DemoRecorder(tmp_path)
    recorder._remember((None,))
    assert demo.DemoRecorder(tmp_path).pending()
    recorder.shutdown()
    recorder.shutdown()
    assert recorder.pending()
    recorder.stop()
    assert not recorder.pending()


@pytest.mark.parametrize("cause", ["escape", "stop_flag", "cancel"])
def test_wait_without_focus(tmp_path, monkeypatch, cause):
    rec = demo.DemoRecorder(tmp_path)
    flag = tmp_path / "stop"
    rec._remember((None,))
    monkeypatch.setattr(demo, "_down", lambda key: cause == "escape")
    monkeypatch.setattr(demo, "_foreground_game", lambda: None)
    if cause == "stop_flag":
        flag.touch()
    if cause == "cancel":
        monkeypatch.setattr(rec._stop, "wait", lambda delay: rec.cancel())
    rec._run(None, [flag], (None,), {}, None)
    assert not rec.pending()
    assert rec.status()["reason"] == ("stopped" if cause == "cancel" else cause)


def test_play_blocks_restore(tmp_path):
    demo.DemoRecorder(tmp_path)._remember((None,))
    page = Mock(root=tmp_path, _recording=False, _job=None)
    page.block_play.return_value = True
    assert not LearningPage.resume_on_launch(page)
    page._start.assert_not_called()
    page.block_play.assert_called_once()
    assert not page._recording


def test_restore_waits_then_uses_verified_window(tmp_path, monkeypatch):
    rec = demo.DemoRecorder(tmp_path)
    rec._remember((None,))
    monkeypatch.setattr(demo, "_down", lambda key: False)
    monkeypatch.setattr(demo, "_activate", Mock(side_effect=AssertionError))
    monkeypatch.setattr(demo, "_foreground_game", Mock(side_effect=[None, (7, 1, 2)]))
    monkeypatch.setattr(rec._stop, "wait", Mock())
    rec._record = Mock(side_effect=demo._End("stopped"))
    rec._run(None, [tmp_path / "stop"], (None,), {}, None)
    assert rec._record.call_args.args[1] == 7
    assert rec.pending()


def test_failed_start_clears_intent(tmp_path, monkeypatch):
    rec = demo.DemoRecorder(tmp_path)
    rec._remember((None,))
    monkeypatch.setattr(demo, "_flags", Mock(side_effect=OSError))
    with pytest.raises(RuntimeError):
        rec.start()
    assert not rec.pending()
