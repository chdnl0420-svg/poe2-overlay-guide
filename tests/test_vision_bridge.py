import hashlib
import json
import threading

import pytest

from play_runtime import vision_bridge as bridge


def test_launch_failure_redacted(tmp_path, monkeypatch):
    monkeypatch.setattr(bridge, "_base", lambda: tmp_path)
    monkeypatch.setattr(bridge, "available", lambda: True)

    def fail(*args):
        error = PermissionError(13, "secret")
        error.winerror = 1314
        error.stage = "shell_execute"
        raise error

    monkeypatch.setattr(bridge, "_Worker", fail)
    result = bridge.train_vision(tmp_path / "training", threading.Event(), lambda _: None)
    raw = (tmp_path / "vision-policy/worker_status.json").read_text()
    assert "secret" not in raw + result and "1314" in result
    info = json.loads(raw)
    assert info["stage"] == "shell_execute" and info["errno"] == 13
    assert info["exception"] == "PermissionError" and info["winerror"] == 1314


def test_only_training_is_throttled():
    assert bridge._limits("predict") == ({}, 0)
    env, flags = bridge._limits("train")
    assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "1"
    assert flags == 0x4000


def test_background_batches_restore_policy(tmp_path):
    from unittest.mock import Mock
    (tmp_path / "vision_background.flag").touch()
    features = Mock(side_effect=lambda net, frames, device: frames)
    namespace = {"_features": features}
    exec("def train(root, stage, device): return _features(None, list(range(5)), device)", namespace)
    torch = Mock()
    torch.cat.side_effect = lambda chunks: sum(chunks, [])
    assert bridge._train_policy(namespace, tmp_path, tmp_path, torch) == list(range(5))
    assert [len(call.args[1]) for call in features.call_args_list] == [2, 2, 1]
    assert namespace["_features"] is features


@pytest.mark.parametrize("elevated", [True, False])
def test_launch_route(tmp_path, monkeypatch, elevated):
    from unittest.mock import Mock
    desktop, popen = Mock(), Mock()
    monkeypatch.setattr(bridge, "_base", lambda: tmp_path)
    monkeypatch.setattr(bridge, "_elevated", lambda: elevated)
    monkeypatch.setattr(bridge, "_desktop_execute", desktop)
    monkeypatch.setattr(bridge.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(bridge.subprocess, "Popen", popen)
    args = ["train", "a b.py"]
    result = bridge._launch(args, {})
    exe = str(tmp_path / "detector-lab/.venv/Scripts/pythonw.exe")
    if elevated:
        assert result is None
        desktop.assert_called_once_with(exe, '-I -B -X utf8 train "a b.py"', str(tmp_path))
        desktop.side_effect = OSError()
        with pytest.raises(OSError):
            bridge._launch(args, {})
        popen.assert_not_called()
    else:
        desktop.assert_not_called()
        assert result is popen.return_value
        assert popen.call_args.args[0] == [exe, "-I", "-B", "-X", "utf8", *args]
        assert popen.call_args.kwargs["creationflags"] == 0x08004000


def test_admin_child_aborts_before_connect(monkeypatch):
    from unittest.mock import Mock
    monkeypatch.setattr(bridge, "_elevated", lambda: True)
    connect = Mock()
    monkeypatch.setattr(bridge.socket, "create_connection", connect)
    with pytest.raises(SystemExit):
        bridge._child_main()
    connect.assert_not_called()


def test_disconnect_stops_training(monkeypatch):
    from unittest.mock import Mock
    sock, stop = Mock(), Mock()
    sock.recv.return_value = b""
    monkeypatch.setattr(bridge.os, "_exit", stop)
    bridge._watch_training(sock, threading.Event())
    stop.assert_called_once_with(1)


def test_frozen_requires_both_scripts(tmp_path, monkeypatch):
    monkeypatch.setattr(bridge.sys, "_MEIPASS", str(tmp_path), raising=False)
    script = tmp_path / "play_runtime/vision_policy.py"
    script.parent.mkdir()
    script.touch()
    assert not bridge._scripts_ready()
    script.with_name("vision_bridge.py").touch()
    assert bridge._scripts_ready()


@pytest.fixture
def report(tmp_path):
    (tmp_path / "candidate.pt").write_bytes(b"candidate")
    return dict(promoted=True, sha256=hashlib.sha256(b"candidate").hexdigest(),
                train_sessions=["one"], validation_sessions=["two"],
                active_frames=100, validation_frames=120, attacks=30, dodges=10,
                mouse_frames=30, active_accuracy=.85, baseline=.5,
                attack_precision=.85, attack_recall=.85, dodge_recall=.7,
                cursor_error=.12, center_error=.3)


def test_regression_never_commits(tmp_path, monkeypatch, report):
    from unittest.mock import Mock
    worker = Mock()
    worker.receive.return_value = dict(report, regressed=True)
    monkeypatch.setattr(bridge, "_base", lambda: tmp_path)
    monkeypatch.setattr(bridge, "available", lambda: True)
    monkeypatch.setattr(bridge, "_Worker", Mock(return_value=worker))
    result = bridge.train_vision(tmp_path / "training", threading.Event(), Mock())
    assert "성능 하락" in result
    worker.send.assert_not_called()
    worker.close.assert_called_once()


def test_pair(tmp_path, report):
    assert not bridge.model_ready(tmp_path)
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(report))
    assert bridge.model_ready(tmp_path)
    (tmp_path / "candidate.pt").write_bytes(b"changed")
    assert not bridge.model_ready(tmp_path)
    path.write_text("{")
    assert not bridge.model_ready(tmp_path)


@pytest.mark.parametrize("change", [
    dict(promoted=1), dict(sha256=""), dict(validation_sessions=["one"]),
    dict(active_accuracy=.84), dict(baseline=.85), dict(attack_precision=.8),
    dict(dodge_recall=.69), dict(mouse_frames=29), dict(center_error=.14),
    dict(cursor_error=float("nan")), dict(validation_sessions=[]),
])
def test_reject(tmp_path, report, change):
    (tmp_path / "metrics.json").write_text(json.dumps({**report, **change}))
    assert not bridge.model_ready(tmp_path)


def test_cancel_before_launch(tmp_path):
    cancel = threading.Event()
    cancel.set()
    assert "중지" in bridge.train_vision(tmp_path, cancel, pytest.fail)


def test_no_launch_outside_fixed_root(tmp_path):
    with pytest.raises(ValueError):
        bridge.Predictor(tmp_path)


def test_failed_validation_keeps_existing_model(tmp_path, monkeypatch, report):
    folder = tmp_path / "vision-policy"
    folder.mkdir()
    (folder / "candidate.pt").write_bytes(b"candidate")
    (folder / "metrics.json").write_text(json.dumps(report))
    closed = []

    class Worker:
        def receive(self, timeout):
            return dict(report, promoted=False, active_accuracy=.1)

        def send(self, data):
            pytest.fail("unqualified replacement")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(bridge, "_base", lambda: tmp_path)
    monkeypatch.setattr(bridge, "available", lambda: True)
    monkeypatch.setattr(bridge, "_Worker", lambda *args: Worker())
    result = bridge.train_vision(tmp_path / "training", threading.Event(), lambda msg: None)
    assert "유지" in result and closed == [True]
    assert bridge.model_ready(folder)
