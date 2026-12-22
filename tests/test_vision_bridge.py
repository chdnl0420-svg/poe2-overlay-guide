import hashlib
import json
import threading

import pytest

from play_runtime import vision_bridge as bridge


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
