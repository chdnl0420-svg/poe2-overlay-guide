import threading
from unittest.mock import Mock

import pytest

from play_runtime import vision_bridge as bridge


@pytest.mark.parametrize("end", ["publish", "decline", "cancel", "error", "bad_digest"])
def test_training_status(tmp_path, monkeypatch, end):
    worker = Mock()
    cancel = threading.Event()
    messages = []
    monkeypatch.setattr(bridge, "_base", lambda: tmp_path)
    monkeypatch.setattr(bridge, "available", lambda: True)
    monkeypatch.setattr(bridge, "_Worker", lambda *args: worker)
    monkeypatch.setattr(bridge, "model_ready", lambda folder: False)
    monkeypatch.setattr(bridge, "_digest", lambda path: "x")
    monkeypatch.setattr(bridge, "_qualified", lambda report: False)
    packet = dict(progress=23, detail="학습 8/16 프레임")
    report = dict(regressed=end == "decline", promoted=False,
                  sha256="bad" if end == "bad_digest" else "x")
    worker.receive.side_effect = [packet, dict(worker_error={}) if end == "error" else report, True]

    def status(message):
        if message.startswith("학습 진행 100% "):
            worker.close.assert_called_once()
        messages.append(message)
        if end == "cancel" and len(messages) == 2:
            cancel.set()

    bridge.train_vision(tmp_path / "training", cancel, status)
    assert messages[0].startswith("학습 진행 0% ")
    assert messages[1] == "학습 진행 23% 학습 8/16 프레임"
    assert sum(m.startswith("학습 진행 100% ") for m in messages) == int(end in ("publish", "decline"))
    assert all("·" not in m for m in messages)
    if end == "cancel":
        worker.send.assert_not_called()


@pytest.mark.parametrize("percent", [-1, True, 3.5, 100, "5"])
def test_invalid_progress(percent):
    worker = Mock()
    worker.receive.side_effect = [dict(progress=percent, detail="검증"), {}]
    with pytest.raises(ValueError):
        bridge._response(worker, 10, pytest.fail)


def test_deadline_survives_progress(monkeypatch):
    monkeypatch.setattr(bridge, "monotonic", Mock(side_effect=[0, 1, 11]))
    worker = Mock()
    worker.receive.side_effect = [dict(progress=10, detail="검증"), {}]
    with pytest.raises(TimeoutError):
        bridge._response(worker, 10, Mock())
    worker.receive.assert_called_once()


def test_extraction_counts_checked_inputs_across_segments(tmp_path, monkeypatch):
    from play_runtime import vision_policy as policy

    rows = [(i, tmp_path / "missing", [], None, i // 9) for i in range(12)]
    monkeypatch.setattr(policy, "_rows", lambda *args: rows)
    counts = []
    assert policy._extract([tmp_path], None, "cpu", feedback=True,
                           on_frames=lambda n, total: counts.append((n, total))) == []
    assert counts == [(0, 12), (8, 12), (9, 12), (12, 12)]


def test_adapter_forwards_callback_and_restores_features(tmp_path):
    original = Mock()
    namespace = {"_features": original}
    exec("def train(root, out, device, progress=None): progress(76, '반복 학습 20/20')", namespace)
    callback = Mock()
    bridge._train_policy(namespace, tmp_path, tmp_path, Mock(), callback)
    callback.assert_called_once_with(76, "반복 학습 20/20")
    assert namespace["_features"] is original
