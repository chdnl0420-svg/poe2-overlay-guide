import json
from threading import Event

import cv2
import numpy as np
import pytest

from play_runtime.demo_training import train


def record(root, name="one", count=60, constant=False):
    session = root / "sessions" / name
    (session / "frames").mkdir(parents=True)
    with (session / "manifest.jsonl").open("w", encoding="utf8") as stream:
        for i in reversed(range(count)):
            value = 20 + i // 2 + 170 * (i % 2)
            frame = f"frames/frame_{i}.jpg"
            assert cv2.imwrite(str(session / frame), np.full((24, 32), value, np.uint8))
            action = "move" if constant or i % 2 else "attack"
            print(json.dumps(dict(frame=frame, t=i, actions=[action])), file=stream)
    return session


def test_chronological_gap_and_global_duplicates(tmp_path):
    record(tmp_path)
    record(tmp_path, "copy")
    messages = []
    result = train(tmp_path, Event(), messages.append)
    assert messages and result["promoted"]
    assert (result["train_samples"], result["validation_samples"]) == (43, 12)
    assert result["accuracy"] == 1 and result["baseline_accuracy"] == .5
    models = tmp_path / "models"
    assert json.loads((models / "metrics.json").read_text()) == result
    with np.load(models / "demo_policy.npz", allow_pickle=False) as policy:
        assert policy["labels"].tolist() == ["attack", "move"]


def test_no_gain_preserves_both_files(tmp_path):
    record(tmp_path, constant=True)
    models = tmp_path / "models"
    models.mkdir()
    for name in ("demo_policy.npz", "metrics.json"):
        (models / name).write_bytes(b"old")
    result = train(tmp_path, Event(), lambda _: None)
    assert not result["promoted"]
    assert result["accuracy"] == result["baseline_accuracy"] == 1
    assert [p.read_bytes() for p in models.iterdir()] == [b"old"] * 2


def test_idle_and_escaping_paths_never_decoded(tmp_path, monkeypatch):
    session = record(tmp_path, count=1)
    frame = session / "frames/frame_0.jpg"
    (session.parent / "outside.jpg").write_bytes(frame.read_bytes())
    rows = [dict(t=0, frame="frames/frame_0.jpg", actions=[]),
            dict(t=1, frame="../outside.jpg", actions=["move"]),
            dict(t=2, frame=frame.as_posix(), actions=["move"])]
    (session / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(cv2, "imdecode", lambda *_: pytest.fail("unexpected decode"))
    result = train(tmp_path, Event(), lambda _: None)
    assert result["reason"] == "insufficient"
    assert not (tmp_path / "models").exists()


def test_cancel_from_callback(tmp_path):
    record(tmp_path)
    stop = Event()
    result = train(tmp_path, stop, lambda _: stop.set())
    assert result["reason"] == "cancelled"
    assert not (tmp_path / "models").exists()
