import json

import cv2
import numpy as np

from play_runtime import legacy_safety as safety


def test_mask():
    frame = np.zeros((576, 960, 3), np.uint8)
    expected = safety.features(frame)
    frame[:26] = frame[460:] = frame[:, 731:] = frame[200:, :450] = 255
    np.testing.assert_array_equal(expected, safety.features(frame))


def test_clip_validation_and_disable(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    rows = []
    for i in range(120):
        frame = np.full((576, 960, 3), 20 + i, np.uint8)
        if i % 2:
            frame[50:400, 470:700] = 250
        ok, encoded = cv2.imencode(".jpg", frame)
        assert ok
        (images / f"{i}.jpg").write_bytes(encoded.tobytes())
        rows.append(dict(id=str(i), group=str(i // 20), scene="panel" if i % 2 else "field"))
    labels = tmp_path / "labels.jsonl"
    labels.write_text("\n".join(map(json.dumps, rows)))
    assert safety.train(tmp_path)["enabled"]
    veto = safety.load_veto(tmp_path)
    assert veto(frame)
    assert not veto(np.full_like(frame, 90))
    labels.write_text("\n".join(json.dumps(dict(row, group="one")) for row in rows))
    assert not safety.train(tmp_path)["enabled"]
    assert safety.load_veto(tmp_path) is None
    assert (tmp_path / "safety_report.json").exists()


def test_invalid_model(tmp_path):
    np.savez(tmp_path / "safety.npz", weights=np.array([None]))
    assert safety.load_veto(tmp_path) is None
