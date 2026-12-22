import json
import threading
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from play_runtime import vision_judge as judge


@pytest.fixture
def batch(tmp_path):
    folder = tmp_path / "vision_pending" / "sample"
    (folder / "frames").mkdir(parents=True)
    for marker in ("vision_auto.enabled", "vision_judge.enabled"):
        (tmp_path / marker).touch()
    (folder / "closed.flag").touch()
    rows = []
    for i in range(7):
        frame = np.full((576, 960, 3), 80 + i * 10, np.uint8)
        frame[240:, :448] = 0
        frame[494:549, 869:922] = (240, 10, 10)
        frame[-20::2, 448:652] = 255
        path = f"frames/frame_{i:08d}.jpg"
        (folder / path).write_bytes(cv2.imencode(".jpg", frame)[1].tobytes())
        if i:
            rows.append(json.dumps(dict(frame=prev, after=path, t=i, segment=1,
                                        actions=["move_up"], cursor=None)))
        prev = path
    (folder / "manifest.jsonl").write_text("\n".join(rows))
    with patch.object(judge.boss_review, "api_key", return_value="mock"), \
            patch.object(judge, "_panel", return_value=False), \
            patch.object(judge, "_request") as request:
        yield tmp_path, folder, request


def run(root):
    return judge.judge_pending(root, threading.Event(), lambda _: None)


def test_votes_and_cache(batch):
    root, _, request = batch
    request.side_effect = [("success", 3), ("failure", 2)] + [("unknown", 1)] * 4
    assert run(root) == dict(judged=5, accepted=2, unknown=3, failed=0, pending=1)
    assert run(root)["unknown"] == 1
    assert run(root)["judged"] == 0
    rows = (root / "vision_feedback/api_sample/manifest.jsonl").read_text().splitlines()
    assert [json.loads(line)["reward"] for line in rows] == [1, -2/3]
    image = cv2.imdecode(np.frombuffer(request.call_args.args[-1][0], np.uint8), 1)
    assert not image[:, :432].any() and not image[:, 720:].any()
    assert image[300, 500].any()


def test_closed_consent_and_errors(batch):
    root, folder, request = batch
    for marker in (folder / "closed.flag", root / "vision_auto.enabled",
                   root / "vision_judge.enabled"):
        marker.unlink()
        run(root)
        marker.touch()
    request.assert_not_called()
    request.side_effect = OSError("secret")
    assert run(root)["failed"] == 1
    request.assert_called_once()
    assert not (root / "vision_feedback").exists()


def test_daily_limit(batch, monkeypatch):
    root, _, request = batch
    monkeypatch.setattr(judge, "_DAILY", 2)
    request.return_value = ("unknown", 1)
    assert run(root)["pending"] == run(root)["pending"] == 4
    assert request.call_count == 2


def test_no_key_or_invalid_response(batch):
    root, _, request = batch
    with patch.object(judge.boss_review, "api_key", return_value=""):
        assert run(root)["pending"] == 6
    request.assert_not_called()
    request.return_value = ("success", True)
    assert run(root)["failed"] == 1
    request.assert_called_once()
    assert not (root / "vision_feedback").exists()


def test_ui_veto(batch):
    root, _, request = batch
    with patch.object(judge, "_panel", return_value=True):
        assert run(root)["failed"] == 6
    request.assert_not_called()


def test_unmasked_and_traversal(batch):
    root, folder, request = batch
    manifest = folder / "manifest.jsonl"
    row = json.loads(manifest.read_text().splitlines()[0])
    (folder / row["after"]).write_bytes(cv2.imencode(
        ".jpg", np.full((576, 960, 3), 150, np.uint8))[1].tobytes())
    manifest.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, frame="../a.jpg")))
    run(root)
    request.assert_not_called()
