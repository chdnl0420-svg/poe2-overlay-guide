import hashlib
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
            rows.append(json.dumps(dict(frame=prev, after=path, t=i * 5, segment=1,
                                        actions=["move_up"], cursor=None)))
        prev = path
    (folder / "manifest.jsonl").write_text("\n".join(rows))
    with patch.object(judge.boss_review, "api_key", return_value="mock"), \
            patch.object(judge, "_panel", return_value=False), \
            patch.object(judge, "_request") as request:
        yield tmp_path, folder, request


def run(root):
    return judge.judge_pending(root, threading.Event(), lambda _: None)


def test_evasion_votes(batch):
    root, folder, request = batch
    path = folder / "manifest.jsonl"
    actions = [["move_left", "attack"], ["dodge"], ["skill_6"], ["mouse_right"],
               ["move_right"]]
    rows = [dict(json.loads(line), actions=keys, right_slot=7)
            for line, keys in zip(path.read_text().splitlines(), actions)]
    path.write_text("\n".join(map(json.dumps, rows)))
    request.side_effect = [("success", 2, "walk"), ("failure", 3, "roll"),
                           ("success", 3, "escape_shot"), ("unknown", 1, "none"),
                           ("success", 1, "none")]
    with patch("play_runtime.skill_bar.identify", return_value="Escape_Shot") as identify:
        assert run(root)["accepted"] == 3
        assert [c.args[1] for c in identify.call_args_list] == [6, 7]
    saved = root / "vision_feedback/api_sample/manifest.jsonl"
    records = list(map(json.loads, saved.read_text().splitlines()))
    assert [r["actions"] for r in records] == [["move_left"], ["dodge"], ["skill_6"]]
    assert "attack" not in records[0]["actions"]
    assert [r["evasion"] for r in records] == ["walk", "roll", "escape_shot"]
    assert records[0]["reward"] == pytest.approx(2 / 3)
    assert records[1]["reward"] == -1
    assert records[2]["reward"] == 1


def test_error_quarantine(batch):
    root, _, request = batch
    request.side_effect = TimeoutError
    # Keep the quarantine day fixed while advancing past the first 30s backoff.
    today = judge.datetime.date.today()
    with patch.object(judge, "datetime") as calendar, patch.object(judge, "time") as clock:
        calendar.date.today.return_value = today
        clock.time.return_value = 1000
        assert run(root)["failed"] == 1
        assert run(root)["pending"] == 6
        request.assert_called_once()
        request.side_effect = None
        request.return_value = ("unknown", 1, "none")
        clock.time.return_value += 31
        assert run(root)["pending"] == 1
    assert request.call_args_list[0] not in request.call_args_list[1:]


@pytest.mark.parametrize("extra", [True, False])
def test_generated_only_after_commit(batch, extra):
    from play_runtime.vision_feedback import Feedback
    root, source, request = batch
    writer = Feedback(root, None)
    writer.close()
    folder = writer.folder
    (folder / "frames").mkdir(parents=True)
    row = json.loads((source / "manifest.jsonl").read_text().splitlines()[0])
    source.rename(root / "human")
    for key in ("frame", "after"):
        data = (root / "human" / row[key]).read_bytes()
        row[key] = f"frames/{key}_00000000.jpg"
        (folder / row[key]).write_bytes(data)
        writer.hashes[row[key][7:]] = hashlib.sha256(data).hexdigest()
    (folder / "manifest.jsonl").write_text(json.dumps(row))
    writer.count = 1
    writer._rotate()
    if extra:
        (folder / "labels.json").touch()
    request.return_value = ("success", 3, "walk")
    with patch.object(judge, "_publish", side_effect=OSError):
        assert run(root)["failed"] == 1
    assert (folder / row["after"]).exists()
    run(root)
    request.assert_called_once()
    assert (folder / row["after"]).exists() == extra
    assert (folder / "manifest.jsonl").exists()
    assert (root / "vision_feedback" / ("api_" + folder.name) / row["frame"]).exists()


def test_votes_and_cache(batch):
    root, _, request = batch
    request.side_effect = [("success", 3, "walk"), ("failure", 2, "walk")] + [("unknown", 1, "none")] * 4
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
    request.return_value = ("unknown", 1, "none")
    assert run(root)["pending"] == run(root)["pending"] == 4
    assert request.call_count == 2


def test_no_key_or_invalid_response(batch):
    root, _, request = batch
    with patch.object(judge.boss_review, "api_key", return_value=""):
        assert run(root)["pending"] == 6
    request.assert_not_called()
    request.return_value = ("success", True, "walk")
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


def test_old_unverified_evasion_produces_no_reward(batch):
    root, folder, request = batch
    path = folder / "manifest.jsonl"
    actions = [["move_left", "attack"], ["dodge"], ["move_up"], ["dodge"]]
    rows = [dict(json.loads(line), actions=keys)
            for line, keys in zip(path.read_text().splitlines(), actions)]
    path.write_text("\n".join(map(json.dumps, rows)))
    request.side_effect = [
        ("success", 3, "none"),
        ("failure", 2, "walk"),
        ("success", 3),
        ("failure", 2),
    ]
    res = run(root)
    assert res["accepted"] == 0
    assert res["unknown"] >= 2
    assert not (root / "vision_feedback").exists()


def test_cooldown_spam_produces_no_reward(batch):
    root, folder, request = batch
    path = folder / "manifest.jsonl"
    specs = [
        (1.0, ["move_up"]),
        (2.0, ["dodge"]),
        (3.0, ["move_left", "attack"]),
        (3.5, ["dodge"]),
        (4.5, ["move_right"]),
    ]
    rows = [dict(json.loads(line), t=t, actions=keys)
            for line, (t, keys) in zip(path.read_text().splitlines(), specs)]
    path.write_text("\n".join(map(json.dumps, rows)))
    request.side_effect = [
        ("success", 3, "walk"),
        ("success", 3, "roll"),
        ("success", 3, "walk"),
        ("failure", 2, "roll"),
        ("failure", 3, "walk"),
    ]
    res = run(root)
    assert res == dict(judged=5, accepted=2, unknown=3, failed=0, pending=0)
    saved = root / "vision_feedback/api_sample/manifest.jsonl"
    records = list(map(json.loads, saved.read_text().splitlines()))
    assert [r["t"] for r in records] == [1.0, 3.5]
    assert [r["actions"] for r in records] == [["move_up"], ["dodge"]]
    assert [r["reward"] for r in records] == [1, -2 / 3]
