import hashlib
import json
import os
import threading
from unittest.mock import patch

from play_runtime import vision_teacher as vt


def recording(root, n):
    folder = root / "sessions" / str(n)
    (folder / "frames").mkdir(parents=True)
    manifest = folder / "manifest.jsonl"
    with manifest.open("w") as stream:
        stream.write("bad row\n")
        for i, t in enumerate([0, .4, .8]):
            name = f"frames/frame_{i:08d}.jpg"
            (folder / name).write_bytes(bytes([n, i]))
            row = dict(frame=name, t=t, cursor=[.55, .5],
                       actions=["mouse_left"] if i == 1 else [])
            stream.write(json.dumps(row) + "\n")
    os.utime(manifest, (100+n, 100+n))


def test_manual_cache_and_split(tmp_path):
    for n in range(3):
        recording(tmp_path, n)
    messages = []
    row = dict(hp_before=None, hp_current=None, hp_after=None,
               enemy="unknown", event="objective")
    part = dict(type="output_text", text=json.dumps(row))
    reply = dict(status="completed", usage=dict(input_tokens=10, output_tokens=5),
                 output=[dict(status="completed", type="message", role="assistant",
                              content=[part])])
    with patch.object(vt.demo_teacher, "api_key", return_value="mock"), \
            patch.object(vt.demo_teacher, "_crop", side_effect=lambda r, s: s[2]) as crop, \
            patch.object(vt.demo_teacher, "_request", return_value=reply) as request:
        assert vt.grade(tmp_path, threading.Event(), messages.append)["graded"] == 1
        assert crop.call_args_list[1].args[1][5] == [.55, .5]
        assert vt.grade(tmp_path, threading.Event(), messages.append)["cached"] == 1
        request.assert_called_once()
    assert messages == ["API 채점 1/100"]
    saved = json.loads((tmp_path / "vision_teacher_weights.json").read_bytes())
    assert saved == {hashlib.sha256(bytes([0, 1])).hexdigest(): 1.5}


def test_all_fresh_sessions_with_frozen_exam(tmp_path):
    root = tmp_path / "training"
    for n in range(5):
        recording(root, n)
    policy = tmp_path / "vision-policy"
    policy.mkdir()
    prior = dict(train_sessions=["0"], validation_sessions=["1"])
    (policy / "metrics.json").write_text(json.dumps(prior))
    exam = root / "vision_exam"
    exam.mkdir()
    (exam / "index.json").write_text(json.dumps(dict(
        validation_sessions=["1"], files={"frames/test.jpg": "held"})))
    training, heldout, excluded = vt._split(root)
    assert [p.name for p in training] == ["4", "3", "2", "0"]
    assert {p.name for p in heldout} == {"1"}
    assert excluded == {"held"}


def test_cancel_and_missing_key(tmp_path):
    stop = threading.Event()
    with patch.object(vt.demo_teacher, "api_key", return_value="") as key, \
            patch.object(vt.demo_teacher, "_request") as request:
        assert vt.grade(tmp_path, stop, print)["attempts"] == 0
        stop.set()
        vt.grade(tmp_path, stop, print)
        key.assert_called_once()
        request.assert_not_called()
