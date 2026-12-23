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
    assert [p.name for p in training] == ["4", "3", "2"]
    assert {p.name for p in heldout} == {"1"}
    assert excluded == {"held"}


def _mock_reply():
    row = dict(hp_before=None, hp_current=None, hp_after=None,
               enemy="unknown", event="objective")
    part = dict(type="output_text", text=json.dumps(row))
    return dict(status="completed", usage=dict(input_tokens=10, output_tokens=5),
                output=[dict(status="completed", type="message", role="assistant",
                             content=[part])])


def _feedback(root, name, mtime=200):
    folder = root / "vision_feedback" / name
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.jsonl"
    manifest.write_text('{"t":0,"frame":"frames/f.jpg","actions":["dodge"],"reward":1}\n', encoding="utf8")
    os.utime(manifest, (mtime, mtime))


def test_manual_grading_skips_accepted_and_quarantined_when_fresh_exists_and_retains_heldout(tmp_path):
    root = tmp_path / "training"
    for n in range(5):
        recording(root, n)
    policy = tmp_path / "vision-policy"
    policy.mkdir()
    prior = dict(
        train_sessions=["0"],
        tuning_sessions=["1"],
        validation_sessions=["2"],
        sha256="sha_new",
    )
    (policy / "metrics.json").write_text(json.dumps(prior), encoding="utf8")
    (policy / "vision_quarantine.json").write_text(json.dumps(dict(
        version=1,
        batches=[dict(id="b1", sessions=["3"], feedback_sessions=[], rejected_baselines=["sha_old"])],
    )), encoding="utf8")
    exam = root / "vision_exam"
    exam.mkdir()
    (exam / "index.json").write_text(json.dumps(dict(
        validation_sessions=["2"], files={"frames/exam.jpg": "e" * 64})), encoding="utf8")

    d_accepted = hashlib.sha256(bytes([0, 1])).hexdigest()
    d_heldout = hashlib.sha256(bytes([2, 1])).hexdigest()
    d_quarantined = hashlib.sha256(bytes([3, 1])).hexdigest()
    d_fresh = hashlib.sha256(bytes([4, 1])).hexdigest()
    d_v2 = "f" * 64
    (root / "vision_teacher_weights.json").write_text(json.dumps({
        d_accepted: 1.2,
        d_heldout: 1.4,
        d_quarantined: 1.3,
        d_v2: 1.1,
    }), encoding="utf8")

    with patch("runpy.run_path", return_value={"prepare": lambda r: {d_v2}}), \
            patch.object(vt.demo_teacher, "api_key", return_value="mock"), \
            patch.object(vt.demo_teacher, "_crop", side_effect=lambda r, s: s[2]), \
            patch.object(vt.demo_teacher, "_request", return_value=_mock_reply()) as request:
        report = vt.grade(root, threading.Event(), lambda msg: None)

    assert report["graded"] == 1
    assert report["attempts"] == 1
    assert not report.get("failed")
    request.assert_called_once()
    saved = json.loads((root / "vision_teacher_weights.json").read_bytes())
    assert d_fresh in saved
    assert saved[d_accepted] == 1.2
    assert saved[d_quarantined] == 1.3
    assert d_heldout not in saved
    assert d_v2 not in saved


def test_manual_grading_skips_when_no_fresh_and_quarantined_rejected_on_baseline(tmp_path):
    root = tmp_path / "training"
    for n in range(3):
        recording(root, n)
    policy = tmp_path / "vision-policy"
    policy.mkdir()
    prior = dict(train_sessions=["0"], validation_sessions=["1"], sha256="sha_a")
    (policy / "metrics.json").write_text(json.dumps(prior), encoding="utf8")
    (policy / "vision_quarantine.json").write_text(json.dumps(dict(
        version=1,
        batches=[dict(id="b1", sessions=["2"], feedback_sessions=[], rejected_baselines=["sha_a"])],
    )), encoding="utf8")
    d_accepted = hashlib.sha256(bytes([0, 1])).hexdigest()
    d_heldout = hashlib.sha256(bytes([1, 1])).hexdigest()
    (root / "vision_teacher_weights.json").write_text(json.dumps({
        d_accepted: 1.2,
        d_heldout: 1.4,
    }), encoding="utf8")

    with patch("runpy.run_path", return_value={"prepare": lambda r: set()}), \
            patch.object(vt.demo_teacher, "api_key", return_value="mock"), \
            patch.object(vt.demo_teacher, "_crop", side_effect=lambda r, s: s[2]), \
            patch.object(vt.demo_teacher, "_request", return_value=_mock_reply()) as request:
        report = vt.grade(root, threading.Event(), lambda msg: None)

    assert report["attempts"] == 0
    assert report["graded"] == 0
    assert not report.get("failed")
    request.assert_not_called()
    saved = json.loads((root / "vision_teacher_weights.json").read_bytes())
    assert saved == {d_accepted: 1.2}


def test_manual_grading_deferred_retry_grades_only_first_eligible_batch_and_skips_on_fresh_feedback(tmp_path):
    root = tmp_path / "training"
    for n in range(4):
        recording(root, n)
    policy = tmp_path / "vision-policy"
    policy.mkdir()
    prior = dict(
        train_sessions=["0"],
        validation_sessions=["1"],
        feedback_train_sessions=["api_old"],
        sha256="sha_new",
    )
    (policy / "metrics.json").write_text(json.dumps(prior), encoding="utf8")
    (policy / "vision_quarantine.json").write_text(json.dumps(dict(
        version=1,
        batches=[
            dict(id="b1", sessions=["2"], feedback_sessions=[], rejected_baselines=["sha_old"]),
            dict(id="b2", sessions=["3"], feedback_sessions=[], rejected_baselines=["sha_old"]),
        ],
    )), encoding="utf8")
    _feedback(root, "api_old", mtime=200)
    _feedback(root, "api_fresh", mtime=201)

    with patch("runpy.run_path", return_value={"prepare": lambda r: set()}), \
            patch.object(vt.demo_teacher, "api_key", return_value="mock"), \
            patch.object(vt.demo_teacher, "_crop", side_effect=lambda r, s: s[2]), \
            patch.object(vt.demo_teacher, "_request", return_value=_mock_reply()) as request:
        fb_report = vt.grade(root, threading.Event(), lambda msg: None)
    assert fb_report["attempts"] == 0
    assert fb_report["graded"] == 0
    request.assert_not_called()

    (root / "vision_feedback" / "api_fresh" / "manifest.jsonl").unlink()
    with patch("runpy.run_path", return_value={"prepare": lambda r: set()}), \
            patch.object(vt.demo_teacher, "api_key", return_value="mock"), \
            patch.object(vt.demo_teacher, "_crop", side_effect=lambda r, s: s[2]), \
            patch.object(vt.demo_teacher, "_request", return_value=_mock_reply()) as request:
        retry_report = vt.grade(root, threading.Event(), lambda msg: None)
    assert retry_report["graded"] == 1
    assert retry_report["attempts"] == 1
    request.assert_called_once()
    saved = json.loads((root / "vision_teacher_weights.json").read_bytes())
    assert saved == {hashlib.sha256(bytes([2, 1])).hexdigest(): 1.5}


def test_manual_grading_corrupt_quarantine_fails_without_api_spend_and_learning_page_falls_back(tmp_path):
    import sys
    from unittest.mock import Mock
    from PySide6.QtWidgets import QApplication
    from play_runtime.learning_page import LearningPage

    root = tmp_path / "training"
    for n in range(3):
        recording(root, n)
    policy = tmp_path / "vision-policy"
    policy.mkdir()
    (policy / "candidate.pt").touch()
    prior = dict(train_sessions=["0"], validation_sessions=["1"], sha256="sha_a")
    (policy / "metrics.json").write_text(json.dumps(prior), encoding="utf8")
    (policy / "vision_quarantine.json").write_text("{corrupt", encoding="utf8")

    with patch("runpy.run_path", return_value={"prepare": lambda r: set()}), \
            patch.object(vt.demo_teacher, "api_key", return_value="mock"), \
            patch.object(vt.demo_teacher, "_crop", side_effect=lambda r, s: s[2]), \
            patch.object(vt.demo_teacher, "_request", return_value=_mock_reply()) as request:
        report = vt.grade(root, threading.Event(), lambda msg: None)
        assert report.get("failed") is True
        assert report["attempts"] == 0
        request.assert_not_called()

        app = QApplication.instance() or QApplication(["teacher-fallback", "-platform", "offscreen"])
        bridge = Mock()
        bridge.available.return_value = True
        bridge.model_ready.return_value = False
        bridge.train_vision.return_value = "학습 완료"
        with patch.dict(sys.modules, {
            "play_runtime.vision_bridge": bridge,
            "play_runtime.vision_teacher": vt,
        }):
            page = LearningPage(lambda: False, root)
            try:
                page.vision_train.click()
                if page._worker:
                    page._worker.join(2)
                app.processEvents()
            finally:
                page.shutdown()
                page.deleteLater()
        bridge.train_vision.assert_called_once()
        assert bridge.train_vision.call_args.kwargs == {}
        request.assert_not_called()


def test_cancel_and_missing_key(tmp_path):
    stop = threading.Event()
    with patch.object(vt.demo_teacher, "api_key", return_value="") as key, \
            patch.object(vt.demo_teacher, "_request") as request:
        assert vt.grade(tmp_path, stop, print)["attempts"] == 0
        stop.set()
        vt.grade(tmp_path, stop, print)
        key.assert_called_once()
        request.assert_not_called()
