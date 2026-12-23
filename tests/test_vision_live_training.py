import hashlib
import json
import socket
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from play_runtime import vision_bridge as bridge


def _make_report(payload):
    return dict(
        promoted=True,
        sha256=hashlib.sha256(payload).hexdigest(),
        train_sessions=["s1"],
        validation_sessions=["s2"],
        active_frames=100,
        validation_frames=120,
        attacks=30,
        dodges=10,
        mouse_frames=30,
        active_accuracy=0.9,
        baseline=0.5,
        attack_precision=0.9,
        attack_recall=0.9,
        dodge_recall=0.8,
        cursor_error=0.1,
        center_error=0.3,
    )


def _setup_model_dir(tmp_path, payload=b"old-model"):
    folder = tmp_path / "vision-policy"
    folder.mkdir(parents=True, exist_ok=True)
    report = _make_report(payload)
    (folder / "candidate.pt").write_bytes(payload)
    (folder / "metrics.json").write_text(json.dumps(report), encoding="utf8")
    return folder, report


def _write_feedback(root, name, count):
    path = root / "vision_feedback" / name / "manifest.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"frame":"frames/a.jpg","t":1,"segment":0,"actions":["dodge"],"reward":1}\n' * count, encoding="utf8")
    return path


def test_watch_training_keepalive_then_commit(monkeypatch):
    parent, child = socket.socketpair()
    try:
        commit = threading.Event()
        keepalive = threading.Event()
        exited = []
        monkeypatch.setattr(bridge.os, "_exit", exited.append)
        watcher = threading.Thread(target=bridge._watch_training, args=(child, commit, keepalive), daemon=True)
        watcher.start()
        parent.sendall(b"K")
        assert keepalive.wait(1)
        assert not commit.is_set()
        keepalive.clear()
        parent.sendall(b"K")
        assert keepalive.wait(1)
        assert not commit.is_set()
        parent.sendall(b"C")
        assert commit.wait(1)
        watcher.join(1)
        assert not watcher.is_alive()
        assert exited == []
    finally:
        parent.close()
        child.close()


def test_wait_commit_survives_with_keepalive_and_times_out_without():
    commit = threading.Event()
    keepalive = threading.Event()
    result = []

    def runner():
        result.append(bridge._wait_commit(commit, keepalive, timeout=0.06))

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    for _ in range(3):
        time.sleep(0.03)
        keepalive.set()
    assert thread.is_alive()
    commit.set()
    thread.join(1)
    assert result == [True]

    commit2 = threading.Event()
    keepalive2 = threading.Event()
    assert bridge._wait_commit(commit2, keepalive2, timeout=0.04) is False


def test_watch_training_disconnect_after_keepalive_exits(monkeypatch):
    parent, child = socket.socketpair()
    try:
        commit = threading.Event()
        keepalive = threading.Event()
        exited = []
        monkeypatch.setattr(bridge.os, "_exit", exited.append)
        watcher = threading.Thread(target=bridge._watch_training, args=(child, commit, keepalive), daemon=True)
        watcher.start()
        parent.sendall(b"K")
        assert keepalive.wait(1)
        parent.close()
        watcher.join(1)
        assert exited == [1]
        assert not commit.is_set()
    finally:
        child.close()


def test_deferred_publish_keepalive_waits_for_event_and_commits_cleanly(tmp_path, monkeypatch):
    folder, old_report = _setup_model_dir(tmp_path, b"old-model")
    root = tmp_path / "training"
    root.mkdir()
    new_bytes = b"new-model-weights"
    new_report = _make_report(new_bytes)
    sent = []

    class FakeWorker:
        def __init__(self, mode, cancel=None):
            self.cancel = cancel
            self._replies = iter([dict(progress=40, detail="train"), new_report, True])
            self.closed = False

        def receive(self, timeout):
            return next(self._replies)

        def send(self, data):
            sent.append(data)
            if data == b"C":
                (folder / "candidate.pt").write_bytes(new_bytes)
                (folder / "metrics.json").write_text(json.dumps(new_report), encoding="utf8")

        def close(self):
            self.closed = True

    monkeypatch.setattr(bridge, "_base", lambda: tmp_path)
    monkeypatch.setattr(bridge, "available", lambda: True)
    monkeypatch.setattr(bridge, "_Worker", FakeWorker)

    cancel = threading.Event()
    publish_event = threading.Event()
    waiting = threading.Event()
    outcome = []

    def run_train():
        outcome.append(
            bridge.train_vision(
                root,
                cancel,
                lambda _: None,
                publish_event=publish_event,
                on_publish_wait=waiting.set,
                keepalive_interval=0.05,
            )
        )

    thread = threading.Thread(target=run_train, daemon=True)
    thread.start()
    assert waiting.wait(2)
    time.sleep(0.14)
    assert b"K" in sent
    assert b"C" not in sent
    assert (folder / "candidate.pt").read_bytes() == b"old-model"
    assert json.loads((folder / "metrics.json").read_text(encoding="utf8")) == old_report

    publish_event.set()
    thread.join(2)
    assert not thread.is_alive()
    assert sent[-1] == b"C"
    assert (folder / "candidate.pt").read_bytes() == new_bytes
    assert bridge.model_ready(folder)
    assert outcome and "학습 완료" in outcome[0]


def test_deferred_publish_aborts_if_model_changed_externally(tmp_path, monkeypatch):
    folder, _ = _setup_model_dir(tmp_path, b"old-model")
    root = tmp_path / "training"
    root.mkdir()
    new_bytes = b"new-model-weights"
    new_report = _make_report(new_bytes)
    sent = []

    class FakeWorker:
        def __init__(self, mode, cancel=None):
            self.cancel = cancel
            self._replies = iter([new_report, True])

        def receive(self, timeout):
            return next(self._replies)

        def send(self, data):
            sent.append(data)

        def close(self):
            pass

    monkeypatch.setattr(bridge, "_base", lambda: tmp_path)
    monkeypatch.setattr(bridge, "available", lambda: True)
    monkeypatch.setattr(bridge, "_Worker", FakeWorker)

    publish_event = threading.Event()
    waiting = threading.Event()
    outcome = []

    thread = threading.Thread(
        target=lambda: outcome.append(
            bridge.train_vision(
                root,
                threading.Event(),
                lambda _: None,
                publish_event=publish_event,
                on_publish_wait=waiting.set,
                keepalive_interval=0.05,
            )
        ),
        daemon=True,
    )
    thread.start()
    assert waiting.wait(2)
    (folder / "candidate.pt").write_bytes(b"external-newer-model")
    publish_event.set()
    thread.join(2)
    assert b"C" not in sent
    assert (folder / "candidate.pt").read_bytes() == b"external-newer-model"
    assert outcome and "실패" in outcome[0]


def test_deferred_publish_preserves_regression_and_sha_safety(tmp_path, monkeypatch):
    folder, old_report = _setup_model_dir(tmp_path, b"old-model")
    root = tmp_path / "training"
    root.mkdir()
    sent = []
    waited = []

    class RegressedWorker:
        def __init__(self, mode, cancel=None):
            self.cancel = cancel

        def receive(self, timeout):
            return dict(old_report, regressed=True)

        def send(self, data):
            sent.append(data)

        def close(self):
            pass

    monkeypatch.setattr(bridge, "_base", lambda: tmp_path)
    monkeypatch.setattr(bridge, "available", lambda: True)
    monkeypatch.setattr(bridge, "_Worker", RegressedWorker)

    result = bridge.train_vision(
        root,
        threading.Event(),
        lambda _: None,
        publish_event=threading.Event(),
        on_publish_wait=lambda: waited.append(True),
        keepalive_interval=0.05,
    )
    assert "성능 하락" in result
    assert sent == []
    assert waited == []
    assert (folder / "candidate.pt").read_bytes() == b"old-model"

    bad_report = _make_report(b"expected-bytes")

    class BadShaWorker:
        def __init__(self, mode, cancel=None):
            self.cancel = cancel
            self._replies = iter([bad_report, True])

        def receive(self, timeout):
            return next(self._replies)

        def send(self, data):
            if data == b"C":
                (folder / "candidate.pt").write_bytes(b"corrupted-bytes")

        def close(self):
            pass

    monkeypatch.setattr(bridge, "_Worker", BadShaWorker)
    ev = threading.Event()
    ev.set()
    bad_result = bridge.train_vision(
        root,
        threading.Event(),
        lambda _: None,
        publish_event=ev,
        keepalive_interval=0.05,
    )
    assert "실패" in bad_result


def test_live_trainer_markers_cadence_and_threshold_16(tmp_path, monkeypatch):
    from play_runtime.vision_live_training import LiveTrainer
    from play_runtime import vision_judge

    _setup_model_dir(tmp_path, b"old-model")
    root = tmp_path / "training"
    root.mkdir()
    pending = root / "vision_pending" / "batch1"
    pending.mkdir(parents=True)
    (pending / "closed.flag").write_text("{}", encoding="utf8")

    judge_calls = []
    train_calls = []
    flag_seen = []

    def fake_judge(r, cancel, status):
        judge_calls.append(r)
        return dict(judged=0, accepted=0, unknown=0, failed=0, pending=0)

    def fake_train(r, cancel, status, **kwargs):
        flag_seen.append((r / "vision_background.flag").is_file())
        train_calls.append(kwargs)
        on_wait = kwargs.get("on_publish_wait")
        if on_wait:
            on_wait()
        pub = kwargs.get("publish_event")
        if pub:
            pub.wait(2)
        return "화면 학습 완료 · 별도 세션 검증 통과"

    monkeypatch.setattr(vision_judge, "judge_pending", fake_judge)
    monkeypatch.setattr(bridge, "available", lambda: True)
    monkeypatch.setattr(bridge, "train_vision", fake_train)

    cancel = threading.Event()
    trainer = LiveTrainer(root, cancel, interval=0.02, keepalive_interval=0.05)
    try:
        time.sleep(0.08)
        assert judge_calls == []
        assert train_calls == []

        (root / "vision_auto.enabled").touch()
        _write_feedback(root, "raw_ignore", 20)
        _write_feedback(root, "api_one", 15)
        time.sleep(0.08)
        assert judge_calls == []
        assert train_calls == []

        (root / "vision_judge.enabled").touch()
        time.sleep(0.08)
        assert len(judge_calls) >= 1
        assert train_calls == []

        _write_feedback(root, "api_two", 1)
        deadline = time.monotonic() + 2
        while not train_calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(train_calls) == 1
        assert flag_seen == [True]
    finally:
        trainer.finish()

    assert not (root / "vision_background.flag").exists()
    assert (root / "vision_attempt.json").is_file()


def test_live_trainer_isolated_errors_keep_running(tmp_path, monkeypatch):
    from play_runtime.vision_live_training import LiveTrainer
    from play_runtime import vision_judge

    _setup_model_dir(tmp_path, b"old-model")
    root = tmp_path / "training"
    root.mkdir()
    (root / "vision_auto.enabled").touch()
    (root / "vision_judge.enabled").touch()
    pending = root / "vision_pending" / "batch1"
    pending.mkdir(parents=True)
    (pending / "closed.flag").write_text("{}", encoding="utf8")
    _write_feedback(root, "api_one", 16)

    judge_attempts = []
    train_attempts = []

    def flaky_judge(r, cancel, status):
        judge_attempts.append(1)
        if len(judge_attempts) == 1:
            raise RuntimeError("judge boom")
        return dict(judged=1, accepted=0, unknown=1, failed=0, pending=0)

    def flaky_train(r, cancel, status, **kwargs):
        train_attempts.append(1)
        raise OSError("train boom")

    monkeypatch.setattr(vision_judge, "judge_pending", flaky_judge)
    monkeypatch.setattr(bridge, "available", lambda: True)
    monkeypatch.setattr(bridge, "train_vision", flaky_train)

    trainer = LiveTrainer(root, threading.Event(), interval=0.02, retry_delay=60.0)
    try:
        deadline = time.monotonic() + 2
        while len(judge_attempts) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(judge_attempts) >= 2
        assert len(train_attempts) == 1
    finally:
        trainer.finish()

    assert trainer.stats["judge_errors"] >= 1
    assert trainer.stats["train_errors"] == 1
    assert not (root / "vision_background.flag").exists()
    assert not (root / "vision_attempt.json").exists()


def test_live_trainer_defers_until_finish_and_prevents_idle_double_train(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from play_runtime.learning_page import LearningPage
    from play_runtime.vision_live_training import LiveTrainer
    from play_runtime import vision_judge

    app = QApplication.instance() or QApplication(["live", "-platform", "offscreen"])
    folder, old_report = _setup_model_dir(tmp_path, b"old-model")
    root = tmp_path / "training"
    root.mkdir()
    (root / "vision_auto.enabled").touch()
    (root / "vision_judge.enabled").touch()
    _write_feedback(root, "api_batch", 16)

    new_bytes = b"trained-during-play"
    new_report = _make_report(new_bytes)
    sent = []
    waiting = threading.Event()

    class FakeWorker:
        def __init__(self, mode, cancel=None):
            self.cancel = cancel
            self._replies = iter([new_report, True])

        def receive(self, timeout):
            return next(self._replies)

        def send(self, data):
            sent.append(data)
            if data == b"C":
                (folder / "candidate.pt").write_bytes(new_bytes)
                (folder / "metrics.json").write_text(json.dumps(new_report), encoding="utf8")

        def close(self):
            pass

    monkeypatch.setattr(bridge, "_base", lambda: tmp_path)
    monkeypatch.setattr(bridge, "available", lambda: True)
    monkeypatch.setattr(bridge, "_Worker", FakeWorker)
    monkeypatch.setattr(vision_judge, "judge_pending", Mock(return_value=dict(judged=0, accepted=0, unknown=0, failed=0, pending=0)))

    orig_train = bridge.train_vision

    def spy_train(*args, **kwargs):
        orig_on_wait = kwargs.get("on_publish_wait")

        def on_wait():
            if orig_on_wait:
                orig_on_wait()
            waiting.set()

        kwargs["on_publish_wait"] = on_wait
        return orig_train(*args, **kwargs)

    monkeypatch.setattr(bridge, "train_vision", spy_train)

    session_cancel = threading.Event()
    trainer = LiveTrainer(root, session_cancel, interval=0.02, keepalive_interval=0.05)
    assert waiting.wait(2)
    time.sleep(0.12)
    assert b"K" in sent
    assert b"C" not in sent
    assert (folder / "candidate.pt").read_bytes() == b"old-model"

    session_cancel.set()
    time.sleep(0.08)
    assert b"C" not in sent
    assert (folder / "candidate.pt").read_bytes() == b"old-model"

    trainer.finish()
    assert sent[-1] == b"C"
    assert (folder / "candidate.pt").read_bytes() == new_bytes
    assert bridge.model_ready(folder)
    assert (root / "vision_attempt.json").is_file()

    idle_bridge = Mock()
    idle_bridge.available.return_value = True
    idle_bridge.model_ready.return_value = True
    idle_bridge.train_vision.return_value = "학습 완료"
    with patch.dict(sys.modules, {"play_runtime.vision_bridge": idle_bridge}):
        page = LearningPage(Mock(return_value=False), root)
        try:
            page._auto_tick()
            if page._worker:
                page._worker.join(2)
            app.processEvents()
            idle_bridge.train_vision.assert_not_called()
        finally:
            page.shutdown()
            page.deleteLater()


def test_live_trainer_user_stop_before_completion_cancels_and_idle_auto_picks_up(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from play_runtime.learning_page import LearningPage
    from play_runtime.vision_live_training import LiveTrainer
    from play_runtime import vision_judge

    app = QApplication.instance() or QApplication(["live", "-platform", "offscreen"])
    folder, _ = _setup_model_dir(tmp_path, b"old-model")
    root = tmp_path / "training"
    root.mkdir()
    (root / "vision_auto.enabled").touch()
    (root / "vision_judge.enabled").touch()
    sample_file = _write_feedback(root, "api_batch", 16)

    started = threading.Event()
    cancelled_seen = threading.Event()

    def slow_train(r, cancel, status, **kwargs):
        started.set()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if cancel.is_set():
                cancelled_seen.set()
                return "화면 학습 중지"
            time.sleep(0.01)
        return "화면 학습 완료"

    monkeypatch.setattr(bridge, "available", lambda: True)
    monkeypatch.setattr(bridge, "train_vision", slow_train)
    monkeypatch.setattr(vision_judge, "judge_pending", Mock(return_value=dict(judged=0, accepted=0, unknown=0, failed=0, pending=0)))

    session_cancel = threading.Event()
    trainer = LiveTrainer(root, session_cancel, interval=0.02, keepalive_interval=0.05)
    assert started.wait(2)
    session_cancel.set()
    assert cancelled_seen.wait(1)
    t0 = time.monotonic()
    trainer.finish()
    assert time.monotonic() - t0 < 1.0
    assert (folder / "candidate.pt").read_bytes() == b"old-model"
    assert sample_file.is_file()
    assert len(sample_file.read_text(encoding="utf8").splitlines()) == 16
    assert not (root / "vision_attempt.json").exists()
    assert not (root / "vision_background.flag").exists()

    idle_bridge = Mock()
    idle_bridge.available.return_value = True
    idle_bridge.model_ready.return_value = True
    idle_bridge.train_vision.return_value = "화면 학습 완료"
    with patch.dict(sys.modules, {"play_runtime.vision_bridge": idle_bridge}):
        page = LearningPage(Mock(return_value=False), root)
        try:
            page._auto_tick()
            if page._worker:
                page._worker.join(2)
            app.processEvents()
            idle_bridge.train_vision.assert_called_once()
        finally:
            page.shutdown()
            page.deleteLater()


def test_live_trainer_skips_when_train_lock_busy(tmp_path, monkeypatch):
    from play_runtime.vision_live_training import LiveTrainer
    from play_runtime import vision_judge

    _setup_model_dir(tmp_path, b"old-model")
    root = tmp_path / "training"
    root.mkdir()
    (root / "vision_auto.enabled").touch()
    _write_feedback(root, "api_batch", 16)

    train_spy = Mock(return_value="이미 화면 학습 중입니다.")
    monkeypatch.setattr(bridge, "available", lambda: True)
    monkeypatch.setattr(bridge, "train_vision", train_spy)
    monkeypatch.setattr(vision_judge, "judge_pending", Mock(return_value=dict(judged=0, accepted=0, unknown=0, failed=0, pending=0)))

    assert bridge._train_lock.acquire(False)
    try:
        trainer = LiveTrainer(root, threading.Event(), interval=0.02)
        try:
            time.sleep(0.08)
            train_spy.assert_not_called()
            assert not (root / "vision_background.flag").exists()
        finally:
            trainer.finish()
    finally:
        bridge._train_lock.release()


def test_vision_session_starts_live_trainer_and_publishes_only_after_input_stopped(tmp_path, monkeypatch):
    import importlib
    from contextlib import ExitStack
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_session as session

    pkg_name = session.__package__
    pkg = sys.modules[pkg_name]
    skill_bar = importlib.import_module(".skill_bar", pkg_name)
    vision_live_training = importlib.import_module(".vision_live_training", pkg_name)

    folder, _ = _setup_model_dir(tmp_path, b"old-model")
    root = tmp_path / "training"
    root.mkdir()
    files = (folder / "candidate.pt", folder / "metrics.json")
    baseline = session.demo._flags(files)

    events = []
    config_path = tmp_path / "poe2_production_Config.ini"
    config_path.write_text(
        "[GENERAL]\nuser_input_mode=wasd\nlast_selected_KBM_input_mode=wasd\n"
        "[WASD_ACTION_KEYS]\nmove_up=87\nmove_left=65\nmove_down=83\nmove_right=68\n"
        "use_bound_skill1=1\nuse_bound_skill3=2\nuse_dodge_roll=32\n",
        encoding="utf-8",
    )

    class FakeFeedback:
        def __init__(self, r, b):
            events.append("feedback_init")

        def offer(self, *args, **kwargs):
            pass

        def close(self):
            events.append("feedback_close")

    class FakeLiveTrainer:
        def __init__(self, r, cancel):
            assert "feedback_init" in events
            events.append("live_trainer_init")
            self.root = r
            self.cancel = cancel

        def finish(self):
            assert "shutdown" in events
            assert "release" in events
            assert "feedback_close" in events
            assert session.demo._flags(files) == baseline
            events.append("live_trainer_finish")

    class FakeOverlay:
        pid = 222

        def poll(self):
            return None

    class FakeWorkerProc:
        pid = 111

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    class FakeSession:
        def __init__(self, q):
            self.cancelled = threading.Event()
            self.stop_event = threading.Event()
            self.worker = FakeWorkerProc()
            self.children = []

        def watch_escape(self):
            pass

        def start_worker(self, hwnd, pid):
            return True

        def spawn(self, cmd):
            return FakeOverlay()

        def stop(self, reason=""):
            events.append("shutdown")

        def close_children(self):
            pass

    class FakeActions:
        def step(self, *args, **kwargs):
            return False

        def release(self, call_worker):
            events.append("release")

    class FakeSource:
        def __init__(self, fg, counter):
            self.calls = 0

        def start(self):
            pass

        def read(self, timeout=0.3, after=None):
            self.calls += 1
            now = time.monotonic()
            shot = dict(ok=True, gameHwnd=10, cropFallback=False, captureStart=now, frameId=self.calls)
            frame = np.zeros((576, 960, 3), dtype=np.uint8)
            return shot, frame

        def close(self):
            events.append("source_close")

    class FakePredictor:
        def __init__(self, model_dir):
            pass

        def reset(self):
            pass

        def predict(self, frame):
            assert session.demo._flags(files) == baseline
            return dict(keys=[], cursor=[0.5, 0.5], confidence=0.95)

        def close(self):
            events.append("predictor_close")

    fake_bridge = Mock()
    fake_bridge.Predictor = FakePredictor

    overlay_hb = tmp_path / "overlay_hb.json"
    overlay_hb.touch()
    worker_file = tmp_path / "worker.json"
    bot_mock = SimpleNamespace(
        STOP_FLAG=tmp_path / "stop.flag",
        OVERLAY_STOP_FLAG=tmp_path / "ostop.flag",
        STREAM_STOP_FLAG=tmp_path / "sstop.flag",
        PAUSE_FLAG=tmp_path / "pause.flag",
        STATUS_FILE=tmp_path / "status.json",
        STREAM_STATUS_FILE=tmp_path / "stream.json",
        WORKER_FILE=worker_file,
        OVERLAY_HEARTBEAT_FILE=overlay_hb,
        call_worker=lambda action, params=None, timeout=None: dict(
            ok=True, pid=111, emergencyStopped=False, userInputSeq=0, userMouseTouchSeq=0
        ),
        write_json_safe=lambda path, data: True,
    )
    controller_mock = SimpleNamespace(
        ROOT=tmp_path,
        game_target=lambda: (10, 20),
        Session=FakeSession,
        command=lambda name: [name],
        read=lambda path: (
            dict(pid=111) if path == worker_file else
            dict(pid=222, running=True, ts=time.time()) if path == overlay_hb else
            {}
        ),
    )

    actions_mock = SimpleNamespace(
        VisionActions=FakeActions,
        _point=lambda *a, **kw: None,
        _plan=lambda *a, **kw: False,
    )
    feedback_mock = SimpleNamespace(Feedback=FakeFeedback, executed=lambda *a, **kw: [])
    legacy_safety_mock = SimpleNamespace(load_veto=lambda: None)

    monkeypatch.setitem(sys.modules, f"{pkg_name}.skill_bar", skill_bar)
    monkeypatch.setattr(pkg, "skill_bar", skill_bar, raising=False)
    monkeypatch.setattr(skill_bar, "CONFIG", config_path)
    monkeypatch.setattr(session.demo, "_guard", lambda: None)
    monkeypatch.setattr(session.demo, "_down", lambda vk: False)
    monkeypatch.setattr(session.demo, "_foreground_game", lambda: (10, 20, 30.0))
    monkeypatch.setattr(session.demo, "_target", lambda t: t)
    monkeypatch.setattr(session.demo, "_client", lambda hwnd: (0, 0, 960, 576))
    monkeypatch.setattr(session.demo, "_crop", lambda shot, img, rect: (img, rect))
    monkeypatch.setattr(session.demo, "_check_screen", lambda b, frame: None)
    monkeypatch.setattr(session.demo, "GameFrames", FakeSource)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.controller", controller_mock)
    monkeypatch.setattr(pkg, "controller", controller_mock, raising=False)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.poe2_local_reflex_bot", bot_mock)
    monkeypatch.setattr(pkg, "poe2_local_reflex_bot", bot_mock, raising=False)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.vision_actions", actions_mock)
    monkeypatch.setattr(pkg, "vision_actions", actions_mock, raising=False)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.vision_feedback", feedback_mock)
    monkeypatch.setattr(pkg, "vision_feedback", feedback_mock, raising=False)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.legacy_safety", legacy_safety_mock)
    monkeypatch.setattr(pkg, "legacy_safety", legacy_safety_mock, raising=False)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.vision_live_training", vision_live_training)
    monkeypatch.setattr(pkg, "vision_live_training", vision_live_training, raising=False)
    monkeypatch.setattr(vision_live_training, "LiveTrainer", FakeLiveTrainer)

    cancel = threading.Event()
    statuses = []

    def on_status(msg):
        statuses.append(msg)
        if len(statuses) >= 2:
            cancel.set()

    with pytest.raises(session._Stop):
        with ExitStack() as stack:
            session._play(stack, root, cancel, on_status, False, fake_bridge, files, baseline)

    assert events.index("feedback_init") < events.index("live_trainer_init")
    assert events.index("release") < events.index("shutdown") < events.index("feedback_close") < events.index("live_trainer_finish") < events.index("predictor_close")


def test_live_trainer_aborts_deferred_publish_if_model_changed_during_session(tmp_path, monkeypatch):
    from play_runtime.vision_live_training import LiveTrainer
    from play_runtime import vision_judge

    folder, _ = _setup_model_dir(tmp_path, b"old-model")
    root = tmp_path / "training"
    root.mkdir()
    (root / "vision_auto.enabled").touch()
    _write_feedback(root, "api_batch", 16)

    new_bytes = b"trained-model"
    new_report = _make_report(new_bytes)
    sent = []
    waiting = threading.Event()

    class FakeWorker:
        def __init__(self, mode, cancel=None):
            self.cancel = cancel
            self._replies = iter([new_report, True])

        def receive(self, timeout):
            return next(self._replies)

        def send(self, data):
            sent.append(data)

        def close(self):
            pass

    monkeypatch.setattr(bridge, "_base", lambda: tmp_path)
    monkeypatch.setattr(bridge, "available", lambda: True)
    monkeypatch.setattr(bridge, "_Worker", FakeWorker)
    monkeypatch.setattr(vision_judge, "judge_pending", Mock(return_value=dict(judged=0, accepted=0, unknown=0, failed=0, pending=0)))

    orig_train = bridge.train_vision

    def spy_train(*args, **kwargs):
        orig_on_wait = kwargs.get("on_publish_wait")

        def on_wait():
            if orig_on_wait:
                orig_on_wait()
            waiting.set()

        kwargs["on_publish_wait"] = on_wait
        return orig_train(*args, **kwargs)

    monkeypatch.setattr(bridge, "train_vision", spy_train)

    trainer = LiveTrainer(root, threading.Event(), interval=0.02, keepalive_interval=0.05)
    assert waiting.wait(2)
    (folder / "candidate.pt").write_bytes(b"externally-replaced")
    trainer.finish()
    assert b"C" not in sent
    assert (folder / "candidate.pt").read_bytes() == b"externally-replaced"
    assert not (root / "vision_attempt.json").exists()
