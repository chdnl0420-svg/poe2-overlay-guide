import hashlib
import json
import os
import re
import sys
import threading
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication

from play_runtime import vision_companions as companions
from play_runtime.learning_page import LearningPage


def _setup_isolated_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    base = tmp_path / "Poe2Guide"
    py = base / "detector-lab/.venv/Scripts/pythonw.exe"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_bytes(b"")
    torch_init = base / "detector-lab/.venv/Lib/site-packages/torch/__init__.py"
    torch_init.parent.mkdir(parents=True, exist_ok=True)
    torch_init.write_text("", encoding="utf-8")
    tv_init = base / "vision-policy/packages/torchvision/__init__.py"
    tv_init.parent.mkdir(parents=True, exist_ok=True)
    tv_init.write_text("", encoding="utf-8")
    training = base / "training"
    training.mkdir(parents=True, exist_ok=True)
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "vision_companions.py",
        "vision_ui_exam.py",
        "vision_nav_exam.py",
        "vision_quest_exam.py",
    ):
        (scripts_dir / name).write_text("print('{}')\n", encoding="utf-8")
    monkeypatch.setattr(companions, "_script_dir", lambda: scripts_dir)
    monkeypatch.setattr(companions.sys, "platform", "win32")
    return training, scripts_dir


def _seed_input_data(training: Path):
    ui_rec = training / "ui_recordings" / "u1"
    ui_rec.mkdir(parents=True, exist_ok=True)
    (ui_rec / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    sess = training / "sessions" / "s1"
    sess.mkdir(parents=True, exist_ok=True)
    (sess / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")


def _write_ok_report(script_name: str, task_out: Path):
    task_out.mkdir(parents=True, exist_ok=True)
    if script_name == "vision_ui_exam.py":
        (task_out / "summary.json").write_text(
            json.dumps({"tasks": {"panel_recognition": {"supported": True, "accuracy": 0.9}}}),
            encoding="utf-8",
        )
    elif script_name == "vision_nav_exam.py":
        (task_out / "evaluation.json").write_text(
            json.dumps({
                "status": "evaluated",
                "heldout": {"all_moving": {"exact_accuracy": 0.7, "within45_accuracy": 0.9}},
            }),
            encoding="utf-8",
        )
    else:
        (task_out / "report.json").write_text(
            json.dumps({
                "status": "ok",
                "heldout_text_exam": {"neural": {"destination_top1_acc": 0.85, "next_hop_acc": 0.88}},
            }),
            encoding="utf-8",
        )


def _assert_clean_stage_messages(messages: list[str], forbidden_fragments: tuple[str, ...] = ()):
    for msg in messages:
        assert "%" not in msg
        assert LearningPage._parse_vision_progress(msg) is None
        assert not re.search(r"[A-Za-z]:\\", msg)
        assert "/" not in msg
        for frag in forbidden_fragments:
            assert frag not in msg


def test_full_run_emits_exact_korean_stages_before_fingerprint_and_preserves_running(tmp_path, monkeypatch):
    training, _ = _setup_isolated_env(tmp_path, monkeypatch)
    _seed_input_data(training)

    events = []
    orig_fp = companions._recording_fingerprint

    def tracked_fp(root, task_key, script_path):
        events.append(("fp", task_key))
        return orig_fp(root, task_key, script_path)

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        events.append(("worker", script.name))
        _write_ok_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_recording_fingerprint", tracked_fp)
    monkeypatch.setattr(companions, "_run_worker", fake_worker)

    statuses = []

    def on_status(msg: str):
        statuses.append(msg)
        events.append(("status", msg))

    res = companions.run_companions(training, threading.Event(), on_status, device="cpu")
    assert all(res[k]["status"] == "ran" for k in ("ui", "navigation", "quest"))
    assert statuses == [
        "UI 보조 시험 시작",
        "보조 시험 실행 중 (UI)",
        "UI 보조 시험 완료",
        "이동 보조 시험 시작",
        "보조 시험 실행 중 (이동)",
        "이동 보조 시험 완료",
        "퀘스트 보조 시험 시작",
        "보조 시험 실행 중 (퀘스트)",
        "퀘스트 보조 시험 완료",
    ]
    assert events.index(("status", "UI 보조 시험 시작")) < events.index(("fp", "ui"))
    assert events.index(("status", "이동 보조 시험 시작")) < events.index(("fp", "navigation"))
    assert events.index(("status", "퀘스트 보조 시험 시작")) < events.index(("fp", "quest"))
    _assert_clean_stage_messages(statuses, (str(tmp_path), "vision_ui_exam.py"))


def test_cache_reuse_emits_start_before_fingerprint_then_skipped(tmp_path, monkeypatch):
    training, _ = _setup_isolated_env(tmp_path, monkeypatch)
    _seed_input_data(training)

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        _write_ok_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    companions.run_companions(training, threading.Event(), device="cpu")

    worker_spy = Mock()
    monkeypatch.setattr(companions, "_run_worker", worker_spy)
    statuses = []
    res = companions.run_companions(training, threading.Event(), statuses.append, device="cpu")

    worker_spy.assert_not_called()
    assert all(res[k]["status"] == "reused" for k in ("ui", "navigation", "quest"))
    assert statuses == [
        "UI 보조 시험 시작",
        "UI 보조 시험 건너뜀",
        "이동 보조 시험 시작",
        "이동 보조 시험 건너뜀",
        "퀘스트 보조 시험 시작",
        "퀘스트 보조 시험 건너뜀",
    ]
    _assert_clean_stage_messages(statuses)


def test_existing_report_adoption_emits_start_then_skipped(tmp_path, monkeypatch):
    training, scripts_dir = _setup_isolated_env(tmp_path, monkeypatch)
    old_ts = 1_700_000_000.0
    exp = tmp_path / "Poe2GuideExperiments" / "ui-navigation"

    guide = scripts_dir.parent / "data" / "acts_zones.json"
    guide.parent.mkdir(parents=True, exist_ok=True)
    guide.write_text('{"zones":[{"name_ko":"강둑"}]}\n', encoding="utf-8")
    os.utime(guide, (old_ts - 200, old_ts - 200))

    ui_rec_root = training / "ui_recordings"
    for name in ("u1", "u2"):
        d = ui_rec_root / name
        (d / "frames").mkdir(parents=True, exist_ok=True)
        mf = d / "manifest.jsonl"
        mf.write_text('{"t":1}\n', encoding="utf-8")
        os.utime(mf, (old_ts - 100, old_ts - 100))
        os.utime(d / "frames", (old_ts - 100, old_ts - 100))
    ui_out = exp / "ui"
    (ui_out / "frozen_exam").mkdir(parents=True, exist_ok=True)
    ui_model = ui_out / "model.pt"
    ui_model.write_bytes(b"ui-model")
    ui_sha = hashlib.sha256(b"ui-model").hexdigest()
    (ui_out / "frozen_exam" / "index.json").write_text(json.dumps({"exam_id": "ui-1"}), encoding="utf-8")
    ui_summary = ui_out / "summary.json"
    ui_summary.write_text(
        json.dumps({
            "version": 1,
            "exam_id": "ui-1",
            "source_root": str(ui_rec_root),
            "model_sha256": ui_sha,
            "splits": {"train_recordings": ["u1"], "exam_recordings": ["u2"]},
            "tasks": {"panel_recognition": {"supported": True, "accuracy": 0.9}},
        }),
        encoding="utf-8",
    )
    os.utime(ui_model, (old_ts, old_ts))
    os.utime(ui_summary, (old_ts, old_ts))

    sess_root = training / "sessions"
    for name in ("s1", "s2", "s3"):
        d = sess_root / name
        (d / "frames").mkdir(parents=True, exist_ok=True)
        mf = d / "manifest.jsonl"
        mf.write_text('{"t":1}\n', encoding="utf-8")
        os.utime(mf, (old_ts - 100, old_ts - 100))
        os.utime(d / "frames", (old_ts - 100, old_ts - 100))
    nav_out = exp / "navigation"
    (nav_out / "nav_exam").mkdir(parents=True, exist_ok=True)
    nav_model = nav_out / "model.pt"
    nav_model.write_bytes(b"nav-model")
    nav_sha = hashlib.sha256(b"nav-model").hexdigest()
    (nav_out / "nav_exam" / "index.json").write_text(json.dumps({"exam_id": "nav-1"}), encoding="utf-8")
    nav_eval = nav_out / "evaluation.json"
    nav_eval.write_text(
        json.dumps({
            "status": "evaluated",
            "exam_id": "nav-1",
            "model_sha256": nav_sha,
            "splits": {"train_sessions": ["s1"], "tuning_sessions": ["s2"], "exam_sessions": ["s3"]},
            "exclusions": {
                "excluded_v1_v2_sessions": 0,
                "non_wasd_sessions_skipped": 0,
                "removed_duplicate_sessions": 0,
            },
            "heldout": {"all_moving": {"exact_accuracy": 0.7, "within45_accuracy": 0.9}},
        }),
        encoding="utf-8",
    )
    os.utime(nav_model, (old_ts, old_ts))
    os.utime(nav_eval, (old_ts, old_ts))

    quest_out = exp / "quest"
    quest_out.mkdir(parents=True, exist_ok=True)
    quest_model = quest_out / "model.pt"
    quest_model.write_bytes(b"quest-model")
    (quest_out / "exam_manifest.json").write_text(json.dumps({"exam_id": "q-1"}), encoding="utf-8")
    quest_report = quest_out / "report.json"
    quest_report.write_text(
        json.dumps({
            "status": "ok",
            "exam_id": "q-1",
            "knowledge": {"zone_count": 10},
            "heldout_text_exam": {"neural": {"destination_top1_acc": 0.9, "next_hop_acc": 0.9}},
        }),
        encoding="utf-8",
    )
    os.utime(quest_model, (old_ts, old_ts))
    os.utime(quest_report, (old_ts, old_ts))

    worker_spy = Mock()
    monkeypatch.setattr(companions, "_run_worker", worker_spy)
    statuses = []
    res = companions.run_companions(training, threading.Event(), statuses.append, device="cpu")

    worker_spy.assert_not_called()
    assert all(res[k]["status"] == "reused" for k in ("ui", "navigation", "quest"))
    assert statuses == [
        "UI 보조 시험 시작",
        "UI 보조 시험 건너뜀",
        "이동 보조 시험 시작",
        "이동 보조 시험 건너뜀",
        "퀘스트 보조 시험 시작",
        "퀘스트 보조 시험 건너뜀",
    ]
    _assert_clean_stage_messages(statuses)


def test_missing_script_no_data_insufficient_and_missing_runtime(tmp_path, monkeypatch):
    training, scripts_dir = _setup_isolated_env(tmp_path, monkeypatch)
    (scripts_dir / "vision_ui_exam.py").unlink()

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        task_out.mkdir(parents=True, exist_ok=True)
        (task_out / "report.json").write_text(
            json.dumps({"status": "insufficient", "independent_recordings": 0}),
            encoding="utf-8",
        )
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    statuses = []
    logs = []
    res = companions.run_companions(
        training, threading.Event(), statuses.append, log=logs.append, device="cpu"
    )
    assert res["ui"]["status"] == "skipped"
    assert res["navigation"]["status"] == "insufficient"
    assert res["quest"]["status"] == "ran"
    assert statuses == [
        "UI 보조 시험 건너뜀",
        "이동 보조 시험 시작",
        "이동 보조 시험 건너뜀",
        "퀘스트 보조 시험 시작",
        "보조 시험 실행 중 (퀘스트)",
        "퀘스트 보조 시험 건너뜀",
    ]
    assert any("스크립트 없음" in msg for msg in logs)
    _assert_clean_stage_messages(statuses, (str(tmp_path), "vision_ui_exam.py"))

    training2, _ = _setup_isolated_env(tmp_path / "case2", monkeypatch)
    _seed_input_data(training2)

    def insufficient_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        return {"ok": False, "exception": "ValueError", "insufficient": True}

    monkeypatch.setattr(companions, "_run_worker", insufficient_worker)
    statuses2 = []
    res2 = companions.run_companions(training2, threading.Event(), statuses2.append, device="cpu")
    assert all(res2[k]["status"] == "insufficient" for k in ("ui", "navigation", "quest"))
    assert statuses2 == [
        "UI 보조 시험 시작",
        "보조 시험 실행 중 (UI)",
        "UI 보조 시험 건너뜀",
        "이동 보조 시험 시작",
        "보조 시험 실행 중 (이동)",
        "이동 보조 시험 건너뜀",
        "퀘스트 보조 시험 시작",
        "보조 시험 실행 중 (퀘스트)",
        "퀘스트 보조 시험 건너뜀",
    ]
    _assert_clean_stage_messages(statuses2, ("ValueError",))

    monkeypatch.setattr(companions, "available", lambda: False)
    statuses3 = []
    logs3 = []
    res3 = companions.run_companions(
        training2, threading.Event(), statuses3.append, log=logs3.append, device="cpu"
    )
    assert res3 == {}
    assert statuses3 == ["보조 시험 건너뜀"]
    assert logs3 == ["보조 시험 건너뜀 (로컬 실행 환경 없음)"]
    _assert_clean_stage_messages(statuses3, (str(tmp_path),))


def test_errors_emit_exact_stage_error_without_paths_or_raw_messages(tmp_path, monkeypatch):
    training, _ = _setup_isolated_env(tmp_path, monkeypatch)
    _seed_input_data(training)

    secret_err = f"boom at {tmp_path}\\secret\\model.pt raw_secret_token"

    def flaky_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        if script.name == "vision_ui_exam.py":
            raise RuntimeError(secret_err)
        if script.name == "vision_nav_exam.py":
            return {"ok": False, "exception": "C:\\raw\\nav_crash"}
        _write_ok_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", flaky_worker)
    statuses = []
    logs = []
    res = companions.run_companions(
        training, threading.Event(), statuses.append, log=logs.append, device="cpu"
    )
    assert res["ui"]["status"] == "error"
    assert res["navigation"]["status"] == "error"
    assert res["quest"]["status"] == "ran"
    assert statuses == [
        "UI 보조 시험 시작",
        "보조 시험 실행 중 (UI)",
        "UI 보조 시험 오류",
        "이동 보조 시험 시작",
        "보조 시험 실행 중 (이동)",
        "이동 보조 시험 오류",
        "퀘스트 보조 시험 시작",
        "보조 시험 실행 중 (퀘스트)",
        "퀘스트 보조 시험 완료",
    ]
    _assert_clean_stage_messages(
        statuses,
        (str(tmp_path), "raw_secret_token", "model.pt", "nav_crash", "boom"),
    )
    assert len(logs) == 2


def test_cancellation_paths_emit_truthful_status_and_preserve_results(tmp_path, monkeypatch):
    training, _ = _setup_isolated_env(tmp_path, monkeypatch)
    _seed_input_data(training)

    pre_cancel = threading.Event()
    pre_cancel.set()
    statuses_pre = []
    assert companions.run_companions(training, pre_cancel, statuses_pre.append, device="cpu") == {}
    assert statuses_pre == []

    fp_cancel = threading.Event()
    orig_fp = companions._recording_fingerprint

    def cancel_in_fp(root, task_key, script_path):
        fp_cancel.set()
        return orig_fp(root, task_key, script_path)

    worker_spy = Mock()
    monkeypatch.setattr(companions, "_recording_fingerprint", cancel_in_fp)
    monkeypatch.setattr(companions, "_run_worker", worker_spy)
    statuses_fp = []
    res_fp = companions.run_companions(training, fp_cancel, statuses_fp.append, device="cpu")
    worker_spy.assert_not_called()
    assert res_fp == {"ui": {"status": "cancelled"}}
    assert statuses_fp == ["UI 보조 시험 시작"]

    monkeypatch.setattr(companions, "_recording_fingerprint", orig_fp)
    mid_cancel = threading.Event()

    def cancel_in_worker(script, root, task_out, ev, *, device="cpu", timeout=180.0):
        ev.set()
        raise InterruptedError()

    monkeypatch.setattr(companions, "_run_worker", cancel_in_worker)
    statuses_mid = []
    res_mid = companions.run_companions(training, mid_cancel, statuses_mid.append, device="cpu")
    assert res_mid == {"ui": {"status": "cancelled"}}
    assert statuses_mid == ["UI 보조 시험 시작", "보조 시험 실행 중 (UI)"]

    between_cancel = threading.Event()

    def cancel_after_ui(script, root, task_out, ev, *, device="cpu", timeout=180.0):
        _write_ok_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", cancel_after_ui)
    statuses_between = []

    def status_and_cancel(msg: str):
        statuses_between.append(msg)
        if msg == "UI 보조 시험 완료":
            between_cancel.set()

    res_between = companions.run_companions(
        training, between_cancel, status_and_cancel, device="cpu"
    )
    assert list(res_between.keys()) == ["ui"]
    assert res_between["ui"]["status"] == "ran"
    assert statuses_between == [
        "UI 보조 시험 시작",
        "보조 시험 실행 중 (UI)",
        "UI 보조 시험 완료",
    ]


def test_non_default_temp_root_skips_silently_without_status(tmp_path, monkeypatch):
    _setup_isolated_env(tmp_path, monkeypatch)
    other_root = tmp_path / "isolated_other" / "training"
    other_root.mkdir(parents=True)
    statuses = []
    res = companions.run_companions(other_root, threading.Event(), statuses.append)
    assert res == {}
    assert statuses == []


def test_missing_report_and_fingerprint_error_emit_stage_error_cleanly(tmp_path, monkeypatch):
    training, _ = _setup_isolated_env(tmp_path, monkeypatch)
    _seed_input_data(training)

    orig_fp = companions._recording_fingerprint

    def failing_fp(root, task_key, script_path):
        if task_key == "ui":
            raise RuntimeError(f"fp crash {tmp_path}\\private\\file.jsonl")
        return orig_fp(root, task_key, script_path)

    def worker_missing_nav_report(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        if script.name == "vision_nav_exam.py":
            task_out.mkdir(parents=True, exist_ok=True)
            return {"ok": True}
        _write_ok_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_recording_fingerprint", failing_fp)
    monkeypatch.setattr(companions, "_run_worker", worker_missing_nav_report)

    statuses = []
    res = companions.run_companions(training, threading.Event(), statuses.append, device="cpu")
    assert res["ui"]["status"] == "error"
    assert res["navigation"]["status"] == "error"
    assert res["quest"]["status"] == "ran"
    assert statuses == [
        "UI 보조 시험 시작",
        "UI 보조 시험 오류",
        "이동 보조 시험 시작",
        "보조 시험 실행 중 (이동)",
        "이동 보조 시험 오류",
        "퀘스트 보조 시험 시작",
        "보조 시험 실행 중 (퀘스트)",
        "퀘스트 보조 시험 완료",
    ]
    _assert_clean_stage_messages(
        statuses,
        (str(tmp_path), "private", "file.jsonl", "report missing", "fp crash"),
    )


def test_cancel_during_adoption_does_not_write_state_or_emit_skipped(tmp_path, monkeypatch):
    training, _ = _setup_isolated_env(tmp_path, monkeypatch)
    _seed_input_data(training)

    cancel = threading.Event()

    def cancel_in_adopt(root, input_root, task, task_out, script_path):
        cancel.set()
        return "a" * 64

    monkeypatch.setattr(companions, "_can_adopt_existing_report", cancel_in_adopt)
    statuses = []
    res = companions.run_companions(training, cancel, statuses.append, device="cpu")
    assert res == {"ui": {"status": "cancelled"}}
    assert statuses == ["UI 보조 시험 시작"]
    assert not (
        tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "ui" / "companion_state.json"
    ).exists()


def test_learning_page_manual_training_displays_stage_text_without_faux_percent(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(["companions-stage", "-platform", "offscreen"])
    training, _ = _setup_isolated_env(tmp_path, monkeypatch)
    _seed_input_data(training)

    model_dir = training.parent / "vision-policy"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "candidate.pt").touch()

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        _write_ok_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)

    api = Mock()
    api.bridge.available.return_value = True
    api.bridge.model_ready.return_value = False
    api.bridge.train_vision.return_value = "화면 학습 완료 · 별도 세션 검증 통과"
    api.teacher.grade.return_value = {"graded": 1, "attempts": 1}
    api.session.run.return_value = "종료"

    with patch.dict(
        sys.modules,
        {
            "play_runtime.vision_bridge": api.bridge,
            "play_runtime.vision_teacher": api.teacher,
            "play_runtime.vision_judge": api.judge,
            "play_runtime.vision_session": api.session,
        },
    ):
        page = LearningPage(lambda: False, training)
        observed_progress = []
        observed_run_ids = []
        observed_snapshots = []

        def capture_progress(msg: str, run_id=None):
            observed_progress.append(msg)
            if run_id is not None:
                observed_run_ids.append(run_id)
            status = page.learning_status()
            observed_snapshots.append((
                msg,
                status["progress"]["percent"],
                page._vision_progress_percent.text(),
                page.vision_progress_detail.text(),
                (page.vision_progress.minimum(), page.vision_progress.maximum()),
                page.vision_progress.isVisibleTo(page),
            ))

        page.progress.connect(capture_progress)
        page._run_progress.connect(lambda run_id, msg: capture_progress(msg, run_id))
        try:
            page.resize(800, 600)
            page.show()
            app.processEvents()
            page.vision_train.click()
            if page._worker:
                page._worker.join(5)
            app.processEvents()
            assert page._job is None
            assert observed_run_ids
            assert len(set(observed_run_ids)) == 1
            assert observed_run_ids[0] >= 1
            expected_prep = [
                "학습 자료 확인 0/1건",
                "학습 자료 확인 1/1건",
                "API 채점 준비 중",
                "모델 학습 준비 중",
                "보조 시험 준비 중",
            ]
            expected_companions = [
                "UI 보조 시험 시작",
                "보조 시험 실행 중 (UI)",
                "UI 보조 시험 완료",
                "이동 보조 시험 시작",
                "보조 시험 실행 중 (이동)",
                "이동 보조 시험 완료",
                "퀘스트 보조 시험 시작",
                "보조 시험 실행 중 (퀘스트)",
                "퀘스트 보조 시험 완료",
            ]
            assert observed_progress == expected_prep + expected_companions
            for msg, reported_percent, badge_text, detail_text, bar_range, visible in observed_snapshots:
                assert "%" not in msg
                assert LearningPage._parse_vision_progress(msg) is None
                assert reported_percent is None
                assert "%" not in badge_text
                assert detail_text == msg
                assert visible
                if msg in expected_companions or msg in ("API 채점 준비 중", "모델 학습 준비 중", "보조 시험 준비 중"):
                    assert bar_range == (0, 0)
            assert "%" not in page._vision_progress_percent.text()
            assert page._vision_progress_percent.text() == "완료"
            assert page.vision_progress.isVisibleTo(page)
            assert "화면 학습 완료" in page.vision_status.text()
        finally:
            page.shutdown()
            page.close()
            page.deleteLater()
            app.processEvents()
