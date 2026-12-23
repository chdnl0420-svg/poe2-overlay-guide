import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton

import build_release
from play_runtime import vision_companions as companions
from play_runtime.learning_page import LearningPage


def _setup_fake_env(tmp_path: Path, monkeypatch):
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


def test_output_root_uses_localappdata_for_default_and_isolates_temp_root(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    default_training = tmp_path / "Poe2Guide" / "training"
    default_training.mkdir(parents=True)
    assert companions.is_default_training_root(default_training)
    assert companions.output_root(default_training) == (
        tmp_path / "Poe2GuideExperiments" / "ui-navigation"
    )

    temp_root = tmp_path / "custom_temp" / "training"
    temp_root.mkdir(parents=True)
    assert not companions.is_default_training_root(temp_root)
    isolated = companions.output_root(temp_root)
    assert isolated == temp_root / "vision_companions"
    assert isolated != tmp_path / "Poe2GuideExperiments" / "ui-navigation"


def test_run_companions_skips_non_default_temp_root_without_spawning(tmp_path, monkeypatch):
    _setup_fake_env(tmp_path, monkeypatch)
    temp_root = tmp_path / "other" / "training"
    temp_root.mkdir(parents=True)
    runner = Mock()
    monkeypatch.setattr(companions, "_run_worker", runner)
    result = companions.run_companions(temp_root, threading.Event())
    assert result == {}
    runner.assert_not_called()


def test_launch_uses_pythonw_no_console_and_respects_elevation(tmp_path, monkeypatch):
    _setup_fake_env(tmp_path, monkeypatch)
    desktop = Mock()
    popen = Mock()
    monkeypatch.setattr(companions, "_desktop_execute", desktop)
    monkeypatch.setattr(companions.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(companions.subprocess, "Popen", popen)

    exe = str(tmp_path / "Poe2Guide/detector-lab/.venv/Scripts/pythonw.exe")
    monkeypatch.setattr(companions, "_elevated", lambda: False)
    proc = companions._launch(["runner.py", "1234"], {"LOCALAPPDATA": str(tmp_path)})
    assert proc is popen.return_value
    assert popen.call_args.args[0] == [exe, "-I", "-B", "-X", "utf8", "runner.py", "1234"]
    assert popen.call_args.kwargs["creationflags"] == 0x08004000
    assert popen.call_args.kwargs["stdin"] == companions.subprocess.DEVNULL
    assert popen.call_args.kwargs["stdout"] == companions.subprocess.DEVNULL
    assert popen.call_args.kwargs["stderr"] == companions.subprocess.DEVNULL
    desktop.assert_not_called()

    popen.reset_mock()
    monkeypatch.setattr(companions, "_elevated", lambda: True)
    proc = companions._launch(["runner.py", "1234"], {"LOCALAPPDATA": str(tmp_path)})
    assert proc is None
    desktop.assert_called_once_with(exe, "-I -B -X utf8 runner.py 1234", str(tmp_path / "Poe2Guide"))
    popen.assert_not_called()


def test_environment_enforces_offline_and_bounded_cpu_threads(tmp_path, monkeypatch):
    monkeypatch.setenv("SystemRoot", "C:\\Windows")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("POE2_COMPANION_DEVICE", raising=False)
    monkeypatch.setattr(companions.os, "cpu_count", lambda: 16)
    env = companions._environment(tmp_path / "Poe2Guide" / "vision-policy")
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["MKL_NUM_THREADS"] == "4"
    assert env["OPENBLAS_NUM_THREADS"] == "4"
    assert env["NUMEXPR_NUM_THREADS"] == "4"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["TORCH_HOME"] == str(tmp_path / "Poe2Guide" / "vision-policy" / "torch")

    monkeypatch.setattr(companions.os, "cpu_count", lambda: 4)
    assert companions._cpu_thread_limit() == 2
    monkeypatch.setattr(companions.os, "cpu_count", lambda: 2)
    assert companions._cpu_thread_limit() == 1

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("POE2_COMPANION_DEVICE", "cpu")
    env_override = companions._environment(tmp_path / "Poe2Guide" / "vision-policy")
    assert env_override["CUDA_VISIBLE_DEVICES"] == ""
    assert env_override["POE2_COMPANION_DEVICE"] == "cpu"


def test_run_companions_reuses_unchanged_and_reruns_on_change(tmp_path, monkeypatch):
    training, scripts_dir = _setup_fake_env(tmp_path, monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("POE2_COMPANION_DEVICE", raising=False)
    sess = training / "sessions" / "s1"
    sess.mkdir(parents=True)
    (sess / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    ui_rec = training / "ui_recordings" / "u1"
    ui_rec.mkdir(parents=True)
    (ui_rec / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")

    calls = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls.append((script.name, root, task_out, device, timeout))
        task_out.mkdir(parents=True, exist_ok=True)
        if script.name == "vision_ui_exam.py":
            (task_out / "summary.json").write_text(
                json.dumps({"tasks": {"panel_recognition": {"supported": True, "accuracy": 0.85, "heldout_samples": 12}}}),
                encoding="utf-8",
            )
        else:
            (task_out / "report.json").write_text(
                json.dumps({"status": "insufficient", "independent_recordings": 1}),
                encoding="utf-8",
            )
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)

    first = companions.run_companions(training, threading.Event())
    assert [c[0] for c in calls] == [
        "vision_ui_exam.py",
        "vision_nav_exam.py",
        "vision_quest_exam.py",
    ]
    assert calls[0][1] == training / "ui_recordings"
    assert calls[1][1] == training
    assert calls[2][1] == training
    assert [c[3] for c in calls] == ["cpu", "auto", "cpu"]
    assert all(0 < c[4] <= 300.0 for c in calls)
    assert [c[2].name for c in calls] == ["ui", "navigation", "quest"]
    assert all(c[2].parent == tmp_path / "Poe2GuideExperiments" / "ui-navigation" for c in calls)
    assert all(first[k]["status"] == "ran" for k in ("ui", "navigation", "quest"))

    calls.clear()
    second = companions.run_companions(training, threading.Event())
    assert calls == []
    assert all(second[k]["status"] == "reused" for k in ("ui", "navigation", "quest"))

    (ui_rec / "manifest.jsonl").write_text('{"t":1}\n{"t":2}\n', encoding="utf-8")
    third = companions.run_companions(training, threading.Event())
    assert [c[0] for c in calls] == ["vision_ui_exam.py"]
    assert third["ui"]["status"] == "ran"
    assert third["navigation"]["status"] == "reused"
    assert third["quest"]["status"] == "reused"

    calls.clear()
    (sess / "manifest.jsonl").write_text('{"t":1}\n{"t":2}\n', encoding="utf-8")
    fourth = companions.run_companions(training, threading.Event())
    assert [c[0] for c in calls] == ["vision_nav_exam.py"]
    assert fourth["ui"]["status"] == "reused"
    assert fourth["navigation"]["status"] == "ran"
    assert fourth["quest"]["status"] == "reused"

    calls.clear()
    (scripts_dir / "vision_quest_exam.py").write_text("print('updated')\n", encoding="utf-8")
    fifth = companions.run_companions(training, threading.Event())
    assert [c[0] for c in calls] == ["vision_quest_exam.py"]
    assert fifth["ui"]["status"] == "reused"
    assert fifth["navigation"]["status"] == "reused"
    assert fifth["quest"]["status"] == "ran"


def test_run_companions_cancels_promptly_and_isolates_errors(tmp_path, monkeypatch):
    training, _ = _setup_fake_env(tmp_path, monkeypatch)
    sess = training / "sessions" / "s1"
    sess.mkdir(parents=True)
    (sess / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    ui_rec = training / "ui_recordings" / "u1"
    ui_rec.mkdir(parents=True)
    (ui_rec / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")

    cancel = threading.Event()
    cancel.set()
    worker = Mock()
    monkeypatch.setattr(companions, "_run_worker", worker)
    cancelled = companions.run_companions(training, cancel)
    assert cancelled == {}
    worker.assert_not_called()

    cancel2 = threading.Event()
    seen = []

    def cancel_midway(script, root, task_out, ev, *, device="cpu", timeout=900):
        seen.append(script.name)
        ev.set()
        raise InterruptedError()

    monkeypatch.setattr(companions, "_run_worker", cancel_midway)
    res2 = companions.run_companions(training, cancel2)
    assert seen == ["vision_ui_exam.py"]
    assert res2["ui"]["status"] == "cancelled"
    assert "navigation" not in res2

    logs = []
    ran = []

    def fail_first_only(script, root, task_out, ev, *, device="cpu", timeout=900):
        ran.append(script.name)
        if script.name == "vision_ui_exam.py":
            raise RuntimeError("ui crash")
        task_out.mkdir(parents=True, exist_ok=True)
        (task_out / "report.json").write_text(
            json.dumps({"status": "insufficient"}),
            encoding="utf-8",
        )
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fail_first_only)
    res3 = companions.run_companions(training, threading.Event(), log=logs.append)
    assert ran == ["vision_ui_exam.py", "vision_nav_exam.py", "vision_quest_exam.py"]
    assert res3["ui"]["status"] == "error"
    assert res3["navigation"]["status"] == "ran"
    assert res3["quest"]["status"] == "ran"
    assert any("UI" in msg for msg in logs)


def test_format_companion_lines_distinct_insufficient_and_never_implies_success(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    training = tmp_path / "Poe2Guide" / "training"
    training.mkdir(parents=True)
    exp = tmp_path / "Poe2GuideExperiments" / "ui-navigation"

    (exp / "ui").mkdir(parents=True)
    (exp / "ui" / "summary.json").write_text(
        json.dumps({
            "tasks": {
                "panel_recognition": {"supported": True, "accuracy": 0.912, "heldout_samples": 40},
                "click_prediction": {"supported": True, "any_click_f1": 0.74, "heldout_samples": 40},
            },
            "unsupported_tasks": {
                "actual_sale_success": {"supported": False, "is_actual_sale_success": False},
            },
        }),
        encoding="utf-8",
    )

    (exp / "navigation").mkdir(parents=True)
    (exp / "navigation" / "report.json").write_text(
        json.dumps({
            "status": "insufficient",
            "independent_recordings": 1,
            "required": {"independent_recordings": 3, "train": 12, "holdout": 5},
        }),
        encoding="utf-8",
    )

    (exp / "quest").mkdir(parents=True)
    (exp / "quest" / "report.json").write_text(
        json.dumps({
            "status": "ok",
            "heldout_text_exam": {
                "source": "synthetic_guide_and_ocr_text_heldout",
                "neural": {
                    "destination_top1_acc": 0.88,
                    "abstain_f1": 0.82,
                    "next_hop_acc": 0.85,
                },
            },
            "real_recordings": {"labeled_eval_available": False},
        }),
        encoding="utf-8",
    )

    lines = companions.format_companion_lines(training)
    assert len(lines) == 3
    ui_line, nav_line, quest_line = lines
    assert ui_line.startswith("UI 시험")
    assert "91.2%" in ui_line
    assert "판매 성공" not in ui_line

    assert nav_line.startswith("이동 시험")
    assert "표본 부족" in nav_line
    assert "완료" not in nav_line
    assert "통과" not in nav_line

    assert quest_line.startswith("퀘스트 시험")
    assert "합성" in quest_line
    assert "88.0%" in quest_line
    assert "실제 표본 없음" in quest_line or "실제 라벨 없음" in quest_line

    (exp / "navigation" / "report.json").unlink()
    (exp / "navigation" / "evaluation.json").write_text(
        json.dumps({
            "status": "evaluated",
            "heldout": {
                "all_moving": {
                    "exact_accuracy": 0.625,
                    "within45_accuracy": 0.875,
                },
            },
            "task_success": {"offline_imitation_only": True},
        }),
        encoding="utf-8",
    )
    lines_eval = companions.format_companion_lines(training)
    assert "이동 시험: 방향 62.5%, 45도 87.5% (오프라인 모방)" in lines_eval


def test_insufficient_worker_outcome_persists_state_and_skips_unchanged_rerun(tmp_path, monkeypatch):
    training, _ = _setup_fake_env(tmp_path, monkeypatch)
    sess = training / "sessions" / "s1"
    sess.mkdir(parents=True)
    (sess / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    ui_rec = training / "ui_recordings" / "u1"
    ui_rec.mkdir(parents=True)
    (ui_rec / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    calls = []

    def worker_insufficient(script, root, task_out, cancel, *, device="cpu", timeout=900):
        calls.append(script.name)
        return {"ok": False, "exception": "ValueError", "insufficient": True}

    monkeypatch.setattr(companions, "_run_worker", worker_insufficient)
    first = companions.run_companions(training, threading.Event())
    assert all(first[k]["status"] == "insufficient" for k in ("ui", "navigation", "quest"))
    assert len(calls) == 3

    lines = companions.format_companion_lines(training)
    assert lines == ["UI 시험: 표본 부족", "이동 시험: 표본 부족", "퀘스트 시험: 표본 부족"]

    calls.clear()
    second = companions.run_companions(training, threading.Event())
    assert calls == []
    assert all(second[k]["status"] == "reused" for k in ("ui", "navigation", "quest"))


def test_child_main_enforces_offline_packages_and_module_execution(tmp_path, monkeypatch):
    import runpy
    import socket as sock_mod
    import struct
    import urllib.request

    training, _ = _setup_fake_env(tmp_path, monkeypatch)
    pkg_dir = tmp_path / "play_runtime"
    pkg_dir.mkdir(parents=True)
    script = pkg_dir / "vision_nav_exam.py"
    script.write_text("", encoding="utf-8")
    out_dir = tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "navigation"

    sent = []

    class FakeSock:
        def sendall(self, data):
            sent.append(data)

        def recv(self, n):
            return b"A" if len(sent) == 1 else b""

        def settimeout(self, t):
            pass

    monkeypatch.chdir(tmp_path / "Poe2Guide")
    monkeypatch.setattr(companions, "_elevated", lambda: False)
    monkeypatch.setattr(companions.sys, "flags", type("F", (), {"isolated": True})(), raising=False)
    monkeypatch.setattr(companions.socket, "create_connection", lambda addr, timeout: FakeSock())
    monkeypatch.setattr(companions.threading, "Thread", lambda *a, **kw: Mock(start=Mock()))
    monkeypatch.setattr(companions.c.windll.kernel32, "SetDllDirectoryW", lambda arg: 1)

    orig_connect = sock_mod.socket.connect
    orig_connect_ex = sock_mod.socket.connect_ex
    orig_create = sock_mod.create_connection
    orig_urlopen = urllib.request.urlopen
    orig_argv = list(sys.argv)
    orig_path = list(sys.path)
    orig_env = dict(companions.os.environ)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr

    observed = {}

    def fake_run_module(mod_name, run_name=None, alter_sys=False):
        observed["mod_name"] = mod_name
        observed["run_name"] = run_name
        observed["alter_sys"] = alter_sys
        observed["argv"] = list(sys.argv)
        observed["packages_in_path"] = str(tmp_path / "Poe2Guide" / "vision-policy" / "packages") in sys.path
        observed["repo_in_path"] = str(tmp_path) in sys.path
        print("pythonw safe print")
        with pytest.raises(RuntimeError, match="Offline only"):
            urllib.request.urlopen("https://example.com")
        with pytest.raises(RuntimeError, match="Offline only"):
            sock_mod.create_connection(("1.1.1.1", 80))

    try:
        sys.stdout = None
        sys.stderr = None
        sys.argv = [
            "vision_companions.py",
            "5555",
            "aa" * 32,
            str(script),
            str(training),
            str(out_dir),
            "cpu",
        ]
        monkeypatch.setattr(runpy, "run_module", fake_run_module)
        companions._child_main()
    finally:
        sock_mod.socket.connect = orig_connect
        sock_mod.socket.connect_ex = orig_connect_ex
        sock_mod.create_connection = orig_create
        urllib.request.urlopen = orig_urlopen
        sys.argv = orig_argv
        sys.path[:] = orig_path
        companions.os.environ.clear()
        companions.os.environ.update(orig_env)
        sys.stdout, sys.stderr = orig_stdout, orig_stderr

    assert observed["mod_name"] == "play_runtime.vision_nav_exam"
    assert observed["run_name"] == "__main__"
    assert observed["alter_sys"] is True
    assert observed["packages_in_path"] is True
    assert observed["repo_in_path"] is False
    assert observed["argv"] == [
        str(script.resolve()),
        "--root",
        str(training),
        "--out",
        str(out_dir),
        "--device",
        "cpu",
    ]
    raw_msg = sent[-1]
    size, = struct.unpack("!I", raw_msg[:4])
    assert json.loads(raw_msg[4:4 + size]) == {"ok": True}


def test_fingerprint_uses_script_content_hash_not_mtime(tmp_path, monkeypatch):
    import os

    training, scripts_dir = _setup_fake_env(tmp_path, monkeypatch)
    ui_rec = training / "ui_recordings" / "u1"
    ui_rec.mkdir(parents=True)
    (ui_rec / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    script = scripts_dir / "vision_ui_exam.py"
    fp1 = companions._recording_fingerprint(training, "ui", script)

    st = script.stat()
    os.utime(script, ns=(st.st_atime_ns + 5_000_000_000, st.st_mtime_ns + 5_000_000_000))
    fp2 = companions._recording_fingerprint(training, "ui", script)
    assert fp1 == fp2

    script.write_text("print('changed')\n", encoding="utf-8")
    fp3 = companions._recording_fingerprint(training, "ui", script)
    assert fp3 != fp1


def test_ui_input_root_prefers_ui_recordings_even_with_stray_training_manifest(tmp_path, monkeypatch):
    training, _ = _setup_fake_env(tmp_path, monkeypatch)
    stray = training / "legacy_auto"
    stray.mkdir(parents=True)
    (stray / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    ui_rec = training / "ui_recordings" / "u1"
    ui_rec.mkdir(parents=True)
    (ui_rec / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")

    seen_ui_root = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        if script.name == "vision_ui_exam.py":
            seen_ui_root.append(root)
        task_out.mkdir(parents=True, exist_ok=True)
        (task_out / "report.json").write_text(json.dumps({"status": "insufficient"}), encoding="utf-8")
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    companions.run_companions(training, threading.Event(), device="cpu")
    assert seen_ui_root == [training / "ui_recordings"]


def test_quest_fingerprint_ignores_unlabeled_gameplay_and_tracks_static_guide(tmp_path, monkeypatch):
    training, scripts_dir = _setup_fake_env(tmp_path, monkeypatch)
    guide = scripts_dir.parent / "data" / "acts_zones.json"
    guide.parent.mkdir(parents=True, exist_ok=True)
    guide.write_text('{"zones":[{"name_ko":"강둑"}]}\n', encoding="utf-8")
    matcher = scripts_dir / "poe2_quest_goal_matcher.py"
    matcher.write_text("_NAMES = {}\n", encoding="utf-8")

    quest_script = scripts_dir / "vision_quest_exam.py"
    fp_initial = companions._recording_fingerprint(training, "quest", quest_script)

    sess = training / "sessions" / "s1"
    sess.mkdir(parents=True)
    (sess / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    ui_rec = training / "ui_recordings" / "u1"
    ui_rec.mkdir(parents=True)
    (ui_rec / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    flight = training / "flight_recorder" / "c1"
    flight.mkdir(parents=True)
    (flight / "frames.jsonl").write_text('{"t":1}\n', encoding="utf-8")

    fp_after_unlabeled = companions._recording_fingerprint(training, "quest", quest_script)
    assert fp_after_unlabeled == fp_initial

    guide.write_text('{"zones":[{"name_ko":"강둑"},{"name_ko":"클리어펠"}]}\n', encoding="utf-8")
    fp_after_guide = companions._recording_fingerprint(training, "quest", quest_script)
    assert fp_after_guide != fp_initial


def _seed_valid_existing_artifacts(tmp_path: Path, training: Path, scripts_dir: Path, *, old_ts: float = 1_700_000_000.0):
    import hashlib
    import os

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
    ui_model.write_bytes(b"ui-model-bytes")
    ui_sha = hashlib.sha256(b"ui-model-bytes").hexdigest()
    (ui_out / "frozen_exam" / "index.json").write_text(
        json.dumps({"exam_id": "ui-exam-1"}),
        encoding="utf-8",
    )
    ui_summary = ui_out / "summary.json"
    ui_summary.write_text(
        json.dumps({
            "version": 1,
            "exam_id": "ui-exam-1",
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
    nav_model.write_bytes(b"nav-model-bytes")
    nav_sha = hashlib.sha256(b"nav-model-bytes").hexdigest()
    (nav_out / "nav_exam" / "index.json").write_text(
        json.dumps({"exam_id": "nav-exam-1"}),
        encoding="utf-8",
    )
    nav_eval = nav_out / "evaluation.json"
    nav_eval.write_text(
        json.dumps({
            "status": "evaluated",
            "exam_id": "nav-exam-1",
            "model_sha256": nav_sha,
            "splits": {
                "train_sessions": ["s1"],
                "tuning_sessions": ["s2"],
                "exam_sessions": ["s3"],
            },
            "exclusions": {
                "excluded_v1_v2_sessions": 0,
                "non_wasd_sessions_skipped": 0,
                "removed_duplicate_sessions": 0,
            },
            "heldout": {"all_moving": {"exact_accuracy": 0.65, "within45_accuracy": 0.9}},
        }),
        encoding="utf-8",
    )
    os.utime(nav_model, (old_ts, old_ts))
    os.utime(nav_eval, (old_ts, old_ts))

    quest_out = exp / "quest"
    quest_out.mkdir(parents=True, exist_ok=True)
    quest_model = quest_out / "model.pt"
    quest_model.write_bytes(b"quest-model-bytes")
    (quest_out / "exam_manifest.json").write_text(
        json.dumps({"exam_id": "quest-exam-1"}),
        encoding="utf-8",
    )
    quest_report = quest_out / "report.json"
    quest_report.write_text(
        json.dumps({
            "status": "ok",
            "exam_id": "quest-exam-1",
            "knowledge": {"zone_count": 42},
            "heldout_text_exam": {
                "neural": {"destination_top1_acc": 0.89, "next_hop_acc": 0.89},
            },
        }),
        encoding="utf-8",
    )
    os.utime(quest_model, (old_ts, old_ts))
    os.utime(quest_report, (old_ts, old_ts))
    return exp


def test_post_install_adopts_valid_existing_reports_without_retraining(tmp_path, monkeypatch):
    training, scripts_dir = _setup_fake_env(tmp_path, monkeypatch)
    exp = _seed_valid_existing_artifacts(tmp_path, training, scripts_dir)

    runner = Mock()
    monkeypatch.setattr(companions, "_run_worker", runner)
    res = companions.run_companions(training, threading.Event())
    runner.assert_not_called()
    assert all(res[k]["status"] == "reused" for k in ("ui", "navigation", "quest"))
    assert all((exp / sub / "companion_state.json").is_file() for sub in ("ui", "navigation", "quest"))

    for sub in ("ui", "navigation", "quest"):
        (exp / sub / "companion_state.json").write_text(
            json.dumps({"fingerprint": "legacy-mtime-fp", "ok": True, "insufficient": False}),
            encoding="utf-8",
        )
    res_upgrade = companions.run_companions(training, threading.Event())
    runner.assert_not_called()
    assert all(res_upgrade[k]["status"] == "reused" for k in ("ui", "navigation", "quest"))

    (exp / "ui" / "model.pt").write_bytes(b"corrupted-after-adopt")
    rerun_calls = []

    def rerun_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        rerun_calls.append(script.name)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", rerun_worker)
    res_tampered = companions.run_companions(training, threading.Event(), device="cpu")
    assert rerun_calls == ["vision_ui_exam.py"]
    assert res_tampered["ui"]["status"] == "ran"
    assert res_tampered["navigation"]["status"] == "reused"
    assert res_tampered["quest"]["status"] == "reused"


def test_post_install_rejects_stale_tampered_or_changed_reports(tmp_path, monkeypatch):
    import os

    training, scripts_dir = _setup_fake_env(tmp_path, monkeypatch)
    exp = _seed_valid_existing_artifacts(tmp_path, training, scripts_dir, old_ts=1_700_000_000.0)

    (exp / "ui" / "model.pt").write_bytes(b"tampered-ui-model")
    new_sess = training / "sessions" / "s4"
    (new_sess / "frames").mkdir(parents=True, exist_ok=True)
    mf = new_sess / "manifest.jsonl"
    mf.write_text('{"t":2}\n', encoding="utf-8")
    os.utime(mf, (1_700_000_500.0, 1_700_000_500.0))
    (exp / "quest" / "exam_manifest.json").write_text(
        json.dumps({"exam_id": "mismatched-quest-id"}),
        encoding="utf-8",
    )

    calls = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls.append(script.name)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    res = companions.run_companions(training, threading.Event(), device="cpu")
    assert calls == ["vision_ui_exam.py", "vision_nav_exam.py", "vision_quest_exam.py"]
    assert all(res[k]["status"] == "ran" for k in ("ui", "navigation", "quest"))

    exp2 = _seed_valid_existing_artifacts(tmp_path, training, scripts_dir, old_ts=1_700_000_000.0)
    for sub in ("ui", "navigation", "quest"):
        (exp2 / sub / "companion_state.json").unlink(missing_ok=True)
    os.utime(training / "ui_recordings" / "u1" / "manifest.jsonl", (1_700_000_500.0, 1_700_000_500.0))
    assert companions._can_adopt_existing_report(
        training,
        training / "ui_recordings",
        companions.COMPANION_TASKS[0],
        exp2 / "ui",
        scripts_dir / "vision_ui_exam.py",
    ) is None


def test_zero_data_skips_worker_for_ui_and_navigation_without_spawning(tmp_path, monkeypatch):
    training, _ = _setup_fake_env(tmp_path, monkeypatch)
    empty_ui = training / "ui_recordings" / "empty_u"
    empty_ui.mkdir(parents=True)
    (empty_ui / "manifest.jsonl").write_text("", encoding="utf-8")

    calls = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls.append(script.name)
        task_out.mkdir(parents=True, exist_ok=True)
        (task_out / "report.json").write_text(
            json.dumps({
                "status": "ok",
                "exam_id": "q1",
                "heldout_text_exam": {"neural": {"destination_top1_acc": 0.9, "next_hop_acc": 0.9}},
            }),
            encoding="utf-8",
        )
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    res = companions.run_companions(training, threading.Event(), device="cpu")
    assert calls == ["vision_quest_exam.py"]
    assert res["ui"]["status"] == "insufficient"
    assert res["navigation"]["status"] == "insufficient"
    assert res["quest"]["status"] == "ran"
    lines = companions.format_companion_lines(training)
    assert lines[0] == "UI 시험: 표본 부족"
    assert lines[1] == "이동 시험: 표본 부족"
    assert lines[2].startswith("퀘스트 시험:")


def test_device_policy_auto_only_for_navigation_and_respects_explicit_cpu_or_env(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("POE2_COMPANION_DEVICE", raising=False)
    assert companions._task_device("ui", "auto") == "cpu"
    assert companions._task_device("navigation", "auto") == "auto"
    assert companions._task_device("quest", "auto") == "cpu"

    assert companions._task_device("navigation", "cpu") == "cpu"
    monkeypatch.setenv("POE2_COMPANION_DEVICE", "cpu")
    assert companions._task_device("navigation", "auto") == "cpu"
    monkeypatch.delenv("POE2_COMPANION_DEVICE", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert companions._task_device("navigation", "auto") == "cpu"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert companions._task_device("navigation", "auto") == "cpu"


def test_worker_conservative_cuda_auto_detect_and_guards(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("POE2_COMPANION_DEVICE", raising=False)
    released = []

    class FakeCuda:
        def __init__(self, avail=True, free_gb=4.0, total_gb=8.0):
            self._avail = avail
            self._free = int(free_gb * 1024**3)
            self._total = int(total_gb * 1024**3)

        def is_available(self):
            return self._avail

        def mem_get_info(self, idx=0):
            return (self._free, self._total)

    class FakeTorch:
        def __init__(self, cuda):
            self.cuda = cuda

    monkeypatch.setattr(companions, "_is_game_running", lambda: False)
    monkeypatch.setattr(companions, "_query_gpu_idle", lambda: True)
    monkeypatch.setattr(companions, "_acquire_gpu_mutex", lambda: "MUTEX_HANDLE")
    monkeypatch.setattr(companions, "_release_gpu_mutex", lambda h: released.append(h))

    dev, handle = companions._select_worker_device("auto", "vision_nav_exam", FakeTorch(FakeCuda(True, 4.0, 8.0)))
    assert dev == "cuda"
    assert handle == "MUTEX_HANDLE"

    assert companions._select_worker_device("auto", "vision_ui_exam", FakeTorch(FakeCuda(True, 4.0, 8.0))) == ("cpu", None)
    assert companions._select_worker_device("auto", "vision_quest_exam", FakeTorch(FakeCuda(True, 4.0, 8.0))) == ("cpu", None)
    assert companions._select_worker_device("cpu", "vision_nav_exam", FakeTorch(FakeCuda(True, 4.0, 8.0))) == ("cpu", None)

    monkeypatch.setattr(companions, "_is_game_running", lambda: True)
    assert companions._select_worker_device("auto", "vision_nav_exam", FakeTorch(FakeCuda(True, 4.0, 8.0))) == ("cpu", None)

    monkeypatch.setattr(companions, "_is_game_running", lambda: False)
    monkeypatch.setattr(companions, "_query_gpu_idle", lambda: False)
    assert companions._select_worker_device("auto", "vision_nav_exam", FakeTorch(FakeCuda(True, 4.0, 8.0))) == ("cpu", None)

    monkeypatch.setattr(companions, "_query_gpu_idle", lambda: True)
    monkeypatch.setattr(companions, "_acquire_gpu_mutex", lambda: None)
    assert companions._select_worker_device("auto", "vision_nav_exam", FakeTorch(FakeCuda(True, 4.0, 8.0))) == ("cpu", None)

    monkeypatch.setattr(companions, "_acquire_gpu_mutex", lambda: "MUTEX_LOW")
    released.clear()
    assert companions._select_worker_device("auto", "vision_nav_exam", FakeTorch(FakeCuda(True, 1.0, 8.0))) == ("cpu", None)
    assert released == ["MUTEX_LOW"]

    released.clear()
    assert companions._select_worker_device("auto", "vision_nav_exam", FakeTorch(FakeCuda(True, 2.5, 10.0))) == ("cpu", None)
    assert released == ["MUTEX_LOW"]

    class OutOfMemoryError(RuntimeError):
        pass

    assert companions._is_cuda_failure(OutOfMemoryError("alloc failed")) is True
    assert companions._is_cuda_failure(RuntimeError("CUDNN_STATUS_INTERNAL_ERROR")) is True
    assert companions._is_cuda_failure(ValueError("Need at least 2 recordings")) is False


def test_child_main_cuda_failure_falls_back_to_cpu_and_releases_gpu_lock(tmp_path, monkeypatch):
    import runpy
    import socket as sock_mod
    import struct
    import urllib.request

    training, _ = _setup_fake_env(tmp_path, monkeypatch)
    pkg_dir = tmp_path / "play_runtime"
    pkg_dir.mkdir(parents=True)
    script = pkg_dir / "vision_nav_exam.py"
    script.write_text("", encoding="utf-8")
    out_dir = tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "navigation"

    sent = []

    class FakeSock:
        def sendall(self, data):
            sent.append(data)

        def recv(self, n):
            return b"A" if len(sent) == 1 else b""

        def settimeout(self, t):
            pass

    monkeypatch.chdir(tmp_path / "Poe2Guide")
    monkeypatch.setattr(companions, "_elevated", lambda: False)
    monkeypatch.setattr(companions.sys, "flags", type("F", (), {"isolated": True})(), raising=False)
    monkeypatch.setattr(companions.socket, "create_connection", lambda addr, timeout: FakeSock())
    monkeypatch.setattr(companions.threading, "Thread", lambda *a, **kw: Mock(start=Mock()))
    monkeypatch.setattr(companions.c.windll.kernel32, "SetDllDirectoryW", lambda arg: 1)
    monkeypatch.setattr(companions.os, "cpu_count", lambda: 8)

    released = []
    empty_called = []
    threads_set = []

    fake_cuda = type(
        "FakeCuda",
        (),
        {
            "is_available": staticmethod(lambda: True),
            "mem_get_info": staticmethod(lambda idx=0: (4 * 1024**3, 8 * 1024**3)),
            "empty_cache": staticmethod(lambda: empty_called.append(True)),
        },
    )()
    fake_torch = type(
        "FakeTorch",
        (),
        {
            "cuda": fake_cuda,
            "set_num_threads": staticmethod(lambda n: threads_set.append(n)),
            "set_num_interop_threads": staticmethod(lambda n: None),
        },
    )()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(companions, "_select_worker_device", lambda req, stem, t: ("cuda", "LOCK_1"))
    monkeypatch.setattr(companions, "_release_gpu_mutex", lambda h: released.append(h))

    orig_connect = sock_mod.socket.connect
    orig_connect_ex = sock_mod.socket.connect_ex
    orig_create = sock_mod.create_connection
    orig_urlopen = urllib.request.urlopen
    orig_argv = list(sys.argv)
    orig_path = list(sys.path)
    orig_env = dict(companions.os.environ)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr

    seen_devices = []

    def fake_run_module(mod_name, run_name=None, alter_sys=False):
        dev = sys.argv[sys.argv.index("--device") + 1]
        seen_devices.append(dev)
        if dev == "cuda":
            raise RuntimeError("cuDNN error: CUDNN_STATUS_ALLOC_FAILED")

    try:
        sys.argv = [
            "vision_companions.py",
            "5555",
            "aa" * 32,
            str(script),
            str(training),
            str(out_dir),
            "auto",
        ]
        monkeypatch.setattr(runpy, "run_module", fake_run_module)
        companions._child_main()
    finally:
        sock_mod.socket.connect = orig_connect
        sock_mod.socket.connect_ex = orig_connect_ex
        sock_mod.create_connection = orig_create
        urllib.request.urlopen = orig_urlopen
        sys.argv = orig_argv
        sys.path[:] = orig_path
        companions.os.environ.clear()
        companions.os.environ.update(orig_env)
        sys.stdout, sys.stderr = orig_stdout, orig_stderr

    assert seen_devices == ["cuda", "cpu"]
    assert threads_set == [4]
    assert empty_called == [True]
    assert released == ["LOCK_1"]
    raw_msg = sent[-1]
    size, = struct.unpack("!I", raw_msg[:4])
    payload = json.loads(raw_msg[4:4 + size])
    assert payload["ok"] is True
    assert payload["device"] == "cpu"
    assert payload["fallback"] is True


def test_concurrent_run_companions_serializes_workers(tmp_path, monkeypatch):
    import time

    training, _ = _setup_fake_env(tmp_path, monkeypatch)
    sess = training / "sessions" / "s1"
    sess.mkdir(parents=True)
    (sess / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")

    active = 0
    max_active = 0
    guard = threading.Lock()

    def slow_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with guard:
            active -= 1
        task_out.mkdir(parents=True, exist_ok=True)
        (task_out / "report.json").write_text(json.dumps({"status": "insufficient"}), encoding="utf-8")
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", slow_worker)
    t1 = threading.Thread(target=companions.run_companions, args=(training, threading.Event()))
    t2 = threading.Thread(target=companions.run_companions, args=(training, threading.Event()))
    t1.start()
    t2.start()
    t1.join(5)
    t2.join(5)
    assert max_active == 1


def test_build_release_bundles_companion_scripts_and_version_minimum():
    with patch.object(build_release, "_run") as run:
        build_release.build_overlay_exe(dry_run=True)

    cmd = run.call_args.args[0]
    sep = ";" if sys.platform == "win32" else ":"
    pairs = list(zip(cmd, cmd[1:]))
    for name in (
        "__init__.py",
        "panels.py",
        "poe2_quest_goal_matcher.py",
        "vision_companions.py",
        "vision_ui_exam.py",
        "vision_nav_exam.py",
        "vision_quest_exam.py",
    ):
        target = build_release.ROOT / "play_runtime" / name
        assert target.is_file()
        expected = f"{target}{sep}play_runtime"
        assert ("--add-data", expected) in pairs
    assert (build_release.ROOT / "quest_tracker_ocr.py").is_file()
    assert ("--add-data", f"{build_release.ROOT / 'quest_tracker_ocr.py'}{sep}.") in pairs
    assert (build_release.ROOT / "data" / "acts_zones.json").is_file()
    assert ("--add-data", f"{build_release.ROOT / 'data' / 'acts_zones.json'}{sep}data") in pairs
    for task in getattr(companions, "ALL_COMPANION_TASKS", companions.COMPANION_TASKS):
        script_path = build_release.ROOT / "play_runtime" / task["script"]
        assert script_path.is_file()
        assert ("--add-data", f"{script_path}{sep}play_runtime") in pairs
        mod_name = f"play_runtime.{script_path.stem}"
        if script_path.stem == "vision_town_exam":
            assert ("--exclude-module", mod_name) not in pairs
            assert ("--hidden-import", mod_name) in pairs
        else:
            assert ("--exclude-module", mod_name) in pairs
            assert ("--hidden-import", mod_name) not in pairs

    version_data = json.loads((build_release.ROOT / "version.json").read_text(encoding="utf-8"))
    version_parts = tuple(int(part) for part in str(version_data["version"]).split("."))
    assert len(version_parts) == 3
    assert version_parts >= (1, 1, 216)
    assert isinstance(version_data.get("release_notes"), str)
    assert version_data["release_notes"].strip()


class LearningPageCompanionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["companions", "-platform", "offscreen"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        env = patch.dict("os.environ", {"LOCALAPPDATA": str(self.base)})
        env.start()
        self.addCleanup(env.stop)

        self.root = self.base / "Poe2Guide" / "training"
        model = self.root.parent / "vision-policy"
        model.mkdir(parents=True, exist_ok=True)
        (model / "candidate.pt").touch()

        self.api = Mock()
        self.api.bridge.available.return_value = True
        self.api.bridge.model_ready.return_value = False
        self.api.bridge.train_vision.return_value = "화면 학습 완료 · 별도 세션 검증 통과"
        self.api.teacher.grade.return_value = {"graded": 1, "attempts": 1}
        self.api.session.run.return_value = "종료"

        self.run_comp = Mock(return_value={})
        modules = patch.dict(sys.modules, {
            "play_runtime.vision_bridge": self.api.bridge,
            "play_runtime.vision_teacher": self.api.teacher,
            "play_runtime.vision_judge": self.api.judge,
            "play_runtime.vision_session": self.api.session,
        })
        modules.start()
        self.addCleanup(modules.stop)

        p_run = patch.object(companions, "run_companions", self.run_comp)
        p_run.start()
        self.addCleanup(p_run.stop)

        self.page = LearningPage(lambda: False, self.root)
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.shutdown)
        self.page.resize(800, 600)
        self.page.show()
        self.addCleanup(self.page.close)
        self.app.processEvents()

    def finish(self):
        if self.page._worker:
            self.page._worker.join(2)
        self.app.processEvents()
        self.assertIsNone(self.page._job)

    def test_no_extra_button_and_only_manual_training_runs_companions(self):
        p = self.page
        visible_buttons = [b.text() for b in p.findChildren(QPushButton) if b.isVisibleTo(p)]
        self.assertEqual(visible_buttons, ["녹화", "녹화 중지", "AI 학습", "AI 플레이"])
        visible_checkboxes = [c for c in p.findChildren(QCheckBox) if c.isVisibleTo(p)]
        self.assertEqual(visible_checkboxes, [])

        sess = self.root / "sessions" / "s1" / "manifest.jsonl"
        sess.parent.mkdir(parents=True)
        sess.write_text("{}\n", encoding="utf-8")
        p._auto_tick()
        self.finish()
        self.api.bridge.train_vision.assert_called_once()
        self.run_comp.assert_not_called()

        p.vision_train.click()
        self.finish()
        self.run_comp.assert_called_once()
        self.assertEqual(self.run_comp.call_args.args[0], self.root)

    def test_companion_error_logs_and_preserves_normal_training_result(self):
        p = self.page
        self.run_comp.side_effect = RuntimeError("companion boom")
        p.vision_train.click()
        self.finish()
        self.assertIn("화면 학습 완료", p.vision_status.text())
        log_text = (self.root / "vision_auto.log").read_text(encoding="utf-8")
        self.assertIn("보조 시험", log_text)

    def test_visible_summary_displays_companions_alongside_old_exams(self):
        p = self.page
        fixed = self.root / "vision_exam" / "results.jsonl"
        fixed.parent.mkdir(parents=True, exist_ok=True)
        fixed.write_text(
            json.dumps(dict(
                time=1, exam_id="abcdefgh1234", score=82.0, previous_score=80.0,
                action=82, attack=82, dodge=82, aim=82, frames=50,
                regressed=False, outcome="성능 향상",
            )) + "\n",
            encoding="utf-8",
        )
        exp = self.base / "Poe2GuideExperiments" / "ui-navigation"
        (exp / "navigation").mkdir(parents=True, exist_ok=True)
        (exp / "navigation" / "report.json").write_text(
            json.dumps({"status": "insufficient", "independent_recordings": 1}),
            encoding="utf-8",
        )
        p._refresh_exam()
        p._sync_vision()
        self.app.processEvents()
        self.assertTrue(p.exam_summary.isVisibleTo(p))
        text = p.exam_summary.text()
        self.assertIn("고정 시험 80.00 → 82.00/100 (+2.00)", text)
        self.assertIn("이동 시험", text)
        self.assertIn("표본 부족", text)


if __name__ == "__main__":
    unittest.main()
