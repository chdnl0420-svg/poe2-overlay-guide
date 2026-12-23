import ast
import hashlib
import json
import os
import re
import sys
import threading
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import QBuffer, QIODevice
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton

from play_runtime import vision_companions as companions
from play_runtime.learning_page import LearningPage


def _encode_real_jpeg(seed: int = 1) -> bytes:
    img = QImage(96, 64, QImage.Format_RGB888)
    img.fill(QColor(40 + (seed * 19) % 180, 60 + (seed * 31) % 160, 80 + (seed * 47) % 150))
    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    assert img.save(buf, "JPG", 85)
    raw = bytes(buf.data())
    buf.close()
    assert raw.startswith(b"\xff\xd8\xff")
    assert len(raw) > 100
    return raw


def _hex32(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()[:32]


def _write_valid_recording(
    parent: Path,
    name: str,
    *,
    rows: list[dict] | None = None,
    seed: int = 1,
) -> Path:
    folder = parent / name
    frames = folder / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    specs = rows or [{"t": 1.0, "actions": ["move_up"], "cursor": [0.5, 0.5]}]
    lines = []
    for idx, spec in enumerate(specs, start=1):
        row = dict(spec)
        rel = row.get("frame") or f"frames/{idx:08d}.jpg"
        row["frame"] = rel
        (folder / rel).write_bytes(_encode_real_jpeg(seed + idx))
        lines.append(json.dumps(row, ensure_ascii=False))
    (folder / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def _setup_companion_env(
    tmp_path: Path,
    monkeypatch,
    *,
    include_town: bool = True,
    include_activity: bool = True,
):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("POE2_COMPANION_DEVICE", raising=False)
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
    names = [
        "vision_companions.py",
        "vision_ui_exam.py",
        "vision_nav_exam.py",
        "vision_quest_exam.py",
    ]
    if include_town:
        names.append("vision_town_exam.py")
    if include_activity:
        names.append("vision_activity_exam.py")
    for name in names:
        (scripts_dir / name).write_text("print('{}')\n", encoding="utf-8")
    monkeypatch.setattr(companions, "_script_dir", lambda: scripts_dir)
    monkeypatch.setattr(companions.sys, "platform", "win32")
    return training, scripts_dir


def _write_fake_report(
    script_name: str,
    task_out: Path,
    *,
    town_status: str = "ready",
    activity_status: str = "evaluated",
):
    task_out.mkdir(parents=True, exist_ok=True)
    if script_name == "vision_ui_exam.py":
        model = task_out / "model.pt"
        model.write_bytes(b"ui-model")
        (task_out / "summary.json").write_text(
            json.dumps({
                "exam_id": "ui-1",
                "model_sha256": hashlib.sha256(b"ui-model").hexdigest(),
                "tasks": {"panel_recognition": {"supported": True, "accuracy": 0.9}},
            }),
            encoding="utf-8",
        )
    elif script_name == "vision_nav_exam.py":
        model = task_out / "model.pt"
        model.write_bytes(b"nav-model")
        (task_out / "evaluation.json").write_text(
            json.dumps({
                "status": "evaluated",
                "exam_id": "nav-1",
                "model_sha256": hashlib.sha256(b"nav-model").hexdigest(),
                "heldout": {"all_moving": {"exact_accuracy": 0.72, "within45_accuracy": 0.9}},
            }),
            encoding="utf-8",
        )
    elif script_name == "vision_quest_exam.py":
        model = task_out / "model.pt"
        model.write_bytes(b"quest-model")
        (task_out / "report.json").write_text(
            json.dumps({
                "status": "ok",
                "exam_id": "quest-1",
                "heldout_text_exam": {"neural": {"destination_top1_acc": 0.88, "next_hop_acc": 0.86}},
            }),
            encoding="utf-8",
        )
    elif script_name == "vision_town_exam.py":
        inf = task_out / "inference.json"
        inf_bytes = json.dumps({"version": 1, "status": town_status, "allow_actions": town_status == "ready"}).encode("utf-8")
        inf.write_bytes(inf_bytes)
        sha = hashlib.sha256(inf_bytes).hexdigest()
        if town_status == "ready":
            payload = {
                "version": 1,
                "status": "ready",
                "reason": None,
                "allow_actions": True,
                "exam_id": "a" * 64,
                "model_sha256": sha,
                "train_sessions": 3,
                "exam_sessions": 1,
                "train_transitions": 3,
                "exam_transitions": 2,
                "metrics_by_kind": {
                    "town_move": {"approved": True, "action_accuracy": 0.92, "sequence_accuracy": 0.9},
                    "waypoint_open": {"approved": True, "action_accuracy": 0.95, "click_coord_accuracy": 0.94},
                    "waypoint_select": {"approved": True, "action_accuracy": 0.93, "click_coord_accuracy": 0.91},
                },
            }
        else:
            payload = {
                "version": 1,
                "status": "waiting",
                "reason": "insufficient_proven_sessions",
                "allow_actions": False,
                "exam_id": None,
                "model_sha256": sha,
                "train_sessions": 0,
                "exam_sessions": 0,
                "train_transitions": 0,
                "exam_transitions": 0,
                "metrics_by_kind": {},
            }
        (task_out / "evaluation.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    elif script_name == "vision_activity_exam.py":
        if activity_status == "insufficient_data":
            (task_out / "evaluation.json").write_text(
                json.dumps({
                    "version": 1,
                    "status": "insufficient_data",
                    "ready": False,
                    "train_frames": 0,
                    "exam_frames": 0,
                }),
                encoding="utf-8",
            )
            return
        model = task_out / "model.pt"
        model.write_bytes(b"activity-model")
        sha = hashlib.sha256(b"activity-model").hexdigest()
        (task_out / "evaluation.json").write_text(
            json.dumps({
                "version": 1,
                "status": activity_status,
                "ready": True,
                "offline_only": True,
                "combat_policy_isolated": True,
                "exam_id": "c" * 64,
                "model_sha256": sha,
                "train_frames": 40,
                "exam_frames": 12,
                "heldout": {
                    "composite_score": 0.85,
                    "context_accuracy": 0.86,
                    "context_macro_f1": 0.82,
                    "action_micro_f1": 0.79,
                },
                "task_success": {
                    "offline_imitation_only": True,
                    "actual_game_task_success": {"proven": False, "rate": None},
                },
            }),
            encoding="utf-8",
        )


def _assert_clean_stage_messages(messages: list[str], forbidden: tuple[str, ...] = ()):
    for msg in messages:
        assert "%" not in msg
        assert LearningPage._parse_vision_progress(msg) is None
        assert not re.search(r"[A-Za-z]:\\", msg)
        assert "/" not in msg
        for frag in forbidden:
            assert frag not in msg


def test_real_exam_modules_expose_verified_cli_and_run_contracts():
    repo_root = Path(__file__).resolve().parent.parent
    for mod_name in ("vision_town_exam.py", "vision_activity_exam.py"):
        mod_path = repo_root / "play_runtime" / mod_name
        assert mod_path.is_file(), f"Expected module {mod_name} to exist"
        source = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        fn_defs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        assert "run" in fn_defs
        assert "main" in fn_defs
        run_args = [arg.arg for arg in fn_defs["run"].args.args[:3]]
        assert run_args == ["root", "out", "device"]
        assert "--root" in source
        assert "--out" in source
        assert "--device" in source
        assert "evaluation.json" in source
    town_src = (repo_root / "play_runtime" / "vision_town_exam.py").read_text(encoding="utf-8")
    act_src = (repo_root / "play_runtime" / "vision_activity_exam.py").read_text(encoding="utf-8")
    assert "inference.json" in town_src
    assert "model.pt" in act_src


def test_legacy_absent_new_data_preserves_ui_nav_quest_call_counts(tmp_path, monkeypatch):
    training, _ = _setup_companion_env(tmp_path, monkeypatch, include_town=True, include_activity=True)
    sess = training / "sessions" / "s1"
    sess.mkdir(parents=True)
    (sess / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    ui_rec = training / "ui_recordings" / "u1"
    ui_rec.mkdir(parents=True)
    (ui_rec / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")

    calls = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls.append((script.name, root, task_out, device))
        _write_fake_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    statuses = []
    res = companions.run_companions(training, threading.Event(), statuses.append, device="auto")

    assert [c[0] for c in calls] == [
        "vision_ui_exam.py",
        "vision_nav_exam.py",
        "vision_quest_exam.py",
    ]
    assert res["ui"]["status"] == "ran"
    assert res["navigation"]["status"] == "ran"
    assert res["quest"]["status"] == "ran"
    assert res["town"]["status"] == "insufficient"
    assert res["activity"]["status"] == "insufficient"
    assert "마을 보조 시험 시작" in statuses
    assert "마을 보조 시험 건너뜀" in statuses
    assert "활동 보조 시험 시작" in statuses
    assert "활동 보조 시험 건너뜀" in statuses
    _assert_clean_stage_messages(statuses, (str(tmp_path),))


def test_missing_optional_scripts_keeps_exact_legacy_statuses_and_lines(tmp_path, monkeypatch):
    training, _ = _setup_companion_env(tmp_path, monkeypatch, include_town=False, include_activity=False)
    sess = training / "sessions" / "s1"
    sess.mkdir(parents=True)
    (sess / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    ui_rec = training / "ui_recordings" / "u1"
    ui_rec.mkdir(parents=True)
    (ui_rec / "manifest.jsonl").write_text('{"t":1}\n', encoding="utf-8")

    calls = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls.append(script.name)
        _write_fake_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    statuses = []
    res = companions.run_companions(training, threading.Event(), statuses.append, device="cpu")
    assert calls == ["vision_ui_exam.py", "vision_nav_exam.py", "vision_quest_exam.py"]
    assert set(res.keys()) == {"ui", "navigation", "quest"}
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


def test_activity_consumes_legacy_sessions_and_ui_recordings_with_valid_jpeg(tmp_path, monkeypatch):
    training, _ = _setup_companion_env(tmp_path, monkeypatch, include_town=True, include_activity=True)
    _write_valid_recording(training / "sessions", "s_valid", seed=10)

    calls = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls.append((script.name, root, task_out, device))
        _write_fake_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    res = companions.run_companions(training, threading.Event(), device="auto")

    assert [c[0] for c in calls] == [
        "vision_nav_exam.py",
        "vision_quest_exam.py",
        "vision_activity_exam.py",
    ]
    act_call = [c for c in calls if c[0] == "vision_activity_exam.py"][0]
    assert act_call[1] == training
    assert act_call[2] == tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "activity"
    assert act_call[3] == "cpu"
    assert res["activity"]["status"] == "ran"
    assert res["town"]["status"] == "insufficient"

    training2, _ = _setup_companion_env(tmp_path / "case_ui", monkeypatch, include_town=True, include_activity=True)
    _write_valid_recording(training2 / "ui_recordings", "u_valid", seed=20)
    calls2 = []

    def fake_worker2(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls2.append((script.name, root, task_out, device))
        _write_fake_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker2)
    res2 = companions.run_companions(training2, threading.Event(), device="auto")
    assert [c[0] for c in calls2] == [
        "vision_ui_exam.py",
        "vision_quest_exam.py",
        "vision_activity_exam.py",
    ]
    assert res2["activity"]["status"] == "ran"
    assert res2["town"]["status"] == "insufficient"


def test_malformed_stub_or_traversal_jpeg_does_not_trigger_activity_or_town(tmp_path, monkeypatch):
    training, _ = _setup_companion_env(tmp_path, monkeypatch, include_town=True, include_activity=True)

    bad_sess = training / "sessions" / "bad_jpg"
    (bad_sess / "frames").mkdir(parents=True)
    (bad_sess / "frames" / "00000001.jpg").write_bytes(b"not-a-real-jpeg")
    (bad_sess / "manifest.jsonl").write_text(
        json.dumps({"t": 1.0, "frame": "frames/00000001.jpg"}) + "\n",
        encoding="utf-8",
    )

    stub_sess = training / "sessions" / "stub_4byte_jpg"
    (stub_sess / "frames").mkdir(parents=True)
    (stub_sess / "frames" / "00000001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (stub_sess / "manifest.jsonl").write_text(
        json.dumps({"t": 1.0, "frame": "frames/00000001.jpg"}) + "\n",
        encoding="utf-8",
    )

    outside_jpg = training / "outside.jpg"
    outside_jpg.write_bytes(_encode_real_jpeg(33))
    trav_town = training / "town_recordings" / _hex32("trav")
    trav_town.mkdir(parents=True)
    (trav_town / "manifest.jsonl").write_text(
        json.dumps({"t": 1.0, "frame": "../../outside.jpg"}) + "\n",
        encoding="utf-8",
    )

    calls = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls.append(script.name)
        _write_fake_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    res = companions.run_companions(training, threading.Event(), device="cpu")
    assert "vision_town_exam.py" not in calls
    assert "vision_activity_exam.py" not in calls
    assert res["town"]["status"] == "insufficient"
    assert res["activity"]["status"] == "insufficient"


def test_town_and_activity_run_once_per_changed_source_and_verify_artifacts(tmp_path, monkeypatch):
    training, scripts_dir = _setup_companion_env(tmp_path, monkeypatch, include_town=True, include_activity=True)
    _write_valid_recording(training / "sessions", "s1", seed=1)
    _write_valid_recording(training / "ui_recordings", "u1", seed=2)
    _write_valid_recording(training / "activity_recordings", _hex32("a1"), seed=3)
    _write_valid_recording(training / "town_recordings", _hex32("t1"), seed=4)

    calls = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls.append((script.name, root, task_out, device))
        _write_fake_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    statuses = []
    first = companions.run_companions(training, threading.Event(), statuses.append, device="auto")

    assert [c[0] for c in calls] == [
        "vision_ui_exam.py",
        "vision_nav_exam.py",
        "vision_quest_exam.py",
        "vision_town_exam.py",
        "vision_activity_exam.py",
    ]
    exp = tmp_path / "Poe2GuideExperiments" / "ui-navigation"
    assert [c[2] for c in calls] == [
        exp / "ui",
        exp / "navigation",
        exp / "quest",
        exp / "town",
        exp / "activity",
    ]
    assert [c[3] for c in calls] == ["cpu", "auto", "cpu", "cpu", "cpu"]
    assert all(first[k]["status"] == "ran" for k in ("ui", "navigation", "quest", "town", "activity"))
    assert (exp / "town" / "inference.json").is_file()
    assert (exp / "activity" / "model.pt").is_file()
    assert statuses[-6:] == [
        "마을 보조 시험 시작",
        "보조 시험 실행 중 (마을)",
        "마을 보조 시험 완료",
        "활동 보조 시험 시작",
        "활동 보조 시험 실행 중 (자료 분석 및 학습 대기)",
        "활동 보조 시험 완료",
    ]
    _assert_clean_stage_messages(statuses, (str(tmp_path),))

    calls.clear()
    statuses.clear()
    second = companions.run_companions(training, threading.Event(), statuses.append, device="auto")
    assert calls == []
    assert all(second[k]["status"] == "reused" for k in ("ui", "navigation", "quest", "town", "activity"))
    assert statuses[-4:] == [
        "마을 보조 시험 시작",
        "마을 보조 시험 건너뜀",
        "활동 보조 시험 시작",
        "활동 보조 시험 건너뜀",
    ]

    calls.clear()
    _write_valid_recording(training / "activity_recordings", _hex32("a2"), seed=5)
    third = companions.run_companions(training, threading.Event(), device="cpu")
    assert [c[0] for c in calls] == ["vision_activity_exam.py"]
    assert third["activity"]["status"] == "ran"
    assert third["town"]["status"] == "reused"
    assert third["ui"]["status"] == "reused"

    calls.clear()
    _write_valid_recording(training / "town_recordings", _hex32("t2"), seed=6)
    fourth = companions.run_companions(training, threading.Event(), device="cpu")
    assert [c[0] for c in calls] == ["vision_town_exam.py", "vision_activity_exam.py"]
    assert fourth["town"]["status"] == "ran"
    assert fourth["activity"]["status"] == "ran"
    assert fourth["ui"]["status"] == "reused"
    assert fourth["navigation"]["status"] == "reused"

    calls.clear()
    _write_valid_recording(training / "sessions", "s2", seed=7)
    fifth = companions.run_companions(training, threading.Event(), device="cpu")
    assert [c[0] for c in calls] == ["vision_nav_exam.py", "vision_activity_exam.py"]
    assert fifth["navigation"]["status"] == "ran"
    assert fifth["activity"]["status"] == "ran"
    assert fifth["town"]["status"] == "reused"

    calls.clear()
    _write_valid_recording(training / "ui_recordings", "u2", seed=8)
    sixth = companions.run_companions(training, threading.Event(), device="cpu")
    assert [c[0] for c in calls] == ["vision_ui_exam.py", "vision_activity_exam.py"]
    assert sixth["ui"]["status"] == "ran"
    assert sixth["activity"]["status"] == "ran"
    assert sixth["town"]["status"] == "reused"

    calls.clear()
    (exp / "town" / "inference.json").write_bytes(b"tampered-town-artifact")
    seventh = companions.run_companions(training, threading.Event(), device="cpu")
    assert [c[0] for c in calls] == ["vision_town_exam.py"]
    assert seventh["town"]["status"] == "ran"
    assert seventh["activity"]["status"] == "reused"

    calls.clear()
    (exp / "activity" / "model.pt").write_bytes(b"tampered-activity-model")
    eighth = companions.run_companions(training, threading.Event(), device="cpu")
    assert [c[0] for c in calls] == ["vision_activity_exam.py"]
    assert eighth["activity"]["status"] == "ran"
    assert eighth["town"]["status"] == "reused"

    calls.clear()
    st = (scripts_dir / "vision_town_exam.py").stat()
    os.utime(scripts_dir / "vision_town_exam.py", ns=(st.st_atime_ns + 5_000_000_000, st.st_mtime_ns + 5_000_000_000))
    ninth = companions.run_companions(training, threading.Event(), device="cpu")
    assert calls == []
    assert ninth["town"]["status"] == "reused"


def test_town_waiting_and_activity_insufficient_data_statuses_and_reuse(tmp_path, monkeypatch):
    training, _ = _setup_companion_env(tmp_path, monkeypatch, include_town=True, include_activity=True)
    _write_valid_recording(training / "town_recordings", _hex32("click-only"), seed=41)

    calls = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls.append(script.name)
        _write_fake_report(script.name, task_out, town_status="waiting", activity_status="insufficient_data")
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    statuses = []
    first = companions.run_companions(training, threading.Event(), statuses.append, device="cpu")
    assert "vision_town_exam.py" in calls
    assert "vision_activity_exam.py" in calls
    assert first["town"]["status"] == "ran"
    assert first["activity"]["status"] == "ran"
    assert "마을 보조 시험 시작" in statuses
    assert "마을 보조 시험 완료" in statuses
    assert "활동 보조 시험 시작" in statuses
    assert "활동 보조 시험 건너뜀" in statuses

    lines = companions.format_companion_lines(training)
    town_line = [ln for ln in lines if ln.startswith("마을 시험")][0]
    act_line = [ln for ln in lines if ln.startswith("활동 시험")][0]
    assert "대기" in town_line
    assert "성공" not in town_line
    assert "완료" not in town_line
    assert "표본 부족" in act_line

    calls.clear()
    second = companions.run_companions(training, threading.Event(), device="cpu")
    assert calls == []
    assert second["town"]["status"] == "reused"
    assert second["activity"]["status"] == "reused"


def test_town_waiting_vs_ready_and_activity_summaries_never_claim_false_success(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    training = tmp_path / "Poe2Guide" / "training"
    training.mkdir(parents=True)
    exp = tmp_path / "Poe2GuideExperiments" / "ui-navigation"

    (exp / "town").mkdir(parents=True)
    (exp / "town" / "evaluation.json").write_text(
        json.dumps({
            "version": 1,
            "status": "waiting",
            "reason": "insufficient_proven_sessions",
            "allow_actions": False,
            "train_sessions": 0,
            "train_transitions": 0,
            "exam_transitions": 0,
            "metrics_by_kind": {
                "waypoint_open": {"approved": False, "action_accuracy": 1.0},
            },
        }),
        encoding="utf-8",
    )
    (exp / "activity").mkdir(parents=True)
    (exp / "activity" / "evaluation.json").write_text(
        json.dumps({
            "version": 1,
            "status": "insufficient_data",
            "ready": False,
            "train_frames": 0,
            "exam_frames": 0,
        }),
        encoding="utf-8",
    )

    lines_wait = companions.format_companion_lines(training)
    town_wait = [ln for ln in lines_wait if ln.startswith("마을 시험")]
    act_insuff = [ln for ln in lines_wait if ln.startswith("활동 시험")]
    assert len(town_wait) == 1
    assert "대기" in town_wait[0]
    assert "완료" not in town_wait[0]
    assert "통과" not in town_wait[0]
    assert "성공" not in town_wait[0]
    assert len(act_insuff) == 1
    assert "표본 부족" in act_insuff[0]
    assert "완료" not in act_insuff[0]

    (exp / "town" / "evaluation.json").write_text(
        json.dumps({
            "version": 1,
            "status": "ready",
            "allow_actions": False,
            "train_transitions": 0,
            "exam_transitions": 0,
            "metrics_by_kind": {},
        }),
        encoding="utf-8",
    )
    lines_unproven = companions.format_companion_lines(training)
    town_unproven = [ln for ln in lines_unproven if ln.startswith("마을 시험")][0]
    assert "대기" in town_unproven
    assert "성공" not in town_unproven

    (exp / "town" / "evaluation.json").write_text(
        json.dumps({
            "version": 1,
            "status": "ready",
            "allow_actions": True,
            "train_transitions": 4,
            "exam_transitions": 2,
            "metrics_by_kind": {
                "town_move": {"approved": True, "action_accuracy": 0.91, "sequence_accuracy": 0.9},
                "waypoint_open": {"approved": True, "action_accuracy": 0.95, "click_coord_accuracy": 0.94},
                "waypoint_select": {"approved": True, "action_accuracy": 0.93, "click_coord_accuracy": 0.92},
            },
        }),
        encoding="utf-8",
    )
    (exp / "activity" / "evaluation.json").write_text(
        json.dumps({
            "version": 1,
            "status": "evaluated",
            "ready": True,
            "offline_only": True,
            "heldout": {
                "composite_score": 0.86,
                "context_accuracy": 0.875,
                "action_micro_f1": 0.81,
            },
            "task_success": {
                "offline_imitation_only": True,
                "actual_game_task_success": {"proven": False, "rate": None},
            },
        }),
        encoding="utf-8",
    )

    lines_ready = companions.format_companion_lines(training)
    town_ready = [ln for ln in lines_ready if ln.startswith("마을 시험")][0]
    act_ready = [ln for ln in lines_ready if ln.startswith("활동 시험")][0]
    assert "대기" not in town_ready
    assert "오프라인" in town_ready
    assert "91.0%" in town_ready
    assert "오프라인 모방" in act_ready
    assert "87.5%" in act_ready

    (exp / "activity" / "evaluation.json").write_text(
        json.dumps({
            "version": 1,
            "status": "kept_previous_model",
            "ready": True,
            "offline_only": True,
            "heldout": {"context_accuracy": 0.84, "action_micro_f1": 0.8},
        }),
        encoding="utf-8",
    )
    act_kept = [ln for ln in companions.format_companion_lines(training) if ln.startswith("활동 시험")][0]
    assert "84.0%" in act_kept
    assert "기존 모델 유지" in act_kept


def test_post_install_adopts_valid_town_and_activity_reports_and_rejects_tampered(tmp_path, monkeypatch):
    training, scripts_dir = _setup_companion_env(tmp_path, monkeypatch, include_town=True, include_activity=True)
    old_ts = 1_700_000_000.0
    exp = tmp_path / "Poe2GuideExperiments" / "ui-navigation"

    t_id1, t_id2 = _hex32("adopt-t1"), _hex32("adopt-t2")
    for sid in (t_id1, t_id2):
        folder = _write_valid_recording(training / "town_recordings", sid, seed=50)
        os.utime(folder / "manifest.jsonl", (old_ts - 100, old_ts - 100))
        os.utime(folder / "frames", (old_ts - 100, old_ts - 100))

    town_out = exp / "town"
    (town_out / "town_exam").mkdir(parents=True)
    inf_bytes = json.dumps({"version": 1, "status": "ready", "allow_actions": True}).encode("utf-8")
    inf_path = town_out / "inference.json"
    inf_path.write_bytes(inf_bytes)
    inf_sha = hashlib.sha256(inf_bytes).hexdigest()
    (town_out / "town_exam" / "index.json").write_text(
        json.dumps({"exam_id": "t" * 64}),
        encoding="utf-8",
    )
    town_eval = town_out / "evaluation.json"
    town_eval.write_text(
        json.dumps({
            "version": 1,
            "status": "ready",
            "allow_actions": True,
            "exam_id": "t" * 64,
            "model_sha256": inf_sha,
            "train_transitions": 2,
            "exam_transitions": 1,
            "splits": {"train_sessions": [t_id1], "exam_sessions": [t_id2]},
            "metrics_by_kind": {
                "town_move": {"approved": True, "action_accuracy": 0.92},
            },
        }),
        encoding="utf-8",
    )
    os.utime(inf_path, (old_ts, old_ts))
    os.utime(town_eval, (old_ts, old_ts))

    act_out = exp / "activity"
    (act_out / "activity_exam").mkdir(parents=True)
    act_model = act_out / "model.pt"
    act_model.write_bytes(b"valid-activity-model")
    act_sha = hashlib.sha256(b"valid-activity-model").hexdigest()
    (act_out / "activity_exam" / "index.json").write_text(
        json.dumps({"exam_id": "a" * 64}),
        encoding="utf-8",
    )
    act_eval = act_out / "evaluation.json"
    act_eval.write_text(
        json.dumps({
            "version": 1,
            "status": "evaluated",
            "ready": True,
            "exam_id": "a" * 64,
            "model_sha256": act_sha,
            "splits": {
                "train_sessions": [f"town_recordings/{t_id1}"],
                "tuning_sessions": [],
                "exam_sessions": [f"town_recordings/{t_id2}"],
            },
            "heldout": {"context_accuracy": 0.88, "action_micro_f1": 0.8},
        }),
        encoding="utf-8",
    )
    os.utime(act_model, (old_ts, old_ts))
    os.utime(act_eval, (old_ts, old_ts))

    calls = []

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        calls.append(script.name)
        _write_fake_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fake_worker)
    res = companions.run_companions(training, threading.Event(), device="cpu")
    assert "vision_town_exam.py" not in calls
    assert "vision_activity_exam.py" not in calls
    assert res["town"]["status"] == "reused"
    assert res["activity"]["status"] == "reused"

    (town_out / "companion_state.json").unlink()
    inf_path.write_bytes(b"tampered-inf")
    calls.clear()
    res_tampered = companions.run_companions(training, threading.Event(), device="cpu")
    assert calls == ["vision_town_exam.py"]
    assert res_tampered["town"]["status"] == "ran"
    assert res_tampered["activity"]["status"] == "reused"


def test_town_and_activity_error_isolation_and_cancellation(tmp_path, monkeypatch):
    training, _ = _setup_companion_env(tmp_path, monkeypatch, include_town=True, include_activity=True)
    _write_valid_recording(training / "town_recordings", _hex32("t1"), seed=11)
    _write_valid_recording(training / "activity_recordings", _hex32("a1"), seed=12)

    secret = f"town crash {tmp_path}\\secret\\inference.json"

    def fail_town_only(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        if script.name == "vision_town_exam.py":
            raise RuntimeError(secret)
        _write_fake_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", fail_town_only)
    statuses = []
    logs = []
    res = companions.run_companions(training, threading.Event(), statuses.append, log=logs.append, device="cpu")
    assert res["town"]["status"] == "error"
    assert res["activity"]["status"] == "ran"
    assert "마을 보조 시험 시작" in statuses
    assert "마을 보조 시험 오류" in statuses
    assert "활동 보조 시험 시작" in statuses
    assert "활동 보조 시험 완료" in statuses
    _assert_clean_stage_messages(statuses, (str(tmp_path), "secret", "inference.json"))
    assert any("마을" in msg for msg in logs)

    cancel = threading.Event()
    seen = []

    def cancel_in_town(script, root, task_out, ev, *, device="cpu", timeout=180.0):
        seen.append(script.name)
        if script.name == "vision_town_exam.py":
            ev.set()
            raise InterruptedError()
        _write_fake_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", cancel_in_town)
    res_cancel = companions.run_companions(training, cancel, device="cpu")
    assert "vision_activity_exam.py" not in seen
    assert res_cancel["town"]["status"] == "cancelled"
    assert "activity" not in res_cancel


def test_learning_page_ai_train_hooks_town_and_activity_without_extra_controls(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(["town-companion", "-platform", "offscreen"])
    training, _ = _setup_companion_env(tmp_path, monkeypatch, include_town=True, include_activity=True)
    _write_valid_recording(training / "town_recordings", _hex32("t1"), seed=31)
    _write_valid_recording(training / "activity_recordings", _hex32("a1"), seed=32)

    model_dir = training.parent / "vision-policy"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "candidate.pt").touch()

    def fake_worker(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        _write_fake_report(script.name, task_out, town_status="waiting", activity_status="evaluated")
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
        observed = []
        page.progress.connect(observed.append)
        page._run_progress.connect(lambda _run_id, msg: observed.append(msg))
        try:
            page.resize(800, 600)
            page.show()
            app.processEvents()
            visible_buttons = [b.text() for b in page.findChildren(QPushButton) if b.isVisibleTo(page)]
            assert visible_buttons == ["녹화", "녹화 중지", "AI 학습", "AI 플레이"]
            visible_checkboxes = [c for c in page.findChildren(QCheckBox) if c.isVisibleTo(page)]
            assert visible_checkboxes == []

            page.vision_train.click()
            if page._worker:
                page._worker.join(5)
            app.processEvents()
            assert page._job is None
            assert "마을 보조 시험 시작" in observed
            assert "마을 보조 시험 완료" in observed
            assert "활동 보조 시험 시작" in observed
            assert "활동 보조 시험 완료" in observed
            companion_msgs = [m for m in observed if "보조 시험" in m]
            _assert_clean_stage_messages(companion_msgs, (str(tmp_path),))

            page._refresh_exam()
            app.processEvents()
            summary_text = page.exam_summary.text()
            assert "마을 시험" in summary_text
            assert "대기" in summary_text
            assert "활동 시험" in summary_text
        finally:
            page.shutdown()
            page.close()
            page.deleteLater()
            app.processEvents()


def test_device_flags_non_default_root_and_runtime_unavailable_safety(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("POE2_COMPANION_DEVICE", raising=False)
    assert companions._task_device("town", "auto") == "cpu"
    assert companions._task_device("activity", "auto") == "cpu"
    assert companions._task_device("town", "cpu") == "cpu"
    assert companions._task_device("activity", "cpu") == "cpu"

    monkeypatch.setenv("POE2_COMPANION_DEVICE", "cpu")
    assert companions._task_device("town", "cuda") == "cpu"
    assert companions._task_device("activity", "cuda") == "cpu"
    monkeypatch.delenv("POE2_COMPANION_DEVICE", raising=False)

    fake_torch = type(
        "FakeTorch",
        (),
        {"cuda": type("FakeCuda", (), {"is_available": staticmethod(lambda: True)})()},
    )()
    monkeypatch.setattr(companions, "_is_game_running", lambda: False)
    monkeypatch.setattr(companions, "_query_gpu_idle", lambda: True)
    assert companions._select_worker_device("auto", "vision_town_exam", fake_torch) == ("cpu", None)
    assert companions._select_worker_device("auto", "vision_activity_exam", fake_torch) == ("cpu", None)

    training, _ = _setup_companion_env(tmp_path, monkeypatch, include_town=True, include_activity=True)
    other_root = tmp_path / "temp_other" / "training"
    _write_valid_recording(other_root / "town_recordings", _hex32("other"), seed=71)
    runner = Mock()
    monkeypatch.setattr(companions, "_run_worker", runner)
    statuses = []
    assert companions.run_companions(other_root, threading.Event(), statuses.append) == {}
    assert statuses == []
    runner.assert_not_called()

    _write_valid_recording(training / "town_recordings", _hex32("unavail"), seed=72)
    monkeypatch.setattr(companions, "available", lambda: False)
    statuses2 = []
    assert companions.run_companions(training, threading.Event(), statuses2.append) == {}
    assert statuses2 == ["보조 시험 건너뜀"]
    runner.assert_not_called()


def test_activity_timeout_scales_with_workload_bounded_and_preserves_other_timeouts(tmp_path, monkeypatch):
    training_small, _ = _setup_companion_env(tmp_path / "small", monkeypatch, include_town=True, include_activity=True)
    _write_valid_recording(training_small / "sessions", "s1", seed=1)
    _write_valid_recording(training_small / "ui_recordings", "u1", seed=2)
    _write_valid_recording(training_small / "town_recordings", _hex32("t1"), seed=3)

    small_timeouts = {}

    def capture_small(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        small_timeouts[script.name] = timeout
        _write_fake_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", capture_small)
    companions.run_companions(training_small, threading.Event(), device="cpu")
    assert small_timeouts["vision_ui_exam.py"] == 180.0
    assert small_timeouts["vision_nav_exam.py"] == 240.0
    assert small_timeouts["vision_quest_exam.py"] == 120.0
    assert small_timeouts["vision_town_exam.py"] == 180.0
    assert small_timeouts["vision_activity_exam.py"] == 240.0

    training_large, _ = _setup_companion_env(tmp_path / "large", monkeypatch, include_town=True, include_activity=True)
    large_folder = _write_valid_recording(training_large / "sessions", "s_large", seed=10)
    real_manifest = large_folder / "manifest.jsonl"
    valid_prefix = real_manifest.read_text(encoding="utf-8")
    pad_line = '{"t":1.1,"frame":"frames/00000001.jpg","actions":["move_up"],"cursor":[0.5,0.5],"segment":1}\n'
    real_manifest.write_text(valid_prefix + pad_line * 60000, encoding="utf-8")
    _write_valid_recording(training_large / "ui_recordings", "u_large", seed=11)
    _write_valid_recording(training_large / "town_recordings", _hex32("t_large"), seed=12)

    large_timeouts = {}
    large_statuses = []

    def capture_large(script, root, task_out, cancel, *, device="cpu", timeout=180.0):
        large_timeouts[script.name] = timeout
        _write_fake_report(script.name, task_out)
        return {"ok": True}

    monkeypatch.setattr(companions, "_run_worker", capture_large)
    companions.run_companions(training_large, threading.Event(), large_statuses.append, device="cpu")
    assert large_timeouts["vision_ui_exam.py"] == 180.0
    assert large_timeouts["vision_nav_exam.py"] == 240.0
    assert large_timeouts["vision_quest_exam.py"] == 120.0
    assert large_timeouts["vision_town_exam.py"] == 180.0
    assert large_timeouts["vision_activity_exam.py"] > 500.0
    assert large_timeouts["vision_activity_exam.py"] <= companions._ACTIVITY_MAX_WORKER_TIMEOUT
    assert "활동 보조 시험 실행 중 (자료 분석 및 학습 대기)" in large_statuses
    _assert_clean_stage_messages(large_statuses, (str(tmp_path),))

    fake_huge_info = type("FakeStat", (), {"st_size": 100 * 1024 * 1024, "st_mtime_ns": 1})()
    monkeypatch.setattr(
        companions,
        "_list_safe_manifests",
        lambda parent: [(f"m{i}", parent / f"m{i}" / "manifest.jsonl", fake_huge_info) for i in range(10)],
    )
    act_task = [t for t in companions.OPTIONAL_COMPANION_TASKS if t["key"] == "activity"][0]
    capped = companions._task_worker_timeout(training_large, act_task)
    assert capped == companions._ACTIVITY_MAX_WORKER_TIMEOUT


def test_large_activity_timeout_still_cancels_immediately_and_emits_worker_stages(tmp_path, monkeypatch):
    import socket as sock_mod
    import struct
    import time

    training, _ = _setup_companion_env(tmp_path, monkeypatch, include_town=True, include_activity=True)
    folder = _write_valid_recording(training / "activity_recordings", _hex32("cancel-large"), seed=21)
    mf = folder / "manifest.jsonl"
    prefix = mf.read_text(encoding="utf-8")
    mf.write_text(prefix + ('{"t":1.2,"frame":"frames/00000001.jpg","actions":["move_right"]}\n' * 30000), encoding="utf-8")

    cancel = threading.Event()
    observed_stages = []

    class SlowBlockingConn:
        def __init__(self, nonce: bytes):
            self._queue = [
                nonce,
                self._pack({"stage": "import_media"}),
                self._pack({"stage": "import_torch"}),
                self._pack({"stage": "module_start"}),
            ]
            self._buf = bytearray()

        @staticmethod
        def _pack(obj: dict) -> bytes:
            raw = json.dumps(obj).encode("utf-8")
            return struct.pack("!I", len(raw)) + raw

        def setsockopt(self, *args):
            return None

        def settimeout(self, t):
            self._timeout = t

        def sendall(self, data: bytes):
            return None

        def recv(self, size: int) -> bytes:
            while not self._buf and self._queue:
                self._buf.extend(self._queue.pop(0))
            if self._buf:
                out = bytes(self._buf[:size])
                del self._buf[:size]
                return out
            cancel.set()
            raise sock_mod.timeout()

        def close(self):
            return None

    pending_nonce = {}

    class FakeListener:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def bind(self, addr):
            return None

        def listen(self, n):
            return None

        def getsockname(self):
            return ("127.0.0.1", 45123)

        def settimeout(self, t):
            return None

        def accept(self):
            return SlowBlockingConn(pending_nonce["v"]), ("127.0.0.1", 45124)

    def fake_launch(args, env):
        pending_nonce["v"] = bytes.fromhex(args[2])
        return None

    monkeypatch.setattr(companions.socket, "socket", lambda *a, **kw: FakeListener())
    monkeypatch.setattr(companions, "_launch", fake_launch)

    act_task = [t for t in companions.OPTIONAL_COMPANION_TASKS if t["key"] == "activity"][0]
    timeout = companions._task_worker_timeout(training, act_task)
    assert timeout > 240.0

    started = time.monotonic()
    try:
        companions._run_worker(
            companions._script_dir() / "vision_activity_exam.py",
            training,
            tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "activity",
            cancel,
            device="cpu",
            timeout=timeout,
            on_stage=observed_stages.append,
        )
        raise AssertionError("Expected InterruptedError on cancel")
    except InterruptedError:
        pass
    elapsed = time.monotonic() - started
    assert elapsed < 2.0
    assert observed_stages == ["import_media", "import_torch", "module_start"]
