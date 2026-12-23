import hashlib
import json
import os
from pathlib import Path

import pytest

from play_runtime import vision_bridge as vb
from tools import migrate_legacy_rejection as mlr


def _write_manifest(folder: Path, text: str, mtime: float) -> tuple[int, int]:
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.jsonl"
    manifest.write_text(text, encoding="utf8")
    os.utime(manifest, (mtime, mtime))
    st = manifest.stat()
    return st.st_size, st.st_mtime_ns


def _build_fixture(
    base: Path,
    *,
    prior_train=("a1", "a2"),
    prior_val=("v1",),
    exam_v1_val=("v1",),
    exam_v2_sessions=("v1",),
    rejected_sessions=("b1", "b2"),
    newer_sessions=("n1",),
    prior_fb_train=None,
    prior_fb_eval=None,
    rejected_fb=(),
    newer_fb=(),
    legacy_feedback_frames=0,
    accepted_time=1797996008.0,
    rejection_time=1798002707.7,
    include_exam_adoptions=True,
):
    training = base / "training"
    policy = base / "vision-policy"
    training.mkdir(parents=True, exist_ok=True)
    policy.mkdir(parents=True, exist_ok=True)

    attempt = {}
    t_cursor = accepted_time - 5000.0

    for name in list(prior_train) + list(prior_val):
        t_cursor += 10.0
        size, mtime_ns = _write_manifest(
            training / "sessions" / name,
            json.dumps({"t": 0.1, "frame": "frames/0.jpg", "actions": ["mouse_right"]}) + "\n",
            t_cursor,
        )
        attempt[f"sessions/{name}/manifest.jsonl"] = [size, mtime_ns]

    t_cursor = accepted_time + 100.0
    for name in rejected_sessions:
        t_cursor += 10.0
        size, mtime_ns = _write_manifest(
            training / "sessions" / name,
            json.dumps({"t": 0.1, "frame": "frames/0.jpg", "actions": ["dodge"]}) + "\n",
            t_cursor,
        )
        attempt[f"sessions/{name}/manifest.jsonl"] = [size, mtime_ns]

    t_newer = rejection_time + 600.0
    for name in newer_sessions:
        t_newer += 10.0
        _write_manifest(
            training / "sessions" / name,
            json.dumps({"t": 0.1, "frame": "frames/0.jpg", "actions": ["move_up"]}) + "\n",
            t_newer,
        )

    fb_cursor = accepted_time - 200.0
    for name in list(prior_fb_train or ()) + list(prior_fb_eval or ()):
        fb_cursor += 5.0
        size, mtime_ns = _write_manifest(
            training / "vision_feedback" / name,
            json.dumps({"t": 0.1, "frame": "frames/0.jpg", "actions": ["dodge"], "reward": 1.0}) + "\n",
            fb_cursor,
        )
        attempt[f"vision_feedback/{name}/manifest.jsonl"] = [size, mtime_ns]

    fb_cursor = accepted_time + 200.0
    for name in rejected_fb:
        fb_cursor += 5.0
        size, mtime_ns = _write_manifest(
            training / "vision_feedback" / name,
            json.dumps({"t": 0.1, "frame": "frames/0.jpg", "actions": ["dodge"], "reward": -1.0}) + "\n",
            fb_cursor,
        )
        attempt[f"vision_feedback/{name}/manifest.jsonl"] = [size, mtime_ns]

    fb_newer = rejection_time + 700.0
    for name in newer_fb:
        fb_newer += 5.0
        _write_manifest(
            training / "vision_feedback" / name,
            json.dumps({"t": 0.1, "frame": "frames/0.jpg", "actions": ["dodge"], "reward": 1.0}) + "\n",
            fb_newer,
        )

    exam_id = hashlib.sha256(b"exam-v1-fixed").hexdigest()
    exam_dir = training / "vision_exam"
    (exam_dir / "sessions").mkdir(parents=True, exist_ok=True)
    for name in exam_v1_val:
        (exam_dir / "sessions" / name).mkdir(parents=True, exist_ok=True)
    exam_index = {
        "version": 1,
        "validation_sessions": list(exam_v1_val),
        "frames": 100,
        "files": {},
        "exam_id": exam_id,
    }
    (exam_dir / "index.json").write_text(json.dumps(exam_index), encoding="utf8")

    row_baseline = {
        "score": 41.9,
        "action": 47.5,
        "attack": 43.0,
        "dodge": 0.0,
        "aim": 80.6,
        "previous_score": None,
        "regressed": False,
        "exam_id": exam_id,
        "frames": 100,
        "time": accepted_time - 3600.0,
        "outcome": "기준 점수",
    }
    row_accepted = {
        "score": 44.79,
        "action": 53.75,
        "attack": 44.1,
        "dodge": 0.0,
        "aim": 81.75,
        "previous_score": 41.9,
        "regressed": False,
        "exam_id": exam_id,
        "frames": 100,
        "time": accepted_time - 0.05,
        "outcome": "성능 향상",
    }
    row_rejected = {
        "score": 41.7,
        "action": 46.87,
        "attack": 44.55,
        "dodge": 0.0,
        "aim": 78.79,
        "previous_score": 44.79,
        "regressed": True,
        "exam_id": exam_id,
        "frames": 100,
        "time": rejection_time - 0.13,
        "outcome": "성능 하락",
    }
    line_base = (json.dumps(row_baseline, ensure_ascii=False) + "\n").encode("utf8")
    line_acc = (json.dumps(row_accepted, ensure_ascii=False) + "\n").encode("utf8")
    line_rej = (json.dumps(row_rejected, ensure_ascii=False) + "\n").encode("utf8")
    accepted_offset = len(line_base)
    (exam_dir / "results.jsonl").write_bytes(line_base + line_acc + line_rej)

    exam_v2_dir = training / "vision_exam_v2"
    exam_v2_dir.mkdir(parents=True, exist_ok=True)
    parts = [
        {
            "name": hashlib.sha256(f"part-{s}".encode("utf8")).hexdigest(),
            "session": s,
            "events": 1,
            "excluded": [],
            "index": {"version": 1, "validation_sessions": [s], "frames": 1, "files": {}},
        }
        for s in exam_v2_sessions
    ]
    v2_state = {"hashes": [], "parts": parts, "seen": sorted(s.casefold() for s in exam_v2_sessions)}
    v2_encoded = json.dumps(v2_state, sort_keys=True, allow_nan=False).encode("utf8")
    v2_record = {"sha256": hashlib.sha256(v2_encoded).hexdigest(), "state": v2_state}
    (exam_v2_dir / "selection.json").write_text(json.dumps(v2_record), encoding="utf8")

    ckpt = policy / "candidate.pt"
    ckpt.write_bytes(b"mock-accepted-checkpoint-v1")
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    os.utime(ckpt, (accepted_time, accepted_time))

    metrics = {
        "active_accuracy": 0.40,
        "baseline": 0.10,
        "attack_precision": 0.57,
        "attack_recall": 0.70,
        "dodge_recall": 0.26,
        "cursor_error": 0.24,
        "center_error": 0.27,
        "active_frames": 200,
        "mouse_frames": 80,
        "attacks": 80,
        "dodges": 20,
        "promoted": False,
        "approved": False,
        "resumed": True,
        "regressed": False,
        "feedback_frames": legacy_feedback_frames,
        "feedback_count": legacy_feedback_frames,
        "train_frames": 500,
        "validation_frames": 200,
        "train_sessions": list(prior_train),
        "validation_sessions": list(prior_val),
        "baseline_keys": ["mouse_right"],
        "exam": {
            "score": 44.79,
            "action": 53.75,
            "attack": 44.1,
            "dodge": 0.0,
            "aim": 81.75,
            "previous_score": 41.9,
            "regressed": False,
            "exam_id": exam_id,
            "frames": 100,
        },
        "sha256": sha,
    }
    if include_exam_adoptions:
        metrics["exam_adoptions"] = {str(accepted_offset): "예측 전용"}
    if prior_fb_train is not None:
        metrics["feedback_train_sessions"] = list(prior_fb_train)
    if prior_fb_eval is not None:
        metrics["feedback_eval_sessions"] = list(prior_fb_eval)
    metrics_path = policy / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf8")
    os.utime(metrics_path, (accepted_time + 0.04, accepted_time + 0.04))

    latest_path = training / "vision_latest.json"
    latest_payload = {
        "train_frames": 900,
        "timestamp": rejection_time,
        "teacher": False,
        "regressed": True,
    }
    latest_path.write_text(json.dumps(latest_payload, separators=(",", ":")), encoding="utf8")
    os.utime(latest_path, (rejection_time + 0.001, rejection_time + 0.001))

    attempt_path = training / "vision_attempt.json"
    attempt_path.write_text(json.dumps(attempt), encoding="utf8")
    os.utime(attempt_path, (rejection_time + 0.006, rejection_time + 0.006))

    return {
        "base": base,
        "training": training,
        "policy": policy,
        "sha": sha,
        "exam_id": exam_id,
        "accepted_time": accepted_time,
        "rejection_time": rejection_time,
        "attempt": attempt,
    }


def _snapshot_tree(root: Path) -> dict[str, tuple[bytes, int]]:
    snap = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            snap[p.relative_to(root).as_posix()] = (p.read_bytes(), p.stat().st_mtime_ns)
    return snap


def test_dry_run_proves_legacy_rejection_excludes_all_non_proven_and_writes_nothing(tmp_path, capsys):
    ctx = _build_fixture(
        tmp_path,
        prior_train=("A1", "a2"),
        prior_val=("v1",),
        exam_v1_val=("v1", "ex1_extra"),
        exam_v2_sessions=("v1", "ex2_held"),
        rejected_sessions=("b1", "b2", "ex1_extra", "ex2_held", "b_changed_size", "b_changed_mtime", "b_missing"),
        newer_sessions=("n1", "n2"),
    )
    training = ctx["training"]

    changed_size_path = training / "sessions" / "b_changed_size" / "manifest.jsonl"
    orig_st = changed_size_path.stat()
    changed_size_path.write_text(changed_size_path.read_text(encoding="utf8") + "extra\n", encoding="utf8")
    os.utime(changed_size_path, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))

    changed_mtime_path = training / "sessions" / "b_changed_mtime" / "manifest.jsonl"
    orig_mtime_st = changed_mtime_path.stat()
    os.utime(changed_mtime_path, ns=(orig_mtime_st.st_atime_ns, orig_mtime_st.st_mtime_ns + 1_000_000_000))

    (training / "sessions" / "b_missing" / "manifest.jsonl").unlink()

    before = _snapshot_tree(tmp_path)

    code = mlr.main(["--base", str(tmp_path), "--json"])
    out = json.loads(capsys.readouterr().out)

    assert code == 0
    assert out["proven"] is True
    assert out["applied"] is False
    assert out["status"] == "ready"
    assert out["reason"] is None
    assert out["prior_sha256"] == ctx["sha"]

    assert _snapshot_tree(tmp_path) == before
    assert not (ctx["policy"] / "vision_quarantine.json").exists()

    payload = out["quarantine_payload"]
    assert payload["version"] == 1
    assert len(payload["batches"]) == 1
    batch = payload["batches"][0]
    assert set(batch.keys()) == {
        "id",
        "sessions",
        "feedback_sessions",
        "rejected_baselines",
        "reason",
        "rejected_at",
    }
    assert batch["sessions"] == ["b1", "b2"]
    assert batch["feedback_sessions"] == []
    assert batch["rejected_baselines"] == [ctx["sha"]]
    assert batch["reason"] == "regressed"
    assert batch["rejected_at"] == pytest.approx(ctx["rejection_time"])
    assert batch["id"] == vb._batch_id(["b1", "b2"], [])

    counts = out["counts"]
    assert counts["excluded_prior_train"] == 2
    assert counts["excluded_prior_validation"] == 1
    assert counts["excluded_fixed_exam"] == 2
    assert counts["excluded_changed_or_missing_sessions"] == 3
    assert counts["excluded_newer_sessions"] == 2
    assert counts["proven_sessions"] == 2


def test_apply_atomically_creates_exact_quarantine_preserves_all_other_files_and_never_overwrites(tmp_path, capsys):
    ctx = _build_fixture(tmp_path, rejected_sessions=("b1", "b2"), newer_sessions=("n1",))
    before = _snapshot_tree(tmp_path)

    code = mlr.main(["--base", str(tmp_path), "--apply", "--json"])
    out = json.loads(capsys.readouterr().out)

    assert code == 0
    assert out["proven"] is True
    assert out["applied"] is True
    assert out["status"] == "applied"

    q_path = ctx["policy"] / "vision_quarantine.json"
    assert q_path.is_file()
    assert q_path.stat().st_nlink == 1
    assert list(ctx["policy"].glob(".vision_quarantine.*.tmp")) == []

    after = _snapshot_tree(tmp_path)
    q_rel = "vision-policy/vision_quarantine.json"
    assert set(after.keys()) - set(before.keys()) == {q_rel}
    for rel, state in before.items():
        assert after[rel] == state

    loaded = vb._read_quarantine(ctx["policy"])
    assert loaded == out["quarantine_payload"]
    assert loaded["version"] == 1
    assert loaded["batches"][0]["id"] == vb._batch_id(["b1", "b2"], [])
    assert loaded["batches"][0]["sessions"] == ["b1", "b2"]
    assert loaded["batches"][0]["feedback_sessions"] == []
    assert loaded["batches"][0]["rejected_baselines"] == [ctx["sha"]]
    assert loaded["batches"][0]["reason"] == "regressed"
    assert loaded["batches"][0]["rejected_at"] == pytest.approx(ctx["rejection_time"])

    q_bytes_before_second = q_path.read_bytes()
    q_mtime_before_second = q_path.stat().st_mtime_ns

    code2 = mlr.main(["--base", str(tmp_path), "--apply", "--json"])
    out2 = json.loads(capsys.readouterr().out)

    assert code2 == 1
    assert out2["proven"] is False
    assert out2["applied"] is False
    assert out2["reason"] == "quarantine_already_exists"
    assert q_path.read_bytes() == q_bytes_before_second
    assert q_path.stat().st_mtime_ns == q_mtime_before_second


def test_apply_handles_concurrent_quarantine_creation_race_without_overwriting(tmp_path, monkeypatch):
    ctx = _build_fixture(tmp_path, rejected_sessions=("b1",))
    q_path = ctx["policy"] / "vision_quarantine.json"
    sentinel = '{"version":1,"batches":[],"sentinel":"keep-me"}'

    orig_atomic = mlr._atomic_create_absent

    def racing_atomic(path: Path, text: str) -> None:
        q_path.write_text(sentinel, encoding="utf8")
        orig_atomic(path, text)

    monkeypatch.setattr(mlr, "_atomic_create_absent", racing_atomic)

    res = mlr.apply_migration(tmp_path)
    assert res["applied"] is False
    assert res["status"] == "refused"
    assert res["reason"] == "quarantine_already_exists"
    assert q_path.read_text(encoding="utf8") == sentinel
    assert list(ctx["policy"].glob(".vision_quarantine.*.tmp")) == []


def test_refuses_prior_sha_mismatch_and_invalid_prior_metrics(tmp_path):
    ctx = _build_fixture(tmp_path)
    (ctx["policy"] / "candidate.pt").write_bytes(b"tampered-bytes")
    os.utime(ctx["policy"] / "candidate.pt", (ctx["accepted_time"], ctx["accepted_time"]))

    res = mlr.plan_migration(tmp_path)
    assert res["proven"] is False
    assert res["reason"] == "prior_sha_mismatch"

    sub = tmp_path / "regressed_prior"
    ctx2 = _build_fixture(sub)
    m_path = ctx2["policy"] / "metrics.json"
    m = json.loads(m_path.read_text(encoding="utf8"))
    m["regressed"] = True
    m_path.write_text(json.dumps(m), encoding="utf8")
    os.utime(m_path, (ctx2["accepted_time"], ctx2["accepted_time"]))

    res2 = mlr.plan_migration(sub)
    assert res2["proven"] is False
    assert res2["reason"] == "invalid_prior_metrics"

    sub3 = tmp_path / "overlap_prior"
    ctx3 = _build_fixture(sub3)
    m3_path = ctx3["policy"] / "metrics.json"
    m3 = json.loads(m3_path.read_text(encoding="utf8"))
    m3["validation_sessions"].append("A1")
    m3_path.write_text(json.dumps(m3), encoding="utf8")
    os.utime(m3_path, (ctx3["accepted_time"], ctx3["accepted_time"]))

    res3 = mlr.plan_migration(sub3)
    assert res3["proven"] is False
    assert res3["reason"] == "invalid_prior_metrics"


def test_refuses_latest_not_regressed_skipped_or_not_after_accepted_model(tmp_path):
    sub1 = tmp_path / "not_regressed"
    ctx1 = _build_fixture(sub1)
    lp = ctx1["training"] / "vision_latest.json"
    data = json.loads(lp.read_text(encoding="utf8"))
    data["regressed"] = False
    lp.write_text(json.dumps(data), encoding="utf8")
    os.utime(lp, (ctx1["rejection_time"], ctx1["rejection_time"]))
    assert mlr.plan_migration(sub1)["reason"] == "latest_not_regressed"

    sub2 = tmp_path / "skipped"
    ctx2 = _build_fixture(sub2)
    lp2 = ctx2["training"] / "vision_latest.json"
    data2 = json.loads(lp2.read_text(encoding="utf8"))
    data2["skipped"] = True
    lp2.write_text(json.dumps(data2), encoding="utf8")
    os.utime(lp2, (ctx2["rejection_time"], ctx2["rejection_time"]))
    assert mlr.plan_migration(sub2)["reason"] == "latest_was_skipped"

    sub3 = tmp_path / "before_accepted"
    ctx3 = _build_fixture(sub3)
    later = ctx3["rejection_time"] + 100.0
    os.utime(ctx3["policy"] / "candidate.pt", (later, later))
    assert mlr.plan_migration(sub3)["reason"] == "rejection_not_after_accepted_model"

    sub4 = tmp_path / "latest_mtime_skew"
    ctx4 = _build_fixture(sub4)
    os.utime(ctx4["training"] / "vision_latest.json", (ctx4["rejection_time"] + 120.0, ctx4["rejection_time"] + 120.0))
    assert mlr.plan_migration(sub4)["reason"] == "latest_timestamp_mismatch"


def test_refuses_exam_history_mismatches_and_exam_v2_anomalies(tmp_path):
    sub1 = tmp_path / "exam_not_regressed"
    ctx1 = _build_fixture(sub1)
    hist1 = ctx1["training"] / "vision_exam" / "results.jsonl"
    lines1 = hist1.read_text(encoding="utf8").splitlines()
    last1 = json.loads(lines1[-1])
    last1["regressed"] = False
    lines1[-1] = json.dumps(last1)
    hist1.write_text("\n".join(lines1) + "\n", encoding="utf8")
    assert mlr.plan_migration(sub1)["reason"] == "latest_exam_not_regressed"

    sub2 = tmp_path / "exam_score_mismatch"
    ctx2 = _build_fixture(sub2)
    hist2 = ctx2["training"] / "vision_exam" / "results.jsonl"
    lines2 = hist2.read_text(encoding="utf8").splitlines()
    last2 = json.loads(lines2[-1])
    last2["previous_score"] = 40.0
    lines2[-1] = json.dumps(last2)
    hist2.write_text("\n".join(lines2) + "\n", encoding="utf8")
    assert mlr.plan_migration(sub2)["reason"] == "exam_baseline_score_mismatch"

    sub3 = tmp_path / "exam_time_mismatch"
    ctx3 = _build_fixture(sub3)
    hist3 = ctx3["training"] / "vision_exam" / "results.jsonl"
    lines3 = hist3.read_text(encoding="utf8").splitlines()
    last3 = json.loads(lines3[-1])
    last3["time"] = ctx3["rejection_time"] - 500.0
    lines3[-1] = json.dumps(last3)
    hist3.write_text("\n".join(lines3) + "\n", encoding="utf8")
    assert mlr.plan_migration(sub3)["reason"] == "exam_latest_time_mismatch"

    sub4 = tmp_path / "exam_adoption_bad_offset"
    ctx4 = _build_fixture(sub4)
    m4_path = ctx4["policy"] / "metrics.json"
    m4 = json.loads(m4_path.read_text(encoding="utf8"))
    m4["exam_adoptions"] = {"99999": "예측 전용"}
    m4_path.write_text(json.dumps(m4), encoding="utf8")
    os.utime(m4_path, (ctx4["accepted_time"], ctx4["accepted_time"]))
    assert mlr.plan_migration(sub4)["reason"] == "accepted_exam_mismatch"

    sub5 = tmp_path / "exam_v2_tampered"
    ctx5 = _build_fixture(sub5)
    sel5 = ctx5["training"] / "vision_exam_v2" / "selection.json"
    rec5 = json.loads(sel5.read_text(encoding="utf8"))
    rec5["sha256"] = "0" * 64
    sel5.write_text(json.dumps(rec5), encoding="utf8")
    assert mlr.plan_migration(sub5)["reason"] == "invalid_exam_v2_selection"

    sub6 = tmp_path / "exam_v2_newer_result"
    ctx6 = _build_fixture(sub6)
    (ctx6["training"] / "vision_exam_v2" / "results.jsonl").write_text(
        json.dumps({"score": 50.0, "time": ctx6["rejection_time"] + 400.0}) + "\n",
        encoding="utf8",
    )
    assert mlr.plan_migration(sub6)["reason"] == "newer_exam_v2_result"


def test_never_infers_by_timestamp_alone_when_attempt_missing_or_mismatched(tmp_path):
    sub1 = tmp_path / "missing_attempt"
    ctx1 = _build_fixture(sub1, rejected_sessions=("b1", "b2"))
    (ctx1["training"] / "vision_attempt.json").unlink()
    res1 = mlr.apply_migration(sub1)
    assert res1["proven"] is False
    assert res1["applied"] is False
    assert res1["reason"] == "missing_attempt_snapshot"
    assert not (ctx1["policy"] / "vision_quarantine.json").exists()

    sub2 = tmp_path / "mismatched_attempt_mtime"
    ctx2 = _build_fixture(sub2, rejected_sessions=("b1", "b2"))
    later = ctx2["rejection_time"] + 180.0
    os.utime(ctx2["training"] / "vision_attempt.json", (later, later))
    res2 = mlr.plan_migration(sub2)
    assert res2["proven"] is False
    assert res2["reason"] == "attempt_time_mismatch"

    sub3 = tmp_path / "manifest_after_rejection"
    ctx3 = _build_fixture(sub3, rejected_sessions=("b1",))
    att3_path = ctx3["training"] / "vision_attempt.json"
    att3 = json.loads(att3_path.read_text(encoding="utf8"))
    att3["sessions/b1/manifest.jsonl"][1] = int((ctx3["rejection_time"] + 60.0) * 1_000_000_000)
    att3_path.write_text(json.dumps(att3), encoding="utf8")
    os.utime(att3_path, (ctx3["rejection_time"] + 0.005, ctx3["rejection_time"] + 0.005))
    res3 = mlr.plan_migration(sub3)
    assert res3["proven"] is False
    assert res3["reason"] == "attempt_manifest_after_rejection"

    sub4 = tmp_path / "traversal_key"
    ctx4 = _build_fixture(sub4, rejected_sessions=("b1",))
    att4_path = ctx4["training"] / "vision_attempt.json"
    att4 = json.loads(att4_path.read_text(encoding="utf8"))
    att4["sessions/../evil/manifest.jsonl"] = [10, int(ctx4["accepted_time"] * 1_000_000_000)]
    att4_path.write_text(json.dumps(att4), encoding="utf8")
    os.utime(att4_path, (ctx4["rejection_time"] + 0.005, ctx4["rejection_time"] + 0.005))
    res4 = mlr.plan_migration(sub4)
    assert res4["proven"] is False
    assert res4["reason"] == "invalid_attempt_entry"


def test_refuses_when_all_candidates_changed_or_excluded(tmp_path):
    ctx = _build_fixture(tmp_path, rejected_sessions=("b1",))
    m_path = ctx["training"] / "sessions" / "b1" / "manifest.jsonl"
    st = m_path.stat()
    m_path.write_text(m_path.read_text(encoding="utf8") + "changed\n", encoding="utf8")
    os.utime(m_path, ns=(st.st_atime_ns, st.st_mtime_ns))

    res = mlr.apply_migration(tmp_path)
    assert res["proven"] is False
    assert res["applied"] is False
    assert res["reason"] == "no_proven_sessions"
    assert res["counts"]["excluded_changed_or_missing_sessions"] == 1
    assert not (ctx["policy"] / "vision_quarantine.json").exists()


def test_feedback_sessions_migrated_and_unattributed_legacy_feedback_refused(tmp_path):
    sub1 = tmp_path / "with_fb_split"
    ctx1 = _build_fixture(
        sub1,
        rejected_sessions=("b1",),
        prior_fb_train=("api_old_train",),
        prior_fb_eval=("api_old_eval",),
        rejected_fb=("api_bad_1", "api_bad_2"),
        newer_fb=("api_newer_1",),
    )
    res1 = mlr.apply_migration(sub1)
    assert res1["proven"] is True
    assert res1["applied"] is True
    loaded = vb._read_quarantine(ctx1["policy"])
    batch = loaded["batches"][0]
    assert batch["sessions"] == ["b1"]
    assert batch["feedback_sessions"] == ["api_bad_1", "api_bad_2"]
    assert batch["id"] == vb._batch_id(["b1"], ["api_bad_1", "api_bad_2"])
    assert res1["counts"]["excluded_prior_feedback"] == 2
    assert res1["counts"]["excluded_newer_feedback"] == 1

    sub2 = tmp_path / "unattributed_legacy_fb"
    _build_fixture(
        sub2,
        rejected_sessions=("b1",),
        rejected_fb=("api_ambiguous",),
        legacy_feedback_frames=50,
    )
    res2 = mlr.plan_migration(sub2)
    assert res2["proven"] is False
    assert res2["reason"] == "unattributed_prior_feedback"


def test_works_without_exam_adoptions_field_using_prior_exam_history_match(tmp_path):
    ctx = _build_fixture(tmp_path, rejected_sessions=("b1",), include_exam_adoptions=False)
    res = mlr.plan_migration(tmp_path)
    assert res["proven"] is True
    assert res["quarantine_payload"]["batches"][0]["sessions"] == ["b1"]
    assert res["quarantine_payload"]["batches"][0]["rejected_baselines"] == [ctx["sha"]]


def test_default_cli_human_summary_is_dry_run_and_refuses_duplicate_casefolded_attempt_entries(tmp_path, capsys):
    ctx = _build_fixture(tmp_path, rejected_sessions=("b1", "b2"), newer_sessions=("n1",))
    before = _snapshot_tree(tmp_path)

    code = mlr.main(["--base", str(tmp_path)])
    text = capsys.readouterr().out
    assert code == 0
    assert "Mode: DRY-RUN" in text
    assert "Dry-run only: no files were created or modified." in text
    assert "Proven: sessions=2 feedback_sessions=0" in text
    assert _snapshot_tree(tmp_path) == before
    assert not (ctx["policy"] / "vision_quarantine.json").exists()

    att_path = ctx["training"] / "vision_attempt.json"
    att = json.loads(att_path.read_text(encoding="utf8"))
    att["sessions/B1/manifest.jsonl"] = list(att["sessions/b1/manifest.jsonl"])
    att_path.write_text(json.dumps(att), encoding="utf8")
    os.utime(att_path, (ctx["rejection_time"] + 0.005, ctx["rejection_time"] + 0.005))

    res = mlr.plan_migration(tmp_path)
    assert res["proven"] is False
    assert res["reason"] == "duplicate_attempt_entry"
