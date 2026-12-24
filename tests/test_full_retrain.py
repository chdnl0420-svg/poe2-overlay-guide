from pathlib import Path

from play_runtime import full_retrain


def _make_sessions(root: Path, names):
    dirs = []
    for name in names:
        d = root / "field" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.jsonl").write_text('{"frame": 1}\n', encoding="utf-8")
        dirs.append(d)
    return dirs


def test_from_scratch_backs_up_candidate_and_trains_all(tmp_path):
    root = tmp_path / "recordings"
    policy_dir = tmp_path / "vision-policy"
    policy_dir.mkdir(parents=True)
    (policy_dir / "candidate.pt").write_bytes(b"old-model")
    _make_sessions(root, ["s1", "s2", "s3", "s4"])

    seen = []

    def fake_train(batch, pdir):
        seen.append([b.name for b in batch])
        return {"promoted": True, "fixed_score": 0.81, "composite_score": 0.79}

    res = full_retrain.run_full_retrain(
        root,
        policy_dir,
        mode="from_scratch",
        batch_size=2,
        min_bisect=1,
        train_fn=fake_train,
    )

    backups = list(policy_dir.glob("candidate.backup.*.pt"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == b"old-model"
    assert not (policy_dir / "candidate.pt").exists()
    assert seen == [["s1", "s2"], ["s3", "s4"]]
    assert res["status"] == "completed"
    assert res["progress_pct"] == 100
    assert res["adopted_sessions"] == 4
    assert res["discarded_sessions"] == 0
    assert res["fixed_score"] == 0.81


def test_resume_keeps_candidate_and_skips_processed(tmp_path):
    root = tmp_path / "recordings"
    policy_dir = tmp_path / "vision-policy"
    policy_dir.mkdir(parents=True)
    (policy_dir / "candidate.pt").write_bytes(b"keep-me")
    _make_sessions(root, ["s1", "s2", "s3", "s4"])

    full_retrain.write_retrain_progress(
        policy_dir,
        {
            "status": "stopped",
            "mode": "resume",
            "processed_session_names": ["s1", "s2"],
            "adopted_sessions": 2,
            "discarded_sessions": 0,
            "fixed_score": 0.75,
            "composite_score": 0.74,
        },
    )

    seen = []

    def fake_train(batch, pdir):
        seen.append([b.name for b in batch])
        return {"promoted": True, "fixed_score": 0.82, "composite_score": 0.80}

    res = full_retrain.run_full_retrain(
        root,
        policy_dir,
        mode="resume",
        batch_size=2,
        min_bisect=1,
        train_fn=fake_train,
    )

    assert (policy_dir / "candidate.pt").read_bytes() == b"keep-me"
    assert seen == [["s3", "s4"]]
    assert res["adopted_sessions"] == 4
    assert res["processed_sessions"] == 4
    assert res["fixed_score"] == 0.82


def test_bisect_splits_failed_batch_and_isolates_bad_sessions(tmp_path):
    root = tmp_path / "recordings"
    policy_dir = tmp_path / "vision-policy"
    _make_sessions(root, ["good1", "good2", "bad1", "good3"])

    def fake_train(batch, pdir):
        names = {b.name for b in batch}
        if "bad1" in names:
            return {"promoted": False, "regressed": True}
        return {"promoted": True, "fixed_score": 0.84, "composite_score": 0.81}

    res = full_retrain.run_full_retrain(
        root,
        policy_dir,
        mode="from_scratch",
        batch_size=4,
        min_bisect=1,
        train_fn=fake_train,
    )

    assert res["status"] == "completed"
    assert res["adopted_sessions"] == 3
    assert res["discarded_sessions"] == 1
    assert res["processed_sessions"] == 4


def test_format_retrain_status_and_dead_pid_fallback(tmp_path, monkeypatch):
    policy_dir = tmp_path / "vision-policy"
    full_retrain.write_retrain_progress(
        policy_dir,
        {
            "status": "running",
            "mode": "from_scratch",
            "pid": 99999999,
            "processed_sessions": 5,
            "total_sessions": 10,
            "adopted_sessions": 4,
            "discarded_sessions": 1,
            "fixed_score": 0.8,
            "composite_score": 0.77,
        },
    )
    monkeypatch.setattr(full_retrain, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(
        full_retrain,
        "detect_external_retrain",
        lambda: {
            "status": "running",
            "mode": "external",
            "pid": 124076,
            "external": True,
            "progress_pct": None,
            "processed_sessions": 0,
            "total_sessions": 0,
            "message": "외부 전체 재학습 진행 중 (PID 124076)",
        },
    )

    info = full_retrain.read_retrain_progress(policy_dir, check_external=True)
    assert info is not None
    assert info["status"] == "running"
    assert info["pid"] == 124076

    text, pct, active = full_retrain.format_retrain_status(info)
    assert active is True
    assert pct is None
    assert "124076" in text
