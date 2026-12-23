import json
from pathlib import Path
import pytest

from play_runtime import vision_bridge, vision_exam


def _import_torch_and_policy():
    torch = pytest.importorskip("torch")
    from play_runtime import vision_policy
    return torch, vision_policy


def test_expand_safe_init_preserves_existing_predictions_and_suppresses_new_key():
    torch, vp = _import_torch_and_policy()
    torch.manual_seed(7)
    old_keys = ["dodge", "mouse_right", "move_up"]
    new_keys = ["dodge", "mouse_right", "mouse_x1", "move_up"]
    old_head = vp._MotionHead(old_keys).eval()
    expanded = vp._expand(old_head, old_keys, new_keys).eval()

    x = torch.randn(2, 6, vp.DIM + vp._FLOW)
    with torch.no_grad():
        old_out, _ = old_head(x)
        new_out, _ = expanded(x)

    old_indices = [new_keys.index(k) for k in old_keys]
    assert torch.allclose(old_out[..., :-2], new_out[..., old_indices], atol=1e-6)
    assert torch.allclose(old_out[..., -2:], new_out[..., -2:], atol=1e-6)

    x1_idx = new_keys.index("mouse_x1")
    x1_probs = new_out[..., x1_idx].sigmoid()
    assert float(x1_probs.max().item()) < 0.05
    decoded = vp._decode(new_keys, new_out[0, :, :-2])
    assert int(decoded[:, x1_idx].sum().item()) == 0


def test_composite_renormalizes_when_tuning_dodges_sparse():
    _, vp = _import_torch_and_policy()
    metrics = dict(
        active_frames=100,
        active_accuracy=0.8,
        attacks=20,
        attack_precision=0.5,
        attack_recall=0.5,
        dodges=2,
        dodge_recall=0.0,
        mouse_frames=20,
        cursor_error=0.2,
    )
    # Default min_dodges=1 keeps 20% dodge weight
    full = vp._composite(metrics)
    assert full["dodge_uncertain"] is False
    expected_full = (40 * 0.8 + 25 * 0.5 + 20 * 0.0 + 15 * 0.8) / 100 * 100
    assert full["score"] == round(expected_full, 2)

    # Tuning min_dodges=5 excludes sparse dodge and renormalizes across 80 weight
    sparse = vp._composite(metrics, min_dodges=5)
    assert sparse["dodge_uncertain"] is True
    expected_sparse = (40 * 0.8 + 25 * 0.5 + 15 * 0.8) / 80 * 100
    assert sparse["score"] == round(expected_sparse, 2)


def test_select_tuning_sessions_caps_single_long_session(tmp_path):
    _, vp = _import_torch_and_policy()
    sessions = []
    # 1 very long session (100 frames) + 9 short sessions (10 frames each) = 190 frames total
    # target_frames = 38.0 -> 35% cap = 13 frames -> long session must not monopolize tuning
    for idx, count in enumerate([100] + [10] * 9):
        folder = tmp_path / f"sess_{idx:02d}"
        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True)
        lines = []
        for f in range(count):
            img = frames_dir / f"f_{f:04d}.jpg"
            img.write_bytes(b"jpg")
            actions = ["move_up"]
            if f == 0:
                actions.append("mouse_right")
            if f == 1 and idx in (1, 2, 3, 4):
                actions.append("dodge")
            lines.append(json.dumps({"t": float(f) * 0.1, "frame": f"frames/{img.name}", "actions": actions, "cursor": [0.5, 0.5]}))
        (folder / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf8")
        sessions.append(folder)

    fit, tuning = vp._select_tuning_sessions(sessions)
    tuning_names = {p.name for p in tuning}
    assert "sess_00" not in tuning_names
    assert len(tuning) >= 2
    assert len(fit) >= 1


def test_vision_exam_diagnostics_and_diff():
    truth = [
        ["move_up"],
        ["move_up", "mouse_right"],
        ["move_down"],
        [],
    ]
    prev_preds = [
        ["move_up"],
        ["move_up", "mouse_right"],
        ["move_down"],
        [],
    ]
    cand_preds = [
        ["move_up", "mouse_x1"],
        ["move_up"],
        ["move_down"],
        ["mouse_x1"],
    ]
    diag = vision_exam._frame_diagnostics(truth, cand_preds)
    assert diag["extra_key_only"] == 1
    assert diag["missing_key_only"] == 1
    assert diag["extra_key_breakdown"] == {"mouse_x1": 1}
    assert diag["per_key"]["mouse_x1"]["fp"] == 2
    assert diag["per_key"]["mouse_x1"]["tp"] == 0

    diff = vision_exam._compare_exam_predictions(
        truth,
        prev_preds,
        cand_preds,
        ["move_up", "move_down", "mouse_right"],
        ["move_up", "move_down", "mouse_right", "mouse_x1"],
    )
    assert diff["exact_match_prev"] == 3
    assert diff["exact_match_cand"] == 1
    assert diff["exact_match_delta"] == -2
    assert diff["new_keys"] == ["mouse_x1"]
    assert diff["new_key_only_false_positives"] == 1
    assert diff["new_key_false_positive_frames"] == 2


def test_save_attempt_report_statuses_and_quarantine_separation(tmp_path):
    policy_dir = tmp_path / "vision-policy"
    sample_report = dict(
        sha256="a" * 64,
        validation_mode="human_imitation",
        best_epoch=7,
        epoch_scores=[{"epoch": 7, "score": 45.0}],
        regression_reasons=[{"gate": "exam", "detail": "exam 44.79->40.37"}],
        diagnostic_regression_reasons=[],
        prior_baseline={"exam_score": 44.79},
        train_frames=1000,
        tuning_frames=200,
        keys=["dodge", "mouse_right", "mouse_x1"],
        prior_keys=["dodge", "mouse_right"],
        added_keys=["mouse_x1"],
        incremental={"baseline_sha256": "b" * 64},
        exam={"exam_id": "fc84c2d8", "score": 40.37, "exam_diff": {"exact_match_delta": -10}},
    )

    path = vision_bridge._save_attempt_report(
        policy_dir,
        sample_report,
        status="rejected_regression",
        accepted=False,
        regressed=True,
        teacher=True,
    )
    assert path.is_file()
    saved = json.loads(path.read_text(encoding="utf8"))
    assert saved["status"] == "rejected_regression"
    assert saved["regressed"] is True
    assert saved["accepted"] is False
    assert saved["best_epoch"] == 7
    assert saved["keys"]["added"] == ["mouse_x1"]
    assert saved["exam_diff"] == {"exact_match_delta": -10}

    # Cancelled and failed_error must not create quarantine records
    for st in ("cancelled", "failed_error"):
        p = vision_bridge._save_attempt_report(
            policy_dir,
            None,
            status=st,
            accepted=False,
            regressed=False,
            teacher=False,
            error_detail="train:RuntimeError" if st == "failed_error" else None,
        )
        data = json.loads(p.read_text(encoding="utf8"))
        assert data["status"] == st
        assert data["regressed"] is False
    assert not (policy_dir / vision_bridge._QUARANTINE_FILE).exists()
