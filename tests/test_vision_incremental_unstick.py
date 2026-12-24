import json
import sys
import types
from pathlib import Path

_STUBBED = []
if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        _torch = types.ModuleType("torch")
        _torch.nn = types.SimpleNamespace(Module=object)
        _torch.no_grad = lambda: (lambda fn: fn)
        _torch.inference_mode = _torch.no_grad
        sys.modules["torch"] = _torch
        sys.modules["torch.nn"] = _torch.nn
        _STUBBED.extend(["torch", "torch.nn"])
if "torchvision" not in sys.modules:
    try:
        import torchvision  # noqa: F401
    except ModuleNotFoundError:
        _tv = types.ModuleType("torchvision")
        _tvm = types.ModuleType("torchvision.models")
        _tvm.mobilenet_v3_small = lambda *a, **kw: None
        _tvm.MobileNet_V3_Small_Weights = object
        _tv.models = _tvm
        sys.modules["torchvision"] = _tv
        sys.modules["torchvision.models"] = _tvm
        _STUBBED.extend(["torchvision", "torchvision.models"])

from play_runtime import vision_bridge, vision_policy

for _mod in _STUBBED:
    sys.modules.pop(_mod, None)


def _metrics(
    *,
    active_accuracy=0.40,
    attack_precision=0.57,
    attack_recall=0.70,
    dodge_recall=0.26,
    cursor_error=0.24,
):
    return dict(
        active_accuracy=active_accuracy,
        attack_precision=attack_precision,
        attack_recall=attack_recall,
        dodge_recall=dodge_recall,
        cursor_error=cursor_error,
        active_frames=1000,
        attacks=400,
        dodges=50,
        mouse_frames=500,
    )


def test_regressed_allows_composite_improvement_with_small_tradeoff():
    old = _metrics(
        active_accuracy=0.40,
        attack_precision=0.57,
        attack_recall=0.70,
        dodge_recall=0.26,
        cursor_error=0.2468,
    )
    # Overall composite improves strongly (active_accuracy +4%, attack_recall +8%)
    # with tiny precision (-0.01) and cursor_error (+0.002) tradeoff
    improved = _metrics(
        active_accuracy=0.44,
        attack_precision=0.56,
        attack_recall=0.78,
        dodge_recall=0.26,
        cursor_error=0.2488,
    )
    assert vision_policy._regressed(old, improved) is False

    # Genuine overall drop must still be rejected
    worse = _metrics(
        active_accuracy=0.35,
        attack_precision=0.55,
        attack_recall=0.65,
        dodge_recall=0.20,
        cursor_error=0.26,
    )
    assert vision_policy._regressed(old, worse) is True

    # Catastrophic active_accuracy collapse must still be rejected even if composite is close
    collapsed = _metrics(
        active_accuracy=0.33,  # dropped by 0.07 (> 0.05 tolerance)
        attack_precision=0.70,
        attack_recall=0.85,
        dodge_recall=0.50,
        cursor_error=0.20,
    )
    assert vision_policy._regressed(old, collapsed) is True


def test_plan_incremental_unsticks_legacy_quarantine_and_prevents_infinite_retry(tmp_path: Path):
    root = tmp_path / "training"
    model_dir = tmp_path / "vision-policy"
    (root / "sessions" / "s_old").mkdir(parents=True)
    (root / "sessions" / "s_quarantined").mkdir(parents=True)
    model_dir.mkdir(parents=True)

    baseline_sha = "a" * 64
    prior = {
        "sha256": baseline_sha,
        "train_sessions": ["s_old"],
        "validation_sessions": [],
        "promoted": False,
    }
    (model_dir / "metrics.json").write_text(json.dumps(prior), encoding="utf8")

    # Legacy quarantine entry rejected under old bare baseline_sha (before v2_composite)
    legacy_quarantine = {
        "version": 1,
        "batches": [
            {
                "id": "batch_legacy",
                "sessions": ["s_quarantined"],
                "feedback_sessions": [],
                "rejected_baselines": [baseline_sha],
                "reason": "regressed",
            }
        ],
    }
    (model_dir / "vision_quarantine.json").write_text(json.dumps(legacy_quarantine), encoding="utf8")

    training = [root / "sessions" / "s_old", root / "sessions" / "s_quarantined"]
    plan = vision_policy._plan_incremental(root, training, [], [], prior, manual=False)
    assert plan["mode"] == "deferred_retry"
    assert plan["skip_reason"] is None
    assert plan["retry_batch_id"] == "batch_legacy"
    assert [p.name for p in plan["active_human"]] == ["s_quarantined"]

    # If it STILL regresses under v2_composite, _record_rejection records the versioned tag
    # so subsequent runs skip with deferred_already_retried instead of looping forever.
    report = {
        "incremental": {
            "mode": "deferred_retry",
            "baseline_sha256": baseline_sha,
            "retry_batch_id": "batch_legacy",
            "attempt_sessions": ["s_quarantined"],
            "attempt_feedback_sessions": [],
        }
    }
    vision_bridge._record_rejection(model_dir, report, "regressed")

    plan_after = vision_policy._plan_incremental(root, training, [], [], prior, manual=False)
    assert plan_after["mode"] == "skip"
    assert plan_after["skip_reason"] == "deferred_already_retried"


def test_record_rejection_bisects_large_batch_and_quarantines_small_chunk(tmp_path: Path):
    root = tmp_path / "training"
    model_dir = tmp_path / "vision-policy"
    model_dir.mkdir(parents=True)
    baseline_sha = "b" * 64
    prior = {
        "sha256": baseline_sha,
        "train_sessions": ["s_base"],
        "validation_sessions": [],
        "promoted": False,
    }
    (model_dir / "metrics.json").write_text(json.dumps(prior), encoding="utf8")

    large_sessions = [f"s_{i:03d}" for i in range(40)]
    for name in ["s_base", *large_sessions]:
        (root / "sessions" / name).mkdir(parents=True, exist_ok=True)

    # Large batch (> 16 sessions) rejected -> split into 2 halves of 20 sessions each, immediately retryable
    report_large = {
        "incremental": {
            "mode": "incremental",
            "baseline_sha256": baseline_sha,
            "attempt_sessions": large_sessions,
            "attempt_feedback_sessions": [],
        }
    }
    vision_bridge._record_rejection(model_dir, report_large, "regressed")
    q = json.loads((model_dir / "vision_quarantine.json").read_text(encoding="utf8"))
    assert len(q["batches"]) == 2
    assert len(q["batches"][0]["sessions"]) == 20
    assert len(q["batches"][1]["sessions"]) == 20
    assert q["batches"][0]["rejected_baselines"] == []
    assert q["batches"][1]["rejected_baselines"] == []

    training = [root / "sessions" / n for n in ["s_base", *large_sessions]]
    plan_half = vision_policy._plan_incremental(root, training, [], [], prior, manual=False)
    assert plan_half["mode"] == "deferred_retry"
    assert len(plan_half["active_human"]) == 20

    # Small batch (<= 16 sessions) rejected -> NOT split, finally quarantined
    small_dir = tmp_path / "vision-policy-small"
    small_dir.mkdir(parents=True)
    (small_dir / "metrics.json").write_text(json.dumps(prior), encoding="utf8")
    small_sessions = [f"s_{i:03d}" for i in range(12)]
    report_small = {
        "incremental": {
            "mode": "incremental",
            "baseline_sha256": baseline_sha,
            "attempt_sessions": small_sessions,
            "attempt_feedback_sessions": [],
        }
    }
    vision_bridge._record_rejection(small_dir, report_small, "regressed")
    q_small = json.loads((small_dir / "vision_quarantine.json").read_text(encoding="utf8"))
    assert len(q_small["batches"]) == 1
    assert len(q_small["batches"][0]["sessions"]) == 12
    assert f"{baseline_sha}:{vision_bridge._REGRESSION_POLICY_VERSION}" in q_small["batches"][0]["rejected_baselines"]


def test_balanced_human_regressed_allows_small_drop_for_large_gain_and_blocks_steep_drop():
    from play_runtime import vision_policy as vp

    old = dict(
        active_frames=100,
        active_accuracy=0.60,
        attacks=40,
        attack_precision=0.60,
        attack_recall=0.60,
        dodges=10,
        dodge_recall=0.50,
        mouse_frames=100,
        cursor_error=0.10,
    )
    # 1. composite 크게 상승(+4.5점), exam 소폭 하락(-1.0점 <= 1.5점) -> 평균 상승 -> 합격(False)
    new_gain = dict(old, active_accuracy=0.68, attack_precision=0.66, attack_recall=0.66)
    exam_small_drop = {"previous_score": 50.0, "score": 49.0, "regressed": True}
    assert vp._balanced_human_regressed(old, new_gain, exam_small_drop) is False

    # 2. exam이 1.5점 초과 급락(-2.0점) -> 평균이 올라도 탈락(True)
    exam_steep_drop = {"previous_score": 50.0, "score": 48.0, "regressed": True}
    assert vp._balanced_human_regressed(old, new_gain, exam_steep_drop) is True

    # 3. 핵심 안전 가드(active_accuracy -0.06 급락) -> exam이 크게 올라도 탈락(True)
    new_unsafe = dict(old, active_accuracy=0.54)
    exam_big_gain = {"previous_score": 50.0, "score": 60.0, "regressed": False}
    assert vp._balanced_human_regressed(old, new_unsafe, exam_big_gain) is True
