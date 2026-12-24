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

    # Catastrophic single-metric collapse must still be rejected even if composite is close
    collapsed = _metrics(
        active_accuracy=0.50,
        attack_precision=0.57,
        attack_recall=0.70,
        dodge_recall=0.10,  # dropped by 0.16 (> 0.10 tolerance)
        cursor_error=0.24,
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
