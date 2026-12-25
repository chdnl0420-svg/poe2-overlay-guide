from pathlib import Path
import json

from play_runtime.vision_route_policy import (
    ROUTE_ACTION_DIM,
    ROUTE_ACTION_SCHEMA,
    ROUTE_INPUT_SCHEMA,
    ROUTE_OBS_DIM,
    RouteCandidateMetrics,
    RoutePolicyWorker,
    evaluate_route_candidate,
    load_route_policy,
    summarize_route_progress,
    summarize_town_automation_progress,
)

MODEL_HASH = "a" * 64


def _obs(val: float = 0.5):
    return [val] * ROUTE_OBS_DIM


def _mask(*indices):
    m = [False] * ROUTE_ACTION_DIM
    for idx in indices:
        m[idx] = True
    return m


def test_single_legal_direction_is_forced_and_not_learnable(tmp_path):
    worker = RoutePolicyWorker(tmp_path, MODEL_HASH)
    res = worker.request({"op": "route_act", "obs": _obs(), "mask": _mask(3)})
    assert res["ok"] is True
    assert res["action"] == 3
    assert res["learnable"] is False
    assert res["legal_count"] == 1

    # Trying to learn from a forced single-direction decision must be rejected
    learn = worker.request(
        {
            "op": "route_learn",
            "decisions": [
                {
                    "obs": _obs(),
                    "mask": _mask(3),
                    "next_obs": _obs(0.6),
                    "action": 3,
                    "old_logprob": res["old_logprob"],
                    "policy_id": res["policy_id"],
                }
            ],
            "rewards": [{"reward": 1.0}],
        }
    )
    assert learn == {"ok": False}


def test_route_act_learn_persists_policy_with_sha256_and_changes_probability(tmp_path):
    worker = RoutePolicyWorker(tmp_path, MODEL_HASH)
    mask = _mask(0, 2, 5)
    act = worker.request({"op": "route_act", "obs": _obs(0.4), "mask": mask})
    assert act["ok"] is True
    assert act["learnable"] is True
    assert act["legal_count"] == 3
    assert mask[act["action"]] is True

    learn = worker.request(
        {
            "op": "route_learn",
            "decisions": [
                {
                    "obs": _obs(0.4),
                    "mask": mask,
                    "next_obs": _obs(0.5),
                    "action": act["action"],
                    "old_logprob": act["old_logprob"],
                    "policy_id": act["policy_id"],
                }
            ],
            "rewards": [{"reward": 1.5}],
        }
    )
    assert learn["ok"] is True
    assert learn["after"] > learn["before"]
    assert learn["policy_id"] != act["policy_id"]

    # Policy file is isolated under ppo_route_experiment and passes SHA256 reload
    policy_path = tmp_path / "ppo_route_experiment" / MODEL_HASH / "policy.json"
    assert policy_path.is_file()
    reloaded = load_route_policy(policy_path, MODEL_HASH)
    assert reloaded.policy_id == learn["policy_id"]

    # Tampering with policy.json must fail SHA256 verification
    raw = json.loads(policy_path.read_text(encoding="utf-8"))
    raw["actor_bias"][0] += 0.123
    policy_path.write_text(json.dumps(raw), encoding="utf-8")
    try:
        load_route_policy(policy_path, MODEL_HASH)
        assert False, "tampered policy must raise ValueError"
    except ValueError:
        pass


def test_evaluate_route_candidate_enforces_safety_and_sample_gates():
    base = RouteCandidateMetrics(
        eval_set_id="eval_v1",
        sessions=("s1", "s2"),
        sample_count=30,
        new_progress_dist=100.0,
        arrivals=5,
        avg_arrival_sec=18.0,
        loop_ratio=0.15,
        lost_count=2,
        evade_false_penalty=0,
        deaths=0,
        safety_regressions=0,
        input_guard_failures=0,
    )

    good = RouteCandidateMetrics(
        eval_set_id="eval_v1",
        sessions=("s1", "s2"),
        sample_count=30,
        new_progress_dist=140.0,
        arrivals=7,
        avg_arrival_sec=15.0,
        loop_ratio=0.10,
        lost_count=1,
        evade_false_penalty=0,
        deaths=0,
        safety_regressions=0,
        input_guard_failures=0,
    )
    ok = evaluate_route_candidate("h0", "h1", base, good, min_samples=20)
    assert ok.promoted is True
    assert ok.reject_reasons == ()
    assert ok.input_schema == ROUTE_INPUT_SCHEMA
    assert ok.action_schema == ROUTE_ACTION_SCHEMA

    unsafe = RouteCandidateMetrics(
        eval_set_id="eval_v1",
        sessions=("s1", "s2"),
        sample_count=10,
        new_progress_dist=150.0,
        arrivals=8,
        avg_arrival_sec=14.0,
        loop_ratio=0.10,
        lost_count=1,
        evade_false_penalty=0,
        deaths=1,
        safety_regressions=1,
        input_guard_failures=1,
    )
    bad = evaluate_route_candidate("h0", "h2", base, unsafe, min_samples=20)
    assert bad.promoted is False
    for expected in ("insufficient_samples", "safety_regression", "death_increase", "input_guard_failure"):
        assert expected in bad.reject_reasons


def test_summarize_route_progress_and_learning_page_display(tmp_path):
    import importlib.util
    import sys
    from unittest.mock import Mock, patch

    training_root = tmp_path / "training"
    model_dir = tmp_path / "vision-policy"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "candidate.pt").touch()

    # Empty state returns has_data=False and keeps exam_summary hidden/empty
    empty_summary = summarize_route_progress(training_root)
    assert empty_summary["has_data"] is False
    assert empty_summary["total_learns"] == 0
    assert empty_summary["promotion_status"] == "표본 부족 대기"

    # Generate 2 real learns (1 positive reward, 1 negative reward)
    worker = RoutePolicyWorker(training_root, MODEL_HASH)
    mask = _mask(0, 2, 5)
    act1 = worker.request({"op": "route_act", "obs": _obs(0.3), "mask": mask})
    l1 = worker.request({
        "op": "route_learn",
        "decisions": [{"obs": _obs(0.3), "mask": mask, "next_obs": _obs(0.4), "action": act1["action"], "old_logprob": act1["old_logprob"], "policy_id": act1["policy_id"]}],
        "rewards": [{"reward": 0.5}],
    })
    act2 = worker.request({"op": "route_act", "obs": _obs(0.6), "mask": mask})
    l2 = worker.request({
        "op": "route_learn",
        "decisions": [{"obs": _obs(0.6), "mask": mask, "next_obs": _obs(0.5), "action": act2["action"], "old_logprob": act2["old_logprob"], "policy_id": act2["policy_id"]}],
        "rewards": [{"reward": -0.2}],
    })
    assert l1["ok"] and l2["ok"]

    status_file = training_root / "vision_session_status.json"
    status_file.write_text(json.dumps({
        "route": {
            "decisions": 20,
            "acks": 18,
            "learns": 2,
            "arrivals": 1,
            "best_cost": 2.4142,
            "last_policy_id": l2["policy_id"],
        }
    }), encoding="utf-8")

    # Add town automation logs (atlas + trade)
    atlas_dir = training_root / "atlas_mapping_experiment"
    atlas_dir.mkdir(parents=True, exist_ok=True)
    (atlas_dir / "session.jsonl").write_text(
        json.dumps({"completed": True, "reward": 1.0}) + "\n",
        encoding="utf-8",
    )
    trade_dir = training_root / "trade_upgrade_experiment"
    trade_dir.mkdir(parents=True, exist_ok=True)
    (trade_dir / "session.jsonl").write_text(
        json.dumps({"step": "upgraded_bow_equipped", "reward": 1.0, "completed": True})
        + "\n"
        + json.dumps({"step": "market_sale_currency", "reward": 5.0, "exalted_equiv": 10.0})
        + "\n"
        + json.dumps({"step": "unsafe_blocked", "reward": -1.0, "unsafe_blocked": True})
        + "\n",
        encoding="utf-8",
    )

    summary = summarize_route_progress(training_root, status_path=status_file)
    assert summary["has_data"] is True
    assert summary["total_learns"] == 2
    assert summary["positive_ratio"] == 0.5
    assert summary["penalty_ratio"] == 0.5
    assert summary["policy_valid"] is True
    assert summary["latest_policy_id"] == l2["policy_id"]
    assert summary["best_cost"] == 2.4142
    assert summary["arrivals"] == 1
    assert summary["promotion_status"] == "표본 부족 대기"

    town = summarize_town_automation_progress(training_root)
    assert town["has_data"] is True
    assert town["completed_cycles"] == 2
    assert town["total_score"] == 6.0
    assert town["blocked_count"] == 1
    assert town["earned_exalted_equiv"] == 10.0

    from play_runtime.vision_route_policy import format_route_summary_lines
    formatted = "\n".join(format_route_summary_lines(training_root, status_path=status_file))
    assert "길찾기 학습 2회" in formatted
    assert "2.41" in formatted
    assert "승격" in formatted
    assert "마을 자동화" in formatted
    assert "10.00엑잘" in formatted

    # Real Qt LearningPage check when PySide6 is available (UI Python 3.14 env)
    if importlib.util.find_spec("PySide6") is not None:
        from PySide6.QtWidgets import QApplication
        from play_runtime.learning_page import LearningPage

        app = QApplication.instance() or QApplication(["route-summary", "-platform", "offscreen"])
        api = Mock()
        api.bridge.available.return_value = True
        api.bridge.model_ready.return_value = False
        with patch.dict(sys.modules, {
            "play_runtime.vision_bridge": api.bridge,
            "play_runtime.vision_teacher": api.teacher,
            "play_runtime.vision_judge": api.judge,
            "play_runtime.vision_session": api.session,
        }):
            page = LearningPage(lambda: False, training_root)
            try:
                page._refresh_exam_summary()
                app.processEvents()
                txt = page.exam_summary.text()
                assert "길찾기 학습 2회" in txt
                assert "2.41" in txt
                assert "승격" in txt
                assert "마을 자동화" in txt
            finally:
                page.shutdown()
                page.close()
                page.deleteLater()
                app.processEvents()

