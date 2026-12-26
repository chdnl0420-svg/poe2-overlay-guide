import pytest

from play_runtime.vision_exit_rl import VisionExitPolicyRL, ZoneExitLabel
from play_runtime.vision_meta_rl import MetaRLRuntime, MetaStateFeatures


def decide_exit(policy, now):
    return policy.decide(None, zone_kind="field", combat_engaged=False,
                         idle_combat_sec=25, revisit_penalties=4, now_mono=now,
                         detected_labels=[ZoneExitLabel(0.48, 0.21, 0.91, 0.27)],
                         deterministic=True)


def test_exit_evidence(tmp_path):
    policy = VisionExitPolicyRL(tmp_path, model_hash="abc123")
    evidence = dict(event_id="zone1", verified=True, kind="zone_transition")
    for now, action, event, expected in [
        (10, None, evidence, None),
        (20, "click_exit", None, None),
        (30, "click_exit", dict(evidence, died=True), None),
        (40, "click_exit", evidence, 0.9),
        (50, "click_exit", evidence, None),
    ]:
        assert decide_exit(policy, now).action_name == "click_exit"
        assert policy.observe_outcome(None, now_mono=now+2, loading_screen_seen=True,
                                      executed_action=action, reward_evidence=event) == (expected, True)
    assert policy.learns == policy.transitions == 1
    restored = VisionExitPolicyRL(tmp_path, model_hash="abc123")
    for actual, expected in zip(restored.W, policy.W):
        assert actual == pytest.approx(expected, abs=1e-6)
    assert restored.learns == restored.transitions == restored.attempts == 0


def test_skip(tmp_path):
    policy = VisionExitPolicyRL(tmp_path, model_hash="abc123")
    policy.b = [-1, 1]
    assert decide_exit(policy, 10).action_name == "skip"
    assert policy.learns == 0


def test_meta_evidence(tmp_path):
    rt = MetaRLRuntime(tmp_path, model_hash="abc123", seed=42)
    state = MetaStateFeatures(False, True, .4, .9, 0, True, .7, .9, .8)
    for kwargs in [{}, dict(stalled=True), dict(currency_delta_exalted=8), dict(deaths_delta=1),
                   dict(credited_axis="combat_rl", event_id="timer", stalled=True, currency_delta_exalted=8),
                   dict(progress_reward=.5, credited_axis="build_research_rl", event_id="other"),
                   dict(progress_reward=.5, credited_axis="combat_rl", event_id=" ")]:
        assert rt.decide(state, greedy=True).selected_axis == "combat_rl"
        before = rt.snapshot()
        assert rt.observe_outcome(**kwargs) is None
        assert rt.snapshot() == before
    for fresh in (True, False):
        axis = rt.decide(state, greedy=True).selected_axis
        result = rt.observe_outcome(progress_reward=.5, credited_axis=axis, event_id="kill1")
        assert (result is not None) == fresh
    assert rt.snapshot()["learns"] == 1
