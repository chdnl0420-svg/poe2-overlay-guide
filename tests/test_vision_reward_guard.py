"""Focused offline TDD tests for play_runtime.vision_reward_guard."""
import copy
import json

import numpy as np
import pytest

from play_runtime.vision_reward_guard import guarded_reward


def _make_mask(seed: int, *, shape=(16, 242), count: int = 180) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=np.bool_)
    flat = rng.choice(mask.size, size=count, replace=False)
    mask.ravel()[flat] = True
    return mask


def _jitter_mask(mask: np.ndarray, *, flips: int = 4, seed: int = 999) -> np.ndarray:
    """Flip a small number of pixels without exceeding 5% mask XOR."""
    rng = np.random.default_rng(seed)
    out = mask.copy()
    ones = np.flatnonzero(out)
    zeros = np.flatnonzero(~out)
    drop = flips // 2
    add = flips - drop
    if drop:
        out.ravel()[rng.choice(ones, size=drop, replace=False)] = False
    if add:
        out.ravel()[rng.choice(zeros, size=add, replace=False)] = True
    return out


def _bar(mask: np.ndarray, width: int, anchor=(40, 24, 10)):
    return (anchor, mask, width)


def _roundtrip(state: dict) -> dict:
    raw = json.dumps(state, allow_nan=False)
    assert len(raw) < 16384
    return json.loads(raw)


def test_weak_hit_spam_earns_no_more_than_single_hit_same_damage():
    mask = _make_mask(1)
    single_state = {}
    single = guarded_reward(
        single_state,
        category="attack",
        outcome="success",
        strength=1,
        t=1.0,
        before_bar=_bar(mask, 200),
        after_bar=_bar(mask, 160),
    )
    assert single is not None and 0.0 < single <= 1.0

    spam_state = {}
    rewards = []
    width = 200
    for i in range(10):
        # Even with inflated judge strength=3 and slight jitter on every weak hit.
        before_m = _jitter_mask(mask, flips=4, seed=100 + i)
        after_m = _jitter_mask(before_m, flips=2, seed=200 + i)
        r = guarded_reward(
            spam_state,
            category="attack" if i % 2 == 0 else "skill",
            outcome="success",
            strength=3,
            t=1.0 + i * 0.4,
            before_bar=_bar(before_m, width),
            after_bar=_bar(after_m, width - 4),
        )
        assert r is not None and 0.0 < r < single
        rewards.append(r)
        width -= 4

    assert sum(rewards) <= single
    assert sum(rewards) == pytest.approx(single, abs=1e-4)


def test_healing_rebound_loop_earns_zero_until_new_low_water():
    mask = _make_mask(2)
    state = {}

    r1 = guarded_reward(
        state,
        category="attack",
        outcome="success",
        strength=2,
        t=1.0,
        before_bar=_bar(mask, 200),
        after_bar=_bar(mask, 150),
    )
    assert r1 is not None and r1 > 0.0

    # Enemy heals back to 200 and takes repeated hits down to 150 or 160: zero reward.
    for i, (bw, aw) in enumerate([(200, 160), (195, 150), (200, 150), (180, 152)]):
        assert guarded_reward(
            state,
            category="skill" if i % 2 else "attack",
            outcome="success",
            strength=3,
            t=2.0 + i,
            before_bar=_bar(_jitter_mask(mask, flips=4, seed=300 + i), bw),
            after_bar=_bar(_jitter_mask(mask, flips=4, seed=300 + i), aw),
        ) is None

    # Only the 10px NEW low-water drop (150 -> 140) is credited, NOT the 60px from 200.
    r2 = guarded_reward(
        state,
        category="attack",
        outcome="success",
        strength=3,
        t=8.0,
        before_bar=_bar(mask, 200),
        after_bar=_bar(mask, 140),
    )
    assert r2 is not None and 0.0 < r2 < r1

    single_state = {}
    single = guarded_reward(
        single_state,
        category="attack",
        outcome="success",
        strength=2,
        t=1.0,
        before_bar=_bar(mask, 200),
        after_bar=_bar(mask, 140),
    )
    assert single is not None
    assert r1 + r2 <= single
    assert r1 + r2 == pytest.approx(single, abs=1e-4)


def test_cumulative_target_cap_and_no_unseen_gap_overcredit():
    mask = _make_mask(3)
    state = {}

    # Hit 1: 200 -> 180 (20px)
    r1 = guarded_reward(
        state,
        category="attack",
        outcome="success",
        strength=2,
        t=1.0,
        before_bar=_bar(mask, 200),
        after_bar=_bar(mask, 180),
    )
    # Unseen damage drops enemy to 100 before Hit 2: 100 -> 80 (only 20px attributable)
    r2 = guarded_reward(
        state,
        category="attack",
        outcome="success",
        strength=2,
        t=2.0,
        before_bar=_bar(mask, 100),
        after_bar=_bar(mask, 80),
    )
    assert r1 is not None and r2 is not None
    assert r2 == pytest.approx(r1, abs=1e-4)

    # Full bar drain never exceeds 1.0 total.
    mask2 = _make_mask(4)
    st2 = {}
    total = 0.0
    w = 180
    for i in range(44):
        r = guarded_reward(
            st2,
            category="attack",
            outcome="success",
            strength=3,
            t=1.0 + i * 0.5,
            before_bar=_bar(mask2, w),
            after_bar=_bar(mask2, w - 4),
        )
        if r is not None:
            assert 0.0 < r <= 1.0
            total += r
        w -= 4
    assert 0.0 < total <= 1.0


def test_attack_requires_same_stable_target_and_min_4px_drop_and_no_kill_on_disappear():
    m1 = _make_mask(10)
    m2 = _make_mask(20)
    state = {}

    # Missing bars or disappearance (after_bar=None) -> never award a kill.
    assert guarded_reward(
        state, category="attack", outcome="success", strength=3, t=1.0,
        before_bar=_bar(m1, 120), after_bar=None,
    ) is None
    assert guarded_reward(
        state, category="skill", outcome="success", strength=3, t=2.0,
        before_bar=None, after_bar=_bar(m1, 100),
    ) is None

    # No change or <4px decrease -> rejected.
    for delta in (0, -5, 1, 2, 3):
        assert guarded_reward(
            state, category="attack", outcome="success", strength=3, t=3.0 + abs(delta) * 0.1,
            before_bar=_bar(m1, 150), after_bar=_bar(m1, 150 - delta),
        ) is None

    # Different target between before and after -> rejected.
    assert guarded_reward(
        state, category="attack", outcome="success", strength=3, t=5.0,
        before_bar=_bar(m1, 150), after_bar=_bar(m2, 100),
    ) is None

    # Different anchor between before and after -> rejected.
    assert guarded_reward(
        state, category="attack", outcome="success", strength=3, t=6.0,
        before_bar=_bar(m1, 150, anchor=(40, 24, 10)),
        after_bar=_bar(m1, 100, anchor=(41, 24, 10)),
    ) is None

    # Ambiguous grey-zone target (~75% Jaccard with previously tracked target) -> rejected.
    assert guarded_reward(
        state, category="attack", outcome="success", strength=2, t=7.0,
        before_bar=_bar(m1, 200), after_bar=_bar(m1, 180),
    ) is not None
    ambig = _jitter_mask(m1, flips=52, seed=777)
    assert guarded_reward(
        state, category="attack", outcome="success", strength=2, t=8.0,
        before_bar=_bar(ambig, 200), after_bar=_bar(ambig, 160),
    ) is None

    # Exact 4px decrease on stable target -> accepted.
    r4 = guarded_reward(
        state, category="attack", outcome="success", strength=1, t=9.0,
        before_bar=_bar(m1, 180), after_bar=_bar(m1, 176),
    )
    assert r4 is not None and 0.0 < r4 <= 1.0


def test_target_rotation_preserves_low_water_across_enemies():
    mask_a = _make_mask(31)
    mask_b = _make_mask(32)
    state = {}

    ra1 = guarded_reward(
        state, category="attack", outcome="success", strength=2, t=1.0,
        before_bar=_bar(mask_a, 200), after_bar=_bar(mask_a, 160),
    )
    rb1 = guarded_reward(
        state, category="attack", outcome="success", strength=2, t=2.0,
        before_bar=_bar(mask_b, 200), after_bar=_bar(mask_b, 160),
    )
    assert ra1 is not None and rb1 is not None

    # Rotate back to A (rebounded to 190 -> 160): must still remember A's low-water 160!
    assert guarded_reward(
        state, category="attack", outcome="success", strength=3, t=3.0,
        before_bar=_bar(_jitter_mask(mask_a, flips=4, seed=55), 190),
        after_bar=_bar(_jitter_mask(mask_a, flips=4, seed=55), 160),
    ) is None

    # Rotate back to B with NEW damage below 160 -> credited!
    rb2 = guarded_reward(
        state, category="skill", outcome="success", strength=2, t=4.0,
        before_bar=_bar(mask_b, 160), after_bar=_bar(mask_b, 140),
    )
    assert rb2 is not None and rb2 > 0.0


def test_action_rotation_and_cooldown_spam_across_batches():
    state = {}

    # First verified evasion succeeds.
    r1 = guarded_reward(
        state, category="dodge", outcome="success", strength=2, t=10.0, evasion="roll",
    )
    assert r1 == pytest.approx(2 / 3)

    # Rotating evasion categories within cooldown (even after JSON roundtrip / new batch) -> blocked.
    state = _roundtrip(state)
    assert guarded_reward(
        state, category="move left", outcome="success", strength=3, t=10.5, evasion="walk",
    ) is None
    assert guarded_reward(
        state, category="escape_shot", outcome="success", strength=3, t=11.0, evasion="escape_shot",
    ) is None
    assert guarded_reward(
        state, category="move right up while attacking", outcome="success", strength=3, t=11.5, evasion="walk",
    ) is None

    # After cooldown elapses -> next distinct threat evasion succeeds.
    state = _roundtrip(state)
    r2 = guarded_reward(
        state, category="move down left while attacking", outcome="success", strength=3, t=14.0, evasion="walk",
    )
    assert r2 == pytest.approx(1.0)

    # Penalty rotation within cooldown -> blocked; after cooldown -> allowed.
    p1 = guarded_reward(
        state, category="dodge", outcome="failure", strength=2, t=14.5, evasion="roll",
    )
    assert p1 == pytest.approx(-2 / 3)
    state = _roundtrip(state)
    assert guarded_reward(
        state, category="move up", outcome="failure", strength=3, t=15.0, evasion="walk",
    ) is None
    assert guarded_reward(
        state, category="attack", outcome="failure", strength=3, t=15.5,
    ) is None
    assert guarded_reward(
        state, category="idle_evade", outcome="failure", strength=3, t=16.0,
    ) is None

    p2 = guarded_reward(
        state, category="idle_evade", outcome="failure", strength=1, t=18.5,
    )
    assert p2 == pytest.approx(-1 / 3)


def test_duplicate_backward_time_and_noop_rejection():
    mask = _make_mask(40)
    state = {}

    r1 = guarded_reward(
        state, category="dodge", outcome="success", strength=2, t=20.0, evasion="roll",
    )
    assert r1 is not None

    # Exact duplicate timestamp -> rejected.
    assert guarded_reward(
        state, category="dodge", outcome="success", strength=2, t=20.0, evasion="roll",
    ) is None
    # Even a different category at exact same emitted timestamp -> rejected.
    assert guarded_reward(
        state, category="attack", outcome="success", strength=2, t=20.0,
        before_bar=_bar(mask, 200), after_bar=_bar(mask, 150),
    ) is None

    # Backward time (even across batches) -> rejected and does not regress state.
    state = _roundtrip(state)
    before_snapshot = copy.deepcopy(state)
    assert guarded_reward(
        state, category="attack", outcome="success", strength=3, t=19.9,
        before_bar=_bar(mask, 200), after_bar=_bar(mask, 100),
    ) is None
    assert state == before_snapshot

    # Unknown outcome -> never rewarded, still advances monotonic clock.
    assert guarded_reward(
        state, category="attack", outcome="unknown", strength=3, t=25.0,
        before_bar=_bar(mask, 200), after_bar=_bar(mask, 100),
    ) is None
    assert guarded_reward(
        state, category="dodge", outcome="success", strength=2, t=24.0, evasion="roll",
    ) is None


def test_never_positive_for_generic_walking_idle_loot_or_invalid_inputs():
    state = {}
    mask = _make_mask(50)

    # Generic walking (no verified evasion="walk") -> None.
    for cat in ("move up", "move down right", "move left while attacking"):
        assert guarded_reward(state, category=cat, outcome="success", strength=3, t=1.0, evasion=None) is None
        assert guarded_reward(state, category=cat, outcome="success", strength=3, t=1.1, evasion="none") is None
        assert guarded_reward(state, category=cat, outcome="failure", strength=3, t=1.2, evasion=None) is None

    # Idle never positive; only confirmed missed-opportunity failure with cooldown.
    for idle_cat in ("idle_attack", "idle_evade", "idle_move"):
        assert guarded_reward(state, category=idle_cat, outcome="success", strength=3, t=2.0) is None
        assert guarded_reward(state, category=idle_cat, outcome="unknown", strength=3, t=2.1) is None
        assert guarded_reward(state, category=idle_cat, outcome="failure", strength=2, t=2.2, evasion="walk") is None

    p = guarded_reward(state, category="idle_attack", outcome="failure", strength=2, t=3.0)
    assert p == pytest.approx(-2 / 3)
    assert guarded_reward(state, category="idle_move", outcome="failure", strength=2, t=3.5) is None

    # Unsupported categories (loot, generic click, invalid move combos).
    for bad_cat in ("loot", "item_drop", "walk", "move", "move up down", "move left right",
                    "move up up", "move up while looting", "idle", "", 123, None):
        assert guarded_reward(state, category=bad_cat, outcome="success", strength=2, t=10.0) is None

    # Evasion mismatches & unverified dodge/escape_shot.
    assert guarded_reward(state, category="dodge", outcome="success", strength=2, t=10.0, evasion=None) is None
    assert guarded_reward(state, category="dodge", outcome="success", strength=2, t=10.0, evasion="none") is None
    assert guarded_reward(state, category="dodge", outcome="success", strength=2, t=10.0, evasion="walk") is None
    assert guarded_reward(state, category="escape_shot", outcome="success", strength=2, t=10.0, evasion="roll") is None
    assert guarded_reward(
        state, category="attack", outcome="success", strength=2, t=10.0,
        before_bar=_bar(mask, 200), after_bar=_bar(mask, 160), evasion="walk",
    ) is None

    # Invalid strength, outcome, t, state, bar formats -> fail closed without poisoning state.
    snapshot = copy.deepcopy(state)
    assert guarded_reward(state, category="dodge", outcome="success", strength=True, t=999.0, evasion="roll") is None
    assert guarded_reward(state, category="dodge", outcome="success", strength=0, t=999.0, evasion="roll") is None
    assert guarded_reward(state, category="dodge", outcome="success", strength=4, t=999.0, evasion="roll") is None
    assert guarded_reward(state, category="dodge", outcome="win", strength=2, t=999.0, evasion="roll") is None
    assert guarded_reward(state, category="dodge", outcome="success", strength=2, t=float("nan"), evasion="roll") is None
    assert guarded_reward(state, category="dodge", outcome="success", strength=2, t=float("inf"), evasion="roll") is None
    assert guarded_reward(state, category="dodge", outcome="success", strength=2, t=-1.0, evasion="roll") is None
    assert guarded_reward(state, category="dodge", outcome="success", strength=2, t=True, evasion="roll") is None
    assert guarded_reward("not-a-dict", category="dodge", outcome="success", strength=2, t=10.0, evasion="roll") is None
    assert guarded_reward(
        state, category="attack", outcome="success", strength=2, t=999.0,
        before_bar=((10, 20, 8), np.zeros((16, 242), dtype=np.bool_), 200),
        after_bar=((10, 20, 8), np.zeros((16, 242), dtype=np.bool_), 150),
    ) is None
    assert state == snapshot


def test_normal_combat_control_flow_and_json_roundtrip_no_mask_leak():
    state = {}
    enemy_a = _make_mask(61)
    enemy_b = _make_mask(62)

    # Normal combat: attack A -> dodge -> skill A -> evasive strafe -> attack B -> miss idle -> fail dodge.
    r1 = guarded_reward(
        state, category="attack", outcome="success", strength=2, t=1.0,
        before_bar=_bar(enemy_a, 220), after_bar=_bar(enemy_a, 180),
    )
    r2 = guarded_reward(
        state, category="dodge", outcome="success", strength=2, t=1.4, evasion="roll",
    )
    state = _roundtrip(state)
    r3 = guarded_reward(
        state, category="skill", outcome="success", strength=3, t=1.9,
        before_bar=_bar(_jitter_mask(enemy_a, flips=4, seed=1), 180),
        after_bar=_bar(_jitter_mask(enemy_a, flips=4, seed=2), 120),
    )
    r4 = guarded_reward(
        state, category="move left up while attacking", outcome="success", strength=2, t=5.0, evasion="walk",
    )
    state = _roundtrip(state)
    r5 = guarded_reward(
        state, category="attack", outcome="success", strength=2, t=5.4,
        before_bar=_bar(enemy_b, 200), after_bar=_bar(enemy_b, 140),
    )
    r6 = guarded_reward(
        state, category="escape_shot", outcome="success", strength=3, t=9.0, evasion="escape_shot",
    )
    r7 = guarded_reward(
        state, category="idle_attack", outcome="failure", strength=1, t=10.0,
    )
    state = _roundtrip(state)
    r8 = guarded_reward(
        state, category="dodge", outcome="failure", strength=3, t=14.0, evasion="roll",
    )

    for r in (r1, r2, r3, r4, r5, r6):
        assert r is not None and 0.0 < r <= 1.0
    for r in (r7, r8):
        assert r is not None and -1.0 <= r < 0.0

    # Verify JSON-safe bounded state and no raw mask data leakage.
    serialized = json.dumps(state, allow_nan=False)
    assert len(serialized) < 8192
    assert "true" not in serialized.lower() or len(serialized) < 2000
    for entry in state.get("targets", []):
        for val in entry.values():
            assert not isinstance(val, (list, np.ndarray))
            if isinstance(val, str):
                assert len(val) <= 128

    # Bounded target table even after 40 distinct enemies.
    for i in range(40):
        m = _make_mask(1000 + i)
        r = guarded_reward(
            state, category="attack", outcome="success", strength=2, t=20.0 + i,
            before_bar=_bar(m, 200), after_bar=_bar(m, 160),
        )
        assert r is not None and r > 0.0
    state = _roundtrip(state)
    assert len(state["targets"]) <= 24


def test_numpy_int32_anchor_and_width_supported():
    mask = _make_mask(70)
    state = {}
    before = ((np.int32(42), np.int32(25), np.int32(9)), mask, np.int32(200))
    after = ((np.int32(42), np.int32(25), np.int32(9)), mask, np.int32(160))
    r = guarded_reward(
        state, category="attack", outcome="success", strength=2, t=1.0,
        before_bar=before, after_bar=after,
    )
    assert r is not None and r > 0.0
    _roundtrip(state)


def test_corrupted_state_and_unhashable_args_fail_closed():
    mask = _make_mask(80)
    state = {}
    assert guarded_reward(
        state, category="dodge", outcome="success", strength=2, t=1.0, evasion=[],
    ) is None
    assert state == {}

    for bad_state in (
        {"v": 99},
        {"last_t": "bad"},
        {"last_t": float("nan")},
        {"targets": "not-a-list"},
        {"targets": [{"a": "short", "s": "0" * 128, "start": 200, "ref": 200, "low": 150, "credited": 50, "paid": 10, "t": 1.0}]},
        {"targets": [{"a": "0" * 16, "s": "0" * 128, "start": 200, "ref": 200, "low": 180, "credited": 50, "paid": 10, "t": 1.0}]},
    ):
        assert guarded_reward(
            bad_state, category="attack", outcome="success", strength=2, t=2.0,
            before_bar=_bar(mask, 200), after_bar=_bar(mask, 160),
        ) is None


def test_all_valid_move_directions_and_cross_batch_rebound_persistence():
    state = {}
    t = 1.0
    for cat in (
        "move up",
        "move down",
        "move left",
        "move right",
        "move down left",
        "move down right",
        "move left up",
        "move right up",
        "move up left while attacking",
        "move right down while attacking",
    ):
        r = guarded_reward(state, category=cat, outcome="success", strength=1, t=t, evasion="walk")
        assert r == pytest.approx(1 / 3)
        state = _roundtrip(state)
        t += 4.0

    # Healing loop split across multiple JSON-persisted batches stays blocked.
    mask = _make_mask(90)
    r1 = guarded_reward(
        state, category="attack", outcome="success", strength=3, t=t,
        before_bar=_bar(mask, 200), after_bar=_bar(mask, 160),
    )
    assert r1 is not None and r1 > 0.0
    for i in range(5):
        state = _roundtrip(state)
        t += 5.0
        assert guarded_reward(
            state, category="attack", outcome="success", strength=3, t=t,
            before_bar=_bar(mask, 200), after_bar=_bar(mask, 160),
        ) is None

