import ast
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from play_runtime import vision_session


class _SnapshotRuntime:
    def __init__(self, snap=None, **attrs):
        self._snap = {} if snap is None else snap
        for key, value in attrs.items():
            setattr(self, key, value)

    def snapshot(self):
        return dict(self._snap) if isinstance(self._snap, dict) else self._snap


class _BrokenSnapshotRuntime:
    def __init__(self, exc=None, raw_value=None):
        self._exc = exc
        self._raw_value = raw_value

    def snapshot(self):
        if self._exc is not None:
            raise self._exc
        return self._raw_value


class _BrokenAttrRuntime:
    @property
    def pickups(self):
        raise RuntimeError("pickups unavailable")

    @property
    def death_count(self):
        raise RuntimeError("deaths unavailable")

    @property
    def currency_exalt_gained(self):
        raise RuntimeError("currency unavailable")

    def snapshot(self):
        raise RuntimeError("snapshot unavailable")


def test_restored_snapshots_seed_all_baseline_counters():
    atlas_controller = _SnapshotRuntime({"total_score": 18.5, "deaths": 2})
    route_runtime = _SnapshotRuntime({"learns": 7, "last_reward": 0.9})
    combat_rl = _SnapshotRuntime({"learns": 14, "attacks": 8, "last_reward": 0.6})
    atlas_rl = _SnapshotRuntime({"learns": 5, "last_reward": 0.4})
    trade_rl = _SnapshotRuntime({"learns": 4, "last_reward": 0.3})
    build_rl = _SnapshotRuntime({"learns": 3, "last_reward": 0.2})
    vision_loot_rl = _SnapshotRuntime({"learns": 9, "pickups": 6}, pickups=6)
    vision_hideout_rl = _SnapshotRuntime({"learns": 4, "reentries": 5}, reentries=5)
    vision_exit_rl = _SnapshotRuntime({"learns": 6, "transitions": 11}, transitions=11)
    zone_tracker = SimpleNamespace(death_count=2, currency_exalt_gained=3.5)

    baselines = vision_session._seed_session_policy_baselines(
        atlas_controller=atlas_controller,
        route_runtime=route_runtime,
        combat_rl=combat_rl,
        atlas_rl=atlas_rl,
        trade_rl=trade_rl,
        build_rl=build_rl,
        vision_loot_rl=vision_loot_rl,
        vision_hideout_rl=vision_hideout_rl,
        vision_exit_rl=vision_exit_rl,
        zone_tracker=zone_tracker,
    )

    assert baselines["meta_prev_atlas_score"] == 18.5
    assert baselines["atlas_rl_prev_score"] == 18.5
    assert baselines["meta_prev_route_learns"] == 7
    assert baselines["meta_prev_combat_learns"] == 14
    assert baselines["meta_prev_atlas_rl_learns"] == 5
    assert baselines["meta_prev_trade_rl_learns"] == 4
    assert baselines["meta_prev_build_rl_learns"] == 3
    assert baselines["atlas_rl_prev_pickups"] == 6
    assert baselines["trade_build_prev_pickups"] == 6
    assert baselines["atlas_rl_prev_reentries"] == 5
    assert baselines["atlas_rl_prev_transitions"] == 11
    assert baselines["atlas_rl_prev_attacks"] == 8
    assert baselines["meta_prev_deaths"] == 2
    assert baselines["atlas_rl_prev_deaths"] == 2
    assert baselines["trade_build_prev_deaths"] == 2
    assert baselines["combat_prev_deaths"] == 2
    assert baselines["currency_prev_log_exalt"] == 3.5
    expected_clear_spd = min(1.0, max(0.25, 0.45 + 0.05 * min(10, 8) - 0.15 * 2))
    assert math.isclose(baselines["trade_build_prev_clear_spd"], expected_clear_spd)

    meta_prog = max(0.0, 18.5 - baselines["meta_prev_atlas_score"])
    assert meta_prog == 0.0
    assert not (7 > baselines["meta_prev_route_learns"])
    assert not (14 > baselines["meta_prev_combat_learns"])
    assert not (5 > baselines["meta_prev_atlas_rl_learns"])
    assert not (4 > baselines["meta_prev_trade_rl_learns"])
    assert not (3 > baselines["meta_prev_build_rl_learns"])
    assert max(0, 6 - baselines["atlas_rl_prev_pickups"]) == 0
    assert max(0, 6 - baselines["trade_build_prev_pickups"]) == 0
    assert max(0, 5 - baselines["atlas_rl_prev_reentries"]) == 0
    assert max(0, 11 - baselines["atlas_rl_prev_transitions"]) == 0
    assert max(0, 8 - baselines["atlas_rl_prev_attacks"]) == 0

    assert max(0, 7 - baselines["atlas_rl_prev_pickups"]) == 1
    assert max(0, 6 - baselines["atlas_rl_prev_reentries"]) == 1
    assert max(0, 12 - baselines["atlas_rl_prev_transitions"]) == 1
    assert max(0, 9 - baselines["atlas_rl_prev_attacks"]) == 1
    assert max(0.0, 20.0 - baselines["meta_prev_atlas_score"]) == 1.5


def test_empty_snapshots_and_fresh_start_keep_zero_defaults():
    empty = _SnapshotRuntime({})
    zero_loot = _SnapshotRuntime({"pickups": 0}, pickups=0)
    zero_hideout = _SnapshotRuntime({"reentries": 0}, reentries=0)
    zero_exit = _SnapshotRuntime({"transitions": 0}, transitions=0)
    zero_zone = SimpleNamespace(death_count=0, currency_exalt_gained=0.0)

    baselines = vision_session._seed_session_policy_baselines(
        atlas_controller=empty,
        route_runtime=empty,
        combat_rl=empty,
        atlas_rl=empty,
        trade_rl=empty,
        build_rl=empty,
        vision_loot_rl=zero_loot,
        vision_hideout_rl=zero_hideout,
        vision_exit_rl=zero_exit,
        zone_tracker=zero_zone,
    )

    assert baselines == {
        "meta_prev_atlas_score": 0.0,
        "meta_prev_deaths": 0,
        "meta_prev_route_learns": 0,
        "meta_prev_combat_learns": 0,
        "meta_prev_atlas_rl_learns": 0,
        "meta_prev_trade_rl_learns": 0,
        "meta_prev_build_rl_learns": 0,
        "atlas_rl_prev_deaths": 0,
        "atlas_rl_prev_score": 0.0,
        "atlas_rl_prev_pickups": 0,
        "atlas_rl_prev_reentries": 0,
        "atlas_rl_prev_transitions": 0,
        "atlas_rl_prev_attacks": 0,
        "trade_build_prev_clear_spd": 0.5,
        "trade_build_prev_pickups": 0,
        "trade_build_prev_deaths": 0,
        "combat_prev_deaths": 0,
        "currency_prev_log_exalt": 0.0,
    }


def test_absent_none_runtimes_preserve_defaults_without_error():
    baselines = vision_session._seed_session_policy_baselines()

    assert baselines["meta_prev_atlas_score"] == 0.0
    assert baselines["atlas_rl_prev_score"] == 0.0
    assert baselines["meta_prev_route_learns"] == 0
    assert baselines["meta_prev_combat_learns"] == 0
    assert baselines["meta_prev_atlas_rl_learns"] == 0
    assert baselines["meta_prev_trade_rl_learns"] == 0
    assert baselines["meta_prev_build_rl_learns"] == 0
    assert baselines["atlas_rl_prev_pickups"] == 0
    assert baselines["trade_build_prev_pickups"] == 0
    assert baselines["atlas_rl_prev_reentries"] == 0
    assert baselines["atlas_rl_prev_transitions"] == 0
    assert baselines["atlas_rl_prev_attacks"] == 0
    assert baselines["trade_build_prev_clear_spd"] == 0.5
    assert baselines["meta_prev_deaths"] == 0
    assert baselines["currency_prev_log_exalt"] == 0.0


def test_unavailable_or_broken_snapshots_never_raise():
    baselines = vision_session._seed_session_policy_baselines(
        atlas_controller=_BrokenSnapshotRuntime(exc=RuntimeError("boom")),
        route_runtime=_BrokenSnapshotRuntime(raw_value=None),
        combat_rl=_SnapshotRuntime({"learns": float("nan"), "attacks": True}),
        atlas_rl=_BrokenSnapshotRuntime(raw_value=["not", "a", "dict"]),
        trade_rl=_SnapshotRuntime({"learns": "invalid"}),
        build_rl=_SnapshotRuntime({"learns": -5}),
        vision_loot_rl=_BrokenAttrRuntime(),
        vision_hideout_rl=MagicMock(),
        vision_exit_rl=_BrokenSnapshotRuntime(raw_value="bad"),
        zone_tracker=_BrokenAttrRuntime(),
    )

    assert baselines["meta_prev_atlas_score"] == 0.0
    assert baselines["atlas_rl_prev_score"] == 0.0
    assert baselines["meta_prev_route_learns"] == 0
    assert baselines["meta_prev_combat_learns"] == 0
    assert baselines["atlas_rl_prev_attacks"] == 0
    assert baselines["meta_prev_atlas_rl_learns"] == 0
    assert baselines["meta_prev_trade_rl_learns"] == 0
    assert baselines["meta_prev_build_rl_learns"] == 0
    assert baselines["atlas_rl_prev_pickups"] == 0
    assert baselines["trade_build_prev_pickups"] == 0
    assert baselines["atlas_rl_prev_reentries"] == 0
    assert baselines["atlas_rl_prev_transitions"] == 0
    assert baselines["meta_prev_deaths"] == 0
    assert baselines["currency_prev_log_exalt"] == 0.0
    assert baselines["trade_build_prev_clear_spd"] == 0.5


def test_attribute_only_snapshot_only_and_partial_absent_runtimes():
    baselines = vision_session._seed_session_policy_baselines(
        atlas_controller=_SnapshotRuntime({"total_score": -2.5}),
        route_runtime=None,
        combat_rl=_SnapshotRuntime({"learns": 3, "attacks": 4}),
        atlas_rl=_SnapshotRuntime({"learns": 2}),
        trade_rl=None,
        build_rl=_SnapshotRuntime({"learns": 1}),
        vision_loot_rl=SimpleNamespace(pickups=9),
        vision_hideout_rl=_SnapshotRuntime({"reentries": 4}),
        vision_exit_rl=SimpleNamespace(transitions=7),
        zone_tracker=None,
    )

    assert baselines["meta_prev_atlas_score"] == -2.5
    assert baselines["atlas_rl_prev_score"] == -2.5
    assert baselines["meta_prev_route_learns"] == 0
    assert baselines["meta_prev_combat_learns"] == 3
    assert baselines["meta_prev_atlas_rl_learns"] == 2
    assert baselines["meta_prev_trade_rl_learns"] == 0
    assert baselines["meta_prev_build_rl_learns"] == 1
    assert baselines["atlas_rl_prev_pickups"] == 9
    assert baselines["trade_build_prev_pickups"] == 9
    assert baselines["atlas_rl_prev_reentries"] == 4
    assert baselines["atlas_rl_prev_transitions"] == 7
    assert baselines["atlas_rl_prev_attacks"] == 4


def test_run_vision_session_seeds_baselines_immediately_before_feedback():
    src = Path(vision_session.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)

    target_body = None
    feedback_idx = None

    def _walk_body(stmts):
        nonlocal target_body, feedback_idx
        for idx, stmt in enumerate(stmts):
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == "feedback"
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Name)
                and stmt.value.func.id == "Feedback"
            ):
                target_body = stmts
                feedback_idx = idx
                return True
            for attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, attr, None)
                if isinstance(child, list) and _walk_body(child):
                    return True
            for handler in getattr(stmt, "handlers", []):
                if _walk_body(handler.body):
                    return True
        return False

    assert _walk_body(tree.body)
    assert target_body is not None and feedback_idx is not None

    anchor_idx = feedback_idx
    for idx in range(feedback_idx - 1, -1, -1):
        stmt = target_body[idx]
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "perf_events"
        ):
            anchor_idx = idx
            break

    seed_idx = None
    for idx in range(max(0, anchor_idx - 25), anchor_idx):
        stmt = target_body[idx]
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == "_seed_session_policy_baselines"
        ):
            seed_idx = idx
            break

    assert seed_idx is not None
    assert seed_idx < anchor_idx <= feedback_idx
    assigned = set()
    for stmt in target_body[seed_idx + 1 : anchor_idx]:
        assert isinstance(stmt, ast.Assign)
        for target in stmt.targets:
            if isinstance(target, ast.Name):
                assigned.add(target.id)

    expected_assigned = {
        "meta_prev_atlas_score",
        "meta_prev_deaths",
        "meta_prev_route_learns",
        "meta_prev_combat_learns",
        "meta_prev_atlas_rl_learns",
        "meta_prev_trade_rl_learns",
        "meta_prev_build_rl_learns",
        "atlas_rl_prev_deaths",
        "atlas_rl_prev_score",
        "atlas_rl_prev_pickups",
        "atlas_rl_prev_reentries",
        "atlas_rl_prev_transitions",
        "atlas_rl_prev_attacks",
        "trade_build_prev_clear_spd",
        "trade_build_prev_pickups",
        "trade_build_prev_deaths",
        "combat_prev_deaths",
        "currency_prev_log_exalt",
    }
    assert expected_assigned.issubset(assigned)
