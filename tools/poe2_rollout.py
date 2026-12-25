"""Offline, undiscounted transitions. Each episode owns its clock and event IDs."""

from bisect import bisect_right
from dataclasses import dataclass, replace
from math import fsum, isfinite


@dataclass(frozen=True)
class Transition:
    episode_id: str
    step: int
    policy_id: str
    obs: tuple[float, ...]
    mask: tuple[bool, ...]
    action: int
    old_logprob: float
    reward: float
    next_obs: tuple[float, ...]
    terminated: bool
    truncated: bool
    dt: float


def _require(condition, field):
    if not condition:
        raise ValueError(field)


def _number(x):
    _require(type(x) in (int, float), "expected numeric value")
    try:
        _require(isfinite(x), "nonfinite value")
    except OverflowError as exc:
        raise ValueError("numeric overflow") from exc
    return x


def _identifier(x):
    _require(isinstance(x, str) and x.strip(), "invalid identifier")
    return x


def _sequence(x):
    _require(isinstance(x, (list, tuple)), "expected list or tuple")
    return tuple(x)


def validate_rollout(rows, *, obs_dim, action_dim, policy_id) -> None:
    """Require complete episodes, consecutive steps and exact observation continuity."""
    _identifier(policy_id)
    for size in (obs_dim, action_dim):
        _require(type(size) is int and size > 0, "invalid dimension")
    seen = set()
    previous = None
    for row in _sequence(rows):
        _require(isinstance(row, Transition), "expected Transition")
        _require(_identifier(row.policy_id) == policy_id, "policy mismatch")
        _identifier(row.episode_id)
        _require(type(row.step) is int, "step")
        if previous is None:
            _require(row.step == 0 and row.episode_id not in seen, "episode start")
            seen.add(row.episode_id)
        else:
            _require(row.episode_id == previous.episode_id and
                     row.step == previous.step + 1, "episode discontinuity")
            _require(row.obs == previous.next_obs, "observation discontinuity")
        for obs in (row.obs, row.next_obs):
            _require(isinstance(obs, tuple) and len(obs) == obs_dim, "observation shape")
            for value in obs:
                _number(value)
        _require(isinstance(row.mask, tuple) and len(row.mask) == action_dim
                 and all(type(bit) is bool for bit in row.mask), "mask")
        _require(type(row.action) is int and 0 <= row.action < action_dim
                 and row.mask[row.action], "invalid or masked action")
        _require(_number(row.old_logprob) <= 0, "old_logprob")
        _number(row.reward)
        _require(_number(row.dt) > 0, "dt")
        _require(type(row.terminated) is bool and type(row.truncated) is bool
                 and not (row.terminated and row.truncated), "episode flags")
        previous = None if row.terminated or row.truncated else row
    _require(seen and previous is None, "empty or incomplete rollout")


_DECISION = frozenset("""
episode_id step policy_id obs mask action old_logprob executed_action accepted
t ack_t next_t next_obs terminated truncated
""".split())
_EVENT = frozenset(("episode_id", "event_id", "occurred_at", "value"))


def build_rollout(decisions, rewards, *, obs_dim, action_dim, policy_id) -> list[Transition]:
    """Use [ack_t, next_t) plus the final endpoint. Leave discounting to PPO."""
    rows = []
    starts = {}
    offsets = {}
    ends = []
    for d in _sequence(decisions):
        _require(isinstance(d, dict) and d.keys() == _DECISION, "decision fields")
        episode = _identifier(d["episode_id"])
        _require(d["accepted"] is True and type(d["executed_action"]) is int
                 and d["executed_action"] == d["action"], "execution evidence")
        t, ack, end = (_number(d[k]) for k in ("t", "ack_t", "next_t"))
        _require(t <= ack < end, "execution timing")
        if rows and rows[-1].episode_id == episode:
            _require(ends[-1] == t, "decision time discontinuity")
        offsets.setdefault(episode, len(rows))
        starts.setdefault(episode, []).append(ack)
        ends.append(end)
        rows.append(Transition(
            episode, d["step"], d["policy_id"], _sequence(d["obs"]),
            _sequence(d["mask"]), d["action"], d["old_logprob"], 0.0,
            _sequence(d["next_obs"]), d["terminated"], d["truncated"], end - t))
    validate_rollout(rows, obs_dim=obs_dim, action_dim=action_dim, policy_id=policy_id)

    seen = set()
    values = [[] for _ in rows]
    for event in _sequence(rewards):
        _require(isinstance(event, dict) and event.keys() == _EVENT, "reward fields")
        episode = _identifier(event["episode_id"])
        key = (episode, _identifier(event["event_id"]))
        _require(episode in starts and key not in seen, "unknown episode or duplicate event")
        seen.add(key)
        when = _number(event["occurred_at"])
        index = bisect_right(starts[episode], when) - 1
        _require(index >= 0, "event before execution")
        i = offsets[episode] + index
        final = rows[i].terminated or rows[i].truncated
        _require(when < ends[i] or (final and when == ends[i]), "event outside execution")
        values[i].append(_number(event["value"]))
    try:
        return [replace(row, reward=_number(fsum(bucket)))
                for row, bucket in zip(rows, values)]
    except OverflowError as exc:
        raise ValueError("reward overflow") from exc
