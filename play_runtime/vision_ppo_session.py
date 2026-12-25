"""Manual practice only. Contiguous acknowledged holds per truncated rollout."""

import hashlib
import json
import math
import re
import time
import uuid
import weakref
from collections import Counter
from pathlib import Path


def _evidence():
    from . import vision_ppo_evidence
    return vision_ppo_evidence


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _unit(x):
    return _number(x) and 0 <= x <= 1


def _id(x):
    if not isinstance(x, str) or not x.strip() or len(x) > 256:
        raise ValueError
    return hashlib.sha256(x.encode()).hexdigest()[:32]


def _quest(q):
    if type(q) is dict and q.get("verified") is True and q.get("completed") is True:
        ids = {k: q.get(k) for k in ("quest_id", "event_id")}
        if all(type(v) is str and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,63}", v)
               for v in ids.values()):
            return dict(ids, verified=True, completed=True)
    return None


def _visual(frame):
    if frame.shape != (576, 960, 3) or frame.dtype != "uint8":
        raise ValueError
    return [float(frame[y:y+96:4, x:x+160:4].mean()) / 255
            for y, x in ((144, 240), (144, 560), (240, 400), (336, 240), (336, 560))]


def _proposal(pred, roles):
    keys = pred["keys"]
    moves = [d for d in ("up", "down", "left", "right") if "move_" + d in keys]
    if (type(keys) is not list or not moves or len(keys) != len(moves) + 1
            or "mouse_right" not in keys or roles.get("mouse_right") != "primary"
            or {"up", "down"} <= set(moves) or {"left", "right"} <= set(moves)):
        raise ValueError
    x, y = pred["cursor"]
    values = [x, y, pred["confidence"]]
    if not all(map(_unit, values)):
        raise ValueError
    return "+".join(moves), values + [float(d in moves) for d in ("up", "down", "left", "right")]


class PracticePPO:
    def __init__(self, root, predictor, *, clock=time.monotonic):
        self.path = Path(root) / "ppo_experiment" / "session.jsonl"
        self.predictor = predictor
        self.clock = clock
        self.events = set()
        self.damage_history = {}
        self.damage_samples = weakref.WeakValueDictionary()
        self.drops = Counter()
        self.counts = Counter()
        self.reasons = Counter()
        self.timing = {}
        self.execution = None
        self.last = -1
        self.owner = None
        self.seq = 0
        self.steps = []
        self.acks = []
        self.pending = None
        self.capture = None
        self.open = False

    def _log(self, **row):
        try:
            root = self.path.parent.parent
            if (not root.is_absolute() or not root.name or str(root).startswith("\\\\")
                    or self.path.resolve() != self.path or self.path.is_symlink()):
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps(dict(row, drops=self.drops, counts=self.counts,
                                   reasons=self.reasons, timing=self.timing), allow_nan=False) + "\n"
            mode = "a"
            if self.path.exists() and self.path.stat().st_size + len(data) > 512 * 1024:
                mode = "w"
            with self.path.open(mode, encoding="ascii", newline="") as stream:
                stream.write(data)
        except (OSError, ValueError, RuntimeError):
            pass

    def _drop(self, reason, detail=None, **ages):
        self.counts["ack_without_learn"] += self.counts["unsettled"]
        self.counts["unsettled"] = 0
        self.execution = None
        self.steps.clear()
        self.acks.clear()
        self.pending = self.capture = None
        self.open = False
        self.drops[reason] += 1
        detail = detail or reason
        self.reasons[detail] += 1
        if self.reasons[detail] <= 3 or self.reasons[detail] % 64 == 0:
            self._log(reason=detail, **ages)

    def invalidate(self):
        if self.pending or self.steps:
            self._drop("interrupted")
        self.capture = None

    def _fresh(self, t):
        return _number(t) and 0 <= t and self.last <= t and 0 <= self.clock() - t <= .25

    def observe(self, frame, t, *, quest=None, terminal=False):
        skipped = self.capture is not None and self.pending is not None
        self.capture = None
        try:
            if self.pending and _number(t) and t <= self.last:
                self._drop("interrupted", "observation_order")
                return
            if (terminal or skipped or self.open or (self.steps and not self.pending)
                    or not self._fresh(t) or t <= self.last):
                self.invalidate()
                return
            self.last = t
            if self.pending:
                d = self.pending
                if t > self.expires or t - d["ack_t"] > .8:
                    self._drop("stale")
                    return
                if quest is not None:
                    verified = _quest(quest)
                    if verified is None or "_completion" in d:
                        self._drop("ambiguous_quest")
                        return
                    d["_completion"] = (verified, t)
                if t - d["ack_t"] >= .25:
                    self.pending = None
                    self._settle(frame, t, d)
            self.capture = (frame, t)
        except Exception:
            self._drop("observation")

    def choose(self, frame, t, prediction, role_by_key):
        self.counts["choose"] += 1
        detail = "unsupported_proposal"
        try:
            if (not self.capture or self.capture[0] is not frame or self.capture[1] != t
                    or self.open or not self._fresh(t)):
                self._drop("proposal", "capture_invalid")
                return prediction
            self.capture = None
            direction, features = _proposal(prediction, role_by_key)
            if self.pending:
                if direction != self.direction:
                    self._drop("changed")
                    return prediction
            else:
                detail = "invalid_observation"
                obs = features + _visual(frame)
                before = self.before if self.steps else _evidence().snapshot(frame)
                if before is None:
                    self._drop("proposal", "masked_hud")
                    return prediction
                mask = [True, True, False]
                detail = "invalid_act"
                r = self.predictor.ppo(dict(op="act", obs=obs.copy(), mask=mask.copy()))
                if r["ok"] is not True:
                    raise ValueError
                a, p, lp = r["action"], r["probabilities"], r["old_logprob"]
                _id(r["policy_id"])
                if (type(a) is not int or a not in (0, 1) or type(p) is not list
                        or len(p) != 3 or not all(map(_unit, p)) or p[2] != 0
                        or abs(sum(p)-1) > 1e-5 or not _number(lp) or lp > 0
                        or not math.isclose(math.log(p[a]), lp, abs_tol=1e-5)
                        or not self._fresh(t)):
                    raise ValueError
                if self.steps:
                    detail = "continuity"
                    previous = self.steps[-1]
                    if (previous["next_t"] != t or previous["policy_id"] != r["policy_id"]
                            or self.clock() > self.expires):
                        raise ValueError
                    previous["next_obs"] = obs.copy()
                    episode = previous["episode_id"]
                else:
                    episode = uuid.uuid4().hex
                self.before = before
                self.before_sample = weakref.ref(frame)
                self.damage_proof = None
                self.counts["act"] += 1
                self.direction = direction
                self.pending = dict(episode_id=episode, step=len(self.steps), policy_id=r["policy_id"],
                                    obs=obs, mask=mask, action=a, old_logprob=lp, t=t,
                                    terminated=False, truncated=True)
            self.open = True
            self.execution = None
            self.acked = False
            if self.pending["action"] == 1:
                return dict(prediction, keys=[k for k in prediction["keys"] if k != "mouse_right"])
        except Exception:
            self._drop("proposal", detail)
        return prediction

    def pre_dispatch(self, frame, t) -> None:
        if not self.pending:
            return
        try:
            if (not self.open or self.acked or not self._fresh(t)
                    or (self.execution and t < self.execution[0])):
                self._drop("dispatch", "invalid_preframe_time")
                return
            snapshot = _evidence().snapshot(frame)
            if snapshot is None:
                self._drop("dispatch", "masked_execution_hud")
                return
            if snapshot != self.before and (
                    snapshot.anchor != self.before.anchor or snapshot.signature != self.before.signature):
                self._drop("dispatch", "target_changed")
                return
            self.execution = (t, snapshot)
            self.execution_sample = weakref.ref(frame)
            self.independent_sample = frame is not self.before_sample()
            self.counts["pre_dispatch"] += 1
        except Exception:
            self._drop("dispatch", "invalid_preframe")

    def ack(self, params, result, t):
        if not self.pending:
            self.counts["no_proposal"] += 1
            if self.steps:
                self.invalidate()
            elif self.counts["no_proposal"] in (1, 2, 3) or self.counts["no_proposal"] % 64 == 0:
                self._log(reason="no_proposal")
            return
        detail = "invalid_ack_time"
        ages = {}
        try:
            d = self.pending
            latest, baseline = self.execution or (self.last, self.before)
            if not _number(t):
                raise ValueError
            for name, start in (("original_to_ack_ms", self.last), ("latest_to_ack_ms", latest)):
                ms = round((t - start) * 1000, 3)
                if math.isfinite(ms):
                    ages[name] = ms
                    stats = self.timing.setdefault(name, dict(count=0, total=0, maximum=0))
                    stats["count"] += 1
                    stats["total"] += ms
                    stats["maximum"] = max(stats["maximum"], ms)
            detail = "order"
            if not self.open or self.acked or not self.last <= latest <= t:
                raise ValueError
            detail = "original_stale"
            if t >= self.last + .4:
                raise ValueError
            detail = "execution_stale"
            if t > latest + .25 or not self._fresh(t):
                raise ValueError
            detail = "owner"
            owner, seq = _id(params["owner"]), params["seq"]
            if self.owner not in (None, owner) or result.get("owner", params["owner"]) != params["owner"]:
                raise ValueError
            detail = "sequence"
            if (type(seq) is not int or not self.seq < seq < 2**63
                    or type(result["seq"]) is not int or result["seq"] != seq):
                raise ValueError
            detail = "lease"
            if (type(params["leaseMs"]) is not int or params["leaseMs"] != 350
                    or type(result.get("leaseMs", 350)) is not int or result.get("leaseMs", 350) != 350
                    or ((self.steps or "ack_t" in d) and t > self.expires)):
                raise ValueError
            detail = "execution_mismatch"
            attack = "right" if d["action"] == 0 else ""
            if (result["ok"] is not True or params["direction"] != self.direction
                    or params["attack"] != attack
                    or any(params[k] != result[k] for k in ("direction", "attack"))):
                raise ValueError
            self.counts["ack"] += 1
            self.owner, self.seq = owner, seq
            self.last_ack = t
            self.acked = True
            self.last = t
            self.expires = t + .35
            if "ack_t" not in d:
                self.counts["unsettled"] += 1
                if self.execution and self.independent_sample and d["t"] < latest < t:
                    self.damage_proof = (self.before, latest, self.execution_sample)
                self.before = baseline
                self.first_seq = seq
                d.update(accepted=True, executed_action=0 if attack else 1, ack_t=t)
            if self.execution and (self.counts["ack"] <= 3 or self.counts["ack"] % 64 == 0):
                self._log(kind="ack", **ages)
        except Exception:
            self._drop("ack", detail, **ages)

    def end_step(self, success):
        early_keep = (self.pending and "ack_t" in self.pending
                      and self.last - self.last_ack < .12 - 1e-9)
        if ((self.pending or self.steps)
                and (success is not True or not self.open or not (self.acked or early_keep))):
            self._drop("veto")
        self.open = False
        self.capture = None

    def _settle(self, frame, t, d):
        evidence = _evidence()
        after = evidence.snapshot(frame)
        if after is None:
            self._drop("observation", "masked_outcome")
            return
        quest, observed_at = d.pop("_completion", (None, t))
        event = evidence.infer(self.before, after, action=d["action"], quest=quest)
        value = event["reward"]
        kind = event["kind"]
        ack = dict(owner=self.owner, seq=self.first_seq, last_seq=self.seq)
        if (kind == "none" and value is None and not event.get("event_id")
                and quest is None and len(self.steps) < 7
                and evidence.verified_neutral(self.before, after) is True):
            d.update(next_t=t, truncated=False)
            self.steps.append(d)
            self.acks.append(ack)
            self.before = after
            return
        if not (_number(value) and (
                (kind == "player_damage" and -1 <= value < 0)
                or (kind == "enemy_damage" and 0 < value <= .5 and d["action"] == 0)
                or (kind == "quest_completed" and quest and value == 1))):
            self._drop("unknown", "no_verified_reward" if kind == "none" else "invalid_reward")
            return
        token = base = _id(event["event_id"])
        damage = None
        if kind == "player_damage":
            from . import vision_ppo_evidence as hud
            samples = [self.before_sample, weakref.ref(frame)]
            if self.damage_proof:
                original, dispatch_t, execution = self.damage_proof
                samples.append(execution)
            if (isinstance(self.before, hud._Observation) and isinstance(after, hud._Observation)
                    and self.before.life - after.life >= 4
                    and value == (after.life - self.before.life) / 69
                    and event == hud._event(kind, value, self.before.life, after.life)):
                damage = (after.life, t, self.seq)
                if base in self.damage_history and self.damage_proof:
                    life, previous_t, previous_seq = self.damage_history[base]
                    if (isinstance(original, hud._Observation)
                            and original.life > life and self.before.life > life
                            and previous_t < d["t"] < dispatch_t < d["ack_t"] < t
                            and previous_seq < self.first_seq
                            and frame is not self.before_sample() and frame is not execution()
                            and all(id(ref()) not in self.damage_samples for ref in samples)):
                        token = _id(f"{base}:{self.first_seq}")
        if token in self.events or len(self.events) >= 65536:
            self._drop("duplicate")
            return
        d.update(next_t=t, next_obs=d["obs"][:7] + _visual(frame))
        occurred_at = observed_at if kind == "quest_completed" else t
        reward = dict(episode_id=d["episode_id"], event_id=token, occurred_at=occurred_at, value=value)
        if not self._fresh(t) or self.clock() > self.expires:
            self._drop("stale")
            return
        self.events.add(token)
        if damage:
            self.damage_history[base] = damage
            for ref in samples:
                image = ref()
                if image is not None:
                    self.damage_samples[id(image)] = image
        decisions = self.steps + [d]
        acks = self.acks + [ack]
        self.steps.clear()
        self.acks.clear()
        self.counts["learn_attempt"] += 1
        try:
            r = self.predictor.ppo(dict(op="learn", decisions=decisions, rewards=[reward]))
        except Exception:
            self._drop("learn", "learn_error")
            return
        if (r["ok"] is not True or not _unit(r["before"]) or not _unit(r["after"])
                or not _number(r["policy_loss"]) or not _number(r["value_loss"])):
            self._drop("learn", "learn_rejected")
            return
        self.counts["learn"] += 1
        self.counts["unsettled"] = 0
        rewards = [0.] * d["step"] + [value]
        steps = [dict(item, policy_id=_id(item["policy_id"]), ack=proof, reward=amount)
                 for item, proof, amount in zip(decisions, acks, rewards)]
        self._log(kind=kind, decision=dict(d, policy_id=_id(d["policy_id"])), reward=reward,
                  ack=ack, steps=steps, episode_length=len(steps), rewards=rewards,
                  before=r["before"], after=r["after"], policy_id=_id(r["policy_id"]))
