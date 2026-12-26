from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from . import vision_judge
from .vision_combat_rl import estimate_xp_bar_fill_bgr
from .vision_performance_events import MIN_XP_GAIN_DELTA, MAX_XP_GAIN_DELTA
from .vision_expedition import Expedition, Exploration, Vitality
from .vision_score_policy import ScorePolicy
from .vision_score_scene import ACTION_DIM, STATE_DIM, Option, Reader, features, options


@dataclass(frozen=True)
class Offer:
    captured: float
    state: np.ndarray
    action: Option
    vector: np.ndarray
    probability: float
    offered: int
    screen: str
    zone: str
    targets: tuple


class ScoreRun:
    def __init__(self, root, encoder, session):
        folder = Path(root) / "score_rl"
        self.session = session
        self.encoder = encoder
        self.policy = ScorePolicy(folder, STATE_DIM, ACTION_DIM)
        self.book = Expedition(folder)
        self.log_path = folder / "decisions.jsonl"
        self.reader = Reader()
        self.exploration = Exploration()
        self.vitality = Vitality()
        self.zone = ""
        self.pending = self.proposal = None
        self.ack_time = self.last_frame = 0.
        self.rewards = Counter()
        self.totals = Counter()
        self.last_rewards = {}
        self.last_action = ""
        self.last_enemy = None
        self.last_danger = -100.
        self.approved = self.rejected = 0
        self.next_banner = 0.
        self.was_open = set()
        self.portal_rewarded = set()
        self.activation = None
        self.last_attack = -10.
        self.xp_floor = None
        self.xp_confirm = None
        self.xp_high = 0.
        self.xp = None
        self.enemy = 0.
        self.killed = False
        self.dead = False
        self.deaths = 0
        self.deferred = None
        self.interrupted_death = False

    def unverified(self, captured, zone, deaths):
        pending = self.pending or self.deferred
        previous_death = self.interrupted_death or bool(deaths)
        self.interrupt()
        travel = pending and pending.action.label in ("ring", "revive", "hideout", "activate")
        if pending and ((pending.screen == "field" and zone == pending.zone) or travel) and (
                0 < captured - self.ack_time <= (20. if travel else 6.)):
            self.deferred = pending
            self.interrupted_death = previous_death

    def attack_confirmed(self, at):
        self.last_attack = at

    def resolve_combat(self, enemy, xp, now, deaths):
        if deaths or xp is None or not 0 <= now - self.last_attack <= 2.2:
            self.xp_floor = self.xp_confirm = None
            return False
        if enemy:
            self.xp_floor = max(xp, self.xp_high)
            self.xp_confirm = None
        elif self.xp_floor is not None and MIN_XP_GAIN_DELTA <= xp - self.xp_floor <= MAX_XP_GAIN_DELTA:
            if self.xp_confirm is not None and xp >= self.xp_confirm:
                self.xp_high = xp
                self.xp_floor = self.xp_confirm = None
                return True
            self.xp_confirm = xp
        else:
            self.xp_confirm = None
        return False

    def arm_verification(self, offer, now):
        if offer.screen == "atlas" and offer.action.label == "activate":
            self.activation = (offer.zone, now, 0)

    def activation_confirmed(self, scene, zone, now):
        if self.activation is None:
            return False
        source, start, count = self.activation
        if zone != source or not 0 < now - start <= 15.:
            self.activation = None
            return False
        has_ring = scene.screen == "hideout" and any(t.name == "ring" for t in scene.targets)
        count = count + 1 if has_ring else 0
        self.activation = (source, start, count) if count < 2 else None
        return count == 2

    def close(self):
        self.reader.close()
        self.policy.save()

    def interrupt(self):
        self.pending = self.proposal = None
        self.deferred = None
        self.interrupted_death = False
        self.rewards.clear()
        self.exploration.interrupt()
        self.vitality.observe(None)
        self.last_enemy = None
        self.last_attack = -10.
        self.xp_floor = self.xp_confirm = None
        self.was_open.clear()

    def _observe_enemy(self, frame):
        try:
            bar = vision_judge._bar(frame)
        except ValueError:
            bar = None
        if bar is None:
            self.last_enemy = None
            return 0.
        anchor, name, width = bar
        if self.last_enemy is not None:
            old, marker, lowest = self.last_enemy
            if old == anchor and np.count_nonzero(name != marker) < max(6, name.sum() * .11):
                if lowest - width >= 4:
                    self.rewards["damage"] += min(.65, (lowest - width) / 260.)
                    self.last_enemy = anchor, name, width
                return width / 422.
        self.last_enemy = anchor, name, width
        return width / 422.

    def _observe(self, frame, scene, captured, zone, kind, atlas, deaths):
        if zone != self.zone:
            self.exploration = Exploration()
            self.vitality = Vitality()
            self.zone = zone
            self.last_enemy = None
            self.last_attack = -10.
            self.xp_floor = self.xp_confirm = None
            self.xp_high = 0.
            self.was_open.clear()
        dt = captured - self.last_frame
        self.last_frame = captured
        visible = {t.name for t in scene.targets}
        self.enemy = 0.
        self.xp = None
        self.killed = False
        if scene.screen == "field" and not deaths:
            vitality = self.vitality.observe(scene.life)
            if vitality:
                self.rewards["life"] += vitality
            enemy = self._observe_enemy(frame)
            self.enemy = enemy
            self.xp = estimate_xp_bar_fill_bgr(frame)
            self.killed = self.resolve_combat(enemy, self.xp, captured, deaths)
            if self.killed:
                self.rewards["kill"] += 1.
            if vitality < 0 or enemy or (self.pending and "dodge" in self.pending.action.keys):
                self.last_danger = captured
            movement = self.exploration.observe(frame, dt, danger=captured - self.last_danger < 2.)
            if movement:
                self.rewards["explore" if movement > 0 else "stall"] += movement
            scene = replace(scene, enemy=enemy, shift=self.exploration.shift,
                            stalled=self.exploration.stalled, motion=self.exploration.motion)
        else:
            self.exploration.interrupt()
            self.vitality.observe(None)
            self.resolve_combat(0, None, captured, deaths)
            self.last_enemy = None
        if (scene.screen == "field" and self.pending and self.pending.zone == zone
                and "ring" in visible - self.was_open and zone not in self.portal_rewarded
                and (not atlas or zone in self.book.cleared)):
            self.rewards["portal_visible"] += .35
            self.portal_rewarded.add(zone)
        self.was_open = visible
        signals = set(scene.signals)
        if self.activation_confirmed(scene, zone, captured):
            signals.add("activated")
        self.rewards.update(self.book.observe(zone, kind, atlas, deaths, signals))
        return scene

    def offer(self, frame, *, scene, captured, zone, kind, atlas, deaths, bound):
        if captured <= self.last_frame or (self.pending and captured <= self.ack_time):
            return None
        if self.deferred is not None:
            elapsed = captured - self.ack_time
            if (elapsed <= 20. and self.deferred.zone != zone and zone and self.deferred.action.label
                    in ("ring", "hideout")) or (self.deferred.zone == zone and elapsed <= 6.
                    and (scene.screen == "death" or self.interrupted_death)):
                self.pending = self.deferred
                deaths = max(deaths, int(self.interrupted_death))
        if scene.screen == "death":
            deaths = int(not self.dead)
            self.deaths += deaths
            self.dead = True
        elif self.dead:
            deaths = 0
            self.dead = False
        elif deaths:
            self.deaths += deaths
            self.dead = True
        self.deferred = None
        self.interrupted_death = False
        scene = self._observe(frame, scene, captured, zone, kind, atlas, deaths)
        previous = self.pending
        if (previous and zone == previous.zone and previous.screen == scene.screen and not deaths
                and captured - self.ack_time < previous.action.duration):
            return None
        choices = options(scene, bound)
        embedding = self.encoder.encode(frame)
        state, vectors = features(frame, scene, choices, embedding, previous.vector if previous else None)
        if previous:
            terminal = bool(deaths or scene.screen == "death" or previous.zone != zone)
            if len(choices) == 1 and not self.rewards and previous.action.kind == "wait":
                self.interrupt()
            else:
                self.policy.update(previous.state, previous.vector, sum(self.rewards.values()),
                                   None if terminal else state, None if terminal else vectors)
                self.totals.update(self.rewards)
                self.last_rewards = dict(self.rewards)
                self._log(previous, "result", True, self.last_rewards)
                if self.policy.updates % 96 == 0 or terminal:
                    self.policy.save()
        self.pending = None
        self.rewards.clear()
        index = self.policy.choose(state, vectors)
        self.proposal = Offer(captured, state, choices[index], vectors[index],
                              float(self.policy.probabilities(state, vectors)[index]), len(choices),
                              scene.screen, zone, tuple(t.name for t in scene.targets))
        return self.proposal

    def ack(self, proposal, approved, at, *, reason=""):
        if proposal is not self.proposal or proposal is None:
            return
        self.proposal = None
        if not 0 <= at - proposal.captured < .85:
            approved, reason = False, "late_ack"
        self._log(proposal, "decision", approved, {}, reason="" if approved else reason)
        if not approved:
            self.rejected += 1
            return
        self.approved += 1
        self.ack_time = at
        if any(k == "mouse_right" or k.startswith("skill_") for k in proposal.action.keys):
            self.attack_confirmed(at)
        self.arm_verification(proposal, at)
        self.pending = proposal
        self.last_action = self._name(proposal.action)

    @staticmethod
    def _name(action):
        if action.keys:
            return "+".join(action.keys)
        return action.kind + ("/" + action.label if action.label else "")

    def _log(self, offer, event, ack, rewards, reason=""):
        record = dict(t=time.time(), session=self.session, source="score_policy", event=event,
                      captured=offer.captured, screen=offer.screen, instance=offer.zone,
                      visual=hashlib.sha256(offer.state[:96].tobytes()).hexdigest()[:16],
                      action=self._name(offer.action), point=offer.action.point, duration=offer.action.duration,
                      labels=offer.targets, probability=round(offer.probability, 6),
                      offered=offer.offered, ack=ack, scores=rewards, updates=self.policy.updates,
                      reason=reason[:60] if reason.isascii() and reason.replace("_","").isalnum() else "")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.log_path.exists() and self.log_path.stat().st_size >= 16 * 1024 * 1024:
            os.replace(self.log_path, self.log_path.with_suffix(".previous.jsonl"))
        with self.log_path.open("a", encoding="utf8") as out:
            out.write(json.dumps(record, allow_nan=False) + "\n")

    def snapshot(self):
        return dict(source="score_policy", updates=self.policy.updates,
                    ocr_size=list(self.reader.original.shape[1::-1]) if self.reader.original is not None else [],
                    approved=self.approved, rejected=self.rejected, action=self.last_action, deaths=self.deaths,
                    last_rewards=self.last_rewards, totals=dict(self.totals), instance=self.zone,
                    discoveries=len(self.exploration.anchors) - 1, maps=len(self.book.seen),
                    cleared=len(self.book.cleared), returned=len(self.book.returned), cycles=self.book.cycles)
