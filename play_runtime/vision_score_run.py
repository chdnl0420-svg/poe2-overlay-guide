from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np

from . import vision_judge, vision_io_core
from .vision_decision_journal import DecisionJournal
from .vision_enemy_focus import EnemyFocus
from .vision_waystone_supply import WaystoneSupply
from .vision_atlas_progress import AtlasProgress
from .vision_ranger import RangerCombat, PREPARATIONS, combat_preferences
from .vision_performance_events import MIN_XP_GAIN_DELTA, MAX_XP_GAIN_DELTA
from .vision_expedition import DEATH_PENALTY, Expedition, Exploration, Landmark, Vitality
from .vision_score_policy import CombatValue, InterfaceValue, ScorePolicy
from .vision_survey import Survey,wall_observation,remaining_surface
from .vision_score_scene import _overlay_crop, ROLL_INDEX
from .vision_score_scene import (ACTION_DIM, STATE_DIM, PRE_MAP_STATE_DIM, PRE_BAR_ACTION_DIM, MOVEMENT_SLICE,
                                 TARGET_SLICE, Option, Reader, action_groups, features, options, experience_edge, aim_relation)


def health_bar(frame):
    try:
        wide = vision_judge._bar(frame)
    except ValueError:
        wide = None
    if wide is not None:
        return wide
    pixels = frame[13:24, 395:565].astype(np.int16)
    blue, green, red = pixels.transpose(2, 0, 1)
    text = (pixels.min(axis=2) >= 84) & (pixels.max(axis=2) - pixels.min(axis=2) < 72)
    text |= (red>=139) & (green>=80) & (red>blue+62) & (green>blue+26)
    text[:3] = False
    filled = (red >= 55) & (red > green+22) & (red > blue+18)
    rim = frame[9:13,395:565].mean(axis=(1,2))
    if (16 <= text[:, 22:148].sum() <= 580 and (pixels.mean(axis=2) < 78).mean() > .62
            and (rim[2] > rim[3]+5 or rim[0] > rim[1]+15)):
        supported = ((filled | text).sum(axis=0) >= 5) | (filled[1] & filled[2])
        start = np.flatnonzero(supported[:5])
        if start.size:
            end = np.flatnonzero(~supported[start[0]:])
            width = int(start[0] + end[0]) if end.size else pixels.shape[1]
            if width >= 2 and filled[:, :width].sum() >= 4 * width:
                return (395,13,11), text[:,22:148], width
    return None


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
    signals: tuple
    mana: float
    life: float
    bars: tuple = ()
    xp: float | None = None
    remaining: float | None = None
    combat_value: float | None = None
    context_weight: float = 0.
    goal_id: int | str | None = None
    skill_name: str = ""
    boss_point: tuple | None = None


class ScoreRun:
    def __init__(self, root, encoder, session):
        folder = Path(root) / "score_rl"
        self.session = session
        self.encoder = encoder
        self.encode_pool = ThreadPoolExecutor(max_workers=3,thread_name_prefix="score-image")
        self.policy = ScorePolicy(folder, STATE_DIM, ACTION_DIM, group_by=action_groups,aim_index=-1,
                                  previous_dim=PRE_MAP_STATE_DIM, movement=MOVEMENT_SLICE, targets=TARGET_SLICE, roll=ROLL_INDEX,
                                  duration=PRE_BAR_ACTION_DIM-4, previous_action_dim=PRE_BAR_ACTION_DIM)
        self.book = Expedition(folder)
        self.landmark = Landmark()
        self.landmark_key = ""
        self.log_path = folder / "decisions.jsonl"
        self.journal = DecisionJournal(self.log_path)
        self._restore_log_memory()
        self.reader = Reader()
        self.supply = WaystoneSupply(root)
        self.atlas_progress = AtlasProgress()
        self.supply.tier = self.reader.desired_tier = self.book.desired_tier
        self.recent_combat = deque()
        self.death_summary = ""
        self.survey = Survey(folder)
        self.exploration = Exploration()
        self.vitality = Vitality()
        self.zone = ""
        self.pending = self.proposal = None
        self.ack_time = self.last_frame = 0.
        self.rewards = Counter()
        self.totals = Counter()
        self.last_rewards = {}
        self.last_action = ""
        self.captures = {}
        self.last_enemy = None
        self.last_danger = -100.
        self.last_flask = -100.
        self.moved = False
        self.start_position = 0j
        self.approved = self.rejected = 0
        self.next_banner = 0.
        self.was_open = set()
        self.portal_attempts=0
        self.activation = None
        self.destination = None
        self.insertion = None
        self.refill_seen = 0
        self.selection = None
        self.ui_actions = {}
        self.last_attack = -10.
        self.xp_floor = None
        self.xp_confirm = None
        self.xp_high = 0.
        self.xp = None
        self.edge_once = self.edge_peak = None
        self.edge_shot = None
        self.enemy_seen = -10.
        self.enemy = 0.
        self.killed = False
        self.dead = False
        self.revive_due = False
        self.deaths = 0
        self.deferred = None
        self.interrupted_death = False
        self.held_life = None
        self.cut_short = False
        self.resolved = None
        self.shot = self.shot_result = None
        self.target_trace = self.observed_hit = None
        self._survey_hold = None
        self._landmark_rebased = set()
        self._next_boss_restore = 0.
        self._depleted_streak = 0
        self._empty_device = None
        self._shifted_target = None
        self._device_receipt = None
        self._receipt_empty_frames = 0
        self._dead_ring_zone = ""
        self._dead_ring_at = 0.0
        self._ring_fail_streak = 0
        self._bad_atlas_nodes = {}
        self._atlas_inspections = 0
        self.focus = EnemyFocus()
        self.ranger = RangerCombat()
        self._stash_resupply_streak = 0
        self.combat_judge = vision_judge.LiveCombatJudge(root)
        self._field_frame = self._shot_before = self._hit_review = None
        self._scored_shot = None
        self._pending_hit_source = None
        self._shot_bar = None
        self._matched_hit = False

    def hold_failed(self,captured,zone,reason):
        if self.pending:
            self._log(self.pending,"keep_failed",False,{},reason=reason)
        self.unverified(captured,zone,0)
        self.cut_short = self.deferred is not None

    def unverified(self, captured, zone, deaths):
        pending = self.pending or self.deferred
        resolved = self.resolved
        previous_death = self.interrupted_death or bool(deaths)
        life = self.held_life or (self.vitality.previous,self.vitality.debt,dict(self.rewards))
        interrupted = self.cut_short
        self.interrupt()
        if resolved and resolved[0].zone == zone and 0 < captured - resolved[0].captured <= 6.:
            self.resolved = resolved
        travel = pending and pending.action.label in ("ring", "revive", "hideout", "activate")
        transfer = (pending and pending.action.kind=="transfer" and pending.screen in ("stash","atlas")
                    and zone and zone==pending.zone==self.book.private_hub and not previous_death)
        if pending and ((pending.screen == "field" and zone == pending.zone) or travel or transfer) and (
                0 < captured - self.ack_time <= (20. if travel else 6.)):
            self.deferred = pending
            self.cut_short = interrupted
            self.interrupted_death = previous_death
            if not previous_death and pending.screen == "field":
                self.held_life = life

    def attack_confirmed(self, at):
        self.last_attack = at
        self.shot = self.pending
        self.shot_result = None
        self._shot_before = None
        self._shot_bar = self.last_enemy
        self._matched_hit = False
        self.target_trace = self.observed_hit = None
        if self.shot:
            aimed = [bar for bar in self.shot.bars if aim_relation(self.shot.action,(bar,))]
            if (self._field_frame is not None and self.shot.captured == self.last_frame
                    and self.shot.screen == "field" and self.shot.zone == self.zone
                    and getattr(self.shot, "skill_name", "") not in ("Barrage", "Ice-Tipped_Arrows", "Escape_Shot")
                    and (len(aimed) == 1 or (not aimed and "confirmed_target" in self.shot.signals))):
                self._shot_before = self._field_frame.copy()
            if len(aimed)==1:
                x,y,width=aimed[0]
                self.target_trace=(complex(x,y),width,width,self.shot.captured)

    def track_hit(self,bars,now):
        trace,self.target_trace=self.target_trace,None
        if not trace or self.observed_hit or self.zone!=self.shot.zone or now-self.last_attack>2.2:
            return
        last,initial,previous,at=trace
        if not 0<now-at<=.75:
            return
        radius=min(65,16+(now-at)*100)
        expected=last-self.exploration.shift
        matches=[(complex(x,y),width) for x,y,width in bars if abs(complex(x,y)-expected)<radius]
        if len(matches)!=1:
            return
        pos,width=matches[0]
        if width>previous+2:
            return
        if initial-max(width,previous)>=4:
            self.observed_hit=(initial,max(width,previous))
            self._matched_hit = True
            self.combat_reward("damage",.65*(initial-max(width,previous))/70.,now)
        else:
            self.target_trace=(pos,initial,width,now)

    def combat_reward(self, kind, amount, now):
        if not self.shot or self.shot.zone != self.zone or not 0 < now - self.last_attack <= 2.2:
            return
        if kind == "damage" and self.observed_hit is not None:
            if self._scored_shot is self.shot:
                return
            self._scored_shot = self.shot
            moving = (self._matched_hit and self.pending is self.shot and any(key.startswith("move_") for key in self.shot.action.keys)
                      and self.exploration.verified >= 2 and abs(self.exploration.shift) >= 2)
            review = dict(shot=self.shot, row=self.shot_result, local=amount, widths=self.observed_hit,
                          matched=self._matched_hit, moving=moving, key=f"{self.session}:{self.shot.captured!r}")
            category = "attack" if "mouse_right" in self.shot.action.keys else "skill"
            if (self._matched_hit and self._hit_review is None and self._shot_before is not None and self._field_frame is not None
                    and self.combat_judge.submit(review["key"], category, self._shot_before, self._field_frame)):
                self._hit_review = review
            else:
                self._credit_hit(review, None)
            return
        if self.shot is self.pending:
            self.rewards[kind] += amount
        elif self.shot_result is not None and self.policy.credit(*self.shot_result, amount):
            self.totals[kind] += amount
            self._log(self.shot, "delayed_result", True, {kind:amount})

    def _credit_hit(self, review, vote):
        shot = review["shot"]
        amount = review["local"] if vote is None else vote
        scores = {"damage": amount}
        if amount > 0 and review["matched"]:
            if review["moving"]:
                scores["moving_hit"] = min(.15, review["local"] * .3)
            if review["local"] > .2:
                scores["heavy_hit"] = min(.2, (review["local"] - .2) * .5)
            if sum(bool(aim_relation(shot.action,(bar,))) for bar in shot.bars) == 1:
                if "rare_focus" in shot.signals:
                    scores["rare_hit"] = min(.1, review["local"] * .2)
                if "frozen_focus" in shot.signals and getattr(shot, "skill_name", "") == "Snipe":
                    scores["frozen_snipe"] = min(.15, review["local"] * .3)
        if shot is self.pending:
            self.rewards.update(scores)
            self._pending_hit_source = (shot, "local" if vote is None else "openai", review["widths"])
        elif review["row"] is not None and self.policy.credit(*review["row"], sum(scores.values())):
            self.totals.update(scores)
            self._log(shot, "delayed_result", True, scores, hit_widths=review["widths"],
                      damage_judge="local" if vote is None else "openai")

    def _collect_combat(self, ending=False):
        for key, vote in self.combat_judge.collect():
            if self._hit_review is not None and self._hit_review["key"] == key:
                review, self._hit_review = self._hit_review, None
                self._credit_hit(review, vote)
        review = self._hit_review
        if review is not None and (ending or (review["row"] is not None and len(self.policy.replay) >= 12
                and self.policy.replay[-12][0] is review["row"][0])):
            self._hit_review = None
            self._credit_hit(review, None)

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

    def experience_progress(self,now):
        if self.enemy:
            self.enemy_seen = now
        old, self.edge_once = self.edge_once, self.xp
        shot = self.edge_shot
        self.edge_shot = self.shot if now-self.enemy_seen <= 2.2 and 0 < now-self.last_attack <= 2.2 else None
        if self.xp is None or old is None or self.xp < old:
            return
        peak = self.edge_peak
        self.edge_peak = max(peak or 0.,old)
        if (peak is not None and 0 < old-peak <= .03 and not self.killed
                and shot is not None and shot is self.shot):
            self.combat_reward("xp_progress",min(.65,(old-peak)*145),now)

    def arm_verification(self, offer, now):
        if (self.revive_due and offer.screen=="death" and offer.action.kind=="click"
                and offer.action.label=="revive"):
            self.ui_actions["revive"]=(offer,now,None)
        stage = {"stone":"inserted", "node":"selected", "activate":"activated",
                 "device":"atlas", "hideout":"hideout", "waypoint":"waypoint"}.get(offer.action.label)
        if stage and (stage != "inserted" or offer.screen == "atlas"):
            self.ui_actions[stage] = (offer,now,None)
        if (offer.screen=="stash" and offer.action.kind=="transfer" and offer.action.label=="stone"
                and {"personal","bag_unmarked","stock"}.issubset(offer.signals)):
            self.ui_actions["supplied"] = (offer,now,None)
            self.refill_seen = 0
        if offer.action.label == "ring" and offer.screen == "field":
            self.ui_actions["early_exit"] = (offer,now,None)
        if offer.action.label == "ring" and offer.screen == "hideout":
            self.ui_actions["entered"] = (offer,now,None)
        if offer.screen == "atlas" and offer.action.label in ("node","close","stone"):
            self.activation = None
            self.ui_actions.pop("activated",None)
        if offer.screen == "atlas" and offer.action.label == "activate":
            self._device_receipt = None
            self._receipt_empty_frames = 0
            self.activation = (offer.zone, now, 0)
            self._clear_dead_ring()
            self._bad_atlas_nodes.clear()
        if offer.screen == "atlas" and offer.action.label in ("close", "node"):
            self.insertion = None
            self.selection = (offer.zone, now, 0) if offer.action.label == "node" else None
        if (offer.screen == "atlas" and offer.action.kind == "transfer"
                and offer.action.label == "stone"):
            self._device_receipt = None
            self._receipt_empty_frames = 0
            self.insertion = (offer.zone, now, 0)
        if offer.screen == "waypoint" and offer.action.label == "hideout":
            self.destination = offer.zone, now

    def private_hub(self, zone, now):
        if not zone or not zone.lower().startswith("hideout"):
            return False
        if self.destination:
            source, at = self.destination
            if now <= at:
                return False
            if now - at > 20.:
                self.destination = None
            elif source and zone != source:
                self.book.private_hub = zone
                self.book.save()
                self.destination = None
        return self.book.private_hub == zone

    def _credit_milestones(self, scores, now):
        recovered = []
        for kind, amount in scores.items():
            link = self.ui_actions.pop(kind,None)
            if link is None:
                if kind not in ("selected","inserted","activated"):
                    self.rewards[kind] += amount
                continue
            offer, stamp, row = link
            if not 0 < now - stamp <= 20.:
                continue
            if offer is self.pending:
                self.rewards[kind] += amount
                continue
            if row is None:
                recovered.append((offer,kind,amount))
                continue
            elif not self.policy.credit(*row, amount):
                continue
            self.totals[kind] += amount
            self._log(offer,"delayed_result",True,{kind:amount})
        return recovered

    @staticmethod
    def transfer_progress(previous,scene):
        if (previous.action.kind!="transfer" or previous.action.label!="stone"
                or previous.screen!=scene.screen):
            return False
        if scene.screen=="stash":
            return ({"personal","bag_unmarked","stock"}.issubset(previous.signals)
                    and {"personal","bag_marked"}.issubset(scene.signals))
        return (scene.screen=="atlas" and "occupied" not in previous.signals
                and {"selected","occupied"}.issubset(scene.signals))

    def lost_stage(self, previous, scene):
        if (previous.screen=="stash" and previous.action.label=="close" and scene.screen=="hideout"
                and {"personal","bag_unmarked"}.issubset(previous.signals)
                and ("stock" in previous.signals or "tab" in previous.targets)):
            return -.35
        if previous.screen=="atlas" and {"bag_unmarked","bag_tier_mismatch","tier_incompatible","travel_only"}.intersection(getattr(previous,"signals",())):
            return 0.
        if (previous.screen != "atlas" or scene.screen not in ("hideout","stash")
                or previous.action.label != "close" or self.activation is not None):
            return 0.
        if "activate" in previous.targets:
            return -1.25
        if "inserted" in self.book.stages and "occupied" in getattr(previous,"signals",()):
            return -.65
        if "stone" in previous.targets:
            return -.65
        if "node" in previous.targets and scene.screen == "hideout":
            return -.25
        return 0.

    def _clear_dead_ring(self):
        self._dead_ring_zone = ""
        self._dead_ring_at = 0.0
        self._ring_fail_streak = 0

    def _is_dead_ring(self, zone, captured):
        if not self._dead_ring_zone or self._dead_ring_zone != zone:
            return False
        if captured - self._dead_ring_at >= 45.0:
            self._clear_dead_ring()
            return False
        return self.activation is None

    @property
    def raw_frame(self):
        return self.reader.original

    @property
    def needs_supply(self):
        return not self.book.supplied

    def is_private_hub(self, scene, zone):
        signals = getattr(scene, "signals", ()) or ()
        return (bool(zone) and zone == self.book.private_hub) or "personal" in signals

    def verify_insertion(self, scene, zone, captured):
        dead_ring = self._is_dead_ring(zone, captured)
        if self._device_receipt != zone:
            self._device_receipt = None
            self._receipt_empty_frames = 0
        if scene.screen=="atlas" and {"occupied","tier_incompatible"}.issubset(scene.signals):
            self._device_receipt = self.insertion = self.activation = None
            self._receipt_empty_frames = 0
            self.ui_actions.pop("inserted",None)
            self.ui_actions.pop("activated",None)
            return replace(scene,targets=tuple(t for t in scene.targets if t.name=="close"))
        if scene.screen == "atlas" and "covered_title" in scene.signals:
            if self.selection and self.selection[0] != zone:
                self.selection = None
            if self.insertion and self.insertion[0] != zone:
                self.insertion = None
            return scene
        stock_seen = not {"occupied", "bag_marked", "supplied"}.isdisjoint(scene.signals)
        if stock_seen or (self._empty_device and zone != self._empty_device[0]):
            self._empty_device = None
        if scene.screen == "hideout" and self.is_private_hub(scene, zone):
            drop_targets = {"waypoint"}
            if (zone and zone==self.book.private_hub and "activated" in self.book.stages
                    and self.book.slot_tier==self.book.desired_tier and not dead_ring):
                drop_targets.update(("device","stash"))
            if self.book.supplied:
                drop_targets.add("stash")
            elif (zone and self._empty_device and scene.inventory_closed
                  and ("bag_unmarked" in scene.signals or self._empty_device[1]=="bag_tier_mismatch")
                  and "supply_check_device" not in scene.signals
                  and self.insertion is None and self.activation is None
                  and self.book.stages.isdisjoint(("inserted", "activated"))
                  and (dead_ring or not any(t.name == "ring" for t in scene.targets))
                  and (scene.supply_offset is not None or any(t.name == "stash" for t in scene.targets))):
                drop_targets.add("device")
            scene = replace(scene, targets=tuple(t for t in scene.targets if t.name not in drop_targets))
        if scene.screen == "hideout" and dead_ring:
            scene = replace(scene, targets=tuple(t for t in scene.targets if t.name != "ring"))
        elif (scene.screen == "hideout" and "activated" in self.book.stages
                and zone and zone==self.book.private_hub
                and any(t.name == "ring" for t in scene.targets)):
            scene = replace(scene, targets=tuple(t for t in scene.targets if t.name not in ("device", "stash", "waypoint")))
        if (scene.screen == "stash" and "inserted" in self.book.stages and "activated" not in self.book.stages):
            scene = replace(scene,targets=tuple(t for t in scene.targets if t.name == "close"))
        if scene.screen != "atlas":
            self.insertion = None
            self.selection = None
            self._receipt_empty_frames = 0
            self._bad_atlas_nodes.clear()
            return scene
        if self._bad_atlas_nodes:
            node_targets = [t for t in scene.targets if t.name == "node"]
            if len(node_targets) > 1:
                bad_pts = [pt for (bz, pt), ttl in self._bad_atlas_nodes.items() if bz and bz == zone and ttl > 0]
                if bad_pts:
                    good_nodes = [
                        t for t in node_targets
                        if not any((t.point[0] - bx) ** 2 + (t.point[1] - by) ** 2 <= 784 for bx, by in bad_pts)
                    ]
                    if good_nodes:
                        good_set = set(good_nodes)
                        scene = replace(
                            scene,
                            targets=tuple(t for t in scene.targets if t.name != "node" or t in good_set),
                        )
        ready = False
        if self.selection:
            source, at, seen = self.selection
            if source != zone or (captured - at > 10. and seen < 2):
                self.selection = None
            elif captured > at:
                seen = min(2,seen+1) if "selected" in scene.signals else 0
                self.selection = (source,at,seen)
                ready = seen == 2
        if (ready and zone == self.book.private_hub and not stock_seen
                and {"bag_unmarked","bag_tier_mismatch"}.intersection(scene.signals)):
            self._empty_device = zone, "bag_tier_mismatch" if "bag_tier_mismatch" in scene.signals else "bag_unmarked"
        if zone and self._device_receipt == zone:
            empty_slot = ready and self._empty_compatible_slot(scene.signals)
            self._receipt_empty_frames = self._receipt_empty_frames + 1 if empty_slot else 0
            if self._receipt_empty_frames >= 2:
                self._device_receipt = None
        if not ready:
            scene = replace(scene, signals=tuple(t for t in scene.signals if t != "selected"),
                            targets=tuple(t for t in scene.targets if t.name not in ("stone","activate")))
        elif (zone and (f"slot_tier_{self.book.desired_tier}" in scene.signals or
              (self.book.desired_tier==1 and "slot_tier_one" in scene.signals)) and "occupied" in scene.signals
              and self.book.private_hub == zone and ("inserted" in self.book.stages or self._device_receipt == zone)):
            return self._prune_atlas_close(replace(scene, signals=scene.signals + ("inserted",)))
        if self.insertion:
            source, at, seen = self.insertion
            if source != zone or (captured - at > 10. and seen < 2):
                self.insertion = None
            elif captured > at:
                if "selected" in scene.signals and "occupied" in scene.signals:
                    if zone and zone == self.book.private_hub and self.activation is None and "activated" not in self.book.stages:
                        self._device_receipt = zone
                        self._receipt_empty_frames = 0
                    self.insertion = (source, at, min(2, seen+1))
                elif seen:
                    self.insertion = None
        return self._prune_atlas_close(replace(scene, targets=tuple(t for t in scene.targets if t.name != "activate")))

    @staticmethod
    def _prune_atlas_close(scene):
        if (scene.screen == "atlas"
                and not {"bag_unmarked", "tier_incompatible", "travel_only"}.intersection(scene.signals)
                and any(t.name in ("activate", "stone") for t in scene.targets)):
            return replace(scene, targets=tuple(t for t in scene.targets if t.name != "close"))
        return scene

    def restore_arrival(self, zone, started):
        if not zone.lower().startswith("hideout") or not started:
            return False
        if self.book.private_hub == zone:
            return True
        try:
            with self.log_path.open("rb") as stream:
                stream.seek(max(0, self.log_path.stat().st_size - 2_097_152))
                lines = stream.read().splitlines()
            for line in reversed(lines):
                if b"click/hideout" not in line:
                    continue
                row = json.loads(line)
                sid = row.get("session", "")
                if (not re.fullmatch(r"session_\d{8}T\d{6}Z_\d{6}_[0-9a-f]{6}", sid)
                        or row.get("source") != "score_policy" or row.get("event") != "decision"
                        or row.get("screen") != "waypoint" or row.get("action") != "click/hideout"
                        or row.get("ack") is not True or not row.get("instance")
                        or row["instance"] == zone or not -1 < started - row["t"] <= 20.):
                    continue
                record = self.log_path.parent.parent / "vision_session_history" / (sid + ".json")
                history = json.loads(record.read_text(encoding="utf8"))
                version = tuple(map(int, history["app_version"].split(".")))
                if history.get("session_id") == sid and version >= (1, 1, 364):
                    self.book.private_hub = zone
                    self.book.save()
                    return True
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return False
        return False

    def restore_insertion(self, zone, started):
        if (not started or not zone or zone!=self.book.private_hub or zone!=self.book.zone
                or (not self.book.unfinished and self.book.last_clear not in self.book.returned)
                or self.book.stages.intersection(("inserted","activated")) or self.journal.pending):
            return False
        proof = None
        next_decision = None
        next_empty_slot = None
        try:
            versions = self.journal.history_version()
            for row in self.journal.newest_first(versions):
                if row.get("source")!="score_policy" or row.get("event") != "decision":
                    continue
                if row["t"] < started or row["instance"] != zone:
                    return False
                if row["action"] == "click/activate":
                    return False
                if (row.get("screen")=="atlas"
                        and {"occupied","tier_incompatible"}.issubset(row.get("signals",()))):
                    return False
                late_transfer = (row.get("reason") == "late_ack" and row.get("action") == "transfer/stone"
                                 and row.get("screen") == "atlas")
                if row.get("ack") is not True and not late_transfer:
                    continue
                following = next_decision
                if row.get("ack") is True:
                    next_decision = row
                    signals = row.get("signals", ())
                    empty_slot = (row.get("screen") == "atlas" and self._empty_compatible_slot(signals)
                                  and row["action"] != "transfer/stone")
                    if empty_slot and next_empty_slot and row["session"] == next_empty_slot[0] and row["t"] < next_empty_slot[1]:
                        return False
                    next_empty_slot = (row["session"], row["t"]) if empty_slot else None
                if row.get("screen")!="atlas":
                    continue
                signals=set(row.get("signals",()))
                expected = f"slot_tier_{self.book.desired_tier}"
                if ({"atlas","selected","occupied","inserted"}<=signals
                        and (expected in signals or (self.book.desired_tier==1 and "slot_tier_one" in signals))):
                    proof=row
                if row["action"]!="transfer/stone":
                    continue
                if row.get("device_tier",1) != self.book.desired_tier:
                    return False
                sid=row["session"]
                if (not {"atlas","selected"}<=signals or "stone" not in row["labels"]
                        or not re.fullmatch(r"session_\d{8}T\d{6}Z_\d{6}_[0-9a-f]{6}",sid)):
                    if late_transfer:
                        continue
                    return False
                fully_confirmed = proof and proof["session"] == sid and 0 < proof["t"] - row["t"] <= 10.
                if not late_transfer and not fully_confirmed and not self._followed_by_occupied_slot(row, following):
                    return False
                path=self.log_path.parent.parent/"vision_session_history"/(sid+".json")
                history=json.loads(path.read_text(encoding="utf8"))
                if (history.get("session_id")!=sid or history.get("mode")!="practice"
                        or tuple(map(int,history["app_version"].split(".")))<(1,1,375)):
                    return False
                if late_transfer and not self._verified_late_transfer(row, following, history):
                    continue
                if self.journal.pending or versions != self.journal.history_version():
                    return False
                if not late_transfer and not fully_confirmed:
                    self._device_receipt = zone
                    self._receipt_empty_frames = 0
                    return True
                self.book.stages.update(("atlas","selected","inserted"))
                self.book.save()
                return True
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return False
        return False

    @staticmethod
    def _empty_compatible_slot(signals):
        return "selected" in signals and {"occupied", "travel_only", "tier_incompatible"}.isdisjoint(signals)

    def restore_boss_goal(self, zone, now):
        survey = self.survey
        if (not zone or zone != survey.zone or self.book.unfinished != zone or zone in self.book.cleared
                or survey.pair_id is None or now < self._next_boss_restore):
            return
        self._next_boss_restore = now + 10.
        photo = self.log_path.parent / "evidence" / "death.jpg"
        try:
            stamp = photo.stat().st_mtime
            if stamp <= survey.boss_death_stamp:
                return
            frame = cv2.imread(str(photo))
            if frame is None or frame.shape != (576, 960, 3) or photo.stat().st_mtime != stamp:
                return
            bar = health_bar(frame)
            if bar is None:
                return
            x, y, h = bar[0]
            if not (0 <= x < 80 and 8 <= y < 17 and 10 <= h <= 20):
                return
            for path in (self.log_path, self.log_path.with_suffix(".previous.jsonl")):
                if not path.is_file():
                    continue
                with path.open("rb") as stream:
                    stream.seek(max(0, path.stat().st_size - 4_194_304))
                    for line in reversed(stream.read().splitlines()):
                        if b'"click/revive"' not in line:
                            continue
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if (row.get("source") == "score_policy" and row.get("event") == "decision"
                                and row.get("ack") is True and row.get("screen") == "death"
                                and row.get("action") == "click/revive" and row.get("instance") == zone
                                and -1. <= row.get("t", 0.) - stamp <= 5.):
                            survey.remember_boss_death(zone, frame, stamp)
                            return
        except (OSError, TypeError, ValueError):
            return

    @staticmethod
    def _followed_by_occupied_slot(row, following):
        return (following is not None and following.get("ack") is True and following.get("screen") == "atlas"
                and following.get("session") == row["session"] and following.get("instance") == row["instance"]
                and 0 < following["t"] - row["t"] <= 2 and "occupied" not in row["signals"]
                and {"selected", "occupied"}.issubset(following.get("signals", ())))

    @staticmethod
    def _verified_late_transfer(row, following, history):
        if not ScoreRun._followed_by_occupied_slot(row, following):
            return False
        dispatch = row.get("stages_ms", {}).get("input", -1)
        elapsed = row.get("capture_to_ack_ms", 0)
        if not (0 <= dispatch < 800 and 850 <= elapsed <= 2000):
            return False
        start = datetime.fromisoformat(history["started_at"]).timestamp()
        finish = 1000 * (row["t"] - start)
        clicks = [e for e in history.get("action_events", ()) if isinstance(e, dict)
                  if e.get("kind") == "click" and e.get("event") == "mouse_left"
                  and isinstance(e.get("at_ms"), (int, float)) and -5 <= finish - e["at_ms"] < 1000]
        return (len(clicks) == 1 and isinstance(clicks[0].get("duration_ms"), (int, float))
                and abs(clicks[0]["duration_ms"] - (elapsed - dispatch)) <= 10)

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
        if count == 2:
            self._clear_dead_ring()
        return count == 2

    def read_parallel(self,frame,captured,read,*,field=True):
        if self.pending and captured-self.ack_time<self.pending.action.duration:
            return read(),None
        task=self.encode_pool.submit(self.encoder.encode,frame)
        masks=self.encode_pool.submit(vision_io_core.build_interaction_zones_bgr,frame) if field else None
        try:
            scene=read()
        finally:
            encoded=task.result()
            zones=masks.result() if masks is not None else None
        if scene is not None and scene.screen=="field":
            scene=replace(scene,zones=zones)
        return scene,encoded

    def _restore_log_memory(self):
        combat, interface = CombatValue(None), InterfaceValue(None)
        complete = self.journal.replay(combat.observe, interface.observe)
        if complete or not hasattr(self, "combat"):
            self.combat, self.interface = combat, interface
        self._history_retry_at = None if complete else time.monotonic() + 2.

    def close(self):
        self._collect_combat(ending=True)
        self.combat_judge.close()
        self.encode_pool.shutdown(wait=True)
        self.reader.close()
        self.policy.save()
        self.journal.flush(force=True)

    def recover(self,zone,now,code):
        last=self.pending or self.deferred or (self.resolved[0] if self.resolved else None)
        if last and last.screen=="field" and last.zone==zone:
            self._log(last,"frame_gap",False,{},reason=code,
                      elapsed_ms=round((now-last.captured)*1000))
            if code in ("frozen_screen","capture_no_frame","menu_or_edit","liveness_recovering","unsafe_screen"):
                self.unverified(now,zone,0)
                self.cut_short=True
                return
        self.interrupt()

    def interrupt(self):
        self.focus = EnemyFocus()
        self.ranger.observe_motion(None,self.last_frame)
        self.pending = self.proposal = None
        self.cut_short = False
        self.target_trace = None
        self.held_life = None
        self.landmark.observe(None)
        self.resolved = None
        self.deferred = None
        self.interrupted_death = False
        self.rewards.clear()
        self.exploration.interrupt()
        self.vitality.observe(None)
        self.last_enemy = None
        self.last_attack = -10.
        self.xp_floor = self.xp_confirm = None
        self.edge_once = None
        self.enemy_seen = -10.
        self.was_open.clear()

    def _observe_enemy(self, frame, now, bar=...):
        if bar is ...:
            bar = health_bar(frame)
        if bar is None:
            self.last_enemy = None
            return 0.
        anchor, name, width = bar
        if self.last_enemy is not None:
            old, marker, lowest = self.last_enemy
            if old == anchor and marker.shape == name.shape and np.count_nonzero(name != marker) < max(6, name.sum() * .18):
                if lowest - width >= 4:
                    if not self.observed_hit:
                        self.observed_hit=(lowest,width)
                        self._matched_hit = (self._shot_bar is not None and self._shot_bar[0] == anchor
                                             and self._shot_bar[1].shape == name.shape
                                             and np.count_nonzero(self._shot_bar[1] != name) < max(6, name.sum() * .18)
                                             and self._shot_bar[2] >= lowest)
                        self.combat_reward("damage", min(.65, (lowest - width) / 260.), now)
                    self.last_enemy = anchor, name, width
                return width / 422.
        self.last_enemy = anchor, name, width
        return width / 422.

    def _observe(self, frame, scene, captured, zone, kind, atlas, deaths):
        self._collect_combat(ending=bool(deaths or scene.screen != "field" or zone != self.zone))
        self._field_frame = frame if frame is self.reader.frame and scene.screen == "field" and not deaths else None
        if zone!=self.zone or deaths:
            self.portal_attempts=0
            self.ranger = RangerCombat()
        if zone!=self.zone and self.zone:
            self.atlas_progress = AtlasProgress()
            self.supply.observe("",zone,captured)
            self.reader._bag_tiers.clear()
        if zone!=self.zone or deaths or scene.screen!="field":
            self.focus = EnemyFocus()
        if zone != self.zone:
            self.exploration = Exploration()
            self._shifted_target = None
            self.vitality = Vitality()
            self.zone = zone
            self.reader.frontier = None
            self.last_enemy = None
            self.last_attack = -10.
            self.xp_floor = self.xp_confirm = None
            self.xp_high = 0.
            self.edge_once = self.edge_peak = None
            self.enemy_seen = -10.
            self.was_open.clear()
            self._survey_hold = None
            self._depleted_streak = 0
            if zone:
                self._clear_dead_ring()
            self._bad_atlas_nodes.clear()
            self._stash_resupply_streak = 0
        if scene.screen != "atlas":
            self._bad_atlas_nodes.clear()
            self._atlas_inspections = 0
        elif self._bad_atlas_nodes:
            self._bad_atlas_nodes = {k: v - 1 for k, v in self._bad_atlas_nodes.items() if v > 1}
        if (scene.screen == "atlas" and bool(zone) and zone == self.book.private_hub
                and {"bag_unmarked","bag_tier_mismatch"}.intersection(scene.signals)
                and not {"occupied", "bag_marked", "supplied"}.intersection(scene.signals)):
            self._depleted_streak += 1
            if self._depleted_streak >= 2:
                self.book.mark_depleted()
        else:
            self._depleted_streak = 0
        if (scene.screen != "stash" or "bag_unmarked" not in scene.signals
                or "bag_marked" in scene.signals or "supplied" in scene.signals):
            self._stash_resupply_streak = 0
        self.policy.set_surface(None)
        dt = captured - self.last_frame
        self.last_frame = captured
        visible = {t.name for t in scene.targets}
        dead_ring = self._is_dead_ring(zone, captured)
        supply = (scene.screen=="hideout" and self.is_private_hub(scene, zone)
                  and {"supply_check_device","supply_seek_vendor"}.isdisjoint(scene.signals)
                  and "activated" not in self.book.stages
                  and self.needs_supply
                  and "bag_unmarked" in scene.signals and ("ring" not in visible or dead_ring))
        if supply:
            scene = replace(scene,offset=scene.supply_offset)
        key = zone+"/vendor" if "supply_seek_vendor" in scene.signals else zone+"/supply" if supply else zone
        if (zone and zone==self.book.private_hub and scene.screen=="hideout" and scene.inventory_closed
                and "activated" in self.book.stages and self.book.slot_tier==self.book.desired_tier
                and frame is self.reader.frame and not dead_ring):
            from .vision_score_scene import portal_group_offset
            offset = portal_group_offset(self.reader.original)
            if offset is not None:
                scene=replace(scene,offset=offset)
                key=zone+"/entry"
        self.enemy = 0.
        self.xp = None
        self.killed = False
        if scene.screen == "field" and not deaths:
            vitality = self.vitality.observe(scene.life)
            if vitality:
                self.rewards["life"] += vitality
            bar = health_bar(frame)
            if vitality < 0 or bar is not None or scene.bars:
                self.last_danger = captured
            movement = self.exploration.observe(frame, dt, danger=captured - self.last_danger < 2.)
            self.ranger.observe_motion(self.exploration.shift if self.exploration.verified else None,captured)
            enemy = self._observe_enemy(frame, captured, bar)
            enemy = max(enemy,max((v/70. for _,_,v in scene.bars),default=0.))
            self.enemy = enemy
            focused, traits = self.focus.observe(frame,scene.bars,scene.cursor,self.exploration.shift,captured,bar)
            if traits:
                scene = replace(scene,focus=focused,signals=scene.signals+traits,
                                boss_point=getattr(self.focus,"boss_point",None))
            self.xp = experience_edge(self.reader.original) if frame is self.reader.frame else None
            self.killed = self.resolve_combat(enemy, self.xp, captured, deaths)
            self.experience_progress(captured)
            if self.killed:
                self.combat_reward("kill", 1., captured)
            self.track_hit(scene.bars,captured)
            if movement:
                self.rewards["explore" if movement > 0 else "stall" if self.exploration.stalled else "loop"] += movement
            scene = replace(scene, enemy=enemy, shift=self.exploration.shift,
                            stalled=self.exploration.stalled, motion=self.exploration.motion)
            if self.book.last_clear == zone:
                if self.survey.zone == zone:
                    self.survey.finish_boss_return()
                self._survey_hold = None
                scene = replace(scene,offset=None,remaining=None)
            elif atlas and frame is self.reader.frame and captured-self.last_danger>=2.:
                raw=self.reader.original
                overlay=_overlay_crop(raw,760,652)
                if overlay is not None:
                    self.restore_boss_goal(zone, captured)
                    observed=self.survey.observe(zone,wall_observation(raw),scene.offset,scene.frontiers)
                    goal=self.survey.goal
                    cost=self.survey.cost
                    if cost is None and observed is not None and observed in scene.frontiers:
                        cost=remaining_surface(overlay[1],observed)
                    if observed is not None and goal is not None and goal != "boss_retry":
                        self._survey_hold=(zone,goal,observed,cost,0)
                    elif (observed is None and self._survey_hold is not None
                            and self._survey_hold[0]==zone and self._survey_hold[4]<4
                            and self.survey.zone==zone and self.survey.pair
                            and self.survey.boss_world is None
                            and not self.survey.is_cooled_down(self._survey_hold[1])):
                        h_zone,h_goal,h_off,h_cost,h_miss=self._survey_hold
                        self._survey_hold=(h_zone,h_goal,h_off,h_cost,h_miss+1)
                        observed=h_off
                        cost=h_cost
                        goal=h_goal
                    else:
                        self._survey_hold=None
                    self.policy.set_surface(cost)
                    remaining=cost.distance if cost is not None else None
                    if observed is not None and goal == "boss_retry":
                        scene = replace(scene, offset=observed, remaining=remaining, goal_id=goal,
                                        signals=scene.signals + ("boss_retry",))
                    elif observed is not None and (observed == scene.offset or observed in scene.frontiers):
                        self.reader.frontier=observed
                        self.reader.frontier_misses=0
                        scene=replace(scene,offset=observed,remaining=remaining,goal_id=goal)
                    elif observed is not None:
                        scene=replace(scene,offset=observed,remaining=remaining,goal_id=goal,
                                      signals=scene.signals+("registered_frontier",))
            elif atlas and scene.goal_id is None and self.survey.zone == zone and self.survey.goal is not None:
                self._survey_hold = None
                scene = replace(scene, goal_id=self.survey.goal)
            elif captured - self.last_danger < 2.:
                self._survey_hold = None
        else:
            self._survey_hold = None
            self.ranger.observe_motion(None,captured)
            self.exploration.interrupt()
            self.target_trace = None
            self.edge_once = None
            self.enemy_seen = -10.
            if deaths:
                self.xp_high = 0.
                self.edge_peak = None
            self.vitality.observe(None)
            self.resolve_combat(0, None, captured, deaths)
            self.last_enemy = None
        signals = set(scene.signals)
        refill=self.ui_actions.get("supplied")
        if refill:
            if (scene.screen!="stash" or zone!=refill[0].zone or zone!=self.book.private_hub
                    or captured-refill[1]>6. or self.book.supplied):
                self.ui_actions.pop("supplied",None)
            elif captured>refill[1]:
                confirmed={"personal","bag_marked"}.issubset(signals)
                self.refill_seen=self.refill_seen+1 if confirmed else 0
                if self.refill_seen>=2:
                    signals.add("supplied")
        field = scene.screen == "field" and atlas and zone not in self.book.cleared and not deaths
        evading = field and captured-self.last_danger<2.
        self.policy.distance_enabled = not evading
        if field and scene.goal_id == "boss_retry":
            key = f"{zone}/boss_retry/{round(self.survey.boss_death_stamp * 1000)}"
        elif field and scene.goal_id is not None:
            key=f"{zone}/frontier/{scene.goal_id}"
        elif field and self.landmark_key.startswith(zone+"/frontier/"):
            key=self.landmark_key
        elif field and self.survey.boss_world is not None and self.landmark_key.startswith(zone + "/boss_retry/"):
            key = self.landmark_key
        if key != self.landmark_key:
            if not self.landmark_key or self.landmark_key.split("/")[0]!=zone:
                self.policy.begin_area(96 if atlas else 0)
            self.landmark = Landmark()
            self.landmark_key = key
            self.landmark.best = self.book.closest.get(key)
            if key in self._landmark_rebased:
                self.landmark._anchored = True
            else:
                self._landmark_rebased.add(key)
        if field and self.pending and self.pending.zone == zone and self.pending.screen == scene.screen:
            old = self.landmark.previous
            if ((old and scene.offset and 5 <= np.linalg.norm(np.subtract(old,scene.offset)) < 64)
                    or (self.exploration.verified >= 2 and abs(self.exploration.position-self.start_position) >= 12)):
                self.moved = True
                self.rewards.pop("stall",None)
        if evading or (field and scene.goal_id is None and key!=zone):
            progress=self.landmark.observe(None)
        else:
            progress=self.landmark.observe(scene.offset,scene.remaining)
        if (progress and zone and self.pending and self.pending.zone == zone
                and scene.screen == self.pending.screen and (field or scene.screen in ("town","hideout"))):
            self.book.closest[self.landmark_key] = self.landmark.best
            self.book.save()
            self.rewards["approach"] += progress
        if kind == "hideout" and not self.private_hub(zone, captured):
            signals.add("unverified_hub")
        transit = self.ui_actions.get("early_exit")
        if (transit and transit[0].zone == self.book.zone
                and 0 < captured - transit[1] <= 20. and not deaths and kind == "hideout"):
            signals.add("voluntary_return")
        entry=self.ui_actions.get("entered")
        if (atlas and entry and not deaths and self.book.zone==entry[0].zone==self.book.private_hub
                and zone!=entry[0].zone and 0<captured-entry[1]<=20.):
            signals.add("portal_entry")
        if deaths:
            self.ui_actions.pop("early_exit",None)
            self.ui_actions.pop("entered",None)
        if (scene.screen == "field" and self.pending and self.pending.zone == zone
                and self.pending.action.label == "button" and "ring" in visible - self.was_open):
            signals.add("new_portal")
        if scene.screen == "waypoint":
            signals.add("waypoint")
        self.was_open = visible
        if self.activation_confirmed(scene, zone, captured):
            signals.add("activated")
        scores=self.book.observe(zone, kind, atlas, deaths, signals)
        if self.reader.desired_tier != self.book.desired_tier:
            self.insertion = self.selection = self._device_receipt = self.activation = None
            self._empty_device = None
            self.ui_actions.pop("activated",None)
            self.reader.desired_tier = self.supply.tier = self.book.desired_tier
        if "supplied" in signals or scores.get("supplied", 0.) > 0.:
            self._bad_atlas_nodes.clear()
            self._stash_resupply_streak = 0
            if "supplied" not in scene.signals:
                scene = replace(scene, signals=scene.signals + ("supplied",))
        proofs=tuple(k+"_verified" for k in ("clear","return","cycle") if k in scores)
        if proofs:
            scene=replace(scene,signals=scene.signals+proofs)
        if "return" in scores and transit:
            self.ui_actions["return"]=self.ui_actions.pop("early_exit")
        if atlas and scene.screen=="field" and zone in self.book.cleared:
            scene=replace(scene,signals=scene.signals+("map_cleared",),offset=None,remaining=None,goal_id=None)
            self.policy.set_surface(None)
            self.policy.distance_enabled=False
        if scene.screen == "field":
            in_danger = bool(scene.bars or evading or (captured - self.last_danger < 2.0))
            unfinished_atlas = bool(
                atlas
                and zone not in self.book.cleared
                and "clear_verified" not in scene.signals
            )
            if in_danger or unfinished_atlas:
                scene = replace(scene, targets=tuple(t for t in scene.targets if t.name not in ("button", "ring")))
        if deaths:
            self.ui_actions.pop("revive",None)
            self.revive_due=False
        elif self.revive_due and scene.screen in ("field","town","hideout"):
            life=scene.life
            if scene.screen!="field" and self.reader.frame is frame:
                life=vision_io_core.estimate_hp_mp_ratio_bgr(frame)[0]
            if life>0:
                if "revive" in self.ui_actions:
                    scores["revive"]=1.
                self.revive_due=False
        return scene,self._credit_milestones(scores,captured)

    def offer(self, frame, *, scene, captured, zone, kind, atlas, deaths, bound, encoded=None):
        if captured <= self.last_frame or (self.pending and captured <= self.ack_time):
            return None
        if self.deferred is not None:
            elapsed = captured - self.ack_time
            if (0. < elapsed <= 1.25 and not deaths and not self.interrupted_death and zone
                    and zone==self.deferred.zone==self.book.private_hub
                    and self.transfer_progress(self.deferred,scene)):
                self.pending = self.deferred
            if (self.held_life is not None and scene.screen == "field" and not deaths
                    and self.deferred.zone == zone and 0. < elapsed <= 1.25):
                self.pending = self.deferred
                self.vitality.previous, self.vitality.debt, accumulated = self.held_life
                self.rewards.update(accumulated)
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
        self.held_life = None
        scene,recovered = self._observe(frame, scene, captured, zone, kind, atlas, deaths)
        self.capture_evidence(frame,scene,captured)
        previous = self.pending
        if deaths and not previous and self.resolved:
            last, x, a = self.resolved
            self.resolved = None
            if (last.screen == "field" and last.zone == zone and 0 < captured - last.captured <= 6.
                    and self.policy.correct_terminal(x, a, DEATH_PENALTY * deaths)):
                penalty = {"death": DEATH_PENALTY * deaths}
                self.revive_due=True
                self.totals.update(penalty)
                self.last_rewards = penalty
                self._log(last, "terminal_correction", True, penalty,prior_steps=self.policy.learn_terminal())
                self.policy.save()
        changed = (previous and scene.screen=="field" and
                   ((scene.bars and not previous.bars) or scene.life < previous.life-.06))
        holding = (previous and zone == previous.zone and previous.screen == scene.screen and not deaths
                   and not changed and not self.cut_short and captured - self.ack_time < previous.action.duration)
        if holding and not recovered:
            return None
        controls = bound() if callable(bound) else bound
        scene,controls = self.ranger.prepare(scene,controls,captured)
        choices = options(scene,controls)
        if (scene.screen == "stash" and "inventory_only" in scene.signals
                and any(c.kind == "click" and c.label == "close" for c in choices)):
            choices = [c for c in choices if c.kind != "wait"]
        embedding = self.encoder.encode(frame) if encoded is None else encoded
        state, vectors = features(frame, scene, choices, embedding, previous.vector if previous else None)
        for offer,event,amount in recovered:
            terminal = bool(deaths or scene.screen == "death" or offer.zone != zone)
            self.policy.update(offer.state,offer.vector,amount,
                               None if terminal else state,None if terminal else vectors)
            self.totals[event] += amount
            self._log(offer,"delayed_result",True,{event:amount},terminal=terminal)
        if holding:
            return None
        self.cut_short = False
        if previous:
            terminal = bool(deaths or scene.screen == "death" or previous.zone != zone)
            if (not terminal and zone and previous.screen == "hideout" and scene.screen == "hideout"
                    and previous.action.label == "ring" and previous.zone == zone):
                self._ring_fail_streak += 1
                if self._ring_fail_streak >= 4:
                    self._dead_ring_zone = zone
                    self._dead_ring_at = captured
            else:
                self._ring_fail_streak = 0
                if zone and previous.zone and previous.zone != zone:
                    self._clear_dead_ring()
            if (not terminal and zone and previous.screen == "atlas" and scene.screen == "atlas"
                    and previous.action.label == "node"
                    and isinstance(previous.action.point, (tuple, list)) and len(previous.action.point) >= 2
                    and {"travel_only", "tier_incompatible"}.intersection(scene.signals)):
                bx, by = int(previous.action.point[0]), int(previous.action.point[1])
                self._bad_atlas_nodes[(zone, (bx, by))] = 40
            if (not terminal and scene.screen == previous.screen == "field" and atlas
                    and previous.action.label == "button"
                    and zone not in self.book.cleared and not self.rewards.get("clear")):
                self.rewards["redundant_portal"] = -.35
            if (not terminal and scene.screen == previous.screen == "field" and atlas
                    and captured - self.last_danger >= 2. and not self.rewards
                    and previous.offered > 1 and not self.moved and abs(scene.shift) < 2.):
                self.rewards["delay"] = -.065 * min(2., captured - self.ack_time)
                used = previous.mana - scene.mana
                if .04 <= used <= .5:
                    self.rewards["mana"] = -.24 * used
            if not terminal and not self.rewards:
                loss = self.lost_stage(previous,scene)
                if loss:
                    self.rewards["lost_stage"] = loss
            if (not terminal and scene.screen in ("town", "hideout", "waypoint", "stash", "atlas")
                    and not self.rewards and previous.offered > 1 and not self.transfer_progress(previous,scene)
                    and not (previous.screen == "stash" and "inventory_only" in previous.signals
                             and previous.action.label == "close" and scene.screen == "hideout")):
                self.rewards["delay"] = -.035 * min(3., captured - self.ack_time)
            if len(choices) == 1 and not self.rewards and previous.action.kind == "wait":
                self.interrupt()
            else:
                self.policy.update(previous.state, previous.vector, sum(self.rewards.values()),
                                   None if terminal else state, None if terminal else vectors)
                self.resolved = None if terminal else (previous, *self.policy.replay[-1][:2])
                for stage,(offer,stamp,row) in self.ui_actions.items():
                    if offer is previous:
                        self.ui_actions[stage] = (offer,stamp,self.policy.replay[-1][:2])
                if previous is self.shot and not terminal:
                    self.shot_result = self.policy.replay[-1][:2]
                    if self._hit_review is not None and self._hit_review["shot"] is previous:
                        self._hit_review["row"] = self.shot_result
                self.totals.update(self.rewards)
                if self.rewards.get("death",0)<0:
                    self.revive_due=True
                self.last_rewards = dict(self.rewards)
                self._log(previous, "result", True, self.last_rewards,
                          prior_steps=self.policy.learn_terminal() if deaths else 0,
                          decision_interval_ms=round((captured-previous.captured)*1000),
                          reassessed=bool(changed and captured-self.ack_time<previous.action.duration))
                if self.policy.updates % 96 == 0 or terminal:
                    self.policy.save()
        self.pending = None
        self.rewards.clear()
        adjustment = ()
        bow_aim = ()
        if scene.screen == "field" and scene.bars and self.combat.samples:
            names = [self._name(c) for c in choices]
            aligned = vectors[:, -1]
            adjustment = (self.combat.values(names, aligned=aligned),)
            if self.combat.counts["mouse_right", False] and self.combat.counts["mouse_right", True]:
                bow_aim = (0., lambda p: self.combat.bow_aim_probabilities(p, names, aligned))
        elif scene.screen in self.interface.screens:
            adjustment = self.interface.estimate(scene.screen,scene.signals,
                                                 (t.name for t in scene.targets),
                                                 (self._name(c) for c in choices))
        allowed_mask = None
        recent_flask = 0 <= captured - self.last_flask < 1.25
        verified_life = {"life_confirmed","flask_liquid"}.issubset(scene.signals)
        if (scene.screen=="vendor" and zone and zone==self.book.private_hub
                and any(c.kind=="hover" for c in choices) and all(c.kind in ("hover","wait") for c in choices)):
            allowed_mask=[c.kind=="hover" for c in choices]
        elif scene.screen=="atlas_tree" and self.atlas_progress.pending is None:
            if any(c.kind!="wait" for c in choices):
                allowed_mask = [c.kind!="wait" for c in choices]
        elif (scene.screen == "atlas" and zone and zone == self.book.private_hub
                and self.activation is None and "activated" not in self.book.stages
                and {"travel_only","tier_incompatible","bag_unmarked"}.isdisjoint(scene.signals)
                and any(c.label == "node" or (c.label == "unread" and "occupied" in scene.signals
                                              and self.selection and self.selection[0] == zone)
                        for c in choices)):
            self._atlas_inspections += 1
            if self._atlas_inspections <= 4:
                allowed_mask = [c.label != "close" for c in choices]
        elif scene.screen == "waypoint" and self.is_private_hub(scene, zone):
            has_close = any(c.kind == "click" and c.label == "close" for c in choices)
            mask = [
                c.kind == "click" and c.label == "close" if has_close else c.kind == "wait"
                for c in choices
            ]
            if any(mask):
                allowed_mask = mask
        elif (scene.screen == "stash" and "bag_unmarked" in scene.signals
                and not {"bag_marked", "supplied"}.intersection(scene.signals)
                and any(c.label in ("tab", "stone", "unread") for c in choices)):
            self._stash_resupply_streak += 1
            if self._stash_resupply_streak <= 10:
                mask = [c.kind != "wait" and c.label != "close" for c in choices]
                if any(mask):
                    allowed_mask = mask
        elif (scene.screen == "hideout" and self.activation is None
                and bool(getattr(scene, "inventory_closed", True))):
            has_action = any(
                c.kind == "click"
                or (c.kind == "play" and c.keys and any(k.startswith("move_") for k in c.keys))
                for c in choices
            )
            if has_action:
                mask = [c.kind != "wait" for c in choices]
                if (zone and zone==self.book.private_hub and "activated" in self.book.stages
                        and self.book.slot_tier==self.book.desired_tier and not self._is_dead_ring(zone,captured)
                        and any(c.label=="ring" and c.kind=="click" for c in choices)):
                    mask=[c.kind=="wait" or (c.kind=="click" and c.label=="ring") for c in choices]
                elif (self._shifted_target and zone and zone==self.book.private_hub
                        and 0 < captured-self._shifted_target[1] <= 1.25
                        and sum(t.name==self._shifted_target[0] for t in scene.targets)==1
                        and any(c.label==self._shifted_target[0] for c in choices)):
                    mask=[c.kind=="wait" or c.label==self._shifted_target[0] for c in choices]
                if any(mask):
                    allowed_mask = mask
        elif (scene.screen == "field" and atlas and not deaths and captured-self.last_danger < 2.
                and 0 < scene.life <= .66 and verified_life and not recent_flask
                and any(c.keys == ("flask",) for c in choices)):
            survival = [
                c.keys in (("flask",), ("dodge",))
                or (bool(c.keys) and all(k.startswith("move_") for k in c.keys))
                for c in choices
            ]
            if sum(survival) > 1:
                allowed_mask = survival
        elif (scene.screen == "field" and atlas and not deaths
                and not scene.bars and self.enemy <= 0 and captured - self.last_danger >= 2.0):
            has_move = any(
                c.kind == "play" and c.keys and all(k.startswith("move_") for k in c.keys)
                for c in choices
            )
            if has_move:
                allow_flask = scene.life < .90 and not recent_flask
                allow_attack = bool(scene.motion)
                mask = [
                    c.kind == "click"
                    or (c.keys == ("flask",) and allow_flask)
                    or (
                        c.kind == "play"
                        and c.keys
                        and all(
                            k.startswith("move_") or (allow_attack and k == "mouse_right")
                            for k in c.keys
                        )
                    )
                    for c in choices
                ]
                if any(mask):
                    allowed_mask = mask
        if (scene.screen == "field" and atlas and allowed_mask is None
                and (recent_flask or (verified_life and scene.life >= .90))):
            allowed_mask = [c.keys != ("flask",) for c in choices]
        profile = scene.screen=="field" and isinstance(controls,dict)
        if profile:
            self.policy.skill_prior = combat_preferences(scene,choices,controls)
        self.policy.action_mask = allowed_mask
        try:
            index = self.policy.choose(state, vectors, *adjustment, *bow_aim)
        finally:
            self.policy.action_mask = None
            self.policy.skill_prior = None
        action = choices[index]
        skill = controls.get(action.keys[-1],"") if profile and action.keys else ""
        signals = scene.signals
        boss_point = None
        if scene.boss_point and action.point and skill in ("weapon_q","Snipe","Ice_Shot","Freezing_Mark"):
            from .vision_score_scene import aim_point
            dx,dy=scene.boss_point
            if aim_point(dx,dy)==action.point or aim_relation(action,((dx,dy-24,1),)):
                boss_point = scene.boss_point
                signals += ("confirmed_target",)
        if scene.focus and not aim_relation(action,(scene.focus,)):
            signals = tuple(s for s in signals if s not in ("frozen_focus","rare_focus"))
        self.proposal = Offer(captured, state, choices[index], vectors[index],
                              self.policy.chosen_probability, len(choices),
                              scene.screen, zone, tuple(t.name for t in scene.targets), tuple(signals),
                              scene.mana, scene.life, scene.bars, self.xp,scene.remaining,
                              float(adjustment[0][index]) if len(adjustment)==1 else None,
                              float(adjustment[1]) if len(adjustment)==2 else 0.,scene.goal_id,skill,boss_point)
        return self.proposal

    def ack(self, proposal, approved, at, *, reason="", stages_ms=None):
        if proposal is not self.proposal or proposal is None:
            return
        self.proposal = None
        age = at - proposal.captured
        timings = stages_ms or {}
        dispatch = timings.get("input", -1)
        transfer = (proposal.screen in ("stash", "atlas") and proposal.action.kind == "transfer"
                    and proposal.action.label == "stone")
        activation = (proposal.screen == "atlas" and proposal.zone and proposal.zone == self.book.private_hub
                      and proposal.action.kind == "click" and proposal.action.label == "activate"
                      and "activate" in proposal.targets and {"selected","occupied","inserted"}.issubset(proposal.signals))
        timely_dispatch = (approved and .85 <= age <= 2. and (transfer or activation)
                           and 0 <= dispatch < 800 and 0 < timings.get("worker", 0)
                           and 0 <= age * 1000 - dispatch <= timings["worker"] + 10)
        if not (0 <= age < .85 or timely_dispatch):
            approved, reason = False, "late_ack"
        self._log(proposal, "decision", approved, {}, reason="" if approved else reason,
                  capture_to_ack_ms=round((at-proposal.captured)*1000),stages_ms=stages_ms or {})
        if not approved:
            if (reason=="target_shifted" and proposal.screen=="hideout" and proposal.zone and proposal.zone==self.book.private_hub
                    and proposal.action.kind=="click" and proposal.action.label in ("device","stash","supply_vendor")):
                self._shifted_target=proposal.action.label,at
            self.rejected += 1
            return
        if proposal.action.kind!="wait":
            self._shifted_target=None
        self.approved += 1
        self.resolved = None
        self.ack_time = at
        self.pending = proposal
        if proposal.action.label == "open_atlas_tree":
            self.atlas_progress.requested = self.atlas_progress.checked = True
        elif proposal.action.label == "close_atlas_tree":
            self.atlas_progress.requested = False
        elif proposal.screen=="atlas_tree" and proposal.action.label=="unread":
            self.atlas_progress.inspected.add(proposal.action.point)
        if proposal.screen=="stash" and proposal.action.label=="tab":
            self.supply.tier_tab_opened(proposal.zone,at,proposal.action.point)
        if proposal.screen=="vendor_dialog" and proposal.action.label=="supply_shop":
            self.supply.shop_opened(proposal.zone,at)
        if proposal.action.keys == ("flask",):
            self.last_flask = at
        if proposal.screen=="field" and proposal.action.label=="button":
            self.portal_attempts+=1
        self.moved = False
        self.start_position = self.exploration.position
        self.ranger.accepted(proposal.skill_name,at,proposal.action.point)
        if proposal.skill_name not in PREPARATIONS and any(
                k == "mouse_right" or k.startswith("skill_") for k in proposal.action.keys):
            self.attack_confirmed(at)
        self.arm_verification(proposal, at)
        self.last_action = self._name(proposal.action)

    @staticmethod
    def _name(action):
        if action.keys:
            return "+".join(action.keys)
        return action.kind + ("/" + action.label if action.label else "")

    def _log(self, offer, event, ack, rewards, reason="", hit_widths=None, **timing):
        relation=aim_relation(offer.action,offer.bars)
        if (event == "result" and "damage" in rewards and self._pending_hit_source is not None
                and self._pending_hit_source[0] is offer):
            _, timing["damage_judge"], hit_widths = self._pending_hit_source
            self._pending_hit_source = None
        record = dict(t=time.time(), session=self.session, source="score_policy", event=event,
                      **timing,
                      captured=offer.captured, screen=offer.screen, instance=offer.zone,
                      visual=hashlib.sha256(offer.state[:96].tobytes()).hexdigest()[:16],
                      action=self._name(offer.action), skill=offer.skill_name, point=offer.action.point, duration=offer.action.duration,
                      device_tier=self.book.desired_tier,
                      labels=offer.targets, signals=offer.signals, probability=round(offer.probability, 6),
                      life=round(offer.life,4), mana=round(offer.mana,4),
                      bars=offer.bars, aim_on_bar=relation=="direct", aim_relation=relation, xp_before=offer.xp,
                      hit_widths=(hit_widths or self.observed_hit) if "damage" in rewards else None,
                      xp_after=self.xp if ack and event != "decision" and offer.zone == self.zone else None,
                      start_offset=np.rint(offer.state[-2:]*160).astype(int).tolist() if offer.state[-3] else None,
                      end_offset=self.landmark.previous if event == "result" and offer.zone == self.zone else None,
                      route_before=offer.remaining,
                      goal_id=offer.goal_id,
                      route_after=self.landmark.remaining if event=="result" and offer.zone==self.zone else None,
                      offered=offer.offered, ack=ack, scores=rewards, updates=self.policy.updates,
                      reason=reason[:60] if reason.isascii() and reason.replace("_","").isalnum() else "")
        if offer.combat_value is not None:
            record["combat_value"] = round(offer.combat_value, 6)
        if offer.context_weight:
            record["context_weight"] = round(offer.context_weight, 6)
        self.combat.observe(record)
        self.interface.observe(record)
        self.journal.append(record)
        while self.recent_combat and self.recent_combat[0]["t"] < record["t"]-15.:
            self.recent_combat.popleft()
        if (offer.screen == "field" and event=="decision") or (ack and rewards.get("death",0)<0):
            self.recent_combat.append(record)
        if ack and rewards.get("death",0) < 0:
            from .vision_death_review import build_death_review, save_death_review
            report = build_death_review(self.recent_combat,zone=offer.zone,death_time=record["t"])
            self.death_summary = report["summary"]
            try:
                save_death_review(self.log_path.parent.parent,report)
            except OSError:
                self.death_summary += " 사망 기록 파일을 저장하지 못했습니다."
        if (self._history_retry_at is not None and not self.journal.pending
                and time.monotonic() >= self._history_retry_at):
            self._restore_log_memory()

    def snapshot(self):
        return dict(source="score_policy", updates=self.policy.updates, log_pending=self.journal.pending,
                    device_tier=self.book.desired_tier,death_review=self.death_summary,
                    atlas_quest=self.atlas_progress.quest,atlas_points=self.atlas_progress.points,
                    atlas_allocated=self.atlas_progress.allocated,
                    log_lock_events=self.journal.lock_events,
                    combat_samples=self.combat.samples,
                    landmark_offset=self.landmark.previous, closest=self.landmark.best,
                    distance_samples=self.policy.distance.samples,
                    ocr_size=list(self.reader.original.shape[1::-1]) if self.reader.original is not None else [],
                    approved=self.approved, rejected=self.rejected, action=self.last_action, deaths=self.deaths,
                    last_rewards=self.last_rewards, totals=dict(self.totals), instance=self.zone,
                    discoveries=len(self.exploration.anchors) - 1, maps=len(self.book.seen),
                    cleared=len(self.book.cleared), returned=len(self.book.returned), cycles=self.book.cycles)

    def capture_evidence(self, frame, scene, now):
        labels = set(scene.signals) | {t.name for t in scene.targets}
        verified=next((p for p in ("clear_verified","return_verified","cycle_verified") if p in labels),None)
        if verified:
            stage=verified
        elif scene.screen == "atlas":
            stage = next((s for s in ("activate","inserted","occupied","stone","selected","node") if s in labels),None)
        elif scene.screen in ("stash","death"):
            stage = scene.screen
        elif "ring" in labels and scene.screen == "hideout":
            stage = "entry"
        elif scene.screen == "field" and "complete" in labels:
            stage = "complete"
        elif scene.screen == "field" and self.killed:
            stage = "kill"
        else:
            return
        if not stage or now - self.captures.get(stage,-5.) < 1.:
            return
        self.captures[stage] = now
        view = frame.copy()
        mask_right = 376 if scene.screen == "atlas" else 435
        view[245:,:mask_right] = 0
        path = self.log_path.parent / "evidence" / (stage + ".jpg")
        try:
            ok, data = cv2.imencode(".jpg",view,[cv2.IMWRITE_JPEG_QUALITY,92])
            if ok:
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(data.tobytes())
                os.replace(tmp,path)
        except (OSError,cv2.error):
            self.captures.pop(stage,None)
