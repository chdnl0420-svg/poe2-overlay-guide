from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
import hashlib
import json
import math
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
from .vision_ranger import RangerCombat, PREPARATIONS
from .vision_performance_events import MIN_XP_GAIN_DELTA, MAX_XP_GAIN_DELTA
from .vision_expedition import DEATH_PENALTY, Expedition, Exploration, Landmark, Vitality
from .vision_score_policy import CombatValue, InterfaceValue, ScorePolicy, SteeringValue
from .vision_reward_net import VisionRewardNet, build_vec_in
from .github_sync import enqueue_audit_sample, upload_pending_audits
from .vision_survey import Survey,wall_observation,remaining_surface,registration
from .vision_score_scene import _overlay_crop
from .vision_score_scene import (ACTION_DIM, STATE_DIM, PRE_MAP_STATE_DIM, PRE_BAR_ACTION_DIM, EXTRA_TARGETS_END,
                                 TARGET_SLICE, Option, Reader, action_groups, features, options, experience_edge, aim_relation)


def health_bar(frame):
    try:
        wide = vision_judge._bar(frame)
    except ValueError:
        wide = None
    if wide is not None:
        return wide
    return compact_health_bar(frame)


def compact_health_bar(frame):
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


def _hideout_waypoint(raw, offset):
    if raw is None or offset is None or math.hypot(*offset) < 16.:
        return None, None
    overlay = _overlay_crop(raw, 375, 400)
    if overlay is None:
        return None, None
    _, hsv = overlay
    walls = cv2.inRange(hsv, (107, 14, 70), (149, 103, 225))
    cell = cv2.resize(walls[4:-4, 4:-4], (378, 324), interpolation=cv2.INTER_AREA)
    grid = (cell >= 32)
    dx, dy = offset[0] / 4., offset[1] / 4.
    steps = max(4, math.ceil(math.hypot(dx, dy) / 2.))
    blocked = False
    for i in range(1, steps):
        t = i / steps
        if not .12 <= t <= .88:
            continue
        mx = max(0, min(377, round(189 + dx * t)))
        my = max(0, min(323, round(162 + dy * t)))
        if grid[max(0, my - 1):my + 2, max(0, mx - 1):mx + 2].any():
            blocked = True
            break
    if not blocked:
        return None, None
    cost = remaining_surface(hsv, offset)
    if cost is None:
        return None, None
    return cost.waypoint(offset), cost.distance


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
    offset: tuple | None = None
    stalled: float = 0.
    blocked_dir: tuple | None = None


def _fallback_encode_96(frame):
    if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return [0.0] * 96
    masked = frame.copy()
    if masked.shape[0] >= 246 and masked.shape[1] >= 436:
        masked[245:, :435] = 0
    small = cv2.resize(masked, (8, 4), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    small -= float(small.mean())
    norm = float(np.linalg.norm(small))
    if norm > 1e-6:
        small /= norm
    return np.clip(small, -1.0, 1.0).tolist()


def _in_forbidden_ui(signals):
    return "pause_dismiss" in signals or "unknown_panel" in signals or ("chat_open" in signals and "covered" not in signals)


class ScoreRun:
    def __init__(self, root, encoder, session):
        self.root = Path(root)
        folder = self.root / "score_rl"
        self._closed = False
        self.reward_net, self._reward_net_sig = self._load_reward_net_with_sig()
        self._reward_net_last_check = time.monotonic()
        self._reward_net_last_sync = self._reward_net_last_check
        self._reward_net_sync_thread = None
        self._reward_net_before = None
        self._audit_dir = self.root / "audit_queue"
        self._audit_counter = 0
        self._audit_last_upload = 0.0
        self._audit_upload_thread = None
        self.auto_upload_audits = False
        self.session = session
        self.encoder = encoder
        self.encode_pool = ThreadPoolExecutor(max_workers=3,thread_name_prefix="score-image")
        self.policy = ScorePolicy(folder, STATE_DIM, ACTION_DIM, group_by=action_groups, targets=TARGET_SLICE,
                                  previous_dim=(PRE_MAP_STATE_DIM, PRE_MAP_STATE_DIM + 19, 191),
                                  previous_action_dim=(PRE_BAR_ACTION_DIM, PRE_BAR_ACTION_DIM + 1, EXTRA_TARGETS_END, EXTRA_TARGETS_END + 1))
        self.book = Expedition(folder)
        self.landmark = Landmark()
        self.landmark_key = ""
        self.log_path = folder / "decisions.jsonl"
        self.journal = DecisionJournal(self.log_path)
        self._restore_log_memory()
        self.reader = Reader()
        self.supply = WaystoneSupply(root)
        self.atlas_progress = AtlasProgress()
        self._atlas_checked_cleared = len(self.book.cleared)
        self._atlas_checked_cycles = self.book.cycles
        self.supply.tier = self.reader.desired_tier = self.book.desired_tier
        self.recent_combat = deque()
        self.death_summary = ""
        self._life_lost = 0.
        self.survey = Survey(folder)
        self.exploration = Exploration()
        self.vitality = Vitality()
        self.zone = ""
        self.pending = self.proposal = None
        self._reward_net_before = None
        self.ack_time = self.last_frame = 0.
        self.rewards = Counter()
        self.totals = Counter()
        self.last_rewards = {}
        self.last_action = ""
        self._previous_ui = None
        self._start_landmark = self._ready_since = self._hub_delay = self._hub_distance = None
        self._frontier_clusters = []
        self._active_cluster = None
        self._frontier_progress = None
        self._stagnant_field = None
        self._mechanism_uses = {}
        self._mechanism_pending = None
        self._loot_pending = None
        self._loot_stalled = None
        self._last_boss_seen = -100.
        self._boss_engaged = False
        self._atlas_since = None
        self._atlas_checked_view = None
        self._penalized_repeat_view = None
        self._uninserted_setup_bonus = 0.
        self._hub_target_best = {}
        self._timed_frame = None
        self.captures = {}
        self.last_enemy = None
        self.last_danger = -100.
        self._route_balance=0.
        self._route_zone=""
        self._route_goal=None
        self.start_position = 0j
        self.approved = self.rejected = 0
        self.next_banner = 0.
        self.was_open = set()
        self.portal_attempts=0
        self._last_opener=None
        self.activation = None
        self._activation_inserted = None
        self._device_checked_unsupplied = None
        self._stash_checked_tabs = set()
        self._portal_cancel_penalized = None
        self._boss_entry_zones = set()
        self.destination = None
        self.insertion = None
        self.refill_seen = 0
        self.selection = None
        self.ui_actions = {}
        self._visits={}
        self._view=self._close_at=None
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
        self.deaths = self._reviewed_deaths = 0
        self.deferred = None
        self.interrupted_death = False
        self.held_life = None
        self.cut_short = False
        self.resolved = None
        self.shot = self.shot_result = None
        self.target_trace = self.observed_hit = None
        self._survey_hold = None
        self._hub_offset_hold = None
        self._hub_stalled = 0.
        self._hub_blocked_dir = None
        self._field_blocked_dir = None
        self._map_walls = None
        self._landmark_rebased = set()
        self._next_boss_restore = 0.
        self._depleted_streak = 0
        self._device_receipt = None
        self._receipt_empty_frames = 0
        self.focus = EnemyFocus()
        self.ranger = RangerCombat()
        self.combat_judge = vision_judge.LiveCombatJudge(root)
        self._field_frame = self._shot_before = self._hit_review = None
        self._scored_shot = None
        self._pending_hit_source = None
        self._shot_bar = None
        self._matched_hit = False
        self._prev_ring_min_d = self._proposal_ring_min_d = self._best_ring_min_d = None
        self._valid_portal_zone = ""
        self._valid_portal_at = -math.inf
        self._dead_portal_zone = ""

    def _activating_now(self, zone, now):
        return (
            self.activation is not None
            and bool(zone)
            and self.activation[0] == zone
            and 0. <= now - self.activation[1] <= 15.
        )

    def _stale_portal_state(self):
        return (
            "activated" not in self.book.stages
            and self.activation is None
            and (
                (bool(self._dead_portal_zone) and self._dead_portal_zone == self.zone)
                or (bool(self.book.unfinished) and self.book.unfinished in (self.book.overtime_return, self.book.early_exited))
                or (bool(self.book.last_clear) and self.book.last_clear in self.book.cleared and self.book.last_clear in self.book.returned)
            )
        )

    def _clear_valid_portal(self):
        self._valid_portal_zone = ""
        self._valid_portal_at = -math.inf
        self._dead_portal_zone = ""

    def mark_dead_portal_from_log(self, zone):
        if zone and zone == self.book.private_hub:
            self._clear_valid_portal()
            self._dead_portal_zone = zone
            self.activation = None
            self._activation_inserted = None
            self.book.stages.discard("activated")
            if not self.book.unfinished:
                last_map = self.book.last_clear if (self.book.last_clear and self.book.last_clear != self.book.private_hub) else next((z for z in sorted(self.book.seen) if z != self.book.private_hub), "")
                if last_map:
                    self.book.unfinished = self.book.overtime_return = last_map
            else:
                self.book.overtime_return = self.book.unfinished

    def has_portal_available(self, scene, zone, now=None):
        at = self.last_frame if now is None else now
        if self._activating_now(zone, at) or "activated" in self.book.stages:
            return True
        if not zone or zone != self.book.private_hub or self._stale_portal_state():
            self._clear_valid_portal()
            return False
        if scene is not None and scene.screen == "hideout":
            names = {t.name for t in scene.targets}
            if "ring" in names:
                self._valid_portal_zone = zone
                self._valid_portal_at = at
                return True
            if "device" in names:
                self._clear_valid_portal()
                return False
        if self._valid_portal_zone == zone and 0. <= at - self._valid_portal_at <= 30.:
            return True
        self._clear_valid_portal()
        return False

    def supply_device_confirmed(self):
        return (not self.book.supplied and self.book.slot_tier is None
                and self.book.stages.isdisjoint(("inserted", "activated"))
                and ("selected" in self.book.stages or self.book.atlas_reset_for_supply))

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
        visit=self.ui_actions.get("repeat_view")
        healing=self.ui_actions.get("recovery")
        self.interrupt()
        if healing and not previous_death and healing[0].zone==zone and captured-healing[1]<=4.:
            self.ui_actions["recovery"]=healing
        if visit and zone==visit[0].zone and not previous_death:
            self.ui_actions["repeat_view"]=visit
        if resolved and resolved[0].zone == zone and 0 < captured - resolved[0].captured <= 6.:
            self.resolved = resolved
        if pending and pending.screen=="field" and zone and zone==pending.zone and captured<=self.ack_time:
            if not previous_death:
                self.held_life=life
            self.interrupted_death = previous_death
            self.deferred = pending
            self.cut_short = True
            return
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
            if self._shot_bar is not None:
                boss = self._shot_bar[0][0] < 80
                if not ("confirmed_target" in self.shot.signals if boss else
                        len(aimed)==1 and "aimed_header" in self.shot.signals):
                    self._shot_bar=None
            if ((self.last_enemy is None or self._shot_bar is not None)
                    and self._field_frame is not None and self.shot.captured == self.last_frame
                    and self.shot.screen == "field" and self.shot.zone == self.zone
                    and getattr(self.shot, "skill_name", "") not in ("Barrage", "Ice-Tipped_Arrows", "Escape_Shot")
                    and (len(aimed) == 1 or (not aimed and "confirmed_target" in self.shot.signals))):
                self._shot_before = self._field_frame.copy()
            if len(aimed)==1:
                x,y,width=aimed[0]
                self.target_trace=(complex(x,y),width,width,self.shot.captured)

    def _shot_windows(self):
        duration = getattr(self.shot.action, "duration", .58)
        snipe = getattr(self.shot, "skill_name", "") == "Snipe"
        long_skill = snipe or duration > .75
        trace_window = max(.75, 1.5 if snipe else 0., duration + .75 if long_skill else .75)
        attack_window = max(2.2, duration + 1.2)
        return trace_window, attack_window

    def track_hit(self,bars,now):
        trace,self.target_trace=self.target_trace,None
        if not trace or self.observed_hit or self.zone!=self.shot.zone:
            return
        trace_window, attack_window = self._shot_windows()
        if now-self.last_attack>attack_window:
            return
        last,initial,previous,at=trace
        if not 0<now-at<=trace_window:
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
        if not self.shot or self.shot.zone != self.zone or not 0 < now - self.last_attack <= self._shot_windows()[1]:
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

    def _recovery_credit(self,scene,zone,now,change):
        tracked=self.ui_actions.get("recovery")
        if not tracked:
            return change
        offer,at,row=tracked
        elapsed=now-at
        if (zone!=offer.zone or not 0<elapsed<=4. or not 0<scene.life<=1.
                or (not self._healing and elapsed>1.5)):
            self.ui_actions.pop("recovery",None)
            return min(0.,change)
        if change<0 or scene.life<self._healed_to-.035:
            self.vitality.debt=0.
            if self._healing:
                self._heal_limit=self._healed_to
            return min(0.,change)
        gain=min(scene.life,self._heal_limit)-self._healed_to
        if self._need_baseline:
            if "life_confirmed" in scene.signals and gain>0:
                self._healed_to=scene.life
                self._need_baseline=False
                self._healing=True
            return 0.
        if gain>=.08:
            self._healing=True
        if "life_confirmed" not in scene.signals:
            return 0.
        end=scene.life==1.
        if end:
            self.ui_actions.pop("recovery",None)
        minimum=.08 if self._first_gain else 0. if end else .035
        if not self._healing or gain<=0 or gain<minimum:
            return 0.
        self._first_gain=False
        self._healed_to+=gain
        if offer is self.pending:
            return gain
        if row and self.policy.credit(*row,gain):
            self.totals["life"]+=gain
            self._log(offer,"delayed_result",True,{"life":gain})
        return 0.

    def arm_verification(self, offer, now):
        if offer.screen=="field" and "flask" in offer.action.keys:
            self.ui_actions.pop("recovery",None)
            if offer.zone and 0 < offer.life < .95:
                self.ui_actions["recovery"]=(offer,now,None)
                self._healed_to=offer.life
                self.vitality.debt=0.
                self._need_baseline="life_confirmed" not in offer.signals
                self._first_gain=True
                self._heal_limit=min(1.,offer.life+(self._life_lost if "flask_liquid" in offer.signals else 0.))
                self._healing=False
        if (offer.zone and offer.zone==self.book.private_hub and offer.screen=="hideout"
                and offer.action.kind in ("click","panel")):
            self.ui_actions["repeat_view"]=(offer,now,None)
            self._visit_delay=0.
            self._view=self._close_at=None
        elif "repeat_view" in self.ui_actions and offer.action.kind!="wait":
            if self._view and offer.screen==self._view[0] and offer.action.label in ("close","close_atlas_tree"):
                self._close_at=now
            elif self._view and offer.screen=="stash" and "inventory_only" in offer.signals and offer.action.label=="close":
                if self._close_at is None:
                    self._close_at=now
            else:
                if offer.action.kind=="hover" or (offer.screen=="atlas" and offer.action.label=="node"):
                    self._visits.pop(offer.screen,None)
                else:
                    self._visits.clear()
                self.ui_actions.pop("repeat_view",None)
        if (self.revive_due and offer.screen=="death" and offer.action.kind=="click"
                and offer.action.label=="revive"):
            self.ui_actions["revive"]=(offer,now,None)
        if offer.screen=="atlas_tree" and offer.action.kind=="click" and offer.action.label=="atlas_allocate":
            self.ui_actions["atlas_point"]=(offer,now,None)
        stage = {"stone":"inserted", "node":"selected", "activate":"activated",
                 "device":"atlas", "hideout":"hideout", "waypoint":"waypoint"}.get(offer.action.label)
        if stage and (stage != "inserted" or offer.screen == "atlas"):
            self.ui_actions[stage] = (offer,now,None)
        if (offer.screen=="stash" and offer.action.kind=="transfer" and offer.action.label=="stone"
                and {"personal","bag_unmarked","stock"}.issubset(offer.signals)):
            self.ui_actions["supplied"] = (offer,now,None)
            self.refill_seen = 0
            self.supply.stash_counts = None
            self.supply._stash_slot_cache = None
        if (offer.screen=="field" and offer.action.kind=="click" and offer.action.label=="button"
                and "button" in offer.targets and "ring" not in offer.targets and offer.zone not in self.book.portals):
            previous,self._last_opener=self._last_opener,(offer.zone,now)
            if previous and previous[0]==offer.zone and now-previous[1]<=8.:
                self.ui_actions.pop("portal_visible",None)
            else:
                self.ui_actions["portal_visible"]=(offer,now,None)
                self._portal_cancel_penalized = None
        if offer.screen=="vendor" and offer.action.kind=="transfer" and offer.action.label=="buy_t1":
            self.ui_actions["purchase"]=(offer,now,None)
            self.supply._stash_slot_cache = None
        if offer.action.label == "ring" and offer.screen == "field":
            self.ui_actions["early_exit"] = (offer,now,None)
        if offer.action.label == "ring" and offer.screen == "hideout":
            self.ui_actions["entered"] = (offer,now,None)
        if offer.screen == "field" and offer.action.kind == "click" and offer.action.label == "loot" and offer.action.point:
            pt = tuple(offer.action.point)
            self.ui_actions["loot"] = (offer, now, None)
            self._loot_pending = (offer, now, pt, math.hypot(pt[0] - 480., pt[1] - 245.), 0, False, 0)
        if (offer.screen == "field" and offer.action.kind == "click" and offer.action.label == "ladder"
                and offer.zone and offer.zone not in self._boss_entry_zones
                and "boss_visible" not in getattr(offer, "signals", ())):
            if "mechanism_visible" in getattr(offer, "signals", ()):
                self._mechanism_pending = (offer, now, 0)
            else:
                self.ui_actions["boss_entry"] = (offer, now, None)
        signals = getattr(offer, "signals", ()) or ()
        activating = (
            self._activating_now(offer.zone, now)
            and "atlas" in signals
            and "occupied" not in signals
            and offer.action.label in ("node", "close")
        )
        if offer.screen == "atlas" and offer.action.label in ("node","close","stone") and not activating:
            self.activation = None
            self._activation_inserted = None
            if (offer.action.label!="close" or "occupied" not in signals
                    or "tier_incompatible" in signals):
                self.ui_actions.pop("activated",None)
        if offer.screen == "atlas" and offer.action.label == "activate":
            self._device_receipt = None
            self._receipt_empty_frames = 0
            self.supply.stash_counts = None
            self.activation = (offer.zone, now, 0)
            self.supply._stash_slot_cache = None
            if self._activation_inserted == offer.zone:
                extra = tuple(k for k in ("inserted", f"slot_tier_{self.book.desired_tier}")
                              if k not in offer.signals)
                if extra:
                    self.ui_actions["activated"] = (replace(offer, signals=offer.signals + extra), now, None)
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

    def _score_route(self, previous, scene, zone, now):
        if not zone or zone != self._route_zone or scene.screen != "field" or zone in self.book.cleared:
            self._route_balance = 0.
            self._route_goal = None
            self._route_zone = zone if (zone and scene.screen == "field" and zone not in self.book.cleared) else ""
        if (not previous or previous.zone!=zone or previous.screen!="field" or scene.screen!="field"
                or zone in self.book.cleared):
            if (not previous or previous.zone != zone or previous.screen != "field") and not self._route_zone:
                self._route_balance = 0.
                self._route_goal = None
            return
        prior_goal = previous.goal_id if previous.goal_id is not None else self._route_goal
        if ((self._start_landmark and self._start_landmark != self.landmark_key)
                or (prior_goal is not None and scene.goal_id is not None and prior_goal != scene.goal_id)
                or ((previous.goal_id == "boss_retry" or scene.goal_id == "boss_retry")
                    and previous.goal_id != scene.goal_id)
                or (self.landmark_key.startswith(zone + "/boss_retry/")
                    and (previous.goal_id != "boss_retry" or scene.goal_id != "boss_retry"))):
            self._route_balance = 0.
            self._route_goal = scene.goal_id
            return
        if scene.goal_id is not None:
            self._route_goal = scene.goal_id
        prev_offset = getattr(previous, "offset", None)
        prev_has_offset = prev_offset is not None or bool(previous.state[-3])
        if ("tab_map_visible" not in previous.signals or "tab_map_visible" not in scene.signals
                or previous.captured-self.last_danger<2. or not previous.captured<=self.ack_time<now
                or now-previous.captured>2.8):
            return
        if self.rewards.get("explore") and self.rewards.get("approach"):
            self.rewards.pop("loop",None)
        if previous.remaining is None or scene.remaining is None or not prev_has_offset or scene.offset is None:
            return
        delta=scene.remaining-previous.remaining
        base_offset = prev_offset if prev_offset is not None else np.rint(previous.state[-2:]*160.)
        displacement=np.linalg.norm(np.subtract(base_offset,scene.offset))
        if abs(delta)>85. or displacement>65.:
            return
        if displacement<3. or abs(delta)<4.:
            return
        balance=self._route_balance
        if delta<0:
            if self.rewards.get("explore"):
                self.rewards.pop("loop",None)
            refund=min(balance,-delta*.14/85.)
            if refund>0:
                self.rewards["route_recovered"]=refund
                self._route_balance-=refund
        elif not self.rewards.keys()-{"map_overtime"}:
            loss=min(delta*.14/85.,.065*(now-self.ack_time))
            self.rewards["route_loss"]=-loss
            self._route_balance+=loss

    def _score_hub_motion(self,previous,scene,zone,now,*,allow_recovery=True):
        prior,self._hub_delay=self._hub_delay,None
        prev_off = getattr(previous, "offset", None)
        if (not zone or zone!=previous.zone or zone!=self.book.private_hub
                or previous.screen!="hideout" or scene.screen!="hideout"
                or self._start_landmark!=self.landmark_key
                or (prev_off is None and not previous.state[-3]) or scene.offset is None
                or "tab_map_visible" not in previous.signals or "tab_map_visible" not in scene.signals
                or not 0<now-self.ack_time<=2.8 or previous.offered<=1):
            return
        start=np.asarray(prev_off, float) if prev_off is not None else np.rint(previous.state[-2:]*160.)
        shift=np.linalg.norm(start-scene.offset)
        if shift>=65. or (previous.action.kind!="play" and shift>=4.) or "repeat_view" in self.ui_actions:
            if shift>=4.:
                self._hub_distance=None
            return
        balance,since=0.,now
        if prior:
            key,after,at,cost=prior
            if key==self.landmark_key and 0<now-at<=30. and np.linalg.norm(start-after)<4.:
                balance,since=cost,at
        progress = (float(previous.remaining - scene.remaining)
                    if previous.remaining is not None and scene.remaining is not None
                    and abs(scene.remaining - previous.remaining) <= 85.
                    else float(np.linalg.norm(start) - np.linalg.norm(scene.offset)))
        if progress>=4.:
            refund=min(balance,max(0.,min(.3,progress/120.)-self.rewards.get("approach",0.))) if allow_recovery else 0.
            if refund:
                self.rewards["regained"]=refund
                balance-=refund
        else:
            balance=min(.3,balance-self.rewards.get("delay",0.))
        if balance>0:
            self._hub_delay=self.landmark_key,scene.offset,since,balance
        if self.landmark_key==zone:
            return
        # Charge only the observed setback beyond the time cost already assessed.
        cost,started=0.,now
        if self._hub_distance:
            key,end,at,paid=self._hub_distance
            if key==self.landmark_key and 0<now-at<=30. and np.linalg.norm(start-end)<4.:
                cost,started=paid,at
        amount=min(.3,abs(progress)/120.)
        if progress<=-4.:
            loss=amount+self.rewards.get("delay",0.)
            if loss>0:
                self.rewards["detour"]=-loss
                cost=min(1.,cost+loss)
        elif progress>=4. and allow_recovery:
            recovered=min(cost,amount-self.rewards.get("approach",0.)-self.rewards.get("regained",0.))
            if recovered>0:
                self.rewards["recovered_distance"]=recovered
                cost-=recovered
        self._hub_distance=(self.landmark_key,scene.offset,started,cost) if cost>0 else None

    def _score_visit(self, scene, zone, now, deaths, scores):
        visit=self.ui_actions.get("repeat_view")
        if not visit:
            return
        opener,stamp,_=visit
        if opener is self._penalized_repeat_view:
            self.ui_actions.pop("repeat_view",None)
            return
        if (not zone or zone!=opener.zone or deaths or not 0<now-stamp<=10.
                or scores or scene.screen not in self.interface.screens):
            self.ui_actions.pop("repeat_view",None)
            return
        if scene.screen!="hideout":
            if scene.screen=="stash" and "inventory_only" in scene.signals:
                return
            view_signals = frozenset(scene.signals) - ({"covered_title"} if scene.screen == "atlas_tree" else set())
            view=(scene.screen,view_signals,frozenset(t.name for t in scene.targets),
                  self.atlas_progress.points)
            if self._view and view!=self._view:
                if (self._view[0] == view[0] == "atlas"
                        and "selected" not in self._view[1] and "selected" not in view[1]
                        and self._view[1] == view[1] and self._view[3] == view[3]
                        and "close" in self._view[2] and "node" not in self._view[2]
                        and view[2] == self._view[2] | {"node"}):
                    self._view = view
                    return
                self._visits.pop(self._view[0],None)
                self._visits.pop(scene.screen,None)
                self.ui_actions.pop("repeat_view",None)
            elif not self._view:
                self._view=view
            return
        if self._view:
            if self._close_at and now>self._close_at:
                self._previous_ui=None
                screen=self._view[0]
                previous=self._visits.get(screen)
                self._visits[screen]=(self._view,now)
                recheck = (opener.action.label == "open_atlas_tree" and "atlas_checked" in opener.signals
                           and screen == "atlas_tree" and len(self._view) >= 4
                           and self._view[3] == self.atlas_progress.points
                           and self._atlas_checked_view == self._view)
                if screen == "atlas_tree" and self.atlas_progress.checked:
                    self._atlas_checked_view = self._view
                if recheck or (previous and previous[0]==self._view and 0<now-previous[1]<=30.):
                    elapsed = max(0., now - stamp - self._visit_delay)
                    penalty = -.035*min(3., elapsed)
                    scores["repeat_view"] = min(-2.75, penalty) if recheck else penalty
                    return
            self.ui_actions.pop("repeat_view",None)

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
            elif not self.policy.credit(*row, amount, allow_cross_area=True):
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

    @property
    def raw_frame(self):
        return self.reader.original

    @property
    def needs_supply(self):
        return not self.book.supplied

    def is_private_hub(self, scene, zone):
        signals = getattr(scene, "signals", ()) or ()
        return (bool(zone) and zone == self.book.private_hub) or "personal" in signals

    def has_static_hub_ui(self, frame, zone_kind, *, zone="", now=0., raw=None):
        if zone_kind not in ("hideout", "town"):
            return False
        private = False
        if zone_kind == "hideout" and zone and zone.lower().startswith("hideout"):
            if self.book.private_hub == zone:
                private = True
            elif self.destination:
                source, at = self.destination
                if source and zone != source and 0 < now - at <= 20.:
                    private = True
        supply_active = bool(private and (self.needs_supply or self.supply.pending or self.supply.closing_shop))
        atlas_requested = bool(private and self.atlas_progress.requested)
        return (
            self.reader.static_hub_screen(
                frame,
                zone_kind,
                private_hub=private,
                raw=raw,
                atlas_requested=atlas_requested,
                supply_active=supply_active,
            )
            is not None
        )

    def verify_insertion(self, scene, zone, captured):
        if self._device_receipt != zone:
            self._device_receipt = None
            self._receipt_empty_frames = 0
        if scene.screen=="atlas" and {"occupied","tier_incompatible"}.issubset(scene.signals):
            self._device_receipt = self.insertion = self.activation = None
            self._receipt_empty_frames = 0
            self.ui_actions.pop("inserted",None)
            self.ui_actions.pop("activated",None)
            return scene
        if scene.screen == "atlas" and "covered_title" in scene.signals:
            if self.selection and self.selection[0] != zone:
                self.selection = None
            if self.insertion and self.insertion[0] != zone:
                self.insertion = None
            return scene
        if scene.screen != "atlas":
            self.insertion = None
            self.selection = None
            self._receipt_empty_frames = 0
            return scene
        ready = False
        if self.selection:
            source, at, seen = self.selection
            if source != zone or (captured - at > 10. and seen < 2):
                self.selection = None
            elif captured > at:
                seen = min(2,seen+1) if "selected" in scene.signals else 0
                self.selection = (source,at,seen)
                ready = seen == 2
        if zone and self._device_receipt == zone:
            empty_slot = ready and self._empty_compatible_slot(scene.signals)
            self._receipt_empty_frames = self._receipt_empty_frames + 1 if empty_slot else 0
            if self._receipt_empty_frames >= 2:
                self._device_receipt = None
        if (ready and zone and (f"slot_tier_{self.book.desired_tier}" in scene.signals or
              (self.book.desired_tier==1 and "slot_tier_one" in scene.signals)) and "occupied" in scene.signals
              and self.book.private_hub == zone and ("inserted" in self.book.stages or self._device_receipt == zone)):
            return replace(scene, signals=scene.signals + ("inserted",))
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
            self._activation_inserted = None
            return False
        has_ring = scene.screen == "hideout" and any(t.name == "ring" for t in scene.targets)
        count = count + 1 if has_ring else 0
        self.activation = (source, start, count) if count < 2 else None
        return count == 2

    def _encode(self, frame):
        if self.encoder is not None:
            return self.encoder.encode(frame)
        return _fallback_encode_96(frame)

    def read_parallel(self,frame,captured,read,*,field=True):
        if self.pending and captured-self.ack_time<self.pending.action.duration:
            return read(),None
        task=self.encode_pool.submit(self._encode,frame)
        masks=self.encode_pool.submit(vision_io_core.build_interaction_zones_bgr,frame) if field else None
        try:
            scene=read()
        finally:
            encoded=task.result()
            zones=masks.result() if masks is not None else None
        if scene is not None and scene.screen=="field":
            scene=replace(scene,zones=zones,frame=frame)
        return scene,encoded

    def _restore_log_memory(self):
        combat, interface, steering = CombatValue(None), InterfaceValue(None), SteeringValue(None)
        previous=None
        played={}
        finished,seen,explored,combat_maps,exited=set(),set(),set(),set(),set()
        departure=last_map=None
        def elapsed(row):
            nonlocal previous,departure,last_map
            if row.get("source")!="score_policy":
                return
            zone=row.get("instance")
            if row.get("ack") is True and row.get("event") in ("result","delayed_result"):
                scores=row.get("scores",{})
                if scores.get("explore",0)>0:
                    explored.add(zone)
                if scores.get("damage",0)>0 or scores.get("xp_progress",0)>0:
                    combat_maps.add(zone)
            if (row.get("event")=="result" and row.get("ack") is True and zone in self.book.cleared
                    and row.get("scores",{}).get("clear",0)>0 and zone not in finished):
                finished.add(zone)
                if (zone in played and previous and previous.get("session")==row.get("session")
                        and previous.get("captured")==row.get("captured") and previous.get("instance")==zone):
                    dt=row.get("decision_interval_ms",0)/1000.
                    if 0<dt<=2.8:
                        played[zone]+=dt
                return
            if row.get("event") not in ("decision","frame_gap"):
                return
            prior,previous=previous,row if row["event"]=="decision" else None
            if previous is None:
                return
            session=row.get("session")
            if row.get("screen")=="hideout" and zone and zone==self.book.private_hub:
                if last_map and last_map[0]==session and last_map[1] in played:
                    exited.add(last_map[1])
                last_map=None
                if row.get("action")=="click/ring" and row.get("ack") is True:
                    departure=session,row["captured"]
            if row.get("screen")!="field" or zone not in self.book.seen or zone in finished:
                return
            if zone not in seen and departure and departure[0]==session and 0<row["captured"]-departure[1]<=20.:
                played[zone]=0.
            seen.add(zone)
            last_map=session,zone
            departure=None
            if (zone in played and prior and prior.get("session")==session
                    and prior.get("screen")=="field" and prior.get("instance")==zone):
                dt=row["captured"]-prior["captured"]
                if 0<dt<=2.8:
                    played[zone]+=dt
        complete = self.journal.replay(combat.observe, interface.observe, steering.observe, elapsed)
        if complete:
            for zone,seconds in played.items():
                self.book.play_seconds[zone]=max(self.book.play_seconds.get(zone,0.),seconds)
            self.book.baseline_runs.update(exited & explored & combat_maps)
            self.book.explored_maps.update(explored & played.keys())
            self.book.combat_maps.update(combat_maps & played.keys())
        if complete or not hasattr(self, "combat"):
            self.combat, self.interface, self.steering = combat, interface, steering
        self._history_retry_at = None if complete else time.monotonic() + 2.

    def _load_reward_net_with_sig(self):
        best = VisionRewardNet.latest_path(self.root)
        if best is None:
            return VisionRewardNet.load_from_root(self.root), None
        try:
            sig = (str(best), int(best.stat().st_mtime_ns))
        except OSError:
            sig = None
        net = VisionRewardNet.load(best)
        if net is not None:
            return net, sig
        return VisionRewardNet.load_from_root(self.root), None

    def _maybe_hot_reload_reward_net(self):
        now_m = time.monotonic()
        if now_m - self._reward_net_last_check >= 3.0:
            self._reward_net_last_check = now_m
            best = VisionRewardNet.latest_path(self.root)
            if best is not None:
                try:
                    sig = (str(best), int(best.stat().st_mtime_ns))
                except OSError:
                    sig = None
                if sig is not None and sig != self._reward_net_sig:
                    fresh = VisionRewardNet.load(best)
                    if fresh is not None:
                        self.reward_net = fresh
                        self._reward_net_sig = sig
        if (not self._closed and now_m - self._reward_net_last_sync >= 240.0
                and (self._reward_net_sync_thread is None or not self._reward_net_sync_thread.is_alive())):
            self._reward_net_last_sync = now_m
            import threading

            def _bg_sync():
                try:
                    from .github_sync import sync_latest_models
                    sync_latest_models(self.root, force=False, min_interval_sec=240.0, preserve_policy=True)
                except Exception:
                    pass

            t = threading.Thread(target=_bg_sync, daemon=True, name="reward-net-hot-sync")
            self._reward_net_sync_thread = t
            t.start()

    def close(self):
        self._closed = True
        self._collect_combat(ending=True)
        self.combat_judge.close()
        self.encode_pool.shutdown(wait=True)
        self.reader.close()
        self.policy.save()
        if self.book.play_seconds:
            self.book.save()
        self.journal.flush(force=True)

    def recover(self,zone,now,code):
        if (code=="menu_or_edit" and self.pending and self.pending.action.kind=="panel"
                and zone and zone==self.pending.zone==self.book.private_hub
                and "repeat_view" in self.ui_actions and 0<=now-self.ack_time<=1.0):
            self.unverified(now,zone,0)
            return
        self._visits.clear()
        if code != "menu_or_edit":
            self._atlas_checked_view = False
        self.ui_actions.pop("repeat_view",None)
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
        self._hub_delay=self._hub_distance=None
        self._atlas_since = None
        self._route_balance=0.
        self._route_zone=""
        self._route_goal=None
        self.ui_actions.pop("recovery",None)
        self.ui_actions.pop("repeat_view",None)
        self._previous_ui = self._map_walls = self._timed_frame = None
        self.ui_actions.pop("portal_visible",None)
        self._portal_cancel_penalized = None
        self._loot_pending = None
        self._loot_stalled = None
        self.ui_actions.pop("loot", None)
        self._last_boss_seen = -100.
        self._boss_engaged = False
        self.focus = EnemyFocus()
        self.ranger.observe_motion(None,self.last_frame)
        self.pending = self.proposal = None
        self._reward_net_before = None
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

    def _make_landmark(self, key):
        lm = Landmark()
        lm.best = self.book.closest.get(key)
        if key in self._landmark_rebased and not key.endswith(("/supply", "/vendor", "/entry", "/device")) and key != self.book.private_hub:
            lm._anchored = True
        else:
            self._landmark_rebased.add(key)
        return lm

    @staticmethod
    def _same_corridor(cluster, offset, remaining):
        if cluster["last"] is None:
            return False
        if (math.dist(cluster["last"], offset) <= 65
                and (cluster["last_rem"] is None or remaining is None or abs(remaining - cluster["last_rem"]) <= 85)):
            return True
        ref = cluster["best_offset"] if cluster["best_offset"] is not None else cluster["last"]
        na, nb = math.hypot(*offset), math.hypot(*ref)
        return na > 48. and nb > 48. and (offset[0] * ref[0] + offset[1] * ref[1]) >= .85 * na * nb

    def _select_frontier_cluster(self, zone, goal_id, offset, remaining):
        if goal_id is not None:
            key = f"{zone}/frontier/{goal_id}"
            found = next((c for c in self._frontier_clusters if c["key"] == key), None)
            if found is None:
                found = {"key": key, "landmark": self._make_landmark(key),
                         "best_offset": offset, "last": offset, "last_rem": remaining}
                self._frontier_clusters.append(found)
            return found
        if (self._active_cluster in self._frontier_clusters
                and (self._same_corridor(self._active_cluster, offset, remaining) or math.hypot(*offset) <= 48.)):
            return self._active_cluster
        found = next((c for c in reversed(self._frontier_clusters) if self._same_corridor(c, offset, remaining)), None)
        if found is not None:
            return found
        sector = int(round(math.atan2(offset[1], offset[0]) / (math.pi / 4))) % 8 if math.hypot(*offset) > 0. else 0
        key = f"{zone}/frontier/open/{sector}"
        found = next((c for c in self._frontier_clusters if c["key"] == key), None)
        if found is None:
            found = {"key": key, "landmark": self._make_landmark(key),
                     "best_offset": offset, "last": offset, "last_rem": remaining}
            self._frontier_clusters.append(found)
        return found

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
                        self._matched_hit = (self._shot_bar is not None and self._shot_bar[0] == anchor
                                             and self._shot_bar[1].shape == name.shape
                                             and np.count_nonzero(self._shot_bar[1] != name) < max(6, name.sum() * .18)
                                             and self._shot_bar[2] >= lowest)
                        if self._matched_hit:
                            self.observed_hit=(lowest,width)
                            self.combat_reward("damage", min(.65, (lowest - width) / 260.), now)
                    self.last_enemy = anchor, name, width
                return width / 422.
        self.last_enemy = anchor, name, width
        return width / 422.

    def _observe(self, frame, scene, captured, zone, kind, atlas, deaths):
        self._collect_combat(ending=bool(deaths or scene.screen != "field" or zone != self.zone))
        self.combat_judge.poll_saved(bool(kind=="hideout" and zone and zone==self.book.private_hub
                                          and scene.screen in self.interface.screens and scene.screen!="town"
                                          and not deaths and "unverified_hub" not in scene.signals))
        self._field_frame = frame if frame is self.reader.frame and scene.screen == "field" and not deaths else None
        if zone!=self.zone or deaths:
            self._life_lost=0.
            self.portal_attempts=0
            self.ranger = RangerCombat()
            self._hub_target_best.clear()
            self._prev_ring_min_d = self._proposal_ring_min_d = self._best_ring_min_d = None
            self._hub_offset_hold = None
            self._hub_stalled = 0.
            self._hub_blocked_dir = self._field_blocked_dir = None
            self._last_boss_seen = -100.
            self._boss_engaged = False
            self._loot_pending = None
            self._loot_stalled = None
            self.ui_actions.pop("loot", None)
            self._clear_valid_portal()
        if zone!=self.zone and self.zone:
            if (len(self.book.cleared) > self._atlas_checked_cleared
                    or self.book.cycles > self._atlas_checked_cycles):
                self.atlas_progress = AtlasProgress()
                self._atlas_checked_view = None
                self._penalized_repeat_view = None
                self._atlas_checked_cleared = len(self.book.cleared)
                self._atlas_checked_cycles = self.book.cycles
            else:
                self.atlas_progress.reset_panel()
            self.supply.observe("",zone,captured)
            self.reader._bag_tiers.clear()
        if zone!=self.zone or deaths or scene.screen!="field":
            self.ui_actions.pop("recovery",None)
            self.focus = EnemyFocus()
        if zone != self.zone:
            self._visits.clear()
            self._atlas_since = None
            if kind == "hideout":
                self._landmark_rebased.discard(zone)
            self.exploration = Exploration()
            self.vitality = Vitality()
            self.zone = zone
            self.reader.frontier = None
            self._frontier_clusters = []
            self._active_cluster = None
            self.last_enemy = None
            self.last_attack = -10.
            self.xp_floor = self.xp_confirm = None
            self.xp_high = 0.
            self.edge_once = self.edge_peak = None
            self.enemy_seen = -10.
            self.was_open.clear()
            self._survey_hold = None
            self._depleted_streak = 0
            self._activation_inserted = None
            self._device_checked_unsupplied = None
            self._portal_cancel_penalized = None
            self._route_balance = 0.
            self._route_zone = ""
            self._route_goal = None
            self.ui_actions.pop("boss_entry", None)
        activating_now = self._activating_now(zone, captured)
        if (scene.screen == "atlas" and bool(zone) and zone == self.book.private_hub
                and not activating_now and "activated" not in self.book.stages
                and {"bag_unmarked","bag_tier_mismatch"}.intersection(scene.signals)
                and not {"occupied", "bag_marked", "supplied"}.intersection(scene.signals)):
            self._depleted_streak += 1
            if self._depleted_streak >= 2:
                self._clear_valid_portal()
                self.book.mark_depleted()
        else:
            self._depleted_streak = 0
        previous_walls,self._map_walls = self._map_walls,None
        dt = captured - self.last_frame
        self.last_frame = captured
        visible = {t.name for t in scene.targets}
        stale_portal = (scene.screen == "hideout" and self.is_private_hub(scene, zone)
                        and "ring" in visible and self._stale_portal_state())
        if stale_portal:
            self._clear_valid_portal()
            if "stale_portal" not in scene.signals:
                scene = replace(scene, signals=scene.signals + ("stale_portal",))
        elif scene.screen == "hideout" and bool(zone) and zone == self.book.private_hub:
            if "ring" in visible and not self._stale_portal_state():
                self._valid_portal_zone = zone
                self._valid_portal_at = captured
            elif "device" in visible and not activating_now and "activated" not in self.book.stages:
                self._clear_valid_portal()
        if (self._valid_portal_zone == zone
                and not (0. <= captured - self._valid_portal_at <= 30.)
                and not activating_now and "activated" not in self.book.stages):
            self._clear_valid_portal()
        supply = (scene.screen=="hideout" and self.is_private_hub(scene, zone)
                  and "workbench_modal" not in scene.signals and not _in_forbidden_ui(scene.signals)
                  and {"supply_check_device","supply_seek_vendor","supply_empty_tier","supply_empty_t1"}.isdisjoint(scene.signals)
                  and "activated" not in self.book.stages
                  and self.needs_supply
                  and "bag_unmarked" in scene.signals and ("ring" not in visible or stale_portal))
        if supply:
            scene = replace(scene,offset=scene.supply_offset)
        device_goal = (scene.screen == "hideout" and self.is_private_hub(scene, zone)
                       and not supply and "supply_seek_vendor" not in scene.signals
                       and "workbench_modal" not in scene.signals and not _in_forbidden_ui(scene.signals)
                       and ("supply_check_device" in scene.signals
                            or not {"supply_empty_tier", "supply_empty_t1"}.isdisjoint(scene.signals)
                            or (self.book.supplied and "activated" not in self.book.stages)))
        key = (zone+"/vendor" if "supply_seek_vendor" in scene.signals
               else zone+"/supply" if supply
               else zone+"/device" if device_goal
               else zone)
        if (zone and zone==self.book.private_hub and scene.screen=="hideout" and scene.inventory_closed
                and "workbench_modal" not in scene.signals and not _in_forbidden_ui(scene.signals)
                and (("activated" in self.book.stages and self.book.slot_tier==self.book.desired_tier)
                     or (not stale_portal and not self._stale_portal_state()
                         and (self._valid_portal_zone == zone
                              or not {"supply_empty_tier", "supply_empty_t1"}.isdisjoint(scene.signals))))
                and frame is self.reader.frame):
            from .vision_score_scene import portal_group_offset
            offset = portal_group_offset(self.reader.original)
            if offset is not None:
                scene=replace(scene,offset=offset)
                key=zone+"/entry"
        if (zone and zone==self.book.private_hub and scene.screen=="hideout" and scene.inventory_closed
                and "workbench_modal" not in scene.signals and not _in_forbidden_ui(scene.signals)
                and key == zone + "/device" and scene.offset is None and frame is self.reader.frame):
            from .vision_score_scene import portal_group_offset
            dev_portal_off = portal_group_offset(self.reader.original)
            if dev_portal_off is not None:
                scene = replace(scene, offset=dev_portal_off)
        if (zone and zone==self.book.private_hub and scene.screen=="hideout" and scene.inventory_closed
                and "workbench_modal" not in scene.signals and not _in_forbidden_ui(scene.signals)
                and not {"supply_empty_tier", "supply_empty_t1"}.isdisjoint(scene.signals)
                and scene.offset is None and key == zone + "/device"):
            scene = replace(scene, offset=(12, -210))
        if (scene.screen == "hideout" and scene.inventory_closed and frame is self.reader.frame
                and "workbench_modal" not in scene.signals and not _in_forbidden_ui(scene.signals)):
            raw_offset = scene.offset
            if raw_offset is not None:
                self._hub_offset_hold = (zone, key, raw_offset, 0)
            elif ("tab_map_visible" in scene.signals and self._hub_offset_hold is not None
                    and self._hub_offset_hold[:2] == (zone, key) and self._hub_offset_hold[3] < 2):
                h_zone, h_key, h_off, h_miss = self._hub_offset_hold
                self._hub_offset_hold = (h_zone, h_key, h_off, h_miss + 1)
                scene = replace(scene, offset=h_off)
            else:
                self._hub_offset_hold = None
            if scene.offset is not None and "tab_map_visible" in scene.signals:
                wp, rem = _hideout_waypoint(self.reader.original, scene.offset)
                if wp is not None:
                    scene = replace(scene, waypoint=wp, remaining=rem)
            if raw_offset is not None:
                prev_off = (self.pending.offset if self.pending and self.pending.offset is not None
                            else (np.rint(self.pending.state[-2:] * 160.)
                                  if self.pending and self.pending.state[-3] else None))
                if (self.pending and self.pending.zone == zone and self.pending.screen == "hideout"
                        and self.pending.action.kind == "play"
                        and SteeringValue.move_vector(self.pending.action.keys) is not None
                        and "tab_map_visible" in self.pending.signals and "tab_map_visible" in scene.signals
                        and prev_off is not None and 0. < captured - self.ack_time <= 2.8):
                    disp = math.dist(prev_off, raw_offset)
                    if disp < 2.5:
                        self._hub_stalled = min(3., self._hub_stalled + 1.)
                        self._hub_blocked_dir = SteeringValue.move_vector(self.pending.action.keys)
                    else:
                        self._hub_stalled = 0.
                        self._hub_blocked_dir = None
                elif "tab_map_visible" not in scene.signals:
                    self._hub_stalled = 0.
                    self._hub_blocked_dir = None
            elif scene.offset is None or "tab_map_visible" not in scene.signals:
                self._hub_stalled = 0.
                self._hub_blocked_dir = None
        else:
            self._hub_offset_hold = None
            self._hub_stalled = 0.
            self._hub_blocked_dir = None
        self.enemy = 0.
        self.xp = None
        self.killed = False
        boss_engaged = False
        loot_reward = 0.0
        if scene.screen == "field" and not deaths:
            vitality = self._recovery_credit(scene,zone,captured,self.vitality.observe(scene.life))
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
            if "boss_visible" in scene.signals:
                self._last_boss_seen = captured
            boss_engaged = bool(atlas and ("boss_visible" in scene.signals or (0. <= captured - self._last_boss_seen <= 15.)))
            self.xp = experience_edge(self.reader.original) if frame is self.reader.frame else None
            self.killed = self.resolve_combat(enemy, self.xp, captured, deaths)
            self.experience_progress(captured)
            if self.killed:
                self.combat_reward("kill", 1., captured)
            self.track_hit(scene.bars,captured)
            if movement and (movement < 0 or zone not in self.book.cleared):
                self.rewards["explore" if movement > 0 else "stall" if self.exploration.stalled else "loop"] += movement
            if self.exploration.stalled > 0. and self.pending and self.pending.action.kind == "play":
                b_vec = SteeringValue.move_vector(self.pending.action.keys)
                if b_vec is not None and not self.moved:
                    self._field_blocked_dir = b_vec
            elif self.exploration.stalled <= 0. or self.moved:
                self._field_blocked_dir = None
            scene = replace(scene, enemy=enemy, shift=self.exploration.shift,
                            stalled=self.exploration.stalled, motion=self.exploration.motion)
            if self.book.last_clear == zone:
                if self.survey.zone == zone:
                    self.survey.finish_boss_return()
                self._survey_hold = None
                self._frontier_progress = None
                self._stagnant_field = None
                scene = replace(scene,offset=None,remaining=None)
            elif atlas and frame is self.reader.frame and captured-self.last_danger>=2.:
                raw=self.reader.original
                overlay=_overlay_crop(raw,760,652)
                if overlay is not None:
                    self.restore_boss_goal(zone, captured)
                    self._map_walls=wall_observation(raw)
                    if (self.pending and not self.moved and self.pending.zone==zone and self.pending.screen=="field"
                            and 0.<dt<=.75 and previous_walls is not None and self._map_walls is not None):
                        delta=registration(previous_walls,self._map_walls)
                        if delta and 8.<=np.hypot(*delta)<=160.*dt+8.:
                            self.moved=True
                            self.rewards.pop("stall",None)
                    observed=self.survey.observe(zone,self._map_walls,scene.offset,scene.frontiers)
                    goal=self.survey.goal
                    cost=self.survey.cost
                    if cost is None and observed is not None and observed in scene.frontiers:
                        cost=remaining_surface(overlay[1],observed)
                    if observed is not None and goal is not None and goal != "boss_retry":
                        self._survey_hold=(zone,goal,observed,cost,0)
                    elif (observed is None and self._survey_hold is not None
                            and self._survey_hold[0]==zone and self._survey_hold[4]<4
                            and self.survey.zone==zone and self.survey.pair
                            and self.survey.boss_world is None):
                        h_zone,h_goal,h_off,h_cost,h_miss=self._survey_hold
                        self._survey_hold=(h_zone,h_goal,h_off,h_cost,h_miss+1)
                        observed=h_off
                        cost=h_cost
                        goal=h_goal
                    else:
                        self._survey_hold=None
                    wp = cost.waypoint(observed) if cost is not None and hasattr(cost, "waypoint") else None
                    remaining=cost.distance if cost is not None else None
                    if observed is not None and goal == "boss_retry":
                        scene = replace(scene, offset=observed, waypoint=wp, remaining=remaining, goal_id=goal,
                                        signals=scene.signals + ("boss_retry",))
                    elif observed is not None and (observed == scene.offset or observed in scene.frontiers):
                        self.reader.frontier=observed
                        self.reader.frontier_misses=0
                        scene=replace(scene,offset=observed,waypoint=wp,remaining=remaining,goal_id=goal)
                    elif observed is not None:
                        scene=replace(scene,offset=observed,waypoint=wp,remaining=remaining,goal_id=goal,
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
                self._frontier_progress = None
                self._stagnant_field = None
                self._mechanism_pending = None
            self.vitality.observe(None)
            self.resolve_combat(0, None, captured, deaths)
            self.last_enemy = None
        mech_entry = self._mechanism_pending
        if mech_entry is not None:
            m_offer, m_stamp, m_miss = mech_entry
            if (deaths or not atlas or scene.screen != "field" or not zone or zone != m_offer.zone
                    or "boss_visible" in scene.signals or captured - m_stamp > 3.5):
                self._mechanism_pending = None
            elif not scene.bars and m_offer.action.point is not None:
                near_ladder = any(
                    math.dist(t.point, m_offer.action.point) <= 64.
                    for t in scene.targets if t.name == "ladder"
                )
                if near_ladder:
                    if m_miss > 0:
                        self._mechanism_pending = None
                elif abs(scene.shift) < 35. and math.dist(m_offer.action.point, (480., 245.)) <= 200.:
                    if m_miss + 1 >= 2:
                        self._mechanism_pending = None
                        m_cnt, m_last = self._mechanism_uses.get(zone, (0, -10.))
                        if m_cnt < 4 and captured - m_last >= 4.:
                            self.rewards["mechanism"] = 0.65
                            self._mechanism_uses[zone] = (m_cnt + 1, captured)
                    else:
                        self._mechanism_pending = (m_offer, m_stamp, m_miss + 1)
                else:
                    self._mechanism_pending = None
        loot_entry = self._loot_pending
        if loot_entry is not None:
            l_offer, l_stamp, l_pt, l_dist, l_miss, l_moved, l_gone = loot_entry
            if (deaths or not atlas or scene.screen != "field" or not zone or zone != l_offer.zone
                    or captured - l_stamp > 3.5 or not scene.inventory_closed):
                self._loot_pending = None
                self.ui_actions.pop("loot", None)
            else:
                dx = self.exploration.shift.real if self.exploration.verified else 0.
                dy = self.exploration.shift.imag if self.exploration.verified else 0.
                ex, ey = l_pt[0] - dx, l_pt[1] - dy
                moved_now = l_moved or self.moved or (self.exploration.verified and abs(self.exploration.shift) >= 4.)
                loot_pts = [t.point for t in scene.targets if t.name == "loot"]
                match = min(
                    (p for p in loot_pts if math.hypot(p[0] - ex, p[1] - ey) <= 95.),
                    key=lambda p: math.hypot(p[0] - ex, p[1] - ey),
                    default=None,
                )
                if match is None and not self.exploration.verified and l_dist > 1e-3:
                    ox, oy = l_pt[0] - 480., l_pt[1] - 245.
                    inward = []
                    for p in loot_pts:
                        nx, ny = p[0] - 480., p[1] - 245.
                        nd = math.hypot(nx, ny)
                        if (1e-3 < nd < l_dist and math.hypot(p[0] - l_pt[0], p[1] - l_pt[1]) <= 260.
                                and (ox * nx + oy * ny) >= .75 * l_dist * nd):
                            inward.append((nd, p))
                    if inward:
                        match = min(inward, key=lambda item: item[0])[1]
                in_loot_view = (
                    24 <= ex <= 935 and 28 <= ey <= 525
                    and not (ex < 150 and ey >= 455)
                    and not (ex > 670 and ey >= 475)
                    and not (ex > 820 and ey >= 435)
                )
                if match is None:
                    if in_loot_view and (l_dist <= 135. or moved_now) and not _in_forbidden_ui(l_offer.signals):
                        if l_gone + 1 >= 2:
                            self._loot_pending = None
                            self._loot_stalled = None
                            loot_reward = 0.85
                        else:
                            self._loot_pending = (l_offer, l_stamp, (ex, ey), l_dist, l_miss, moved_now, l_gone + 1)
                    else:
                        self._loot_pending = None
                        self.ui_actions.pop("loot", None)
                else:
                    cur_dist = math.hypot(match[0] - 480., match[1] - 245.)
                    progress = l_dist - cur_dist
                    if progress >= 12.:
                        if l_offer is self.pending:
                            self.rewards["loot_approach"] = max(self.rewards.get("loot_approach", 0.), min(.35, .003 * progress))
                        self._loot_pending = (l_offer, l_stamp, match, cur_dist, 0, True, 0)
                        self._loot_stalled = None
                    elif (l_offer is self.pending and math.hypot(match[0] - l_pt[0], match[1] - l_pt[1]) <= 20.
                          and abs(self.exploration.shift) < 3.):
                        prev_stalled = self._loot_stalled
                        cnt = (prev_stalled[1] + 1) if (prev_stalled and math.hypot(prev_stalled[0][0] - l_pt[0], prev_stalled[0][1] - l_pt[1]) <= 24.) else 1
                        self._loot_stalled = (match, cnt)
                        if l_offer.offered > 1:
                            self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -.55 if cnt >= 2 else -.25)
                        self._loot_pending = None
                        self.ui_actions.pop("loot", None)
                    elif l_miss + 1 >= 3:
                        self._loot_pending = None
                        self.ui_actions.pop("loot", None)
                    else:
                        self._loot_pending = (l_offer, l_stamp, match, min(l_dist, cur_dist), l_miss + 1, moved_now, 0)
        if atlas and scene.screen == "field" and zone and zone not in self.book.cleared and not deaths:
            anchors_n = len(self.exploration.anchors)
            progress_now = bool(
                self.killed
                or self.observed_hit
                or self.rewards.get("damage", 0.) > 0.
                or self.rewards.get("kill", 0.) > 0.
                or self.rewards.get("xp_progress", 0.) > 0.
                or self.rewards.get("mechanism", 0.) > 0.
            )
            if self._stagnant_field is None or self._stagnant_field[0] != zone:
                self._stagnant_field = (zone, 0., anchors_n)
            else:
                _, stag_elapsed, prev_anchors = self._stagnant_field
                if anchors_n > prev_anchors or progress_now:
                    self._stagnant_field = (zone, 0., anchors_n)
                else:
                    next_elapsed = stag_elapsed + (dt if 0. < dt <= 2.8 else 0.)
                    self._stagnant_field = (zone, next_elapsed, min(prev_anchors, anchors_n))
                    if next_elapsed >= 210.:
                        self.book.mark_overtime(zone)
        if (scene.screen == "hideout" and self.atlas_progress.checked
                and ("atlas_check_available" in scene.signals or "atlas_checked" in scene.signals)):
            sigs = tuple(s for s in scene.signals if s != "atlas_check_available")
            if "atlas_checked" not in sigs:
                sigs = sigs + ("atlas_checked",)
            if sigs != scene.signals:
                scene = replace(scene, signals=sigs)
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
        cluster = None
        if field and scene.goal_id == "boss_retry":
            key = f"{zone}/boss_retry/{round(self.survey.boss_death_stamp * 1000)}"
        elif field and (scene.goal_id is not None or (
                scene.offset is not None
                and not (self.survey.boss_world is not None and self.landmark_key.startswith(zone + "/boss_retry/")))):
            cluster = self._select_frontier_cluster(zone, scene.goal_id, scene.offset, scene.remaining)
            key = cluster["key"]
        elif field and self.landmark_key.startswith(zone+"/frontier/"):
            cluster = self._active_cluster
            key = self.landmark_key
        elif field and self.survey.boss_world is not None and self.landmark_key.startswith(zone + "/boss_retry/"):
            key = self.landmark_key
        if self._hub_distance and (zone!=self.book.private_hub or deaths or
                (scene.screen=="hideout" and (key!=self._hub_distance[0] or "tab_map_visible" not in scene.signals))):
            self._hub_distance=None
        if key != self.landmark_key:
            self._route_balance = 0.
            self._route_goal = None
            self._hub_target_best.pop(self.landmark_key, None)
            self._hub_target_best.pop(key, None)
            if not self.landmark_key or self.landmark_key.split("/")[0]!=zone:
                self.policy.begin_area()
            if cluster is not None:
                self.landmark = cluster["landmark"]
                if cluster is not self._active_cluster:
                    self.landmark.observe(None)
            else:
                self.landmark = self._make_landmark(key)
            self.landmark_key = key
        self._active_cluster = cluster
        if field and self.pending and self.pending.zone == zone and self.pending.screen == scene.screen:
            old = self.landmark.previous
            if ((old and scene.offset and 5 <= np.linalg.norm(np.subtract(old,scene.offset)) < 64)
                    or (self.exploration.verified >= 2 and abs(self.exploration.position-self.start_position) >= 12)):
                self.moved = True
                self.rewards.pop("stall",None)
        hub_dist = (float(np.linalg.norm(scene.offset))
                    if scene.screen == "hideout" and zone == self.book.private_hub and scene.offset is not None else None)
        prev_hub_best = self._hub_target_best.get(self.landmark_key) if hub_dist is not None else None
        self._hub_allow_recovery = prev_hub_best is None or hub_dist <= prev_hub_best - 4.
        boss_gap = field and key.startswith(zone + "/boss_retry/") and scene.goal_id != "boss_retry"
        frontier_missing = (field and scene.goal_id is None and key.startswith(zone + "/frontier/")
                            and scene.offset is None)
        if evading or boss_gap or frontier_missing:
            progress=self.landmark.observe(None)
        else:
            progress=self.landmark.observe(scene.offset,scene.remaining)
            if cluster is not None and scene.offset is not None:
                cluster["last"] = scene.offset
                cluster["last_rem"] = scene.remaining
                if progress > 0 or cluster["best_offset"] is None:
                    cluster["best_offset"] = scene.offset
        if (progress and zone and self.pending and self.pending.zone == zone
                and scene.screen == self.pending.screen
                and (field or (scene.screen == "hideout" and self._hub_allow_recovery) or scene.screen == "town")):
            self.book.closest[self.landmark_key] = self.landmark.best
            self.book.save()
            self.rewards["approach"] += progress
        if field and self.landmark_key.startswith(zone + "/frontier/") and scene.offset is not None:
            frontier_ok = bool(
                progress > 0.
                or self.rewards.get("explore", 0.) > 0.
                or self.rewards.get("damage", 0.) > 0.
                or self.rewards.get("kill", 0.) > 0.
                or self.rewards.get("xp_progress", 0.) > 0.
                or self.rewards.get("mechanism", 0.) > 0.
            )
            if frontier_ok or self._frontier_progress is None or self._frontier_progress[0] != self.landmark_key:
                self._frontier_progress = (self.landmark_key, captured, 0)
            elif not evading:
                _, fp_since, fp_ticks = self._frontier_progress
                if (
                    (self.pending and self.pending.action.kind == "play")
                    or self.exploration.stalled > 0.
                    or abs(self.exploration.shift) < 2.
                ):
                    fp_ticks += 1
                self._frontier_progress = (self.landmark_key, fp_since, fp_ticks)
                if captured - fp_since >= 18. and fp_ticks >= 6:
                    self.survey.retire_stalled_frontier(self._map_walls, scene.offset, scene.frontiers)
                    self._survey_hold = None
                    self.reader.frontier = None
                    self.reader.frontier_misses = 0
                    self._frontier_clusters = [c for c in self._frontier_clusters if c is not cluster]
                    self._active_cluster = None
                    self.book.closest.pop(self.landmark_key, None)
                    self._frontier_progress = None
                    next_obs = (
                        self.survey.observe(zone, self._map_walls, None, scene.frontiers)
                        if self._map_walls is not None and scene.frontiers
                        else None
                    )
                    if next_obs is not None and next_obs in scene.frontiers:
                        next_cost = self.survey.cost
                        next_wp = next_cost.waypoint(next_obs) if next_cost is not None and hasattr(next_cost, "waypoint") else None
                        next_rem = next_cost.distance if next_cost is not None else None
                        self.reader.frontier = next_obs
                        scene = replace(
                            scene,
                            offset=next_obs,
                            waypoint=next_wp,
                            remaining=next_rem,
                            goal_id=self.survey.goal,
                            signals=tuple(s for s in scene.signals if s != "registered_frontier"),
                        )
                    else:
                        scene = replace(
                            scene,
                            offset=None,
                            waypoint=None,
                            remaining=None,
                            goal_id=None,
                            signals=tuple(s for s in scene.signals if s != "registered_frontier"),
                        )
        elif not field or not self.landmark_key.startswith(zone + "/frontier/"):
            self._frontier_progress = None
        goal_targets = (("stash",) if self.landmark_key.endswith("/supply")
                        else ("supply_vendor",) if self.landmark_key.endswith("/vendor")
                        else ("device",) if self.landmark_key.endswith("/device")
                        else ("device", "ring"))
        if (hub_dist is not None and (prev_hub_best is None or self._hub_allow_recovery)
                and any(t.name in goal_targets for t in scene.targets)):
            self._hub_target_best[self.landmark_key] = hub_dist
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
            activation=self.ui_actions.get("activated")
            if (activation and scene.screen=="field" and activation[0].zone==entry[0].zone
                    and 0<entry[1]-activation[1]<=15. and captured-activation[1]<=20.
                    and {"selected","inserted","occupied",f"slot_tier_{self.book.desired_tier}"}.issubset(activation[0].signals)):
                signals.add("activation_entry")
        if deaths:
            self.ui_actions.pop("early_exit",None)
            self.ui_actions.pop("entered",None)
            self.ui_actions.pop("boss_entry",None)
        opener=self.ui_actions.get("portal_visible")
        if opener:
            if (deaths or not zone or zone!=opener[0].zone or scene.screen!="field"
                    or not 0<captured-opener[1]<=8.):
                self.ui_actions.pop("portal_visible",None)
                self._portal_cancel_penalized = None
            elif "ring" in visible:
                signals.add("new_portal")
        if (atlas and not deaths and self.pending and self.pending.zone == zone
                and self.pending.screen == scene.screen == "field" and self.pending.action.label == "open_tab_map"
                and "tab_map_closed" in self.pending.signals and "tab_map_visible" in signals):
            signals.add("map_revealed")
        if scene.screen == "waypoint":
            signals.add("waypoint")
        self.was_open = visible
        if self.activation_confirmed(scene, zone, captured):
            self._dead_portal_zone = ""
            self.supply.stash_counts = None
            self.supply._stash_slot_cache = None
            signals.add("activated")
            if self._activation_inserted == zone and zone == self.book.private_hub:
                signals.update(("inserted", "occupied", f"slot_tier_{self.book.desired_tier}"))
                if self.book.desired_tier == 1:
                    signals.add("slot_tier_one")
                self._activation_inserted = None
        self._boss_engaged = boss_engaged
        active=zone if atlas and not deaths and scene.screen=="field" else None
        if active and active==self._timed_frame:
            cost=self.book.record_time(active,dt)
            if cost and not boss_engaged and self.pending and self.pending.screen=="field" and self.pending.zone==zone:
                self.rewards["map_overtime"]+=cost
        self._timed_frame=active
        if (scene.screen=="atlas" and zone and zone==self.book.private_hub and not deaths
                and self.selection and self.selection[0]==zone and self.selection[2]>=2
                and self.book.supplied and "slot_empty" in signals and self._empty_compatible_slot(signals)
                and {"bag_tier_mismatch","bag_unmarked"}.isdisjoint(signals)
                and self.book.stages.isdisjoint(("inserted","activated")) and not self._device_receipt
                and {"stone","unread"}.intersection(visible)):
            for stage in ("atlas","selected"):
                link=self.ui_actions.get(stage)
                if link and link[0].zone==zone and 0<captured-link[1]<=20. and link[1]<=self.selection[1]:
                    signals.add(stage+"_setup")
        bag_confirmed = self.supply.bag_count
        bag_ok = (bag_confirmed is not None and bag_confirmed[0] == self.book.desired_tier and bag_confirmed[1] >= 1)
        bag_fallback = (bag_confirmed is None and self.book.desired_tier == 1 and self.supply.stash_at < 0)
        if (zone == self.book.private_hub and not self.book.supplied and not deaths
                and not self.ui_actions.get("supplied")
                and (({"personal", "bag_marked"}.issubset(signals) and (bag_ok or bag_fallback))
                     or (scene.screen == "atlas" and "stone" in visible))):
            self.book.supplied = True
            self.book.paid_stages.add("supplied")
            self.book.save()
        if self.book.supplied:
            self._device_checked_unsupplied = None
            self._stash_checked_tabs.clear()
        book_signals = (signals - {"slot_empty"}
                        if (activating_now and "occupied" not in signals and "tier_incompatible" not in signals)
                        else signals)
        scores=self.book.observe(zone, kind, atlas, deaths, book_signals)
        if loot_reward:
            scores["loot"] = loot_reward
        if (len(self.book.cleared) > self._atlas_checked_cleared
                or self.book.cycles > self._atlas_checked_cycles):
            self.atlas_progress = AtlasProgress()
            self._atlas_checked_view = None
            self._penalized_repeat_view = None
            self._atlas_checked_cleared = len(self.book.cleared)
            self._atlas_checked_cycles = self.book.cycles
        if self.book.supplied and self.book.stages.isdisjoint(("inserted", "activated")) and zone == self.book.private_hub and not deaths:
            self._uninserted_setup_bonus += sum(scores.get(k, 0.) for k in ("atlas", "selected"))
        else:
            self._uninserted_setup_bonus = 0.
        purchase=self.ui_actions.get("purchase")
        if purchase and (deaths or not zone or zone!=purchase[0].zone or zone!=self.book.private_hub
                         or not 0<captured-purchase[1]<=20.):
            self.ui_actions.pop("purchase",None)
        if "purchase_verified" in signals:
            purchase=self.ui_actions.pop("purchase",None)
            if purchase and scene.screen=="vendor" and f"purchased_tier_{self.book.desired_tier}" in signals:
                self.ui_actions["supplied"]=purchase
            else:
                scores.pop("supplied",None)
        if "new_portal" in signals and "portal_visible" not in scores:
            self.ui_actions.pop("portal_visible",None)
        if "portal_visible" in scores and self._portal_cancel_penalized is not None:
            scores["portal_recovered"] = .45
            self._portal_cancel_penalized = None
        entry_link = self.ui_actions.get("boss_entry")
        if entry_link:
            if (deaths or not zone or zone != entry_link[0].zone or zone in self._boss_entry_zones
                    or scene.screen != "field" or scene.bars or captured - entry_link[1] > 3.5):
                self.ui_actions.pop("boss_entry", None)
            elif 0 < captured - entry_link[1] <= 3.5 and "boss_visible" in signals:
                scores["boss_entry"] = .8
                self._boss_entry_zones.add(zone)
        if "repeat_map" in scores and entry:
            self.ui_actions["repeat_map"]=self.ui_actions.pop("entered")
        if "overtime_return" in scores and transit:
            self.ui_actions["overtime_return"]=transit
            self.ui_actions.pop("early_exit",None)
        point=self.ui_actions.get("atlas_point")
        if point:
            if deaths or scene.screen!="atlas_tree" or not zone or zone!=point[0].zone or zone!=self.book.private_hub:
                self.ui_actions.pop("atlas_point",None)
            elif "atlas_point_verified" in signals:
                scores["atlas_point"]=1.
        if self.reader.desired_tier != self.book.desired_tier:
            self.insertion = self.selection = self._device_receipt = self.activation = self._activation_inserted = None
            self.ui_actions.pop("activated",None)
            self.reader.desired_tier = self.supply.tier = self.book.desired_tier
        if "supplied" in signals or scores.get("supplied", 0.) > 0.:
            if "supplied" not in scene.signals:
                scene = replace(scene, signals=scene.signals + ("supplied",))
        proofs=tuple(k+"_verified" for k in ("clear","return","cycle") if k in scores)
        if proofs:
            scene=replace(scene,signals=scene.signals+proofs)
        if "return" in scores and transit:
            self.ui_actions["return"]=self.ui_actions.pop("early_exit")
        if atlas and scene.screen=="field" and zone in self.book.cleared:
            scene=replace(scene,signals=scene.signals+("map_cleared",),offset=None,remaining=None,goal_id=None)
        elif atlas and scene.screen=="field" and self.book.is_overtime(zone) and not boss_engaged and "map_overtime" not in scene.signals:
            scene=replace(scene,signals=scene.signals+("map_overtime",))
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
        if (scene.screen == "hideout" and zone == self.book.private_hub and self.book.unfinished
                and (self.book.early_exited or self.book.overtime_return)
                and "early_exit_pending" not in scene.signals):
            scene = replace(scene, signals=scene.signals + ("early_exit_pending",))
        if scores:
            self._visits.clear()
        if scene.screen == "atlas" and zone == self.book.private_hub and not deaths:
            if self._atlas_since is None:
                self._atlas_since = captured
        else:
            self._atlas_since = None
        self._score_visit(scene,zone,captured,deaths,scores)
        return scene,self._credit_milestones(scores,captured)

    def offer(self, frame, *, scene, captured, zone, kind, atlas, deaths, bound, encoded=None):
        if captured <= self.last_frame or (self.pending and captured <= self.ack_time):
            return None
        self._maybe_hot_reload_reward_net()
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
        if scene.screen == "field":
            if not scene.life_lost and self._life_lost > 0.:
                scene = replace(scene, life_lost=self._life_lost)
            if scene.frame is None:
                scene = replace(scene, frame=frame)
        choices = options(scene,controls)
        embedding = self._encode(frame) if encoded is None else encoded
        state, vectors = features(frame, scene, choices, embedding, previous.vector if previous else None)
        for offer,event,amount in recovered:
            bootstrap = not deaths and scene.screen != "death" and event in ("overtime_return", "return")
            terminal = bool(deaths or scene.screen == "death" or (offer.zone != zone and not bootstrap))
            self.policy.update(offer.state,offer.vector,amount,
                               None if terminal else state,None if terminal else vectors)
            self.totals[event] += amount
            self._log(offer,"delayed_result",True,{event:amount},terminal=bool(terminal or offer.zone != zone))
        if holding:
            return None
        self.cut_short = False
        cur_rings = [t.point for t in scene.targets if t.name == "ring"]
        cur_ring_min_d = (
            min(float(np.hypot(px - 480., py - 288.)) for px, py in cur_rings)
            if (scene.screen == "field" and cur_rings) else None
        )
        if not atlas or deaths or scene.screen != "field" or not zone or zone in self.book.cleared:
            self._route_balance = 0.
            self._route_zone = ""
            self._route_goal = None
            self.ui_actions.pop("boss_entry", None)
        self._score_route(previous if atlas and not deaths else None,scene,zone,captured)
        if previous:
            terminal = bool(deaths or scene.screen == "death" or previous.zone != zone)
            overtime_or_cleared = ("map_overtime" in previous.signals or "map_cleared" in previous.signals
                                   or "map_overtime" in scene.signals or "map_cleared" in scene.signals)
            if "portal_visible" in self.rewards:
                self._best_ring_min_d = None
            best_ref = (min(self._best_ring_min_d, self._prev_ring_min_d)
                        if (self._best_ring_min_d is not None and self._prev_ring_min_d is not None)
                        else self._best_ring_min_d if self._best_ring_min_d is not None else self._prev_ring_min_d)
            if (not terminal and scene.screen == previous.screen == "field" and atlas
                    and overtime_or_cleared and previous.action.kind == "click" and previous.action.label == "ring"
                    and best_ref is not None and cur_ring_min_d is not None):
                progress = best_ref - cur_ring_min_d
                if progress >= 4.:
                    self.rewards["approach"] = min(.35, .003 * progress)
                    self.rewards.pop("stall", None)
            if (not terminal and scene.screen == previous.screen == "field" and atlas
                    and not getattr(self.reader, "log_loading", False)
                    and captured - self.last_danger >= 2. and not self.rewards.keys()-{"map_overtime"}
                    and previous.offered > 1 and not self.moved and abs(scene.shift) < 2.):
                self.rewards["delay"] = -.065 * min(2., captured - self.ack_time)
                used = previous.mana - scene.mana
                if .04 <= used <= .5:
                    self.rewards["mana"] = -.24 * used
            if (not terminal and scene.screen == previous.screen == "field" and atlas and previous.offered > 1
                    and not previous.bars and not scene.bars and self.enemy == 0
                    and captured - self.last_danger >= 2.
                    and "boss_visible" not in previous.signals and "boss_visible" not in scene.signals
                    and not {"damage", "kill", "xp_progress"}.intersection(self.rewards)
                    and not self.observed_hit and not self.killed
                    and any(k in ("mouse_left", "mouse_right") or k.startswith("skill_") for k in previous.action.keys)):
                self.rewards["whiff"] = -.55
            uncleared_normal = (
                zone not in self.book.cleared
                and not self.book.is_overtime(zone)
                and "complete" not in previous.signals
                and "map_cleared" not in previous.signals
                and "map_overtime" not in previous.signals
                and "map_cleared" not in scene.signals
                and "map_overtime" not in scene.signals
            )
            if (not terminal and scene.screen == previous.screen == "field" and atlas
                    and previous.action.kind == "click" and previous.action.label == "button"
                    and zone not in self.book.cleared
                    and "complete" not in previous.signals and "map_cleared" not in previous.signals
                    and "portal_visible" not in self.rewards):
                if uncleared_normal:
                    self.rewards["portal_waste"] = -2.75
                else:
                    mean = self.book.mean_duration()
                    limit = 1200. if mean is None else min(1200., mean + 300.)
                    dur = self.book.play_seconds.get(zone, 0.)
                    if "ring" in previous.targets or (dur < 1200. and dur <= limit):
                        self.rewards["portal_waste"] = -.75
            if (not terminal and scene.screen == previous.screen == "field" and atlas
                    and previous.action.kind == "click" and previous.action.label == "ring"
                    and uncleared_normal):
                self.rewards["early_exit_attempt"] = -2.5
            portal_opener = self.ui_actions.get("portal_visible")
            if (not terminal and scene.screen == previous.screen == "field" and atlas
                    and zone not in self.book.cleared and "map_cleared" not in previous.signals
                    and "complete" not in previous.signals
                    and portal_opener and portal_opener[0] is not previous
                    and self._portal_cancel_penalized is not portal_opener[0]
                    and portal_opener[0].zone == zone
                    and 0 < previous.captured - portal_opener[1] <= 1.7
                    and not any(t.name == "ring" for t in scene.targets) and "portal_visible" not in self.rewards
                    and previous.action.kind != "wait" and previous.action.label not in ("button", "ring")
                    and not previous.bars and not scene.bars and self.enemy == 0
                    and captured - self.last_danger >= 2.
                    and "boss_visible" not in previous.signals and "boss_visible" not in scene.signals
                    and not {"damage", "kill", "xp_progress", "life"}.intersection(self.rewards)):
                self.rewards["portal_waste"] = -.45
                self._portal_cancel_penalized = portal_opener[0]
            if (not terminal and scene.screen == previous.screen == "field" and atlas
                    and zone in self.book.cleared and "map_cleared" in previous.signals
                    and not previous.bars and not scene.bars and self.enemy == 0
                    and captured - self.last_danger >= 2.
                    and "boss_visible" not in previous.signals and "boss_visible" not in scene.signals
                    and not (previous.action.kind == "click" and previous.action.label in ("button", "ring"))
                    and not {"portal_visible", "return", "damage", "kill", "xp_progress"}.intersection(self.rewards)):
                self.rewards["clear_linger"] = -.08
            if (not terminal and scene.screen == previous.screen == "field"
                    and "flask" in previous.action.keys and previous.life >= .95):
                self.rewards["flask_waste"] = -.95
            if (not terminal and self._ready_since is not None and previous.action.kind=="click" and previous.offered>1
                    and not self.rewards and previous.zone==self.book.private_hub and self.book.supplied
                    and self.book.stages.isdisjoint(("inserted","activated")) and not self._device_receipt
                    and (scene.screen=="hideout" or (scene.screen=="stash" and "inventory_only" in scene.signals))
                    and 0<captured-self.ack_time<=2.8 and self.ack_time>self._ready_since):
                self.rewards["setup_lost"] = -(.35 + self._uninserted_setup_bonus)
                self._uninserted_setup_bonus = 0.
            act_ev = self.ui_actions.get("activated")
            activating_device = bool(
                (self.activation is not None and self.activation[0] == zone
                 and 0. < captured - self.activation[1] <= 3.5)
                or ("activated" in self.book.stages and act_ev is not None
                    and act_ev[0].zone == zone and 0. < captured - act_ev[1] <= 3.0)
            )
            unsupplied_device = (
                not self.book.supplied and "supply_check_device" not in previous.signals
                and ("bag_unmarked" in previous.signals or "supply_seek_vendor" in previous.signals)
                and self.book.stages.isdisjoint(("inserted", "activated"))
                and ("supply_seek_vendor" in previous.signals or self.supply_device_confirmed()
                     or self.supply.device_at >= 0 or self._device_checked_unsupplied == zone)
                and not any(k == "atlas" for _, k, _ in recovered)
            )
            if (not terminal and previous.zone == zone == self.book.private_hub and previous.screen == "hideout"
                    and previous.action.kind == "click" and previous.action.label == "device" and previous.offered > 1
                    and (unsupplied_device or activating_device)
                    and scene.screen in ("hideout", "atlas") and not self.rewards):
                self.rewards["interface_waste"] = -.35
            if (not terminal and previous.screen == "atlas" and previous.zone == self.book.private_hub
                    and previous.offered > 1
                    and "travel_only" not in previous.signals
                    and "tier_incompatible" not in previous.signals):
                lost_atlas_setup = (
                    scene.screen != "atlas"
                    or ("selected" not in scene.signals and "occupied" not in scene.signals)
                )
                if ({"selected", "slot_empty"}.issubset(previous.signals)
                        and "stone" in previous.targets
                        and "bag_tier_mismatch" not in previous.signals):
                    if previous.action.kind == "click" and previous.action.label == "close" and lost_atlas_setup:
                        self.rewards["setup_lost"] = min(self.rewards.get("setup_lost", 0.), -2.25)
                        self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -1.85)
                    elif (previous.action.kind == "wait"
                          and scene.screen == "atlas"
                          and {"selected", "slot_empty"}.issubset(scene.signals)
                          and any(t.name == "stone" for t in scene.targets)):
                        self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -0.85)
                    elif (previous.action.kind == "transfer" and previous.action.label == "stone"
                          and {"occupied", "inserted"}.intersection(scene.signals)):
                        self.rewards["inserted"] = max(self.rewards.get("inserted", 0.), 0.75)
                elif ({"selected", "occupied"}.issubset(previous.signals)
                      and "activate" in previous.targets):
                    if previous.action.kind == "click" and previous.action.label == "close" and lost_atlas_setup:
                        self.rewards["setup_lost"] = min(self.rewards.get("setup_lost", 0.), -2.25)
                        self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -1.85)
                    elif (previous.action.kind == "click" and previous.action.label == "activate"
                          and scene.screen == "atlas"
                          and {"selected", "occupied"}.issubset(scene.signals)
                          and any(t.name == "activate" for t in scene.targets)
                          and captured - self.ack_time >= (
                              2.5 if (self.activation is not None
                                      and ("inserted" in previous.signals or self._activation_inserted == zone))
                              else 0.5
                          )):
                        self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -1.35)
                    elif (previous.action.kind == "wait"
                          and scene.screen == "atlas"
                          and {"selected", "occupied"}.issubset(scene.signals)
                          and any(t.name == "activate" for t in scene.targets)):
                        self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -0.85)
                elif ("selected" in previous.signals
                      and "bag_tier_mismatch" not in previous.signals
                      and ("occupied" in previous.signals or (self.book.supplied and "activated" not in self.book.stages))):
                    if previous.action.kind == "click" and previous.action.label == "close" and lost_atlas_setup:
                        self.rewards["setup_lost"] = min(self.rewards.get("setup_lost", 0.), -2.25)
                        self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -1.85)
                    elif (previous.action.kind == "wait"
                          and scene.screen == "atlas"
                          and "selected" in scene.signals
                          and "unread" in previous.targets
                          and any(t.name == "unread" for t in scene.targets)
                          and not any(t.name in ("stone", "activate") for t in scene.targets)):
                        self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -0.85)
            before_forbidden = _in_forbidden_ui(previous.signals)
            after_forbidden = _in_forbidden_ui(scene.signals)
            if (not terminal and after_forbidden and previous.offered > 1
                    and ((not before_forbidden and previous.action.kind != "wait")
                         or (before_forbidden and not (previous.action.kind == "click" and previous.action.label == "close")))):
                self.rewards["forbidden_action"] = -2.75
            if (not terminal and previous.action.label == "open_atlas_tree"
                    and previous.offered > 1
                    and ("atlas_checked" in previous.signals
                         or (previous.zone == self.book.private_hub and not self.book.supplied
                             and "atlas_check_available" not in previous.signals))
                    and "atlas_point_verified" not in scene.signals
                    and (not self.book.supplied or all(t.name != "atlas_allocate" for t in scene.targets))):
                points = self.atlas_progress.points
                gained = (
                    isinstance(self._atlas_checked_view, tuple)
                    and len(self._atlas_checked_view) >= 4
                    and points is not None
                    and self._atlas_checked_view[3] is not None
                    and points > self._atlas_checked_view[3]
                )
                if not gained and not any(o is previous and ev == "repeat_view" for o, ev, _ in recovered):
                    self.rewards["repeat_view"] = -2.75
                    self.ui_actions.pop("repeat_view", None)
                    self._penalized_repeat_view = previous
            if (not terminal and previous.zone == zone == self.book.private_hub
                    and "unverified_hub" not in previous.signals and previous.offered > 1):
                if (previous.screen == "atlas_tree"
                        and ("atlas_checked" in previous.signals
                             or (not self.book.supplied and "atlas_check_available" not in previous.signals
                                 and self.atlas_progress.checked))
                        and previous.action.label not in ("close_atlas_tree", "atlas_allocate", "close")
                        and "atlas_point_verified" not in scene.signals
                        and all(t.name != "atlas_allocate" for t in scene.targets)):
                    self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -1.75)
                if previous.screen == "hideout" and previous.action.kind == "click" and previous.action.label == "waypoint":
                    self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -2.25)
                elif previous.screen == "waypoint" and not (previous.action.kind == "click" and previous.action.label == "close"):
                    self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -1.75)
                if previous.screen == "stash" and "personal" in previous.signals and not self.book.supplied:
                    if previous.action.kind == "click" and previous.action.label == "tab":
                        tpt = getattr(previous.action, "point", None)
                        tab_key = (int(tpt[0]), int(tpt[1])) if isinstance(tpt, (tuple, list)) and len(tpt) >= 2 else (0, 0)
                        first_tab = tab_key not in self._stash_checked_tabs
                        self._stash_checked_tabs.add(tab_key)
                        stock_sigs = {"supplied", "stock", "supply_stock_available"}
                        new_stock = bool(stock_sigs.intersection(scene.signals) and (
                            first_tab
                            or not stock_sigs.intersection(previous.signals)
                            or ("supply_select_tier" in previous.signals and "supply_select_tier" not in scene.signals)
                        ))
                        if new_stock:
                            self.rewards["stash_tab"] = 0.35
                        elif first_tab and scene.screen == "stash":
                            self.rewards["stash_tab"] = 0.12
                    elif (previous.action.kind == "click" and previous.action.label == "close"
                            and scene.screen != "stash"
                            and {"supply_empty_t1", "supply_empty_tier"}.isdisjoint(previous.signals)
                            and not any(s.startswith("supply_available_tier_") for s in previous.signals)):
                        if "stone" in previous.targets:
                            self.rewards["setup_lost"] = min(self.rewards.get("setup_lost", 0.), -2.25)
                            self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -1.85)
                        elif ({"supply_stock_available", "supply_select_tier"}.intersection(previous.signals)
                              or "unread" in previous.targets
                              or ("stock" not in previous.signals and "tab" in previous.targets
                                  and not self._stash_checked_tabs)):
                            self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -1.85)
                if (previous.screen == "vendor" and scene.screen != "vendor" and not self.book.supplied
                        and not self.supply.closing_shop and "purchase_verified" not in previous.signals
                        and previous.action.kind == "click" and previous.action.label == "close"
                        and {"supply_empty_t1", "supply_empty_tier", "supply_shop_stalled"}.isdisjoint(previous.signals)
                        and not any(s.startswith(("supply_lower_tier_", "supply_available_tier_")) for s in previous.signals)):
                    if "buy_t1" in previous.targets:
                        self.rewards["setup_lost"] = min(self.rewards.get("setup_lost", 0.), -2.25)
                        self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -1.85)
                    elif ("supply_shop_pending" in previous.signals
                          or "unread" in previous.targets
                          or (not previous.signals and not self.supply.shop_empty(previous.captured))):
                        self.rewards["interface_waste"] = min(self.rewards.get("interface_waste", 0.), -1.85)
            if (not deaths and scene.screen != "death" and previous.screen == "hideout"
                    and previous.zone == self.book.private_hub and "stale_portal" in previous.signals
                    and previous.action.kind == "click"
                    and (previous.action.label == "ring"
                         or (previous.action.label == "device" and scene.screen == "field" and zone != self.book.private_hub))
                    and previous.offered > 1):
                self.rewards["repeat_map"] = -2.75
                entered = self.ui_actions.get("entered")
                if entered and entered[0] is previous:
                    self.ui_actions.pop("entered", None)
                rep = self.ui_actions.get("repeat_map")
                if rep and rep[0] is previous:
                    self.ui_actions.pop("repeat_map", None)
            if (not terminal and previous.screen in self.interface.screens and scene.screen in self.interface.screens
                    and not self.rewards and previous.offered > 1):
                before = previous.screen, frozenset(previous.signals), sorted(previous.targets)
                after = scene.screen, frozenset(scene.signals), sorted(t.name for t in scene.targets)
                advanced=False
                if (scene.screen=="hideout" and previous.screen=="hideout" and scene.offset is not None
                        and self._start_landmark==self.landmark_key and previous.state[-3]):
                    start=np.rint(previous.state[-2:]*160.)
                    advanced=(np.linalg.norm(start-scene.offset)<65.
                              and np.linalg.norm(start)-np.linalg.norm(scene.offset)>=4.)
                if not advanced and (after == before or (after == self._previous_ui and "repeat_view" not in self.ui_actions)):
                    delay = min(3., captured - self.ack_time)
                    self.rewards["delay"] = -.035 * delay
                    if "repeat_view" in self.ui_actions:
                        self._visit_delay += delay
                self._previous_ui = before
            else:
                self._previous_ui = None
            if (not terminal and scene.screen=="hideout"
                    and not _in_forbidden_ui(previous.signals) and not _in_forbidden_ui(scene.signals)
                    and not self.rewards.keys()-{"delay","approach"}):
                self._score_hub_motion(previous,scene,zone,captured,allow_recovery=self._hub_allow_recovery)
                if ((self._hub_offset_hold is None or self._hub_offset_hold[3] == 0)
                        and self._hub_stalled >= 1. and self._hub_blocked_dir is not None
                        and previous.action.kind == "play"
                        and SteeringValue.move_vector(previous.action.keys) == self._hub_blocked_dir
                        and not self.rewards.get("approach")):
                    self.rewards["stall"] = min(self.rewards.get("stall", 0.), -.12)
            else:
                self._hub_delay=None
            if (not terminal and previous.screen == "hideout" and previous.action.kind == "wait"
                    and not self.book.supplied and previous.offered > 1
                    and not any(v > 0. for k, v in self.rewards.items() if k != "reward_net")):
                wait_delay = min(3., max(.25, captured - self.ack_time))
                self.rewards["delay"] = min(self.rewards.get("delay", 0.), -.15 * wait_delay)
            if len(choices) == 1 and not self.rewards and previous.action.kind == "wait":
                self.interrupt()
            else:
                if (not terminal and isinstance(frame, np.ndarray) and frame.ndim == 3
                        and self._reward_net_before is not None
                        and self._reward_net_before.shape == frame.shape):
                    zk = "atlas_tree" if previous.screen == "atlas_tree" else previous.screen
                    if self.reward_net is not None:
                        rn_score, rn_unc, rn_vec = self.reward_net.predict(
                            self._reward_net_before, frame, previous.action.point, previous.vector, zk
                        )
                        suppress_pos = (
                            (previous.screen == "hideout" and previous.action.kind == "wait" and not self.book.supplied)
                            or bool({"interface_waste", "repeat_view", "repeat_map", "forbidden_action",
                                     "setup_lost", "portal_waste", "early_exit_attempt", "early_exit"}.intersection(self.rewards))
                        )
                        self.rewards["reward_net"] = 0.0 if (suppress_pos and rn_score > 0.0) else round(0.35 * rn_score, 4)
                    else:
                        rn_score, rn_unc = 0.0, 1.0
                        rn_vec = build_vec_in(previous.vector, zk)
                    self._audit_counter += 1
                    stalled_sec = float(previous.stalled or 0.0)
                    if (self._audit_counter % 25 == 0
                            or (self.reward_net is not None and rn_unc >= 0.45)
                            or stalled_sec >= 10.0):
                        pt = getattr(previous.action, "point", None)
                        pt_list = [float(pt[0]), float(pt[1])] if isinstance(pt, (tuple, list)) and len(pt) >= 2 else None
                        enqueue_audit_sample(
                            self._audit_dir,
                            self._reward_net_before,
                            frame,
                            rn_vec,
                            rn_score,
                            rn_unc,
                            {
                                "zone": previous.zone,
                                "screen": previous.screen,
                                "action": self._name(previous.action),
                                "point": pt_list,
                                "coord_space": "960x576",
                                "stalled": stalled_sec,
                                "captured": float(previous.captured),
                            },
                        )
                        now_mono = time.monotonic()
                        if self.auto_upload_audits:
                            pending_count = sum(
                                1 for p in self._audit_dir.iterdir()
                                if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")
                            ) if self._audit_dir.is_dir() else 0
                            elapsed_audit = now_mono - self._audit_last_upload
                            busy = self._audit_upload_thread is not None and self._audit_upload_thread.is_alive()
                            if not busy and (pending_count >= 20 or (pending_count >= 1 and elapsed_audit >= 360.0)):
                                self._audit_last_upload = now_mono
                                import threading
                                t = threading.Thread(
                                    target=upload_pending_audits,
                                    args=(self._audit_dir,),
                                    kwargs={"min_batch": 1},
                                    daemon=True,
                                )
                                self._audit_upload_thread = t
                                t.start()
                self._reward_net_before = None
                bootstrap_blocked = terminal or bool(
                    {"interface_waste", "repeat_view", "repeat_map", "forbidden_action",
                     "setup_lost", "early_exit_attempt", "early_exit"}.intersection(self.rewards)
                    or self.rewards.get("portal_waste", 0.) <= -2.0
                )
                total_reward = sum(self.rewards.values())
                if bootstrap_blocked and not terminal and total_reward < 0.:
                    q_cur = float(self.policy.values(previous.state, [previous.vector])[0])
                    total_reward = max(-16., min(total_reward, q_cur + total_reward))
                self.policy.update(previous.state, previous.vector, total_reward,
                                   None if bootstrap_blocked else state, None if bootstrap_blocked else vectors,
                                   bootstrap_blocked=bool(bootstrap_blocked and not terminal))
                self.resolved = None if bootstrap_blocked else (previous, *self.policy.replay[-1][:2])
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
                if self.policy.updates % 96 == 0 or terminal or recovered:
                    self.policy.save()
                    if self.book.play_seconds:
                        self.book.save()
        if scene.screen != "atlas":
            self._uninserted_setup_bonus = 0.
        if scene.screen != "stash" or zone != self.book.private_hub:
            self._stash_checked_tabs.clear()
        self.pending = None
        self.rewards.clear()
        adjustment = ()
        portal_mask = np.array(
            [c.kind == "click" and c.label in ("button", "ring") for c in choices],
            bool,
        )
        field_ui_mask = np.array(
            [c.kind == "click" and (c.label in ("button", "ring")
             or (c.label == "loot" and not scene.bars and not self._boss_engaged))
             for c in choices],
            bool,
        )
        ui_adj = ()
        if (scene.screen in self.interface.screens and (
                scene.screen != "hideout"
                or not {"stale_portal", "workbench_modal", "pause_dismiss", "unknown_panel", "chat_open", "bag_unmarked",
                        "supply_seek_vendor", "supply_empty_tier", "supply_empty_t1",
                        "atlas_checked"}.isdisjoint(scene.signals))) or (
                scene.screen == "field" and (
                    field_ui_mask.any()
                    or (("map_cleared" in scene.signals or "map_overtime" in scene.signals)
                        and not scene.bars and "boss_visible" not in scene.signals))):
            ids = ((self._name(c), c.duration) if scene.screen == "field" else self._name(c) for c in choices)
            ui_adj = self.interface.estimate(scene.screen,scene.signals,(t.name for t in scene.targets),ids,life=scene.life)
        uncleared_field = (
            scene.screen == "field"
            and "map_cleared" not in scene.signals
            and "map_overtime" not in scene.signals
        )
        if scene.screen == "field" and scene.bars and self.combat.samples:
            names = [self._name(c) for c in choices]
            aligned = [aim_relation(c, scene.bars) for c in choices]
            combat_vals = self.combat.values(names, aligned=aligned, life=scene.life)
            if ui_adj and portal_mask.any() and ui_adj[1] > 0.:
                merged = combat_vals.copy()
                merged[portal_mask] = np.clip(ui_adj[0][portal_mask] * (2. * ui_adj[1]), -1., 1.)
                adjustment = (merged,)
            else:
                adjustment = (combat_vals,)
        else:
            nav_adj = ()
            if self.steering.samples and scene.screen in ("field", "hideout", "town") and not scene.bars:
                steer = scene.waypoint if getattr(scene, "waypoint", None) is not None else scene.offset
                cur_stalled = float(scene.stalled if scene.screen == "field" else self._hub_stalled)
                blocked_dir = (self._field_blocked_dir if scene.screen == "field" else self._hub_blocked_dir) if cur_stalled > 0. else None
                nav_adj = self.steering.values(
                    choices, steer, blocked=blocked_dir, stalled=cur_stalled > 0.,
                    combat=bool(scene.bars), screen=scene.screen,
                )
            move_mask = np.array([c.kind == "play" and SteeringValue.move_vector(c.keys) is not None for c in choices], bool)
            if ui_adj and uncleared_field:
                portal_vals = np.where(field_ui_mask, ui_adj[0], 0.).astype(np.float32)
                ui_adj = (portal_vals, ui_adj[1]) if portal_vals.any() else ()
            if ui_adj and nav_adj:
                top_w = float(max(ui_adj[1], nav_adj[1]))
                if top_w > 0.:
                    merged = np.where(
                        move_mask,
                        nav_adj[0] * (nav_adj[1] / top_w),
                        ui_adj[0] * (ui_adj[1] / top_w),
                    ).astype(np.float32)
                    adjustment = (merged, top_w)
                else:
                    adjustment = (ui_adj[0].astype(np.float32), 0.)
            elif nav_adj:
                adjustment = nav_adj
            elif ui_adj:
                if move_mask.any() and ui_adj[1] > 0.:
                    q_vals = self.policy.values(state, vectors)
                    q_moves = q_vals[move_mask] - float(q_vals[move_mask].max())
                    merged = ui_adj[0].copy()
                    merged[move_mask] = np.clip(q_moves, -1., 0.)
                    adjustment = (merged, ui_adj[1])
                else:
                    adjustment = ui_adj
        profile = scene.screen=="field" and isinstance(controls,dict)
        index = self.policy.choose(state, vectors, *adjustment)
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
        elif ("boss_visible" in signals and scene.boss_point is None and not scene.bars
                and action.point and skill in ("weapon_q","Snipe","Ice_Shot","Freezing_Mark")):
            signals += ("confirmed_target",)
        if scene.bars and action.point and scene.cursor and not scene.focus:
            near=[bar for bar in scene.bars if abs(scene.cursor[0]-bar[0])<14 and 8<=scene.cursor[1]-bar[1]<=42]
            if len(near)==1 and aim_relation(action,near):
                signals+=("aimed_header",)
        if scene.focus and aim_relation(action,(scene.focus,)):
            signals+=("aimed_header",)
        if scene.focus and not aim_relation(action,(scene.focus,)):
            signals = tuple(s for s in signals if s not in ("frozen_focus","rare_focus"))
        self._proposal_ring_min_d = cur_ring_min_d
        if not self.book.supplied and scene.screen == "atlas" and zone and zone == self.book.private_hub and not deaths:
            self._device_checked_unsupplied = zone
        offer_stalled = float(scene.stalled if scene.screen == "field" else (self._hub_stalled if scene.screen == "hideout" else 0.))
        offer_blocked = (
            (self._field_blocked_dir if scene.screen == "field" else self._hub_blocked_dir if scene.screen == "hideout" else None)
            if offer_stalled > 0. else None
        )
        self._reward_net_before = frame.copy() if (isinstance(frame, np.ndarray) and frame.ndim == 3) else None
        self.proposal = Offer(captured, state, choices[index], vectors[index],
                              self.policy.chosen_probability, len(choices),
                              scene.screen, zone, tuple(t.name for t in scene.targets), tuple(signals),
                              scene.mana, scene.life, scene.bars, self.xp,scene.remaining,
                              float(adjustment[0][index]) if len(adjustment)==1 else None,
                              float(adjustment[1]) if len(adjustment)==2 else 0.,scene.goal_id,skill,boss_point,
                              scene.offset, offer_stalled, offer_blocked)
        return self.proposal

    def ack(self, proposal, approved, at, *, reason="", stages_ms=None):
        if proposal is not self.proposal or proposal is None:
            return
        self.proposal = None
        ring_min_d = self._proposal_ring_min_d
        self._proposal_ring_min_d = None
        age = at - proposal.captured
        timings = stages_ms or {}
        dispatch = timings.get("input", -1)
        transfer = (proposal.screen in ("stash", "atlas") and proposal.action.kind == "transfer"
                    and proposal.action.label == "stone")
        transferred_activate = (
            proposal.screen == "atlas" and proposal.zone and proposal.zone == self.book.private_hub
            and proposal.action.kind == "click" and proposal.action.label == "activate"
            and "activate" in proposal.targets
            and {"selected", "occupied"}.issubset(proposal.signals)
            and "tier_incompatible" not in proposal.signals
            and self.book.supplied
            and (self._device_receipt == proposal.zone
                 or (self.insertion is not None and self.insertion[0] == proposal.zone)))
        activation = (proposal.screen == "atlas" and proposal.zone and proposal.zone == self.book.private_hub
                      and proposal.action.kind == "click" and proposal.action.label == "activate"
                      and "activate" in proposal.targets
                      and ({"selected","occupied","inserted"}.issubset(proposal.signals)
                           or transferred_activate))
        self._log(proposal, "decision", approved, {}, reason="" if approved else reason,
                  capture_to_ack_ms=round((at-proposal.captured)*1000),stages_ms=stages_ms or {})
        if not approved:
            self.rejected += 1
            return
        self._prev_ring_min_d = ring_min_d
        if ring_min_d is not None:
            self._best_ring_min_d = ring_min_d if self._best_ring_min_d is None else min(self._best_ring_min_d, ring_min_d)
        self.approved += 1
        self.resolved = None
        self.ack_time = at
        self._start_landmark = self.landmark_key
        self._ready_since = None
        if (proposal.screen=="atlas" and proposal.zone and proposal.zone==self.book.private_hub
                and self.book.supplied and self.book.stages.isdisjoint(("inserted","activated"))
                and not self._device_receipt
                and ("slot_empty" not in proposal.signals or "selected" in proposal.signals)
                and {"occupied","travel_only","tier_incompatible","bag_tier_mismatch"}.isdisjoint(proposal.signals)):
            self._ready_since = (self.selection[1]
                                 if self.selection and self.selection[0] == proposal.zone
                                 else (self._atlas_since if self._atlas_since is not None else proposal.captured))
        self.pending = proposal
        if proposal.action.label == "open_atlas_tree":
            self.atlas_progress.requested = self.atlas_progress.checked = True
        elif proposal.action.label == "close_atlas_tree":
            self.atlas_progress.requested = False
        if proposal.screen=="stash" and proposal.action.label=="tab":
            self.supply.tier_tab_opened(proposal.zone,at,proposal.action.point)
        if proposal.screen=="vendor_dialog" and proposal.action.label=="supply_shop":
            self.supply.shop_opened(proposal.zone,at)
        if proposal.screen=="field" and proposal.action.label=="button":
            self.portal_attempts+=1
        self.moved = False
        self.start_position = self.exploration.position
        self.ranger.accepted(proposal.skill_name,at,proposal.action.point)
        if proposal.skill_name=="Escape_Shot":
            self.shot=self.shot_result=self._shot_bar=self._shot_before=None
            self.target_trace=self.observed_hit=self.edge_shot=None
            self.last_attack=-10.
        elif proposal.skill_name not in PREPARATIONS and any(
                k == "mouse_right" or k.startswith("skill_") for k in proposal.action.keys):
            self.attack_confirmed(at)
        if proposal.screen == "atlas" and proposal.action.label == "activate":
            self._activation_inserted = proposal.zone if (activation and transferred_activate) else None
        if not (proposal.screen == "atlas" and proposal.action.label == "activate" and not activation):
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
        if offer.stalled > 0. and offer.blocked_dir is not None:
            record["stalled"] = round(float(offer.stalled), 2)
            record["blocked_dir"] = [round(float(offer.blocked_dir[0]), 4), round(float(offer.blocked_dir[1]), 4)]
        if ack and rewards:
            self.book.note_result(offer.zone,rewards)
            if offer.screen=="field" and offer.zone==self.zone and not self.dead and "life" in rewards:
                change=rewards["life"]
                self._life_lost=max(0.,min(1.,self._life_lost-(change/2 if change<0 else change)))
        self.combat.observe(record)
        self.interface.observe(record)
        self.steering.observe(record)
        self.journal.append(record)
        while self.recent_combat and self.recent_combat[0]["t"] < record["t"]-15.:
            self.recent_combat.popleft()
        review_due = (ack and offer.zone and (rewards.get("death",0)<0 or
                      (event=="decision" and offer.screen=="death" and self.deaths>self._reviewed_deaths)))
        if (offer.screen == "field" and event=="decision") or review_due:
            self.recent_combat.append(record)
        if review_due:
            self._reviewed_deaths=self.deaths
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
                    map_play_seconds=self.book.play_seconds.get(self.book.unfinished,0.),
                    map_mean_seconds=self.book.mean_duration(),
                    device_tier=self.book.desired_tier,death_review=self.death_summary,
                    atlas_quest=self.atlas_progress.quest,atlas_points=self.atlas_progress.points,
                    atlas_allocated=self.atlas_progress.allocated,
                    log_lock_events=self.journal.lock_events,
                    combat_samples=self.combat.samples,
                    landmark_offset=self.landmark.previous, closest=self.landmark.best,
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
