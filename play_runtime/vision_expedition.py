import json
import math
import os
from pathlib import Path

import cv2
import numpy as np


DEATH_PENALTY = -12.


class Landmark:
    def __init__(self):
        self.previous = None
        self.remaining = None
        self.best = None
        self._anchored = False

    def observe(self, offset, remaining=None):
        old, self.previous = self.previous, offset
        before,self.remaining=self.remaining,remaining
        if offset is None:
            return 0.
        distance = math.hypot(*offset) if remaining is None else remaining
        if (old is None or math.dist(old,offset)>65 or (before is None)!=(remaining is None)
                or (remaining is not None and abs(remaining-before)>85)):
            if not self._anchored:
                self._anchored = True
                if self.best is not None and distance - self.best >= 65.:
                    self.best = distance
                else:
                    self.best = min(distance, self.best if self.best is not None else distance)
            else:
                self.best = min(distance, self.best if self.best is not None else distance)
            return 0.
        self._anchored = True
        if remaining is not None and (math.dist(old,offset)<3 or remaining>=before):
            return 0.
        progress = self.best - distance
        if progress < 4.:
            return 0.
        self.best = distance
        return min(.3, progress / 120.)


class Exploration:
    def __init__(self):
        self.previous = None
        self.position = 0j
        self.anchors = [(0j, None)]
        self.stalled = 0.
        self.travel = 0.
        self.since_frontier = 0.
        self.shift = 0j
        self.motion = ()
        self.verified = 0

    def interrupt(self):
        self.previous = None
        self.motion = ()
        self.shift = 0j
        self.verified = 0
        self.travel = self.since_frontier = self.stalled = 0.

    def observe(self, frame, dt, *, danger=False):
        self.motion = ()
        self.shift = 0j
        gray = cv2.resize(cv2.cvtColor(frame[64:464, 96:864], cv2.COLOR_BGR2GRAY),
                          (384, 200), interpolation=cv2.INTER_AREA)
        prev, self.previous = self.previous, gray
        if prev is None or not 0. < dt <= .75:
            self.verified = 0
            return 0.
        pts = cv2.goodFeaturesToTrack(prev, 144, .015, 10)
        if pts is None or len(pts) < 18:
            self.verified = 0
            return 0.
        end, status, err = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, winSize=(17, 17), maxLevel=3)
        ok = (status.ravel() == 1) & (err.ravel() < 18.)
        a, b = pts[ok, 0], end[ok, 0]
        shifts = b - a
        if len(a) < 16:
            self.verified = 0
            return 0.
        median = np.median(shifts, axis=0)
        error = np.linalg.norm(shifts - median, axis=1)
        inliers = error < max(1.75, .16 * np.linalg.norm(median))
        if (inliers.sum() < max(15, .52 * len(pts))
                or np.any(np.ptp(a[inliers], axis=0) < (185, 90)) or np.linalg.norm(median) > 65):
            self.verified = 0
            return 0.
        residual = b[(error > 3.5) & (error < 50)]
        self.motion = tuple((int(96 + x * 2), int(64 + y * 2)) for x, y in residual)
        self.shift = -complex(*np.median(shifts[inliers], axis=0)) * 2
        self.verified += 1
        self.since_frontier += dt
        if abs(self.shift) < 2:
            self.stalled += dt
            if self.since_frontier >= 4.5 and not danger:
                self.travel = 0.
                self.since_frontier = 0.
                return -.14
            return -.04 * dt if self.stalled > 2. and not danger else 0.
        self.position += self.shift
        self.travel += abs(self.shift)
        self.stalled = 0.
        if self.verified < 2:
            return 0.
        if all(abs(pos - self.position) >= 96 for pos, _ in self.anchors):
            sig = cv2.resize(gray, (24, 12), interpolation=cv2.INTER_AREA).astype(np.float32)
            sig -= sig.mean()
            sig /= max(1., np.linalg.norm(sig))
            if all(fp is None or np.sum(fp * sig) < .91 for _, fp in self.anchors):
                self.anchors.append((self.position, sig))
                self.travel = self.since_frontier = 0.
                return .09 if not danger else 0.
        if (self.travel > 400 and self.since_frontier > 3. or self.since_frontier >= 4.5) and not danger:
            self.travel = 0.
            self.since_frontier = 0.
            return -.14
        return 0.


class Vitality:
    def __init__(self):
        self.previous = None
        self.debt = 0.

    def observe(self, life):
        if life is None or not math.isfinite(life) or not 0. < life <= 1.:
            self.previous = None
            self.debt = 0.
            return 0.
        if self.previous is not None and abs(life - self.previous) < .035:
            return 0.
        before, self.previous = self.previous, life
        if before is None:
            return 0.
        delta = life - before
        if delta < 0:
            self.debt -= delta
            return 2. * delta
        refund = min(self.debt, delta)
        self.debt -= refund
        return refund


class Expedition:
    hub_events = ("atlas", "selected", "inserted", "activated")
    points = {"atlas": .9, "selected": .65, "inserted": 1.25, "activated": 2.}

    def __init__(self, root, *, inspection=False):
        self.path = Path(root) / "expedition_v1.json"
        data = json.loads(self.path.read_text(encoding="utf8")) if self.path.is_file() else {}
        self._inspection = data if inspection else None
        self.zone = data.get("zone", "")
        self.kind = data.get("kind", "")
        self.seen = set(data.get("seen", ()))
        self.cleared = set(data.get("cleared", ()))
        self.returned = set(data.get("returned", ()))
        self.stages = set(data.get("stages", ()))
        self.paid_stages = set(data.get("paid_stages", self.stages)).intersection((*self.hub_events, "supplied", "repeat_map"))
        self.supplied = data.get("supplied",False)
        self.atlas_reset_for_supply = bool(data.get("atlas_reset_for_supply", False))
        self.need_supply = bool(data.get("need_supply", False))
        if self.supplied:
            self.paid_stages.add("supplied")
        self.portals = set(data.get("portals", ()))
        self.mapped = set(data.get("mapped", ()))
        self.unfinished = data.get("unfinished", self.zone if self.zone in self.seen - self.cleared else "")
        raw_seconds = data.get("play_seconds", {})
        self.play_seconds = {
            k: min(1500. if k == self.unfinished else 900., float(v))
            for k, v in (raw_seconds.items() if isinstance(raw_seconds, dict) else ())
            if isinstance(v, (int, float)) and v >= 0.
        }
        self.overtime_zones = set(data.get("overtime_zones", ()))
        self.baseline_runs = set(data.get("baseline_runs", ()))
        self.explored_maps = set(data.get("explored_maps", ()))
        self.combat_maps = set(data.get("combat_maps", ()))
        self.overtime_return = data.get("overtime_return", "")
        self.early_exited = data.get("early_exited", "")
        self.cycles = data.get("cycles", 0)
        self.hub_outcomes = data.get("hub_outcomes", {})
        self.last_clear = data.get("last_clear", "")
        self.private_hub = data.get("private_hub", "")
        self.closest = data.get("closest", {})
        tier = data.get("desired_tier",1)
        self.desired_tier = tier if type(tier) is int and 1 <= tier <= 16 else 1
        shortage_from = data.get("shortage_from")
        self.shortage_from = shortage_from if (type(shortage_from) is int and 1 <= shortage_from < self.desired_tier) else None
        slot_tier = data.get("slot_tier")
        self.slot_tier = slot_tier if type(slot_tier) is int and slot_tier == self.desired_tier else None
        if slot_tier is not None and self.slot_tier is None:
            self.stages.difference_update(("inserted","activated"))
        self._empty_slot_frames = 0
        self.active_tier = data.get("active_tier")
        self.run_deaths = data.get("run_deaths",0)
        self.streak = 0
        if (not inspection and self.supplied and (not self.unfinished or self._replacement())
                and not self.atlas_reset_for_supply
                and self.stages.isdisjoint(("inserted", "activated"))):
            self.stages.difference_update(("atlas", "selected"))
            self.paid_stages.difference_update(("atlas", "selected"))
            self.atlas_reset_for_supply = True
            try:
                self.save()
            except OSError:
                pass

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        data = dict(zone=self.zone, kind=self.kind, seen=sorted(self.seen), cleared=sorted(self.cleared),
                    returned=sorted(self.returned), stages=sorted(self.stages), supplied=self.supplied,
                    portals=sorted(self.portals), mapped=sorted(self.mapped), cycles=self.cycles, last_clear=self.last_clear,
                    private_hub=self.private_hub, closest=self.closest, unfinished=self.unfinished,
                    hub_outcomes=self.hub_outcomes,
                    desired_tier=self.desired_tier,slot_tier=self.slot_tier,paid_stages=sorted(self.paid_stages),
                    play_seconds=self.play_seconds,baseline_runs=sorted(self.baseline_runs),
                    overtime_return=self.overtime_return,early_exited=self.early_exited,
                    overtime_zones=sorted(self.overtime_zones),
                    explored_maps=sorted(self.explored_maps),
                    combat_maps=sorted(self.combat_maps),
                    active_tier=self.active_tier,run_deaths=self.run_deaths,
                    shortage_from=self.shortage_from,
                    atlas_reset_for_supply=self.atlas_reset_for_supply,
                    need_supply=self.need_supply)
        if self._inspection is not None:
            if json.loads(self.path.read_text(encoding="utf8"))!=self._inspection:
                raise OSError("stale inventory observation")
            data=dict(self._inspection,supplied=self.supplied,need_supply=self.need_supply)
        tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        os.replace(tmp, self.path)

    def correct_empty_bag(self,zone):
        if (not self.supplied or not zone or self.zone!=zone or self.slot_tier or self.active_tier
                or not self.stages.isdisjoint(("inserted","activated")) or not self._matches_hub(self.kind,zone)):
            return False
        prior=self.need_supply
        self.supplied=False
        self.need_supply=True
        try:
            self.save()
        except OSError:
            self.supplied=True
            self.need_supply=prior
            return False
        return True

    def note_result(self, zone, scores):
        if zone in self.play_seconds:
            if scores.get("explore",0)>0:
                self.explored_maps.add(zone)
            if scores.get("damage",0)>0 or scores.get("xp_progress",0)>0:
                self.combat_maps.add(zone)

    def mean_duration(self):
        samples = {k: min(900., float(v)) for k, v in self.play_seconds.items()
                   if k in self.seen and k != self.unfinished and v > 0}
        complete = [v for k,v in samples.items() if k in self.cleared]
        baseline = [v for k,v in samples.items() if k in self.baseline_runs and v>=60.]
        values = complete or (baseline if len(baseline)>=2 else [])
        return sum(values)/len(values) if values else None

    def mark_overtime(self, zone):
        if zone and zone == self.unfinished and zone not in self.cleared and zone not in self.overtime_zones:
            self.overtime_zones.add(zone)
            try:
                self.save()
            except OSError:
                pass

    def is_overtime(self, zone=None):
        zone = self.zone if zone is None else zone
        if not zone or zone != self.unfinished or zone in self.cleared:
            return False
        if zone in self.overtime_zones:
            return True
        dur = self.play_seconds.get(zone, 0.)
        if dur >= 1200.:
            return True
        mean = self.mean_duration()
        return mean is not None and dur > min(1200., mean + 300.)

    def record_time(self, zone, elapsed):
        if (not zone or zone!=self.unfinished or zone in self.cleared or zone not in self.play_seconds
                or not 0<elapsed<=2.8):
            return 0.
        previous = self.play_seconds[zone]
        new_dur = min(1500., previous + elapsed)
        self.play_seconds[zone] = new_dur
        if zone in self.overtime_zones:
            return -.02 * elapsed
        mean = self.mean_duration()
        limit = 1200. if mean is None else min(1200., mean + 300.)
        return -.02 * min(elapsed, max(0., new_dur - limit))

    def _replacement(self):
        zone = self.unfinished
        return bool(zone and (zone == self.overtime_return or
                    (self.run_deaths > 0 and zone in self.seen and self.play_seconds.get(zone,0.) > 0.)))

    def mark_depleted(self):
        if not self.supplied:
            return False
        self.supplied = False
        try:
            self.save()
        except OSError:
            self.supplied = True
            return False
        return True

    @staticmethod
    def is_endgame_town(zone):
        return isinstance(zone, str) and zone.startswith("G_Endgame_Town")

    @staticmethod
    def _is_endgame_town(zone):
        return Expedition.is_endgame_town(zone)

    def _matches_hub(self, kind, zone):
        if kind in ("hideout", "hub", "town_move"):
            return bool(zone) and (zone == self.private_hub or self.is_endgame_town(zone))
        return kind == "town" and self.is_endgame_town(zone)

    def observe(self, zone, kind, atlas, deaths, signals):
        reward = {}
        if deaths:
            reward["death"] = DEATH_PENALTY * deaths
        if not zone or kind == "unknown":
            if (deaths and self.zone==self.unfinished and self.zone in self.seen
                    and (not zone or zone==self.zone) and self.zone in self.play_seconds):
                self.run_deaths += deaths
                self.save()
            self.streak = 0
            self._empty_slot_frames = 0
            return reward
        changed = self.zone != zone
        stage_changed = False
        prior_tier = self.desired_tier
        is_hub_kind = kind in ("hideout", "hub", "town_move") or (kind == "town" and self.is_endgame_town(zone))
        prev_is_hub_kind = self.kind in ("hideout", "hub", "town_move") or (
            self.kind == "town" and self.is_endgame_town(self.zone)
        )
        prev_is_hub = self._matches_hub(self.kind, self.zone)
        hub = not atlas and self._matches_hub(kind, zone) and "unverified_hub" not in signals
        if hub and changed and self.zone in self.explored_maps and self.zone in self.combat_maps:
            self.baseline_runs.add(self.zone)
        empty = hub and "slot_empty" in signals and "occupied" not in signals and not deaths
        if changed or not empty:
            self._empty_slot_frames = 0
        if empty:
            self._empty_slot_frames = min(2, self._empty_slot_frames + 1)
        if deaths or changed or not atlas:
            self.streak = 0
        elif "not_sampled" not in signals:
            self.streak = self.streak + 1 if "complete" in signals else 0
        if atlas:
            if (changed and zone in self.seen and prev_is_hub
                    and zone==self.unfinished and zone in (self.overtime_return, self.early_exited)
                    and "activated" not in self.stages
                    and not deaths and "portal_entry" in signals):
                reward["repeat_map"] = -.3 if "repeat_map" not in self.paid_stages else -1.5
                self.paid_stages.add("repeat_map")
            if changed and zone not in self.seen:
                arrival = (prev_is_hub and bool(self.zone)
                           and not deaths and "portal_entry" in signals)
                if arrival:
                    self.play_seconds.setdefault(zone,0.)
                replacement = self._replacement()
                confirmed = "activated" in self.stages
                if (arrival and not confirmed and "activation_entry" in signals
                        and "inserted" in self.stages and self.slot_tier==self.desired_tier):
                    confirmed = True
                    if ("activated" not in self.paid_stages
                            and (not self.unfinished or replacement)):
                        reward["activated"] = self.points["activated"]
                valid_entry = arrival and confirmed and self.slot_tier==self.desired_tier
                pure_cycle_entry = bool(arrival and "pure_telemetry" in signals)
                self.active_tier = self.desired_tier if valid_entry else None
                self.run_deaths = 0
                self.slot_tier = None
                if prev_is_hub_kind and not deaths and not self.unfinished:
                    reward["entered"] = 2.
                    if (valid_entry or pure_cycle_entry) and self.last_clear in self.cleared and self.last_clear in self.returned:
                        self.cycles += 1
                        self.last_clear = ""
                        reward["cycle"] = 3.
                elif valid_entry and replacement:
                    reward["entered"] = 2.
                self.overtime_return = ""
                self.early_exited = ""
                self.seen.add(zone)
                self.stages.clear()
                self.paid_stages.clear()
                self.atlas_reset_for_supply = False
            if not deaths and not changed and "map_revealed" in signals and zone not in self.mapped:
                self.mapped.add(zone)
                reward["map_revealed"] = .25
            self.run_deaths += deaths
            if zone not in self.cleared:
                self.unfinished = zone
            if self.streak >= 2 and zone not in self.cleared:
                self.cleared.add(zone)
                self.supplied = False
                self.atlas_reset_for_supply = False
                self.unfinished = ""
                self.stages.clear()
                self.paid_stages.clear()
                self.overtime_return = ""
                self.early_exited = ""
                self.last_clear = zone
                reward["clear"] = 5.
        elif is_hub_kind and "unverified_hub" not in signals:
            if hub and changed and deaths and self.zone==self.unfinished and self.zone in self.seen:
                self.run_deaths += deaths
            if (zone == self.private_hub or self.is_endgame_town(zone)) and changed and self.active_tier == self.desired_tier:
                if self.zone == self.unfinished and (deaths or self.run_deaths):
                    floor_tier = self.shortage_from if self.shortage_from is not None else 1
                    self.desired_tier = max(1, min(self.desired_tier - 1, floor_tier) if self.shortage_from is not None else self.desired_tier - 1)
                    if self.shortage_from is not None and self.desired_tier <= self.shortage_from:
                        self.shortage_from = None
                    self.active_tier = None
                    self.supplied = False
                    self.atlas_reset_for_supply = False
            invalid_slot = hub and (self._empty_slot_frames == 2
                                    or ("occupied" in signals and "tier_incompatible" in signals))
            if invalid_slot and "activated" not in self.stages:
                stage_changed = self.slot_tier is not None or "inserted" in self.stages
                self.slot_tier = None
                self.stages.discard("inserted")
            if changed and not deaths:
                if (self.last_clear and self.last_clear not in self.returned and self.zone == self.last_clear
                        and "voluntary_return" in signals):
                    self.returned.add(self.last_clear)
                    if (zone == self.private_hub or self.is_endgame_town(zone)) and self.active_tier == self.desired_tier:
                        if self.run_deaths == 0:
                            if self.shortage_from is not None:
                                self.desired_tier = self.shortage_from
                                self.shortage_from = None
                            else:
                                self.desired_tier = min(16,self.desired_tier+1)
                        elif self.shortage_from is not None:
                            self.desired_tier = self.shortage_from
                            self.shortage_from = None
                        self.active_tier = None
                    reward["return"] = 2.
                elif self.zone and not self.seen and "hideout" not in self.stages:
                    reward["hideout"] = 1.5
                    self.stages.add("hideout")
                elif self.zone and self.zone == self.unfinished and "voluntary_return" in signals:
                    if hub and self.is_overtime(self.zone):
                        if self.overtime_return != self.zone:
                            self.overtime_return = self.zone
                            reward["overtime_return"] = .3
                    else:
                        reward["early_exit"] = -2.75
                        self.early_exited = self.zone
            replacement=self._replacement()
            verified_slot=(not replacement or ("occupied" in signals and not deaths))
            if hub and verified_slot and not invalid_slot and "inserted" in signals and (
                    f"slot_tier_{self.desired_tier}" in signals or
                    (self.desired_tier == 1 and "slot_tier_one" in signals)):
                stage_changed = self.slot_tier != self.desired_tier
                self.slot_tier = self.desired_tier
            if ((zone == self.private_hub or self.is_endgame_town(zone)) and not self.supplied and not self.slot_tier
                    and self.stages.isdisjoint(("inserted","activated"))):
                switched = False
                for tier in range(self.desired_tier-1,0,-1):
                    if f"supply_lower_tier_{tier}" in signals:
                        self.desired_tier = tier
                        if self.shortage_from is not None and tier <= self.shortage_from:
                            self.shortage_from = None
                        stage_changed = True
                        switched = True
                        break
                if not switched:
                    for tier in range(1, 17):
                        if tier != self.desired_tier and f"supply_available_tier_{tier}" in signals:
                            if tier < self.desired_tier:
                                if self.shortage_from is not None and tier <= self.shortage_from:
                                    self.shortage_from = None
                            elif self.shortage_from is None:
                                self.shortage_from = self.desired_tier
                            self.desired_tier = tier
                            stage_changed = True
                            break
            if ((zone == self.private_hub or self.is_endgame_town(zone)) and not self.supplied and "supplied" in signals
                    and (not deaths or "purchase_verified" in signals)):
                if not deaths and (not self.unfinished or (replacement and hub)) and "supplied" not in self.paid_stages:
                    reward["supplied"]=1.
                    self.paid_stages.add("supplied")
                self.supplied=True
                if ((not self.unfinished or replacement) and not self.atlas_reset_for_supply
                        and self.stages.isdisjoint(("inserted", "activated"))):
                    self.stages.difference_update(("atlas", "selected"))
                    self.paid_stages.difference_update(("atlas", "selected"))
                    self.atlas_reset_for_supply = True
                stage_changed = True
            for index, name in enumerate(self.hub_events):
                reopened=replacement and name in ("inserted","activated")
                if reopened and (not hub or deaths or self.slot_tier!=self.desired_tier
                                 or (name=="inserted" and not verified_slot)):
                    continue
                if (replacement and hub and not deaths and name in ("atlas","selected")
                        and ((self.supplied and self.atlas_reset_for_supply and name not in self.paid_stages)
                             or (self._empty_slot_frames==2 and name+"_setup" in signals))):
                    reopened=True
                if (name in signals and (name not in self.stages or (reopened and name not in self.paid_stages))
                        and not (invalid_slot and name in ("inserted","activated"))
                        and (not index or self.hub_events[index - 1] in self.stages or (reopened and name == "inserted"))):
                    self.stages.add(name)
                    stage_changed = True
                    if (not self.unfinished or reopened) and name not in self.paid_stages:
                        reward[name] = self.points[name]
                        self.paid_stages.add(name)
        elif (kind == "town" and changed and self.kind == "combat" and not self.seen
              and not deaths and "town" not in self.stages):
            reward["town"] = 1.
            self.stages.add("town")
        if (kind in ("combat", "field") and not atlas and changed and not deaths
                and self.kind in ("town", "hideout")):
            reward["wrong_destination"] = -1.25
        if kind == "town" and "waypoint" in signals and "waypoint" not in self.stages:
            reward["waypoint"] = .6
            self.stages.add("waypoint")
        if ("new_portal" in signals and kind in ("field", "combat") and not deaths
                and zone not in self.portals):
            if not atlas or zone in self.cleared or self.is_overtime(zone):
                reward["portal_visible"] = .35
                self.portals.add(zone)
        self.zone, self.kind = zone, kind
        if self.desired_tier != prior_tier:
            self.slot_tier = None
            self.stages.difference_update(("inserted","activated"))
            stage_changed = True
        if changed or reward or stage_changed:
            self.save()
        return reward
