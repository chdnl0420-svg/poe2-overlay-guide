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
        if abs(self.shift) < 2:
            self.stalled += dt
            return -.04 * dt if self.stalled > 2. and not danger else 0.
        self.position += self.shift
        self.travel += abs(self.shift)
        self.since_frontier += dt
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
        if self.travel > 400 and self.since_frontier > 3. and not danger:
            self.travel = 0.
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

    def __init__(self, root):
        self.path = Path(root) / "expedition_v1.json"
        data = json.loads(self.path.read_text(encoding="utf8")) if self.path.is_file() else {}
        self.zone = data.get("zone", "")
        self.kind = data.get("kind", "")
        self.seen = set(data.get("seen", ()))
        self.cleared = set(data.get("cleared", ()))
        self.returned = set(data.get("returned", ()))
        self.stages = set(data.get("stages", ()))
        self.paid_stages = set(data.get("paid_stages", self.stages)).intersection((*self.hub_events, "supplied"))
        self.supplied = data.get("supplied",False)
        if self.supplied:
            self.paid_stages.add("supplied")
        self.portals = set(data.get("portals", ()))
        self.cycles = data.get("cycles", 0)
        self.last_clear = data.get("last_clear", "")
        self.private_hub = data.get("private_hub", "")
        self.closest = data.get("closest", {})
        self.unfinished = data.get("unfinished", self.zone if self.zone in self.seen - self.cleared else "")
        tier = data.get("desired_tier",1)
        self.desired_tier = tier if type(tier) is int and 1 <= tier <= 16 else 1
        slot_tier = data.get("slot_tier")
        self.slot_tier = slot_tier if type(slot_tier) is int and slot_tier == self.desired_tier else None
        if slot_tier is not None and self.slot_tier is None:
            self.stages.difference_update(("inserted","activated"))
        self._empty_slot_frames = 0
        self.active_tier = data.get("active_tier")
        self.run_deaths = data.get("run_deaths",0)
        self.streak = 0

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        data = dict(zone=self.zone, kind=self.kind, seen=sorted(self.seen), cleared=sorted(self.cleared),
                    returned=sorted(self.returned), stages=sorted(self.stages), supplied=self.supplied,
                    portals=sorted(self.portals), cycles=self.cycles, last_clear=self.last_clear,
                    private_hub=self.private_hub, closest=self.closest, unfinished=self.unfinished,
                    desired_tier=self.desired_tier,slot_tier=self.slot_tier,paid_stages=sorted(self.paid_stages),
                    active_tier=self.active_tier,run_deaths=self.run_deaths)
        tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        os.replace(tmp, self.path)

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

    def observe(self, zone, kind, atlas, deaths, signals):
        reward = {}
        if deaths:
            reward["death"] = DEATH_PENALTY * deaths
        if not zone or kind == "unknown":
            self.streak = 0
            self._empty_slot_frames = 0
            return reward
        changed = self.zone != zone
        stage_changed = False
        prior_tier = self.desired_tier
        hub = not atlas and kind == "hideout" and zone == self.private_hub and "unverified_hub" not in signals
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
            if changed and zone not in self.seen:
                valid_entry = (self.kind=="hideout" and self.zone==self.private_hub and not deaths and "activated" in self.stages
                               and "portal_entry" in signals and self.slot_tier==self.desired_tier)
                self.active_tier = self.desired_tier if valid_entry else None
                self.run_deaths = 0
                self.slot_tier = None
                if self.kind == "hideout" and not deaths and not self.unfinished:
                    reward["entered"] = 2.
                    if valid_entry and self.last_clear in self.cleared and self.last_clear in self.returned:
                        self.cycles += 1
                        self.last_clear = ""
                        reward["cycle"] = 3.
                self.seen.add(zone)
                self.stages.clear()
                self.paid_stages.clear()
            self.run_deaths += deaths
            if zone not in self.cleared:
                self.unfinished = zone
            if self.streak >= 2 and zone not in self.cleared:
                self.cleared.add(zone)
                self.supplied = False
                self.unfinished = ""
                self.stages.clear()
                self.paid_stages.clear()
                self.last_clear = zone
                reward["clear"] = 5.
        elif kind == "hideout" and "unverified_hub" not in signals:
            if zone == self.private_hub and changed and self.active_tier == self.desired_tier:
                if self.zone == self.unfinished and (deaths or self.run_deaths):
                    self.desired_tier = max(1,self.desired_tier-1)
                    self.active_tier = None
                    self.supplied = False
            invalid_slot = hub and (self._empty_slot_frames == 2
                                    or ("occupied" in signals and "tier_incompatible" in signals))
            if invalid_slot and "activated" not in self.stages:
                stage_changed = self.slot_tier is not None or "inserted" in self.stages
                self.slot_tier = None
                self.stages.discard("inserted")
            if hub and not invalid_slot and "inserted" in signals and (
                    f"slot_tier_{self.desired_tier}" in signals or
                    (self.desired_tier == 1 and "slot_tier_one" in signals)):
                stage_changed = self.slot_tier != self.desired_tier
                self.slot_tier = self.desired_tier
            if (zone == self.private_hub and not self.supplied and not self.slot_tier
                    and self.stages.isdisjoint(("inserted","activated"))):
                for tier in range(self.desired_tier-1,0,-1):
                    if f"supply_lower_tier_{tier}" in signals:
                        self.desired_tier = tier
                        stage_changed = True
                        break
            if zone==self.private_hub and not self.supplied and "supplied" in signals:
                if not self.unfinished and "supplied" not in self.paid_stages:
                    reward["supplied"]=1.
                    self.paid_stages.add("supplied")
                self.supplied=True
                stage_changed = True
            if changed and not deaths:
                if (self.last_clear and self.last_clear not in self.returned and self.zone == self.last_clear
                        and "voluntary_return" in signals):
                    self.returned.add(self.last_clear)
                    if zone == self.private_hub and self.active_tier == self.desired_tier:
                        if self.run_deaths == 0:
                            self.desired_tier = min(16,self.desired_tier+1)
                        self.active_tier = None
                    reward["return"] = 2.
                elif self.zone and not self.seen and "hideout" not in self.stages:
                    reward["hideout"] = 1.5
                    self.stages.add("hideout")
                elif self.zone and self.zone == self.unfinished and "voluntary_return" in signals:
                    reward["early_exit"] = -2.25
            for index, name in enumerate(self.hub_events):
                if (name in signals and name not in self.stages
                        and not (invalid_slot and name in ("inserted","activated"))
                        and (not index or self.hub_events[index - 1] in self.stages)):
                    self.stages.add(name)
                    stage_changed = True
                    if not self.unfinished and name not in self.paid_stages:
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
                and (not atlas or zone in self.cleared) and zone not in self.portals):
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
