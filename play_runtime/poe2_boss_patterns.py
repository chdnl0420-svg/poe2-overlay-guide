from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass
class AttackPattern:
    kind: str
    outline: np.ndarray
    center: tuple[float, float]
    radius: float
    eta: float | None = None
    forecast: np.ndarray | None = None
    track_id: int | None = None
    velocity: tuple[float, float] | None = None

    @property
    def area(self):
        return self.forecast if self.forecast is not None else self.outline


def roll_axis(danger, player):
    kind = getattr(danger, "learned_kind", danger.kind)
    straight = kind in ("line", "projectile", "charge") or (
        kind in ("slam", "windup") and getattr(danger, "escape_mode", None) == "lateral")
    velocity = getattr(danger, "velocity", None)
    if straight and velocity is not None and math.hypot(*velocity) > 1e-6:
        return "lateral", math.atan2(velocity[1], velocity[0]), "velocity"
    mode = "lateral" if straight else "away"
    for source, origin in (("origin" if straight else "center", danger.center),
                           ("boss", getattr(danger, "boss_position", None))):
        if origin is not None and math.dist(player, origin) >= 1:
            return mode, math.atan2(player[1]-origin[1], player[0]-origin[0]), source
    last = getattr(danger, "last_away", None)
    if not straight and last is not None:
        return mode, last, "last_away"
    return mode, None, "unknown" if straight else "outward"


def attack_segment(danger):
    if danger is None or danger.center is None:
        return None
    x, y = danger.center
    # Windups show the enemy-to-player path regardless of the learned escape mode.
    if danger.kind == "windup":
        if math.hypot(480 - x, 271 - y) < 1:
            return None
        angle = math.atan2(271 - y, 480 - x)
        source = "origin"
    else:
        mode, angle, source = roll_axis(danger, (480, 271))
        if mode != "lateral" or angle is None:
            return None
        if danger.kind in ("charge", "projectile") and source != "velocity":
            return None
        if source == "boss":
            x, y = danger.boss_position
    if source == "velocity":
        vx, vy = danger.velocity
        end = (x + vx * 0.4, y + vy * 0.4)
    else:
        end = (480 + 64 * math.cos(angle), 271 + 64 * math.sin(angle))
    if not all(map(math.isfinite, (x, y, *end))):
        return None
    visible, start, stop = cv2.clipLine(
        (0, 0, 960, 576), (round(x), round(y)), tuple(map(round, end))
    )
    return (start, stop) if visible and start != stop else None


def detect_attack_cues(hsv, ignore=None):
    h, w = hsv.shape[:2]
    size = (w//2, h//2)
    small = cv2.resize(hsv, size, interpolation=cv2.INTER_NEAREST)
    red = cv2.inRange(small, (0, 150, 115), (10, 255, 255))
    cv2.bitwise_or(red, cv2.inRange(small, (141, 142, 122), (179, 255, 255)), red)
    hot = cv2.bitwise_or(red, cv2.inRange(small, (11, 185, 180), (23, 255, 255)))
    sh, sw = hot.shape
    hot[:int(sh*0.145)] = hot[int(sh*0.79):] = 0
    hot[:int(sh*0.50), :int(sw*0.18)] = 0
    hot[:int(sh*0.45), int(sw*0.78):] = 0
    hot[int(sh*0.71):, :int(sw*0.22)] = 0
    hot[int(sh*0.71):, int(sw*0.82):] = 0
    if ignore is not None:
        cv2.subtract(hot, cv2.resize(ignore, size, interpolation=cv2.INTER_NEAREST), hot)
    gas = cv2.inRange(small,(27,92,78),(39,230,210))
    near=np.s_[round(sh*.33):round(sh*.61),round(sw*.417):round(sw*.583)]
    bar=small[round(sh*.04):round(sh*.09),round(sw*.35):round(sw*.65)]
    dim=False
    if cv2.countNonZero(gas[near])>=gas[near].size*.005:
        bar_red=cv2.inRange(bar,(0,110,55),(10,255,255))|cv2.inRange(bar,(165,110,55),(180,255,255))
        if cv2.countNonZero(bar_red)>bar_red.size*.09:
            dark_gas=cv2.inRange(small,(26,85,34),(42,235,220))
            if cv2.countNonZero(dark_gas[near])>dark_gas[near].size*.12:
                gas=dark_gas
                dim=True
    gas[:int(sh*.18)] = gas[int(sh*.76):] = 0
    gas[:,:int(sw*.19)] = gas[:,int(sw*.80):] = 0
    if ignore is not None:
        cv2.subtract(gas,cv2.resize(ignore,size,interpolation=cv2.INTER_NEAREST),gas)
    cues = []
    if cv2.countNonZero(gas) >= sw*sh*.004:
        if dim:
            # Preserve dense clouds but separate foliage before closing gaps.
            gas = cv2.morphologyEx(gas, cv2.MORPH_OPEN, np.ones((4,4),np.uint8))
        diameter=9 if dim else 5
        mask = cv2.morphologyEx(gas,cv2.MORPH_CLOSE,np.ones((diameter,diameter),np.uint8))
        for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,bw,bh = cv2.boundingRect(contour)
            if min(bw,bh) < sh*.075 or cv2.contourArea(contour) < sw*sh*.004:
                continue
            density = (.18,.38) if dim else (.24,.55)
            if cv2.countNonZero(gas[y:y+bh,x:x+bw]) < max(density[0]*bw*bh,density[1]*cv2.contourArea(contour)):
                continue
            hull = cv2.convexHull(contour)*2
            center,radius = cv2.minEnclosingCircle(hull)
            cues.append(AttackPattern("poison",hull,center,radius))
    if cv2.countNonZero(hot) < 10:
        return cues
    span = 2*max(1, round(h/320)) + 1
    joined = cv2.morphologyEx(hot, cv2.MORPH_CLOSE, np.ones((span, span), np.uint8))
    for c in cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c)
        if area < max(8, sh*sw*0.00012) or area > sh*sw*0.30:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        rect = cv2.minAreaRect(c)
        narrow, length = sorted(rect[1])
        if narrow < 2 or area < narrow*length*0.23:
            continue
        hull = cv2.convexHull(c)
        outline = cv2.approxPolyDP(hull, max(0.75, 0.009*cv2.arcLength(hull, True)), True)
        if len(outline) < 3:
            continue
        outline *= 2
        (cx, cy), radius = cv2.minEnclosingCircle(outline)
        density = cv2.countNonZero(hot[y:y+bh, x:x+bw]) / (length*narrow)
        if length < sh*0.105:
            if length > narrow*2.3 or density < 0.37:
                continue
            if cv2.mean(small[y:y+bh, x:x+bw], mask=hot[y:y+bh, x:x+bw])[2] < 175:
                continue
            kind = "projectile"
        else:
            if narrow < sh*0.028 and length < sh*0.22:
                continue
            rectangularity = cv2.contourArea(hull) / (length*narrow)
            if density < 0.33 and (len(outline) < 5 or rectangularity > 0.92):
                continue
            if cv2.countNonZero(red[y:y+bh, x:x+bw]) < area*0.15 and (density < 0.66 or rectangularity < 0.70):
                continue
            moments = cv2.moments(hull)
            offset = math.hypot(moments["m10"]/moments["m00"] - rect[0][0],
                                moments["m01"]/moments["m00"] - rect[0][1])
            if offset > 0.063*length and rectangularity < 0.8:
                kind = "cone"
            elif length >= 2.1*narrow:
                kind = "line"
            else:
                kind = "circle" if len(outline) >= 6 and rectangularity < 0.9 else "ground"
        cues.append(AttackPattern(kind, outline, (cx, cy), radius))
    return cues


def charge_cues(boxes):
    cues = []
    for box in boxes:
        if box["kind"] != "hp_bar" or box.get("misses"):
            continue
        center = box["aimX"], box["aimY"]
        radius = max(4, box["w"]//2)
        shape = cv2.ellipse2Poly(center, (radius, radius), 0, 0, 360, 30)
        cues.append(AttackPattern("charge", shape, center, radius, track_id=box["trackId"]))
    return cues


def _matched_cue(cue, previous, shift, height):
    cx, cy = cue.center
    dx, dy = shift
    best, best_dist = None, math.inf
    for old in previous:
        if cue.kind in ("projectile", "charge") or old.kind in ("projectile", "charge"):
            if cue.kind != old.kind or cue.track_id != old.track_id:
                continue
            if not 0.52 <= cue.radius/old.radius <= 1.85:
                continue
        elif not 0.45 <= cue.radius/old.radius <= 3.5:
            continue
        displacement = math.hypot(cx-old.center[0]-dx, cy-old.center[1]-dy)
        if displacement < best_dist and displacement <= height*0.34:
            best, best_dist = old, displacement
    return best


def _predict_trajectory(cue, old, player, body, dt, shift, horizon):
    x, y = cue.center
    dx, dy = x-old.center[0], y-old.center[1]
    vx, vy = dx/dt, dy/dt
    speed = math.hypot(vx, vy)
    residual = math.hypot(dx-shift[0], dy-shift[1])
    if residual < body*0.40 or speed < body*4:
        return
    if (dx-shift[0])*dx + (dy-shift[1])*dy <= 0:
        return
    cue.velocity = vx, vy
    if cue.kind == "charge":
        if not old.velocity or speed < body*11:
            return
        alignment = vx*old.velocity[0] + vy*old.velocity[1]
        if alignment < speed*math.hypot(*old.velocity)*0.90:
            return
    endpoint = cue.outline + np.int32([round(vx*horizon), round(vy*horizon)])
    cue.forecast = cv2.convexHull(np.vstack((cue.outline, endpoint)))
    px, py = player[0]-x, player[1]-y
    along = (vx*px + vy*py)/speed
    cross = abs(vx*py - vy*px)/speed
    reach = body + cue.radius
    if along <= 0 or cross > reach:
        return
    eta = max(0.0, (along - math.sqrt(reach*reach - cross*cross))/speed)
    if eta > horizon:
        return
    cue.eta = eta


def predict_attacks(cues, previous, dt, w, h, shift=(0.0, 0.0), learned=None):
    player = (w*0.50, h*0.47)
    body = h*0.038
    base_horizon = min(0.55, max(0.40, dt*1.25))
    if not 0.015 <= dt <= 0.8:
        previous = []
    matches = list(previous)
    for cue in cues:
        horizon = base_horizon + (learned or {}).get(cue.kind,0)
        old = _matched_cue(cue, matches, shift, h)
        if old is not None:
            matches = [p for p in matches if p is not old]
        if cue.kind in ("projectile", "charge"):
            if old is not None:
                _predict_trajectory(cue, old, player, body, dt, shift, horizon)
            continue
        margin = h*.057 if cue.kind=="poison" else body
        gap = -cv2.pointPolygonTest(cue.outline, player, True)-margin
        if gap <= 0:
            cue.eta = 0.0
        if old is None:
            continue
        growth = cue.radius - old.radius
        if growth < max(h*0.014, old.radius*0.09):
            continue
        prior_gap = -cv2.pointPolygonTest(old.outline, (player[0]-shift[0], player[1]-shift[1]), True)-body
        advance = prior_gap-gap
        if advance < h*0.015 or gap*dt > advance*horizon:
            continue
        speed = growth/dt
        scale = 1 + min(1.5, speed*horizon/cue.radius)
        origin = np.float32(cue.center)
        expanded = np.rint((cue.outline-origin)*scale+origin).astype(np.int32)
        if cv2.pointPolygonTest(expanded, player, True) < -body:
            continue
        cue.forecast = expanded
        cue.eta = max(0.0, gap*dt/advance)
        if cue.kind == "circle":
            cue.kind = "expanding"
    return min((cue for cue in cues if cue.eta is not None), key=lambda c: c.eta, default=None)
