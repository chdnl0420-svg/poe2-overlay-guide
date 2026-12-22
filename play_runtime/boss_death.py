import cv2
import numpy as np
import time, threading, os, json, base64, math
from collections import deque
from .boss_motion import same_title
from .state import log_event, read
from .play_audit import special_bar
from .boss_review import api_key, review_death, playfield
from .poe2_boss_patterns import AttackPattern


_FIELD = playfield(np.full((576, 960, 3), 255, np.uint8))[:, :, 0]
# Center (x,y) covers [x-32,x+32) by [y-32,y+32).
_SUPPORT = cv2.erode(_FIELD, np.ones((64, 64), np.uint8),
                     anchor=(32, 32), borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
_INVALID_WINDOWS = ~_SUPPORT[32:-31, 32:-31]
_FLOW_FIELD = np.zeros((576, 960), np.uint8)
_FLOW_FIELD[56:456, 96:864] = _FIELD
_FLOW_VALID = cv2.resize(_FLOW_FIELD, (480, 288), interpolation=cv2.INTER_AREA) == 255


def _clipped(cue):
    return not (cue.any(axis=0).all() and cue.any(axis=1).all())


def death_window(buffered, title, fallback, end):
    start = end - 4.0

    def unique_recent(samples):
        seen_ts = set()
        seen_frames = set()
        result = []
        for ts, frame in sorted(samples, key=lambda item: item[0], reverse=True):
            if not start <= ts <= end:
                continue
            if ts in seen_ts or id(frame) in seen_frames:
                continue
            seen_ts.add(ts)
            seen_frames.add(id(frame))
            result.append((ts, frame))
            if len(result) == 8:
                break
        return result[::-1]

    matched = []
    for ts, frame in sorted(buffered, key=lambda item: item[0], reverse=True):
        if ts > end:
            continue
        if ts < start:
            break
        bar = special_bar(frame)
        if not bar or bar[0] != "boss":
            continue
        if not same_title(bar, title):
            start = ts
            break
        matched.append((ts, frame))

    buffered_samples = unique_recent(matched)
    fallback_samples = unique_recent(
        (ts, frame) for ts, frame in fallback if ts >= start
    )

    if len(buffered_samples) >= 4 and (
        not fallback_samples
        or buffered_samples[-1][0] >= fallback_samples[-1][0] - 0.35
    ):
        return buffered_samples

    return fallback_samples


class DeathPatterns:
    KINDS = {"slam", "charge", "projectile", "cone", "line", "circle", "ground"}

    def __init__(self, root):
        self.root = root
        self.path = root / "boss_death_patterns.json"
        self.rows = read(self.path).get("rules", [])[-32:]
        from .combat_signals import CombatSignals
        self.signals = CombatSignals()
        self.frames = deque(maxlen=12)
        self.zone = self.title = None
        self._death_history = deque(maxlen=64)
        self.pending = deque()
        self.next_call = 0.0
        self.reject_reason = None
        self.busy = False
        self.lock = threading.Lock()
        self.status = "idle"
        self.last_alert = -math.inf
        self._reported_clipped = set()

    @staticmethod
    def _title(bar):
        if not isinstance(bar, tuple) or len(bar) != 4 or bar[0] != "boss":
            return None
        t = bar[2]
        if (isinstance(t, np.ndarray) and t.shape == (11, 352)
                and t.dtype == np.uint8 and np.count_nonzero(t) >= 26):
            return t

    @staticmethod
    def _gray(frame):
        return cv2.cvtColor(playfield(frame), cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _error(e):
        log_event("audit","death_pattern_error", error=type(e).__name__)

    def observe(self, frame, zone, bar, now):
        t = self._title(bar)
        if bar is None and self.frames and zone == self.zone and now-self.frames[-1][0] <= 2:
            return
        if (t is None or zone != self.zone or self.title is None
                or not same_title(bar, self.title)):
            self.frames.clear()
            self.zone, self.title = zone, None if t is None else t.copy()
        if t is not None and frame.shape == (576, 960, 3):
            self.frames.append((now, frame))

    MIN_INTERVAL = 60

    def died(self, zone, now, buffered=(), loss_time=None):
        with self.lock:
            end = loss_time if loss_time and 0 <= now-loss_time <= 6 else now
            frames = death_window(buffered, self.title, self.frames, end)
            self.frames.clear()
            title = self.title
            timestamps = tuple(ts for ts, _ in frames)

            def audit(reason):
                self.status = reason
                log_event("audit", "boss_death_queue", reason=reason, count=len(self.pending))

            if not zone or zone != self.zone:
                audit("zone_mismatch")
                return
            if title is None:
                audit("missing_title")
                return
            if len(frames) < 4:
                audit("insufficient_frames")
                return
            if end - frames[-1][0] > 2:
                audit("stale_frames")
                return

            if any(t == now for t, _ in self._death_history):
                audit("duplicate_death")
                return
            if any(seq == timestamps for _, seq in self._death_history):
                audit("duplicate_frames")
                return
            if len(self.pending) >= 4:
                audit("queue_full")
                return

            self._death_history.append((now, timestamps))
            metrics = self.signals.snapshot(zone,title,timestamps)
            self.pending.append((zone, title, frames, now, metrics))
            audit("queued")

            if self.busy:
                return

            self.busy = True
            try:
                threading.Thread(
                    target=self._death_worker,
                    name="DeathPatternsWorker",
                    daemon=True,
                ).start()
            except RuntimeError:
                self.busy = False
                self.pending.clear()
                audit("worker_start_failed")

    def _death_worker(self):
        import sys

        while True:
            with self.lock:
                if sys.is_finalizing() or not self.pending:
                    self.busy = False
                    return
                delay = self.next_call - time.monotonic()
                if delay > 0:
                    self.status = "rate_limited"
                else:
                    zone, title, frames, now, metrics = self.pending.popleft()
                    self.status = "analyzing"
                    self.next_call = time.monotonic() + self.MIN_INTERVAL

            if delay > 0:
                time.sleep(delay)
                continue

            try:
                self._analyze(zone, title, [f for _,f in frames], now, metrics)
            except Exception:
                with self.lock:
                    self.status = "analysis_failed"
                    log_event(
                        "audit", "boss_death_queue",
                        reason="analysis_failed", count=len(self.pending),
                    )
            else:
                with self.lock:
                    if self.status == "analyzing":
                        self.status = "completed"
                    log_event(
                        "audit", "boss_death_queue",
                        reason="completed", count=len(self.pending),
                    )

    def _recap(self, now):
        folder = self.root / "death_stats"
        end = time.monotonic() + 5
        while time.monotonic() < end:
            files = []
            for p in folder.glob("death_stats_*.png"):
                s = p.stem[12:]
                if s.isdigit() and now * 1000 <= int(s) <= (now + 6) * 1000:
                    files.append((int(s), p))
            if files:
                img = cv2.imread(str(max(files)[1]))
                if img is not None:
                    h, w = img.shape[:2]
                    crop = img[int(.33*h):int(.72*h), int(.32*w):int(.68*w)]
                    if crop.size:
                        return cv2.resize(crop, (700, round(700 * crop.shape[0] / crop.shape[1])))
            time.sleep(max(0, min(.25, end - time.monotonic())))
        return None

    def _analyze(self, zone, title, frames, now, metrics):
        try:
            key = api_key()
            if not key:
                self.status="disabled"
                return
            try:
                recap = self._recap(now)
            except Exception as e:
                self._error(e)
                recap = None
            result = review_death(frames, recap, key, metrics)
            if isinstance(result, dict):
                self.reject_reason = None
                saved = self.save(zone, title, frames, now, result, metrics)
                self.status = "learned" if saved else "insufficient_evidence"
                log_event("audit","boss_death_review",zone=zone,status=self.status,kind=result["kind"],
                          trigger=result.get("trigger"),response=result.get("response"),confidence=result["confidence"],reject=self.reject_reason,selected=[result["frame"],result["x"],result["y"]],inputTokens=result["input_tokens"],
                          outputTokens=result["output_tokens"],cachedTokens=result["cached_tokens"])
        except Exception as e:
            self.status="error"
            self._error(e)

    def save(self, zone, title, frames, now, result, metrics=None):
        kind, escape = result.get("kind"), result.get("escape")
        conf = float(result.get("confidence", 0))
        if (kind not in self.KINDS or escape not in ("lateral", "away")
                or not .85 <= conf <= 1):
            self.reject_reason="uncertain_attack"
            return
        i, x, y = (result.get(k) for k in ("frame", "x", "y"))
        if (any(type(v) is not int for v in (i, x, y))
                or not 0 <= i < len(frames)
                or not 0 <= x < 768 or not 0 <= y < 400):
            self.reject_reason="invalid_coordinates"
            return
        x,y=max(32,min(736,x)),max(32,min(368,y))

        trigger = result.get("trigger","body")
        response = result.get("response","roll")
        if trigger not in ("red_glow","body","incoming") or response not in ("roll","step"):
            self.reject_reason="no_verified_action"
            return
        if trigger=="red_glow":
            glow = next((m for m in (metrics or [])[max(0,i-1):i+2] if m.get("glow") and m.get("body")),None)
            if not glow:
                self.reject_reason="glow_not_observed"
                return
            x,y=glow["body"]
            if not (32<=x<=736 and 32<=y<=368):
                self.reject_reason="glow_outside"
                return
        if not _SUPPORT[int(round(y)), int(round(x))]:
            self.reject_reason = "hud_overlap"
            return
        point = refine_cue([self._gray(f) for f in frames], i, x, y, kind)
        if point is None:
            self.reject_reason="motion_not_verified"
            return
        x,y = point

        def patch(f):
            return self._gray(f)[y-32:y+32, x-32:x+32]

        cue = patch(frames[i])
        if _clipped(cue):
            self.reject_reason = "hud_clipped_template"
            return
        if cue.std() < 12 or max(cv2.absdiff(cue, patch(f)).mean()
                                 for f in (frames[0], frames[-1])) < 10:
            self.reject_reason="static_or_flat"
            return
        ok, png = cv2.imencode(".png", cue)
        if not ok:
            self.reject_reason="encode_failed"
            return
        row = dict(zone=zone, title=np.packbits(title != 0).tobytes().hex(),
                   kind=kind, escape=escape, confidence=conf,trigger=trigger,response=response,
                   reason=str(result.get("reason", ""))[:300], time=now,
                   template=base64.b64encode(png).decode("ascii"))
        with self.lock:
            rows = (self.rows + [row])[-32:]
            tmp = self.path.with_suffix(".json.tmp")
            try:
                with tmp.open("w", encoding="utf-8") as f:
                    json.dump({"rules": rows}, f, ensure_ascii=False, allow_nan=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path)
                self.rows = rows
            finally:
                tmp.unlink(missing_ok=True)
        return True

    def match(self, frame, zone, bar, shift=None, glow=None):
        self.response = "roll"
        t = self._title(bar)
        if t is None or frame.shape != (576, 960, 3):
            return None
        if not self.rows:
            return None
        gray = self._gray(frame)
        best, hit = .8, None
        slam = None
        for r in reversed(self.rows):
            try:
                if (r["zone"] != zone or r["kind"] not in self.KINDS
                        or r["escape"] not in ("lateral", "away")
                        or not .85 <= r["confidence"] <= 1):
                    continue
                title = np.unpackbits(np.frombuffer(bytes.fromhex(r["title"]),
                                                    np.uint8)).reshape(11, 352)
                if not same_title(bar, title):
                    continue
                if (r.get("trigger") == "red_glow") != (glow is not None):
                    continue
                buf = np.frombuffer(base64.b64decode(r["template"]), np.uint8)
                cue = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                if cue is None or cue.shape != (64, 64):
                    continue
                if _clipped(cue):
                    if r["template"] not in self._reported_clipped:
                        self._reported_clipped.add(r["template"])
                        log_event("audit", "boss_pattern_rejected", zone=zone,
                                  reason="hud_clipped_template")
                    continue
                if cue.std() < 12:
                    continue
                if glow is not None:
                    self.response=r.get("response","roll")
                    return (*glow,r["kind"],r["escape"])
                if r["kind"]=="slam" and slam is None:
                    slam=(r["escape"],r.get("response","roll"))
                scores = cv2.matchTemplate(gray, cue, cv2.TM_CCOEFF_NORMED)
                scores[_INVALID_WINDOWS] = -1
                _, peak, _, (x, y) = cv2.minMaxLoc(scores)
                if peak <= best:
                    continue
                cv2.circle(scores, (x, y), 32, -1, -1)
                if peak - cv2.minMaxLoc(scores)[1] > .05:
                    best = peak
                    self.response=r.get("response","roll")
                    hit = (x + 128, y + 88, r["kind"], r["escape"])
            except (KeyError, ValueError, TypeError, cv2.error):
                continue
        if not hit and slam and shift is not None and len(self.frames)>=2:
            prev,latest = self.frames[-2], self.frames[-1]
            if latest[1] is frame and self.zone == zone and same_title(bar, self.title):
                point = incoming_slam(prev[1],frame,shift,latest[0]-prev[0],38)
                if point and math.dist(point,(480,271)) >= 75:
                    self.response=slam[1]
                    return (*point,"slam",slam[0])
        return hit


def refine_cue(grays, i, x, y, kind):
    if not 0 < i < len(grays) - 1:
        return None

    current = grays[i]
    h, w = current.shape
    x, y = int(round(x)), int(round(y))

    prev_diff = cv2.absdiff(grays[i - 1], current)
    next_diff = cv2.absdiff(current, grays[i + 1])

    prev_blur = cv2.blur(prev_diff.astype(np.float32), (64, 64))
    next_blur = cv2.blur(next_diff.astype(np.float32), (64, 64))

    if (
        0 <= x < w
        and 0 <= y < h
        and _SUPPORT[y, x]
        and (x - 384) ** 2 + (y - 215) ** 2 > 70 ** 2
        and max(prev_blur[y, x], next_blur[y, x]) >= 18
    ):
        return x, y

    if kind != "slam":
        return None

    if np.median(prev_diff) > 5 or np.median(next_diff) > 5:
        return None

    score = np.minimum(prev_blur, next_blur)
    yy, xx = np.ogrid[:h, :w]

    valid = (
        _SUPPORT
        & ((xx - 384) ** 2 + (yy - 215) ** 2 > 90 ** 2)
    )

    score[~valid] = 0
    _, best, _, (bx, by) = cv2.minMaxLoc(score)

    if best < 32:
        return None

    _, labels = cv2.connectedComponents((score >= .6 * best).astype(np.uint8))
    far = labels != labels[by,bx]
    second = float(score[far].max(initial=0))

    if second >= 0.80 * best:
        return None

    return bx, by


def learned_windup(hit, title):
    x, y, kind, escape = hit
    if kind in ("line", "charge", "projectile"):
        escape = "lateral"
    elif kind in ("circle", "ground", "cone", "expanding", "poison", "red_glow"):
        escape = "away"
    point = (int(round(x)), int(round(y)))
    player = (480, 271)

    def disk(center, radius):
        angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        return np.rint(
            np.column_stack((
                center[0] + radius * np.cos(angles),
                center[1] + radius * np.sin(angles),
            ))
        ).astype(np.int32)

    if escape == "lateral":
        radius = 38
    elif escape == "away":
        radius = 56
    else:
        return None

    outline = disk(point, radius)
    points = np.vstack((outline, disk(player, radius)))
    area = cv2.convexHull(points).reshape(-1, 2)

    pattern = AttackPattern(
        "windup", outline, point, radius,
        eta=0., forecast=area, track_id=-1,
    )
    pattern.title = title
    pattern.escape_mode = escape
    pattern.learned_kind = kind
    return pattern


def incoming_slam(before, current, shift, dt, scale_radius):
    if not 0.05 <= dt <= 0.50:
        return None

    center = np.array([480, 271], dtype=np.float32)

    def gray(frame):
        small = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            (480, 288),
            interpolation=cv2.INTER_AREA,
        )
        small[~_FLOW_VALID] = 0
        return small

    prev, curr = gray(before), gray(current)
    yy, xx = np.ogrid[:288, :480]
    radius = np.hypot(2 * xx - 480, 2 * yy - 271)
    mask = ((radius >= 80) & (radius <= 300)).astype(np.uint8) * 255
    mask[~_FLOW_VALID] = 0

    points = cv2.goodFeaturesToTrack(
        prev, maxCorners=500, qualityLevel=0.01,
        minDistance=4, blockSize=5, mask=mask,
    )
    if points is None or len(points) < 8:
        return None

    options = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    tracked, status, error = cv2.calcOpticalFlowPyrLK(
        prev, curr, points, None, **options
    )
    if tracked is None:
        return None

    back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(
        curr, prev, tracked, None, **options
    )
    if back is None:
        return None

    p = points.reshape(-1, 2) * 2
    q = tracked.reshape(-1, 2) * 2
    valid = (
        (status.ravel() == 1)
        & (reverse_status.ravel() == 1)
        & (error.ravel() < 20)
        & (np.linalg.norm(back.reshape(-1, 2) * 2 - p, axis=1) < 3)
        & (q[:, 0] >= 0) & (q[:, 0] < 960)
        & (q[:, 1] >= 0) & (q[:, 1] < 576)
    )
    p, q = p[valid], q[valid]
    inside = _FLOW_FIELD[q[:, 1].astype(int), q[:, 0].astype(int)] != 0
    p, q = p[inside], q[inside]
    if len(q) < 8:
        return None

    motion = q - p - np.asarray(shift, dtype=np.float32)
    distance = np.linalg.norm(motion, axis=1)
    direction = motion / np.maximum(distance[:, None], 1e-6)
    target = center - q
    inward = np.sum(target * direction, axis=1)
    cross = np.abs(
        target[:, 0] * direction[:, 1] - target[:, 1] * direction[:, 0]
    )
    eta = inward * dt / np.maximum(distance, 1e-6)

    valid = (
        (distance >= 10)
        & (inward > 0)
        & (eta <= 0.55)
        & (cross < scale_radius + 22)
    )
    q, direction = q[valid], direction[valid]
    if len(q) < 8:
        return None

    predicted = q + direction * inward[valid, None]
    delta = predicted[:, None] - predicted[None, :]
    nearby = np.sum(delta * delta, axis=2) <= 90**2
    coherent = nearby & ((direction @ direction.T) >= 0.90)
    group = coherent[np.argmax(coherent.sum(axis=1))]
    if group.sum() < 8:
        return None

    inliers = q[group]
    spread = np.linalg.eigvalsh(np.cov(inliers.T))
    if spread[0] < 4**2 or spread[1] < 10**2:
        return None

    return tuple(map(int, np.rint(np.median(inliers, axis=0))))
