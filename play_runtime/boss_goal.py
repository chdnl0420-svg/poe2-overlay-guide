import math

from .boss_motion import same_title


class BossGoal:
    GRACE = 0.7

    def __init__(self):
        self.clear()

    def clear(self):
        self.active = False
        self.title = None
        self.zone = None
        self.point = None
        self.source = "search"
        self.last_bar = None
        self.last_seen = None
        self.lost_since = None
        self.retry_search = False
        self.search_turn = 0
        self.search_anchor = None
        self.probe_count = 0
        self.next_probe = 0

    def search_ready(self, now, lost):
        if not lost:
            self.lost_since = None
            return False
        if self.lost_since is None:
            self.lost_since = now
        if self.retry_search:
            self.retry_search = False
            return True
        return now - self.lost_since >= .5

    @staticmethod
    def _point(value):
        if value is None:
            return None
        try:
            x, y = value
            x, y = float(x), float(y)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        return x, y

    @classmethod
    def _aim(cls, box):
        for key in ("aim", "aimImg", "aimPoint"):
            point = cls._point(box.get(key))
            if point is not None:
                return point
        return cls._point((box.get("aimX"), box.get("aimY")))

    def _anchor(self, boxes):
        best = None
        best_rank = -1
        for box in boxes or ():
            if not isinstance(box, dict):
                continue
            if box.get("lastSeenProbe") or box.get("rollPrediction") or box.get("bodySearch"):
                continue
            if box.get("misses") or not box.get("attackAllowed",True) or box.get("missed") or box.get("ineligible"):
                continue
            if not box.get("eligible", True):
                continue
            if any(
                box.get(key) == "boss_hold"
                for key in ("source", "kind", "type")
            ):
                continue

            title = box.get("bossTitle")
            if title is not None:
                if not same_title(("boss",100,title), self.title):
                    continue

            if box.get("markLocked"):
                rank, source = 3, "mark"
            elif title is not None and box.get("confirmed"):
                rank, source = 2, "body"
            elif box.get("largeBody"):
                rank, source = 1, "body"
            else:
                continue

            point = self._aim(box)
            if point is not None and rank > best_rank:
                best = point, source
                best_rank = rank

        return best

    def update(self, bar, boxes, shift, now, zone):
        if self.active and zone != self.zone:
            self.clear()

        if isinstance(bar, tuple) and len(bar) >= 3 and bar[0] == "boss":
            title = bar[2]
            try:
                pct = float(bar[1])
            except (TypeError, ValueError):
                pct = 0.0

            if not math.isfinite(pct) or pct <= 0:
                self.clear()
                return False

            if title is not None and len(title):
                if self.active and not same_title(bar, self.title):
                    self.clear()
                self.active = True
                self.title = title
                self.zone = zone
                self.last_bar = now

        if not self.active or now - self.last_bar > self.GRACE:
            self.clear()
            return False

        anchor = self._anchor(boxes)
        if anchor is not None:
            self.retry_search = False
            self.point, self.source = anchor
            self.search_anchor = self.point
            self.last_seen = now
            self.probe_count = 0
        elif self.point is not None:
            dx, dy = self._point(shift) or (0.0, 0.0)
            self.point = (self.point[0] + dx, self.point[1] + dy)
            self.search_anchor = self.point
            self.source = "last_seen"
        else:
            self.point = None
            self.last_seen = None
            self.source = "search"

        return True

    def reject(self, box):
        if self.active:
            self.retry_search = True
        point = self._aim(box)
        if self.point is not None and point and math.dist(self.point,point) <= 30:
            self.source = "last_seen"
            return True
        return False

    def apply(self, nav):
        if not self.active:
            return nav

        target = tuple(map(round,self.point)) if self.point is not None else nav.get("originImg")
        nav.update(
            goalKind="boss_chase",
            goalImg=target,
            goalProjectedImg=target,
            goalText="보스 추적" if self.point else "보스 위치 확인 중",
            goalCodePath="boss:"+self.source,
            atlasGuidance=False,
            worldGoal=None,
            destinationId=None,
            questExit=None,
            destinationActive=False,
            frontierImg=None,
            pathImg=[],
            moveImg=None,
        )
        return nav
