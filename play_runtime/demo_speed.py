"""Recording-side timers. Only numeric measurements and the kind leave memory."""
import json
import math
import re

BASE_SECONDS = {"quest": 900, "map": 600}


def speed_points(kind, seconds):
    return round(max(-40., min(40., 40 * (1 - seconds / BASE_SECONDS[kind]))), 2)


_PREFIX = re.compile(
    r"^(?:\d{4}/\d\d/\d\d \d\d:\d\d:\d\d (?:[0-9a-fA-F]+ )*)?"
    r"\[(INFO|DEBUG) (?:Client|KakaoClient) \d+\]\s*"
)
_INSTANCE = re.compile(r'Generating level \d+ area "([^"]+)" with seed (\d+)', re.I)
_ZONE = re.compile(r"You have entered (.+?)\.?|(.+?)(?:에|으로) (?:진입했습니다|입장했습니다)\.?|\[SCENE\] Set Source \[([^\]]+)\]|\[LOADING SCREEN\]\s+\(([^)]+)\) Duration = .+", re.I)
_EVENT = re.compile(r"(Quest Started|Quest Completed|Map Completed|퀘스트 시작|퀘스트 완료|지도 완료|맵 완료)\s*:\s*([^:@#%$<>\[\]]+)", re.I)


def _name(value):
    return " ".join(value.strip().rstrip(".").strip("\"' ").casefold().split())


class SpeedTimers:
    def __init__(self, root, is_town=lambda name: False):
        self.root = root
        self.is_town = is_town
        self.active = {}
        self.results = {}
        self.seen = set()
        self.instance = None
        self.zone = None
        self.errors = {}

    def start(self, kind, state, name=None):
        if kind not in self.active:
            self.active[kind] = (state.get("recorded_seconds", 0.), name)
            self.results.pop(kind, None)

    def elapsed(self, kind, state):
        if kind in self.active:
            return float(state.get("recorded_seconds", 0.) - self.active[kind][0])
        return self.results.get(kind, 0.)

    def finish(self, kind, state):
        seconds = self.elapsed(kind, state)
        t = state.get("last_frame_t")
        session = state.get("session")
        if (kind not in self.active or not session or t is None or
                not math.isfinite(t) or not math.isfinite(seconds) or seconds <= 0):
            return
        path = self.root / "sessions" / session / "speed.jsonl"
        try:
            with path.open("a", encoding="utf8") as stream:
                stream.write(json.dumps(dict(kind=kind, seconds=seconds, t=t)) + "\n")
        except OSError:
            self.errors[kind] = "저장 실패 · 완료로 재시도"
            return
        self.errors.pop(kind, None)
        self.results[kind] = seconds
        del self.active[kind]

    def _leave(self):
        if "map" in self.active and self.active["map"][1] is not None:
            del self.active["map"]
            self.errors.pop("map", None)
        self.instance = self.zone = None

    def live(self, line, state):
        msg = line.strip()
        prefix = _PREFIX.match(msg)
        if prefix:
            msg = msg[prefix.end():].removeprefix(":").strip()
        instance = _INSTANCE.fullmatch(msg)
        if instance:
            key = instance.groups()
            if key == self.instance:
                return
            self._leave()
            self.instance = key
            area = _name(key[0])
            if key not in self.seen:
                self.seen.add(key)
                if not (re.search("town|hideout|은신처", area) or self.is_town(area)):
                    self.start("map", state, area)
            return
        if prefix and prefix[1] == "DEBUG":
            return
        entered = _ZONE.fullmatch(msg)
        if entered:
            zone = _name(next(v for v in entered.groups() if v))
            if zone == "(null)" or (entered[2] and re.search(r"[:@#%$<>]", zone)):
                return
            if self.is_town(zone) or (self.zone and self.zone != zone):
                self._leave()
            self.zone = zone
            return
        event = _EVENT.fullmatch(msg)
        if not event:
            return
        action, name = map(_name, event.groups())
        if not name:
            return
        if action in ("quest started", "퀘스트 시작"):
            self.start("quest", state, name)
            return
        kind = "quest" if action.startswith(("quest", "퀘스트")) else "map"
        if kind in self.active:
            target = self.active[kind][1]
            if target and name in (target, self.zone if kind == "map" else None):
                self.finish(kind, state)
