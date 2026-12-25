import hashlib
import re
from dataclasses import dataclass

import cv2
import numpy as np

from . import vision_judge
from .panels import waypoint_layout


@dataclass(frozen=True, slots=True)
class _Observation:
    life: int
    anchor: tuple
    signature: str
    width: int


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _hud(frame):
    strip = cv2.cvtColor(frame[556:, 448:652], cv2.COLOR_BGR2GRAY)
    if (np.ptp(strip, axis=0) >= 40).mean() < .65 or waypoint_layout(frame):
        return False
    for x, y in ((173, 52), (784, 52), (307, 63), (480, 32)):
        title = cv2.cvtColor(frame[y-7:y+7, x-53:x+53], cv2.COLOR_BGR2HSV)
        if (cv2.inRange(title, (10, 35, 172), (36, 255, 255)) > 0).mean() > .38:
            return False
    menu = frame[118:322, 408:552].max(axis=2).astype(np.int16)
    edges = np.diff(menu, axis=0)
    lines = np.flatnonzero((abs(edges) > 12).mean(axis=1) > .65)
    return len(lines) < 10 and (menu < 8).mean() < .8


def snapshot(frame_bgr):
    f = frame_bgr
    if (not isinstance(f, np.ndarray) or f.shape != (576, 960, 3)
            or f.dtype != np.uint8 or not _hud(f)):
        return None
    core = cv2.cvtColor(f[478:547, 42:74], cv2.COLOR_BGR2HSV)
    if cv2.inRange(core, (80, 40, 60), (130, 255, 255)).any():
        return None
    red = (cv2.inRange(core, (0, 110, 70), (12, 255, 255))
           | cv2.inRange(core, (168, 110, 70), (180, 255, 255)))
    rows = (red > 0).mean(axis=1)
    filled = rows >= .65
    life = int(filled.sum())
    if (life < 6 or not filled[-life:].all()
            or (core[:, :, 2] < 8).mean(axis=1).max() > .8):
        return None
    top = len(rows) - life
    mixed = np.flatnonzero(rows[:top] > .25)
    if mixed.size:
        start = mixed[0]
        if (top - start > 3 or (np.diff(rows[start:top+1]) <= 0).any()
                or not (red[start:top] & red[start+1:top+1]).any(axis=1).all()):
            return None
    try:
        bar = vision_judge._bar(f)
    except ValueError:
        return None
    if bar is None:
        return _Observation(life, (), "", 0)
    anchor, name, width = bar
    return _Observation(life, tuple(map(int, anchor)), _digest(np.packbits(name)), width)


def _event(kind, reward, *evidence):
    return dict(reward=float(reward), kind=kind,
                event_id=_digest(repr((kind, *evidence)).encode("ascii")))


def infer(before, after, *, action: int, quest=None):
    empty = dict(reward=None, kind="none", event_id="")
    if (type(action) is not int or action not in (0, 1, 2)
            or not isinstance(before, _Observation) or not isinstance(after, _Observation)):
        return empty
    loss = before.life - after.life
    if loss >= 4:
        return _event("player_damage", -loss / 69, before.life, after.life)
    if (type(quest) is dict and quest.get("verified") is True and quest.get("completed") is True
            and all(type(quest.get(k)) is str and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,63}", quest[k])
                    for k in ("quest_id", "event_id"))):
        return _event("quest_completed", 1., quest["quest_id"], quest["event_id"])
    delta = before.width - after.width
    if (action in (0, 2) and after.width and delta >= 4
            and before.anchor == after.anchor and before.signature == after.signature):
        return _event("enemy_damage", min(.5, delta / before.width),
                      before.signature, before.anchor, before.width, after.width)
    return empty


def verified_neutral(before, after) -> bool:
    for obs in (before, after):
        if not (
            isinstance(obs, _Observation)
            and type(obs.life) is int and 6 <= obs.life <= 69
            and type(obs.width) is int and obs.width > 0
            and isinstance(obs.signature, str) and obs.signature.strip()
            and isinstance(obs.anchor, tuple) and len(obs.anchor) == 3
            and all(type(n) is int and n >= 0 for n in obs.anchor)
            and obs.anchor[2] > 0
        ):
            return False
    return before == after
