from datetime import datetime
import hashlib
import math
import re

from .demo_speed import _EVENT, _INSTANCE, _ZONE, _name
from .vision_score_scene import normalize_zone_kind


PROGRESS_FIELDS = ("need_waystone_supply", "dead_hideout_portal", "map_cleared", "map_overtime")
_HEADER = re.compile(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d) (\d+) [0-9a-fA-F]+ "
                     r"\[(INFO|DEBUG) (?:Client|KakaoClient) (\d+)\] (.*)$")


def observed_area(lines, game_pid, game_created):
    if not game_pid or game_created is None:
        return None
    area = seed = scene = loaded = last = complete = None
    for line in lines:
        if not any(word in line for word in ("Generating level", "[SCENE]", "[LOADING SCREEN]",
                                              "Map Completed", "지도 완료", "맵 완료")):
            continue
        header = _HEADER.fullmatch(line)
        if header is None or int(header[4]) != game_pid:
            continue
        try:
            wall = datetime.strptime(header[1], "%Y/%m/%d %H:%M:%S").timestamp()
        except ValueError:
            continue
        if wall + 1 <= game_created:
            continue
        stamp = int(header[2]) / 1000., wall
        message = header[5]
        generation = _INSTANCE.fullmatch(message)
        if generation:
            area, seed = generation.groups()
            scene = loaded = complete = None
            last = stamp
            continue
        transition = _ZONE.fullmatch(message)
        if transition and transition[3]:
            scene, last = transition[3], stamp
        elif transition and transition[4]:
            loaded, last = transition[4], stamp
        elif area and area.startswith("Map") and area != "MapDevice" and scene and scene == loaded:
            event = _EVENT.fullmatch(message.removeprefix(":").strip())
            if (header[3] == "INFO" and event and _name(event[1]) in ("map completed", "지도 완료", "맵 완료")
                    and _name(event[2]) in (_name(area), _name(scene))):
                complete = stamp
    if not (area and seed and loaded and scene == loaded) or _name(scene) in ("(null)", "null", "login", "characterselect"):
        return None
    return area, seed, scene, last, complete


def frame_context(session_id, row, shot, jpeg, panels, death, segment_start, observed):
    captured = shot.get("captureStart")
    wall = shot.get("capturedAt")
    t = row["t"]
    wall_known = type(wall) in (float, int) and math.isfinite(wall) and wall > 0
    result = dict(session_id=session_id, segment=row["segment"], t=t, jpeg_sha256=hashlib.sha256(jpeg).hexdigest(),
                  utc_ms=round(wall * 1000) if wall_known else None,
                  panels=list(panels) if panels is not None else None, kind=None, zone=None, area=None, seed=None,
                  map_complete_t=None, **dict.fromkeys(PROGRESS_FIELDS))
    def in_clock(stamp):
        tick, logged_second = stamp
        return tick <= t and logged_second <= wall and abs((wall - logged_second) - (t - tick)) <= 2.

    if observed is not None and wall_known and captured == t:
        area, seed, zone, last, clear = observed
        if in_clock(last):
            result.update(area=area, seed=seed, zone=zone)
            if clear and segment_start <= clear[0] and in_clock(clear):
                result.update(map_cleared=True, map_complete_t=clear[0])
    if panels is not None:
        seen = set(panels)
        direct = seen & {"vendor", "stash", "atlas", "atlas_tree"}
        if len(direct) == 1 and seen <= direct | {"inventory"}:
            result["kind"] = next(iter(direct))
        elif not seen and death is True:
            result["kind"] = "death"
        elif not seen and death is False and result["zone"]:
            from .demo_recording import _classify_zone_kind
            result["kind"] = normalize_zone_kind(_classify_zone_kind(result["zone"]))
    return result


def policy_context(row, session_id, jpeg_sha256):
    if "capture_context" not in row:
        kind = normalize_zone_kind(row["kind"]) if row.get("kind") else None
        return kind, {k: row[k] for k in PROGRESS_FIELDS if type(row.get(k)) is bool}
    observed = row["capture_context"]
    if (not isinstance(observed, dict) or observed.get("session_id") != session_id
            or observed.get("segment") != row.get("segment") or observed.get("t") != row.get("t")
            or observed.get("jpeg_sha256") != jpeg_sha256.hex()):
        return None, {}
    known = {}
    if (observed.get("map_cleared") is True and observed.get("area") and observed.get("seed")
            and observed.get("zone") and type(observed.get("map_complete_t")) in (float, int)
            and observed["map_complete_t"] <= row["t"]):
        known["map_cleared"] = True
    return observed.get("kind"), known
