import configparser
import re
import time
from dataclasses import dataclass

import cv2
import numpy as np


_TITLES = {"아틀라스패시브스킬트리", "아틀라스패시브트리", "atlaspassiveskilltree", "atlaspassivetree"}
_OPEN = {label + "열기" for label in _TITLES if label.startswith("아틀라스")} | {
    "openatlaspassivetree",
    "openatlaspassiveskilltree",
}
_POINTS = re.compile(
    r"(?:남은(?:아틀라스)?(?:패시브스킬)?포인트|할당가능한포인트|아틀라스패시브스킬포인트|"
    r"(?:unspent|available)(?:atlaspassiveskill|atlaspassive)?points)[:：]?(\d{1,2})"
)
_SUPPLY = re.compile(
    r"(?:지도(?:의)?보스가떨어뜨리는|(?:지도에서)?발견하는)경로석(?:의)?수량[1-9]\d?%증가"
    r"|[1-9]\d?%increasedquantityofwaystones(?:droppedbymapbosses|found)"
)
_ALLOCATE = {"클릭하여할당", "할당하려면클릭", "클릭하여배정", "clicktoallocate", "clicktoassign"}
_VETO = re.compile(
    r"감소|반환|초기화|할당취소|무기세트|무기전문화|refund|respec|unallocate|weaponset|reduced"
    r"|잠김|연결되지|할당할수없|조건미충족|notconnected|cannotallocate|locked"
    r"|(?:비용|cost)[:：]?(?:[2-9]|[1-9]\d+)"
)


@dataclass(frozen=True)
class AtlasObservation:
    tree_open: bool = False
    points: int | None = None
    open_point: tuple | None = None
    inspect_points: tuple = ()
    allocate_point: tuple | None = None
    quest: str = ""
    verified: bool = False


def _text(row):
    return "".join(row["text"].lower().split())


def _center(row):
    return row["x"] + row["w"] // 2, row["y"] + row["h"] // 2


def _short_title(row):
    x,y=_center(row)
    return _text(row)=="아틀라스스킬" and 420<=x<=540 and 0<=y<38


def _passive_or_refund_header(row):
    t = _text(row)
    if "반환" in t or "refund" in t:
        return True
    if t.startswith(("아틀라", "atlas", "openatlas")):
        return False
    return any(token in t for token in ("패시브", "캐릭터", "passive"))


def _boxes(contours):
    result = set()
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if 14 <= w <= 440 and 13 <= h <= 225 and cv2.contourArea(contour) > 0.88 * w * h:
            result.add((x, y, w, h))
    return result


def _inside(row, box):
    x, y, w, h = box
    return x <= row["x"] and y <= row["y"] and row["x"] + row["w"] <= x + w and row["y"] + row["h"] <= y + h


def _nodes(frame, contours):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(hsv, (10, 58, 88), (35, 244, 255))
    nodes = {}
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (8 <= w <= 36 and 8 <= h <= 36 and 0.82 <= w / h <= 1.22 and 65 < y < 484):
            continue
        if not 0.62 <= cv2.contourArea(contour) / (w * h) <= 0.85:
            continue
        cx, cy = x + w // 2, y + h // 2
        if any(abs(cx - a) <= 2 and abs(cy - b) <= 2 for a, b in nodes):
            continue
        radius = (w + h) / 4.0
        dy, dx = np.ogrid[-(h // 2) : h - h // 2, -(w // 2) : w - w // 2]
        rim = (np.hypot(dx, dy) >= max(1, radius - 3)) & (np.hypot(dx, dy) <= radius + 1)
        nodes[(cx, cy)] = radius, np.mean(gold[y : y + h, x : x + w][rim] > 0) >= 0.3
    return nodes, gold


def _icon_pattern(gray, point, radius):
    x, y = point
    half = max(2, round(radius * 0.52))
    if not (half <= x < gray.shape[1]-half and half <= y < gray.shape[0]-half):
        return None
    icon = cv2.resize(
        gray[y - half : y + half + 1, x - half : x + half + 1], (5, 5), interpolation=cv2.INTER_AREA
    )
    if np.ptp(icon) < 16:
        return None
    bits = icon > icon.mean()
    if not 2 <= bits.sum() <= 23:
        return None
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def _linked(nodes, gold):
    links = {}
    for target, (radius, active) in nodes.items():
        if active:
            continue
        for source, (other_radius, lit) in nodes.items():
            if not lit:
                continue
            delta = np.subtract(source, target)
            length = np.linalg.norm(delta)
            if not radius + other_radius + 5 < length <= 155:
                continue
            points = np.rint(
                np.array(target)
                + np.linspace(radius + 3, length - other_radius - 3, round(length))[:, None] * delta / length
            ).astype(int)
            if np.mean(gold[points[:, 1], points[:, 0]] > 0) >= 0.90:
                links.setdefault(target, set()).add(source)
    return links


def atlas_binding(config):
    parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
    try:
        parser.read_string(config)
        modes = [line.casefold() for line in config.splitlines() if line.casefold().startswith("last_selected_kbm_input_mode=")]
        if len(set(modes)) > 1:
            return False
        section = "WASD_ACTION_KEYS" if "last_selected_kbm_input_mode=wasd" in modes else "ACTION_KEYS"
        keys = parser[section]
    except (configparser.Error, KeyError):
        return False
    return [key for key,value in keys.items() if value.split()==["85","2"]] == ["open_atlas_passives_screen"]


class AtlasProgress:
    def __init__(self):
        self.last = None
        self.offered = None
        self.pending = None
        self.confirmations = 0
        self.interrupted = False
        self.requested = False
        self.checked = False
        self.points = None
        self.quest = ""
        self.allocated = 0
        self._unsent_allocation = None
        self._missing_since = None
        self._pending_since = None

    def reset_panel(self):
        self.last = None
        self.offered = None
        self.pending = None
        self.confirmations = 0
        self.interrupted = False
        self.requested = False
        self._unsent_allocation = None
        self._missing_since = None
        self._pending_since = None

    def panel(self, reader, frame, scene, cursor, detail):
        from .vision_score_scene import Scene,Target,_close_button
        if detail not in ("","메뉴 또는 패널","HUD 미감지","생명력 확인 실패"):
            self._leave_panel()
            return None if self.requested else scene
        if not self.requested:
            self._missing_since = None
            if scene is not None and scene.screen=="hideout" and scene.inventory_closed and not self.quest:
                rows = reader.region(frame,(710,69,956,491),3.5)
                if any("선도자탑으로이동하기" in _text(r) for r in rows):
                    self.quest="선도자 탑으로 이동하기"
            return scene
        if frame is None or frame.shape!=(576,960,3):
            self._leave_panel()
            return None
        header = reader.region(frame,(0,0,960,96),2.)
        rows = list(header)
        short = [r for r in header if _short_title(r)]
        if (not short and scene is not None and scene.screen=="atlas_tree"
                and not any(_text(r) in _TITLES or _text(r) in _OPEN for r in header)):
            center=reader.region(frame,(420,1,540,36),4.)
            short=[dict(r,x=r["x"]+420,y=r["y"]+1) for r in center if _text(r)=="아틀라스스킬"]
            rows.extend(short)
        close = _close_button(frame,(585,5,632,43)) if len(short)==1 else None
        if cursor and any(_POINTS.fullmatch(_text(r)) for r in header):
            x,y=cursor
            box=(max(0,x-260),max(65,y-180),min(960,x+260),min(576,y+180))
            if box[1] < box[3] and box[0] < box[2]:
                for r in reader.region(frame,box,2.):
                    item = dict(r,x=r["x"]+box[0],y=r["y"]+box[1])
                    if not any(_text(item)==_text(h) and abs(item["x"]-h["x"])<=3
                               and abs(item["y"]-h["y"])<=3 for h in header):
                        rows.append(item)
        observation=self.observe(frame,rows,cursor,short_title=bool(close))
        if not observation.tree_open:
            if (scene is not None and scene.screen == "atlas_tree" and "covered_title" in scene.signals
                    and not any(_passive_or_refund_header(r) for r in header if r["y"] < 65)):
                self._missing_since = None
                return scene
            if scene is not None and scene.screen=="atlas" and "atlas" in scene.signals:
                self.requested=False
                self._missing_since=None
                return scene
            if scene is not None and scene.screen == "hideout" and scene.inventory_closed and not detail:
                now = time.monotonic()
                if self._missing_since is None:
                    self._missing_since = now
                elif now - self._missing_since >= 2.:
                    self.requested = False
                    self._missing_since = None
                    return scene
            else:
                self._missing_since = None
            return None
        self._missing_since = None
        self.points=observation.points
        self.allocated+=int(observation.verified)
        targets=tuple(Target("unread",p) for p in observation.inspect_points)
        if observation.allocate_point:
            targets+=(Target("atlas_allocate",observation.allocate_point),)
        flags=("atlas_point_verified",) if observation.verified else ()
        if self.pending is None:
            flags+=("atlas_close_ready",)
        elif (self.pending is not None and self._pending_since is not None and
              time.monotonic()-self._pending_since >= 2. and not self.confirmations):
            flags+=("atlas_close_ready",)
        if close and "atlas_close_ready" in flags:
            targets+=(Target("close",close),)
        return Scene("atlas_tree",targets,signals=flags)

    def _leave_panel(self):
        self.last = self.offered = None
        self.confirmations = 0
        self.interrupted = self.pending is not None

    def accepted(self, point):
        if self.offered is None or point != self.offered[0] or self.pending is not None:
            return False
        self.pending = self.offered
        self._pending_since = time.monotonic()
        self._unsent_allocation = self.pending
        self.last = self.offered = None
        self.confirmations = 0
        return True

    def cancel_unsent(self):
        if self.pending is None or self.pending is not self._unsent_allocation:
            return False
        self.pending = self._unsent_allocation = self.last = self.offered = None
        self._pending_since = None
        self.interrupted = False
        self.confirmations = 0
        return True

    def observe(self, frame, rows, cursor=None, *, short_title=False):
        self._unsent_allocation = None
        quest = next(
            (
                "선도자 탑으로 이동하기"
                for r in rows
                if r["x"] >= 680 and 85 <= r["y"] < 485 and "선도자탑으로이동하기" in _text(r)
            ),
            "",
        )
        titles = [r for r in rows if _text(r) in _TITLES or _text(r) in _OPEN
                  or (short_title and _short_title(r))]
        if (
            len(titles) != 1
            or any(_passive_or_refund_header(r) for r in rows if r["y"] < 65)
            or frame is None
            or frame.shape != (576, 960, 3)
        ):
            self._leave_panel()
            return AtlasObservation(quest=quest)
        title = titles[0]
        link = _text(title) in _OPEN or _center(title)[1] > 65 or not 220 <= _center(title)[0] <= 740
        reads = [int(m[1]) for r in rows if r["y"] < 95 and (m := _POINTS.fullmatch(_text(r)))]
        points = reads[0] if len(reads) == 1 and 0 <= reads[0] <= 75 else None
        if not link and not points and self.pending is None:
            self.last = self.offered = None
            return AtlasObservation(tree_open=True, points=points, quest=quest)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        contours = cv2.findContours(cv2.Canny(gray, 35, 92), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        boxes = _boxes(contours)
        if link:
            self._leave_panel()
            framed = any(
                _inside(title, box)
                and title["w"] <= box[2] <= title["w"] + 42
                and title["h"] <= box[3] <= title["h"] + 19
                for box in boxes
            )
            button = _center(title) if framed and _text(title) in _OPEN else None
            if framed and button is None and cursor is not None:
                tx, ty = _center(title)
                near = abs(cursor[0] - tx) < title["w"] / 2 + 35 and abs(cursor[1] - ty) < 42
                for x, y, w, h in boxes:
                    if (
                        near
                        and 14 <= w <= 42
                        and 14 <= h <= 42
                        and not _inside(title, (x, y, w, h))
                        and x < cursor[0] < x + w
                        and y < cursor[1] < y + h
                    ):
                        button = tuple(cursor)
                        break
            return AtlasObservation(open_point=button, quest=quest)
        nodes, gold = _nodes(frame, contours)
        links = _linked(nodes, gold)
        active = {pt for pt, (_, lit) in nodes.items() if lit}
        candidate = None
        if (
            points
            and cursor is not None
            and self.pending is None
            and not any(_VETO.search(_text(r)) for r in rows)
        ):
            hovered = [pt for pt in links if np.linalg.norm(np.subtract(pt, cursor)) <= nodes[pt][0]]
            if len(hovered) == 1:
                pt = hovered[0]
                for box in boxes:
                    x, y, w, h = box
                    if (
                        w < 88
                        or h < 32
                        or not (x - 40 <= pt[0] <= x + w + 40 and y - 42 <= pt[1] <= y + h + 42)
                    ):
                        continue
                    if x <= pt[0] <= x + w and y <= pt[1] <= y + h:
                        continue
                    lines = [_text(r) for r in rows if _inside(r, box)]
                    if any(_SUPPLY.fullmatch(line) for line in lines) and any(
                        line in _ALLOCATE for line in lines
                    ):
                        signature = _icon_pattern(gray, pt, nodes[pt][0])
                        if signature is not None:
                            candidate = (pt, points, tuple(sorted(links[pt])), signature)
                        break
        self.offered = candidate if candidate is not None and candidate == self.last else None
        self.last = candidate
        verified = False
        if self.pending:
            pt, before, neighbors, signature = self.pending
            pattern = _icon_pattern(gray, pt, nodes[pt][0]) if pt in active else None
            match = (
                points == before - 1
                and pattern is not None
                and (signature ^ pattern).bit_count() <= 2
                and set(neighbors).issubset(active)
            )
            self.confirmations = self.confirmations + 1 if match else 0
            if self.confirmations >= 2:
                self.pending = None
                self.confirmations = 0
                verified = not self.interrupted
                self.interrupted = False
        return AtlasObservation(
            True,
            points,
            inspect_points=tuple(sorted(links)) if points and self.pending is None else (),
            allocate_point=self.offered[0] if self.offered else None,
            quest=quest,
            verified=verified,
        )
