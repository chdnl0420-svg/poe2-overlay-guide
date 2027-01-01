import hashlib
import json
import math
import os
from dataclasses import replace
from pathlib import Path
import re
from uuid import uuid4

import cv2
import numpy as np


_WAYSTONE_LEVELS = (65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80)
_SHOP_NAMES = {"아이템구입및판매","구매및판매","아이템구매및판매","구매또는판매","buyorsellitems"}


def strict_waystone_level(lines,tier):
    if type(tier) is not int or not 1 <= tier <= len(_WAYSTONE_LEVELS):
        return None
    from .vision_score_scene import _tooltip_level, waystone_tier
    texts = [r["text"] if isinstance(r,dict) else r for r in lines]
    levels = {level for text in texts if (level := _tooltip_level(text)) is not None}
    expected = _WAYSTONE_LEVELS[tier-1]
    return expected if levels == {expected} and waystone_tier(texts) == tier else None


def parse_gold_price(cost_rows):
    texts = [r["text"] if isinstance(r, dict) else r for r in cost_rows]
    if len(texts) != 1 or not isinstance(texts[0], str):
        return None
    m = re.fullmatch(r"(?:비용|가격|cost|price)\s*[:：]\s*([1-9]\d{0,2}(?:(?:,\d{3})+|(?:\.\d{3})+)|[1-9]\d*)\s*(?:골드|금화|gold)", texts[0].strip(), re.I)
    return int(re.sub(r"[.,]", "", m[1])) if m else None


def stash_t1_count(raw):
    slot = stash_tier_slot(raw,1)
    return slot[1] if slot else None


from .vision_score_scene import _stash_glyphs, has_map_stash_anchors as _stash_anchors


_ZERO_GLYPH = np.array([list(row) for row in (
    "000010000", "001111100", "011101110", "011000110", "110000011", "110000011",
    "110000011", "110000011", "110000011", "011000110", "011000110", "001111100", "000010000",
)], dtype=np.uint8)
_ONE_GLYPH = np.array([list(r) for r in (
    "011100", "111100", "111100", "101100", "001100", "001100",
    "001100", "001100", "001100", "001100", "111111",
)], dtype=np.uint8)


def _stash_slot_count(raw, tier, reader=None):
    row, col = divmod(tier - 1, 8)
    x, y = 48 + round(87.8 * col), 172 + 81 * row
    h, w = raw.shape[:2]
    digits = [d for d in _stash_glyphs(raw, x, y, 51, 43) if 9 <= d.shape[0] <= 15 and d.shape[1] >= 4]
    count = None
    if len(digits) == 1:
        digit = digits[0]
        for value, glyph in enumerate((_ZERO_GLYPH, _ONE_GLYPH)):
            if digit.shape == glyph.shape and np.count_nonzero(digit != glyph) <= 3:
                count = value
                break
        if count is None and 10 <= digit.shape[0] <= 15 and 4 <= digit.shape[1] <= 11:
            z_cmp = cv2.resize(digit, (_ZERO_GLYPH.shape[1], _ZERO_GLYPH.shape[0]), interpolation=cv2.INTER_NEAREST)
            o_cmp = cv2.resize(digit, (_ONE_GLYPH.shape[1], _ONE_GLYPH.shape[0]), interpolation=cv2.INTER_NEAREST)
            z_acc = float(np.mean(z_cmp == _ZERO_GLYPH))
            o_acc = float(np.mean(o_cmp == _ONE_GLYPH))
            if digit.shape[1] >= 7 and z_acc >= .74 and z_acc - o_acc >= .20:
                count = 0
            elif digit.shape[1] <= 7 and o_acc >= .68 and o_acc - z_acc >= .15:
                count = 1
    if count is None and reader is not None:
        crop = raw[round(y * h / 1351):round((y + 43) * h / 1351), round(x * w / 2560):round((x + 51) * w / 2560)]
        readings = [reader.read_text(crop, scale) for scale in (3., 5.)]
        if all(len(r) == 1 and re.fullmatch(r"[1-9]\d{0,2}", r[0]["text"].strip()) for r in readings):
            if readings[0][0]["text"].strip() == readings[1][0]["text"].strip():
                count = int(readings[0][0]["text"])
    return count


def stash_tier_counts(raw, reader=None):
    if not _stash_anchors(raw):
        return None
    counts = {}
    for tier in range(1, 17):
        val = _stash_slot_count(raw, tier, reader)
        if val is not None:
            counts[tier] = val
    return counts


def _tier_slot_point(tier):
    row, col = divmod(tier - 1, 8)
    x, y = 48 + round(87.8 * col), 172 + 81 * row
    return (round((x + 61) * 960 / 2560), round((y + 55) * 576 / 1351))


def visible_tier_tabs(raw):
    counts=stash_tier_counts(raw)
    if not counts:
        return ()
    h,w=raw.shape[:2]
    sx,sy=w/960.,h/576.
    result=[]
    for tier,count in counts.items():
        if not count:
            continue
        x,y=_tier_slot_point(tier)
        left,top=round((x-9)*sx),round((y-7)*sy)
        crop=raw[top:round((y+7)*sy),left:round((x+9)*sx)]
        b,g,r=cv2.split(crop)
        ink=(r>130)&((g>103)|(r.astype(np.int16)>g.astype(np.int16)+55))
        components=cv2.connectedComponentsWithStats(ink.astype(np.uint8))[2][1:]
        glyphs=[(i,j,i+width,j+height) for i,j,width,height,area in components.tolist()
                if 4.5*sy<=height<=7*sy and 0<width<7*sx and area>=5*sy]
        if not glyphs:
            continue
        if tier<=3 and len(glyphs)!=tier:
            continue
        px=round((left+(min(t[0]for t in glyphs)+max(t[2]for t in glyphs))/2)/sx)
        py=round((top+(min(t[1]for t in glyphs)+max(t[3]for t in glyphs))/2)/sy)
        if abs(px-x)<=3 and abs(py-y)<=2:
            result.append(((px,py),tier))
    return tuple(result)


def stash_tier_slot(raw,tier,reader=None,cursor=None):
    if type(tier) is not int or not 1 <= tier <= 16 or not _stash_anchors(raw):
        return None
    point = _tier_slot_point(tier)
    count = _stash_slot_count(raw, tier, reader)
    selected = None
    if reader is not None and cursor and count:
        if any(max(abs(a-b) for a,b in zip(cursor,p)) <= 5 for p in _stash_contents(reader)):
            shown = reader.item_tier(reader.frame,cursor)
            if shown:
                selected = shown == tier
    return point,count,selected


def _unique_point(rows, names, bounds):
    points = []
    for row in rows:
        if "".join(row["text"].split()).casefold() not in names:
            continue
        x,y = round(row["x"]+row["w"]/2), round(row["y"]+row["h"]/2)
        if bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3] and 7 <= row["h"] <= 22:
            points.append((x,y))
    return points[0] if len(points) == 1 else None


def doryani_target(frame, reader, cache=None, captured=0.):
    if frame is None or frame.ndim != 3 or frame.shape[0] < 450 or frame.shape[1] < 910:
        return None
    names = {"도리아니", "doryani"}
    point = None
    candidates = {}
    views = [frame]
    if frame is getattr(reader,"frame",None) and reader.original is not None and reader.original.shape[0]>576:
        views.append(cv2.resize(reader.original,(960,576),interpolation=cv2.INTER_AREA))
    for view in views:
        if view.ndim != 3 or view.shape[0] < 450 or view.shape[1] < 910:
            continue
        area = view[41:430,70:885]
        ink = cv2.inRange(cv2.cvtColor(area,cv2.COLOR_BGR2HSV),(0,0,104),(180,98,255))
        blobs = cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((3,5),np.uint8))
        for left,top,w,h,n in cv2.connectedComponentsWithStats(blobs)[2][1:]:
            if not (20<=w<=35 and 7<=h<=12 and n>.42*w*h):
                continue
            x,y = int(70+left+w//2),int(41+top+h//2)
            if not (65<=x<=890 and 45<=y<=435):
                continue
            crop = view[y-6:y+7,x-19:x+20]
            if crop.shape[:2] != (13,39):
                continue
            plate = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
            if min((plate[:2]<64).mean(),(plate[-3:-1]<64).mean())>=.82 and np.count_nonzero(plate>125)>=16:
                half = int(w//2 + (8 if w<24 else 9))
                candidates[(x,y)] = max(candidates.get((x,y),0),half)
    for (x,y),half in sorted(candidates.items()):
        if len(candidates) == 1 and cache is not None and cache.vendor_plate is not None:
            at,old,template = cache.vendor_plate
            if (0 <= captured-at <= .75 and old==(x,y)
                    and np.array_equal(template,frame[y-6:y+7,x-19:x+20])):
                return old
        box = (max(0,x-half),max(0,y-7),min(frame.shape[1],x+half),min(frame.shape[0],y+7))
        lines = [reader.region(frame,box,scale) for scale in (3.,4.)]
        if any(len(line)!=1 for line in lines):
            continue
        labels = {"".join(line[0]["text"].split()).casefold() for line in lines}
        if len(labels)==1 and labels.issubset(names):
            if point is not None and math.dist(point,(x,y))>3:
                return None
            point = (x,y)
    if point is None:
        return None
    x,y = point
    if cache is not None:
        cache.vendor_plate = (captured,point,frame[y-6:y+7,x-19:x+20].copy())
    return point


class WaystoneSupply:
    def __init__(self, training_root):
        self.path = Path(training_root) / "waystone_supply_v1.json"
        self.pending = self.path.exists()
        self._tier = 1
        self.portal_available = False
        self.zone = ""
        self.hub_zone = ""
        self.last_frame = -math.inf
        self.shop_empty_at = -math.inf
        self.shop_empty_tier = None
        self.stash_counts = None
        self._stash_slot_cache = None
        self.bag_count = None
        self._hub_memory = None
        self._reset()

    @property
    def tier(self):
        return self._tier

    @tier.setter
    def tier(self,value):
        tier = value if type(value) is int and 1 <= value <= 16 else None
        if tier != self._tier:
            self._tier = tier
            self.stash_counts = None
            self._stash_slot_cache = None
            self.bag_count = None
            self._hub_memory = None
            self._reset()

    def _reset(self, *, keep_bag=False, keep_hub=False):
        self.closing_shop = False
        if not keep_hub:
            self.stash_at = self.device_at = -math.inf
            self.hub_zone = ""
            self._stash_slot_cache = None
        self.stash_seen = self.device_seen = self.received = 0
        self.quote = None
        self.armed_at = -math.inf
        self.dialog_at = self.dialog_entered_at = self.shop_at = self.shop_entered_at = -math.inf
        self.shop_empty_seen = 0
        self.vendor_plate = None
        self.shelf = None
        self.verified_body = None
        self.stash_tab_offer = self.stash_tab_ack = None
        self.seen_shop_tiers = {}
        self.slot_occupied = False
        if not keep_bag and not keep_hub:
            self.bag_readings = {}
            self.bag_count = None
            self.shop_empty_at = -math.inf
            self.shop_empty_tier = None
        elif not keep_bag:
            self.bag_readings = {}
            self.bag_count = None
        self._unsent_receipt = None

    def _save_hub_memory(self):
        hub = self.zone or self.hub_zone
        if hub and hub.startswith("Hideout") and self.tier is not None and (
                self.stash_at >= 0 or self.device_at >= 0 or self.shop_empty_at >= 0):
            self._hub_memory = (hub, self.tier, self.stash_at, self.device_at, self.shop_empty_at, self.shop_empty_tier, self.last_frame)

    def _restore_hub_memory(self, zone, captured):
        mem = self._hub_memory
        if not mem or mem[0] != zone or mem[1] != self.tier:
            return
        _, _, stash_at, device_at, shop_empty_at, shop_empty_tier, saved_at = mem
        if not math.isfinite(captured) or captured - max(stash_at, shop_empty_at, saved_at) > 180.:
            self._hub_memory = None
            return
        self.hub_zone = zone
        self.stash_at = stash_at
        self.device_at = device_at
        self.shop_empty_at = shop_empty_at
        self.shop_empty_tier = shop_empty_tier
        self._hub_memory = None

    def shop_empty(self, captured):
        return self.shop_empty_tier == self.tier and 0 <= captured - self.shop_empty_at <= 180.

    def shop_opened(self, zone, captured):
        if self.zone == zone and 0 <= captured-self.dialog_at <= 1.5:
            self.shop_at = captured
            self.seen_shop_tiers.clear()

    def tier_tab_opened(self,zone,captured,point):
        offered = self.stash_tab_offer
        if (offered and offered[:3] == (zone,self.tier,tuple(point)) and 0 <= captured-offered[3] <= 1.5):
            self.stash_tab_ack = (zone,self.tier,captured)
            self.stash_counts = None

    def observe(self, screen, zone, captured, *, rows=(), bag_t1=None, stash_t1=None, slot_empty=None,
                bag_free=None, gold=None, tier=None, level=None, price_gold=None, other_cost=False,
                item_point=None, map_tab_active=False, merchant_confirmed=False, purchase_tab=False,
                quantity=None, bag_target_count=None, stash_target_count=None, count_tier=None,
                leave_only=False):
        from .vision_score_scene import Target
        if not math.isfinite(captured) or captured <= self.last_frame:
            return ()
        if zone != self.zone:
            same_hub = bool(zone and zone.startswith("Hideout") and self.hub_zone == zone)
            if not same_hub:
                self._save_hub_memory()
                self.stash_counts = None
            self._reset(keep_bag=same_hub, keep_hub=same_hub)
            self.zone = zone
            if zone and zone.startswith("Hideout"):
                self.hub_zone = zone
        elif captured-self.last_frame > 3.:
            self.stash_seen = self.device_seen = self.received = self.shop_empty_seen = 0
            self.quote = None
        self.last_frame = captured
        if zone and zone.startswith("Hideout") and not self.hub_zone:
            self.hub_zone = zone
        if self.shop_empty_at >= 0 and (captured - self.shop_empty_at > 180. or self.shop_empty_tier != self.tier):
            self.shop_empty_at = -math.inf
            self.shop_empty_tier = None
        if screen != "vendor_dialog":
            self.dialog_entered_at = -math.inf
        elif self.dialog_entered_at < 0:
            self.dialog_entered_at = captured
        if screen!="vendor":
            self.shelf = None
            self.verified_body = None
            self.shop_entered_at = -math.inf
            self.shop_empty_seen = 0
        if not zone or not zone.startswith("Hideout") or self.tier is None:
            return ()
        if self.tier != 1 or bag_target_count is not None:
            bag_t1 = bag_target_count
        if self.tier != 1 or stash_target_count is not None:
            stash_t1 = stash_target_count
        if type(bag_t1) is int:
            self.bag_count = (self.tier, bag_t1)
        if self.pending:
            had_pending = True
            self._reconcile(zone, bag_t1, gold, screen == "vendor" and merchant_confirmed is True and purchase_tab is True,
                            self.tier if count_tier is None else count_tier)
            if not self.pending and had_pending:
                self.stash_counts = None
            return ()
        if self.portal_available:
            self.quote = None
            self.armed_at = -math.inf
            if screen != "vendor_dialog":
                return ()
        if type(bag_t1) is int and bag_t1 > 0:
            self._reset(keep_bag=True)
            return ()
        if screen == "atlas" and slot_empty is False:
            self.device_at = -math.inf
            self.slot_occupied = True
        elif screen == "atlas" and slot_empty is True:
            self.slot_occupied = False
        if screen == "stash" and type(stash_t1) is int and stash_t1 > 0:
            self.stash_at = -math.inf
        device_empty = screen == "atlas" and slot_empty is True
        stash_empty = (screen == "stash" and map_tab_active is True and type(stash_t1) is int and stash_t1 == 0
                       and type(bag_t1) is int and bag_t1 == 0)
        self.device_seen = self.device_seen + 1 if device_empty else 0
        self.stash_seen = self.stash_seen + 1 if stash_empty else 0
        if self.device_seen >= 1:
            self.device_at = captured
        if self.stash_seen >= 1:
            self.stash_at = captured
        last_quote, self.quote = self.quote, None
        self.armed_at = -math.inf
        if captured - self.stash_at > 180. and screen != "vendor_dialog":
            return ()
        if screen == "hideout":
            if self.shop_empty(captured):
                return ()
            point = _unique_point(rows, {"도리아니", "doryani"}, (65,45,890,435))
            return (Target("supply_vendor", point),) if point else ()
        if screen == "vendor_dialog" and merchant_confirmed is True:
            leave = _unique_point(rows, {"떠나기", "leave"}, (65,50,890,565))
            shop = _unique_point(rows, _SHOP_NAMES, (65,50,890,538))
            stalled = self.dialog_entered_at >= 0 and captured - self.dialog_entered_at >= 8.
            need_shop = (not leave_only and not self.portal_available and not self.shop_empty(captured)
                         and captured - self.stash_at <= 180.)
            if need_shop:
                if shop and stalled and leave:
                    return (Target("supply_shop", shop), Target("close", leave))
                if shop:
                    return (Target("supply_shop", shop),)
                return (Target("close", leave),) if (stalled and leave) else ()
            return (Target("close", leave),) if leave else ()
        if (self.portal_available or captured - self.stash_at > 180. or screen != "vendor"
                or merchant_confirmed is not True or purchase_tab is not True or
                other_cost is not False or captured - self.device_at > 180. or
                not all(type(v) is int for v in (tier,level,quantity,bag_t1,bag_free,gold,price_gold)) or
                (tier,level,quantity,bag_t1) != (self.tier,_WAYSTONE_LEVELS[self.tier-1],1,0) or
                not 1 <= bag_free <= 60 or not 0 < price_gold <= gold or
                not isinstance(item_point,(list,tuple)) or len(item_point) != 2 or
                not all(type(v) is int for v in item_point) or not (10 <= item_point[0] <= 470 and 55 <= item_point[1] <= 445)):
            return ()
        self.quote = (zone, tuple(item_point), gold, price_gold,tier,level)
        if self.quote != last_quote:
            return ()
        self.armed_at = captured
        return (Target("buy_t1", tuple(item_point)),)

    def begin_purchase(self, zone, captured, point):
        if (self.pending or self.portal_available or self.quote is None or not isinstance(point,(list,tuple)) or
                self.quote[:2] != (zone,tuple(point)) or not 0 <= captured-self.armed_at < .85):
            return False
        _,_,gold,price,tier,level = self.quote
        purchase_id = uuid4().hex
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("x", encoding="utf8") as out:
                json.dump(dict(zone=zone, gold=gold, price=price,tier=tier,level=level,purchase_id=purchase_id),out)
                out.flush()
                os.fsync(out.fileno())
        except OSError:
            self.pending = self.path.exists()
            return False
        self.pending = True
        self._unsent_receipt = purchase_id
        self.received = 0
        return True

    def cancel_unsent(self):
        if not self.pending or self._unsent_receipt is None:
            return False
        try:
            receipt = json.loads(self.path.read_text(encoding="utf8"))
            if receipt.get("purchase_id") != self._unsent_receipt:
                return False
            self.path.unlink()
        except (OSError,ValueError,AttributeError):
            return False
        self.pending = False
        self._unsent_receipt = self.quote = None
        self.received = 0
        self.armed_at = -math.inf
        return True

    def _reconcile(self, zone, count, gold, vendor,count_tier):
        self._unsent_receipt = None
        try:
            receipt = json.loads(self.path.read_text(encoding="utf8"))
            paid = (vendor and receipt["zone"] == zone and receipt.get("tier",1) == count_tier and
                    type(count) is int and count == 1 and
                    type(gold) is int and gold == receipt["gold"] - receipt["price"])
            self.received = self.received + 1 if paid else 0
            if self.received >= 2:
                self.path.unlink()
                self.pending = False
                self._reset()
                self.closing_shop = count_tier == self.tier
        except (OSError, ValueError, TypeError, KeyError):
            self.received = 0


def _occupied_cells(raw,xs,ys):
    h,w = raw.shape[:2]
    return tuple((round((int(x)+int(x2))*480/w),round((int(y)+int(y2))*288/h))
                 for y,y2 in zip(ys,ys[1:]) for x,x2 in zip(xs,xs[1:])
                 if np.max(raw[y+4:y2-4,x+4:x2-4]) >= 30)


def _inspected_item(reader,frame,cursor):
    tier = reader.item_tier(frame,cursor)
    if tier:
        return tier
    x,y = cursor
    box = (max(0,x-122),max(12,y-190),min(960,x+122),min(575,y+2))
    types = r"(?:아이템\s*(?:종류|유형)|아이템\s*클래스|item\s*class)\s*[:：]\s*(.+)"
    for scale in (4.,2.):
        texts = [r["text"].strip() for r in reader.region(frame,box,scale)]
        kinds = [m[1].strip() for text in texts if (m:=re.fullmatch(types,text,re.I))]
        if (len(kinds)!=1 or not kinds[0] or
                any(re.search(r"경로석|waystone",line,re.I) for line in texts)):
            return None
    return 0


def confirmed_empty_bag(native,frame,tier):
    from types import SimpleNamespace
    from .vision_score_scene import paired_storage_panels, _confirmation_visible, _bag_occupied_cells
    from ui_header_detector import detect_ui_headers
    if (not isinstance(native,np.ndarray) or native.ndim!=3 or native.shape[0]<1080
            or not paired_storage_panels(frame) or _confirmation_visible(frame)):
        return False
    result=_bag_stock(SimpleNamespace(original=native),frame,None,tier)
    if result!=(0,60,()) or _bag_occupied_cells(native):
        return False
    headers=detect_ui_headers(native)
    return headers.visible_panels=={"stash","inventory"} and all(
        headers.scores.get(key,0.)>=.8 for key in ("stash","inventory"))


def _bag_stock(reader, frame, cursor, desired=1, supply=None):
    from .vision_score_scene import _grid_axis, _tier_marks
    raw = reader.original
    h,w = raw.shape[:2]
    pitch = h * .0486
    g = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    xs = _grid_axis(g[round(h*.57):round(h*.78)].mean(0),w*.683,pitch,12)
    ys = _grid_axis(g[:,round(w*.696):round(w*.98)].mean(1),h*.55,pitch,5)
    points = _tier_marks(raw,xs,ys,pitch,12)
    if points is None:
        return None,None,()
    occupied = _occupied_cells(raw,xs,ys)
    free = 60-len(occupied)
    if desired != 1:
        points = occupied
    if supply is not None:
        current = {}
        for y,y2 in zip(ys,ys[1:]):
            for x,x2 in zip(xs,xs[1:]):
                center = (round((int(x)+int(x2))*480/w),round((int(y)+int(y2))*288/h))
                if center in points:
                    tile = raw[y+6:y2-6,x+6:x2-6]
                    current[center] = cv2.resize(tile,(16,16),interpolation=cv2.INTER_AREA).tobytes()
        if cursor:
            cell = next((p for p in current if max(abs(a-b) for a,b in zip(cursor,p)) <= 6),None)
            if cell:
                value = _inspected_item(reader,frame,cursor)
                if value is not None:
                    supply.bag_readings[cell] = (current[cell], value)
        known = {p:supply.bag_readings[p][1] for p,stamp in current.items()
                 if p in supply.bag_readings and supply.bag_readings[p][0] == stamp}
        unknown = tuple(p for p in current if p not in known)
        matched = sum(t == desired for t in known.values())
        if not unknown or matched > 0:
            return matched,int(free),()
        return None,int(free),unknown
    if not points:
        return 0,int(free),()
    if len(points) == 1 and cursor and max(abs(a-b) for a,b in zip(cursor,points[0])) <= 6:
        tier = reader.item_tier(frame,cursor)
        if tier:
            return int(tier == desired),int(free),points
    return None,int(free),points


def _absolute_rows(reader,frame,box):
    return [dict(r,x=box[0]+r["x"],y=box[1]+r["y"]) for r in reader.region(frame,box,4.)]


def _dialog_panel_anchor(frame):
    from .vision_score_scene import _glyph
    name = _glyph(38,"0 0 0 7e7911008 400929008 400905008 407905808 7e4105008 4121008 7d391c8 ff0101008 101008 0 0")
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    scores = cv2.matchTemplate(cv2.threshold(gray,88,255,cv2.THRESH_BINARY)[1],name,cv2.TM_CCOEFF_NORMED)
    _,confidence,_,(x,y) = cv2.minMaxLoc(scores)
    if confidence < .58:
        low = cv2.matchTemplate(cv2.threshold(gray,60,255,cv2.THRESH_BINARY)[1],name,cv2.TM_CCOEFF_NORMED)
        _,conf_low,_,loc_low = cv2.minMaxLoc(low)
        if conf_low > confidence:
            confidence,(x,y) = conf_low,loc_low
    framed=False
    if confidence>=.58 and 119<=x<=800 and 35<=y<=413:
        panel=gray[y:y+163,x-119:x+145].astype(np.int16)
        edges=(np.abs(np.diff(panel,axis=0))>8).mean(axis=1)
        framed=(edges[21:27].max()>=.70 and edges[153:162].max()>=.70
                and np.count_nonzero(edges[153:162]>=.59)>=2
                and np.mean(panel[40:141,11:255]<55)>.86)
    return framed, int(x), int(y)


def _generic_npc_leave_point(reader, frame):
    from .inventory import _dialog_exit_point
    framed, x, y = _dialog_panel_anchor(frame)
    if framed:
        box = x + 55, y + 81, min(960, x + 160), min(576, y + 155)
        rows = _absolute_rows(reader, frame, box)
        leave = _unique_point(rows, {"떠나기", "leave"}, (x + 126, y + 138, x + 142, y + 150))
        if leave:
            check = [dict(r, x=r["x"] + box[0], y=r["y"] + box[1]) for r in reader.region(frame, box, 3.)]
            second_leave = _unique_point(check, {"떠나기", "leave"}, box)
            if second_leave and math.dist(leave, second_leave) <= 3:
                return leave
    pt = _dialog_exit_point(frame)
    if pt is not None:
        box = max(0, pt[0] - 48), max(0, pt[1] - 18), min(960, pt[0] + 48), min(576, pt[1] + 18)
        rows = _absolute_rows(reader, frame, box)
        return _unique_point(rows, {"떠나기", "leave"}, box)
    return None


def _dialog_rows(reader,frame):
    from .inventory import _dialog_exit_point
    framed, x, y = _dialog_panel_anchor(frame)
    if framed:
        title = _absolute_rows(reader,frame,(x-9,y-7,x+49,y+22))
        speaker = _unique_point(title,{"도리아니"},(x+13,y+1,x+25,y+14))
        if not speaker:
            title = [dict(r,x=r["x"]+x-9,y=r["y"]+y-7) for r in reader.region(frame,(x-9,y-7,x+49,y+22),3.)]
            speaker = _unique_point(title,{"도리아니"},(x+13,y+1,x+25,y+14))
        if not speaker:
            return None
        box=x+55,y+81,x+160,y+155
        rows=_absolute_rows(reader,frame,box)
        shop=_unique_point(rows,_SHOP_NAMES,(x+105,y+113,x+120,y+124))
        leave=_unique_point(rows,{"떠나기"},(x+126,y+138,x+142,y+150))
        if not leave:
            return None
        check=[dict(r,x=r["x"]+box[0],y=r["y"]+box[1]) for r in reader.region(frame,box,3.)]
        second_leave=_unique_point(check,{"떠나기"},box)
        if not second_leave or math.dist(leave,second_leave)>3:
            return None
        if shop and 20<=leave[1]-shop[1]<=30:
            second=_unique_point(check,_SHOP_NAMES,box)
            if second and math.dist(shop,second)<=2:
                return title+rows
        return [r for r in title+rows if "".join(r["text"].split()).casefold() in {"도리아니","떠나기"}]
    if _dialog_exit_point(frame) is None:
        return ()
    box = (200,76,764,485)
    rows = _absolute_rows(reader,frame,box)
    speaker = _unique_point(rows,{"도리아니","doryani"},box)
    shop = _unique_point(rows,_SHOP_NAMES,box)
    if speaker and shop and abs(speaker[0]-shop[0]) <= 125 and 10 <= shop[1]-speaker[1] <= 200:
        return rows
    return ()


def _bag_gold(reader,frame):
    coin = cv2.cvtColor(frame[463:477,654:671],cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(coin,(8,51,54),(35,255,255)) > 0
    glyph = (0,0,0x1c0,0x1e0,0x1c0,0xbe0,0xfe0,0x6f8,0x1f8,0xf8,0,0,0,0)
    reference = ((np.array(glyph)[:,None] >> np.arange(16,-1,-1)) & 1).astype(bool)
    if np.count_nonzero(mask != reference) > 12:
        return None
    rows = reader.region(frame,(670,456,716,485),4.)
    if len(rows) != 1:
        return None
    m = re.fullmatch(r"(0|[1-9]\d{0,2}(?:(?:,\d{3})+|(?:\.\d{3})+)|[1-9]\d{0,7})", rows[0]["text"].strip())
    return int(re.sub(r"[.,]", "", m[1])) if m else None


_DORYANI_PORTRAIT = np.frombuffer(bytes.fromhex(
    "e9da08335c449db766097bbe51b7f80447ee0c81ac5a7212184099154b15cd36"
    "98fcd13af4d690c105fca30acdc65e170160522d7d8e6fa91c932f920ff9eb9f"
    "53557d5cc67b6060ef7f699c8347665aa3f949f6891caf2b5eb192a17cf7c6c4"
),dtype=np.uint8)


_DORYANI_HELM = np.frombuffer(bytes.fromhex(
    "5cc98d24388d9d8f4239f82ca01a9db202248526d916f79a7b291f50091d51bd"
    "901a23bbff76fd5a078e08b630de0e36b6c5554c280509c1043a6fab9b77efd4"
    "9d3c3af04e32cd4070dbb715c312baceaaa5c2cfe225830a0ed096acba968105"
),dtype=np.uint8)


def _combined_shop(reader,frame,covered=False):
    from .skill_bar import fingerprints
    from .panels import close_point
    if (reader.frame is not frame or frame.shape!=(576,960,3)
            or not close_point(frame,475,105) or not close_point(frame,944,36)):
        return False
    face=fingerprints([frame[41:61,197:217]])[0]
    if cv2.norm(face,_DORYANI_PORTRAIT,cv2.NORM_HAMMING)>10:
        if not covered or cv2.norm(fingerprints([frame[15:35,197:217]])[0],_DORYANI_HELM,cv2.NORM_HAMMING)>32:
            return False
    for scale in (3.,4.):
        title=reader.region(frame,(295,104,354,117),scale)
        if len(title)!=1 or "".join(title[0]["text"].split())!="구매또는판매":
            return False
    return True


def _vendor_stock(reader,frame,desired=1,*,combined=False):
    from .vision_score_scene import _grid_axis, _tier_marks
    raw = reader.original
    h,w = raw.shape[:2]
    pitch = h * .0486
    g = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    if combined:
        xs=_grid_axis(g[round(h*.263):round(h*.785)].mean(0),w*.183, pitch,12)
        ys=_grid_axis(g[:,round(w*.1875):round(w*.488)].mean(1),h*.255, pitch,11)
        if (xs is None or ys is None or abs(xs[0]/w-.183)>.005 or abs(ys[0]/h-.255)>.006
                or xs[-1]>w*.50 or ys[-1]>h*.81):
            return ()
        return _tier_marks(raw,xs,ys,pitch,12) or ()
    xs = _grid_axis(g[round(h*.23):round(h*.55)].mean(0),w*.02,pitch,12)
    if xs is None or xs[-1] > w*.49:
        return ()
    horizontal = g[:,xs[0]:xs[-1]].mean(1)
    for start in np.arange(h*.12,h*.36,pitch*.65):
        ys = _grid_axis(horizontal,start,pitch,5)
        if ys is not None:
            marks = _tier_marks(raw,xs,ys,pitch,12) if desired == 1 else _occupied_cells(raw,xs,ys)
            if marks:
                return marks
    return ()


def _single_item_title(chip):
    title=chip[6:42].max(axis=2)
    return (not np.any(title[:34,20:158]>55) and not np.any(title[:34,370:506]>55)
            and np.count_nonzero(title[:,:158]>75)<=8 and np.count_nonzero(title[:,370:]>75)<=2)


def _parse_shop_amount(text):
    m = re.fullmatch(r"([1-9]\d{0,2}(?:(?:,\d{3})+|(?:\.\d{3})+)|[1-9]\d*)", text.strip())
    return int(re.sub(r"[.,]", "", m[1])) if m else None


def _native_t1_offer(reader,point):
    from .vision_score_scene import waystone_tier
    raw=reader.original
    x,y=point
    if raw.shape!=(1351,2560,3) or not (184<=x<=192 and 156<=y<=442):
        return {}
    cx,cy=round(x*2560/960),round(y*1351/576)
    area=raw[cy-300:cy-18,cx-263:cx+263]
    gray=cv2.cvtColor(area,cv2.COLOR_BGR2GRAY)
    edges=(gray[3:25]>60).sum(1)
    if edges.max()<500:
        return {}
    start=3+int(edges.argmax())
    chip=area[start:start+252]
    if not _single_item_title(chip):
        return {}
    if np.any(chip[199:245,10:215].max(axis=2)>75) or np.any(chip[199:245,346:516].max(axis=2)>75):
        return {}
    gold=cv2.inRange(cv2.cvtColor(chip[199:245,219:253],cv2.COLOR_BGR2HSV),(8,51,54),(35,255,255))
    if cv2.countNonZero(gold) < 160:
        return {}
    parsed_prices = set()
    levels_ok = 0
    for scale in (2.,3.):
        title=reader.read_text(chip[6:42,158:370],scale)
        level=reader.read_text(chip[48:85,181:353],scale)
        if len(title)!=1 or len(level)!=1 or waystone_tier([title[0]["text"]])!=1:
            return {}
        lv_txt="".join(level[0]["text"].lower().split())
        if strict_waystone_level(title+level,1)==65:
            levels_ok += 1
        elif not re.search(r"65$",lv_txt):
            return {}
        amount=reader.read_text(chip[201:244,254:346],scale)
        if len(amount) > 1:
            return {}
        if len(amount)==1 and (val := _parse_shop_amount(amount[0]["text"])) is not None:
            parsed_prices.add(val)
    if levels_ok < 1 or len(parsed_prices) != 1:
        return {}
    price = next(iter(parsed_prices))
    if not 1000 <= price <= 50000:
        return {}
    return dict(tier=1,level=65,quantity=1,price_gold=price,item_point=point)


def _single_t1_offer(reader,frame,point,cache=None):
    from .vision_score_scene import _glyph
    x,y=point
    if not (184<=x<=192 and 156<=y<=442):
        return {}
    cell=frame[y-12:y+12,x-11:x+11].astype(np.int16)
    if np.count_nonzero(cell[:,:,1]>cell[:,:,[0,2]].max(2)+8)<115:
        return {}
    if (getattr(reader,"frame",None) is frame and reader.original is not None
            and reader.original.shape==(1351,2560,3)):
        if not (np.array_equal(cv2.resize(reader.original,(960,576),interpolation=cv2.INTER_AREA),frame)
                or np.array_equal(cv2.resize(reader.original,(960,576)),frame)):
            return {}
        return _native_t1_offer(reader,point)
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    edge=gray[y-125:y-119,x-100:x+100]
    if (edge>60).sum(axis=1).max()<165:
        return {}
    band=gray[y-39:y-16,x-102:x+101]
    if np.any(band[:,:80]>55) or np.any(band[:,130:]>55):
        return {}
    coin=_glyph(17,"0 0 0 f0 f0 f0 7f0 7f0 37c fc 7c 0 0 0 0")
    digits=_glyph(26,"0 0 0 0 e294a0 824200 c06310 206310 204210 2a94a0 490840 0 0 0 0")
    gold=cv2.inRange(cv2.cvtColor(frame[y-35:y-20,x-20:x-3],cv2.COLOR_BGR2HSV),(8,51,54),(35,255,255))
    if np.count_nonzero(gold!=coin)>5 or np.count_nonzero((gray[y-35:y-20,x:x+26]>86)!=(digits>0))>4:
        return {}
    stamp=None
    if cache is not None and reader.frame is frame and reader.original is not None:
        h,w=reader.original.shape[:2]
        patch=reader.original[round((y-86)*h/576):round((y-39)*h/576),round((x-101)*w/960):round((x+101)*w/960)]
        stamp=(point,h,w,np.where(patch.max(2,keepdims=True)>55,patch,0).tobytes())
    for scale in (3.,4.):
        lines=reader.region(frame,(x-101,y-124,x+101,y-86),scale)
        if not stamp or cache.verified_body!=stamp:
            body=reader.region(frame,(x-101,y-86,x+101,y-39),scale)
            if len(body)!=3:
                return {}
            text=["".join(row["text"].split()) for row in body]
            if (not re.fullmatch(r"부활횟수[:：]5",text[0]) or not text[1].startswith("지도")
                    or "이동" not in text[1] or not text[2].startswith("경로석은한")
                    or re.search(r"\d|수량|가격|비용|골드|금화|화폐|구매|개당|에센스|오브|quantity|cost|price|gold",text[1]+text[2],re.I)
                    or any(abs(row["y"]-top)>3 or abs(row["w"]-width)>8
                           or abs(row["x"]+row["w"]/2-101)>6 or not 6<=row["h"]<=13
                           for row,top,width in zip(body,(1,19,32),(40,186,122)))):
                return {}
        amount=reader.region(frame,(x,y-38,x+29,y-18),scale)
        if (len(lines)!=2 or strict_waystone_level(lines,1)!=65 or len(amount)!=1
                or amount[0]["text"].strip()!="5,000"):
            return {}
    if stamp:
        cache.verified_body=stamp
    return dict(tier=1,level=65,quantity=1,price_gold=5000,item_point=point)


def _vendor_quote(reader,frame,point,desired=1):
    from .vision_score_scene import _tooltip_level
    if reader.item_tier(frame,point) != desired:
        return {}
    x,y = point
    box = (max(0,x-150),max(0,y-250),min(958,x+150),min(575,y+80))
    rows = _absolute_rows(reader,frame,box)
    lines = [r["text"] for r in rows]
    check = [r["text"] for r in reader.region(frame,box,2.)]
    if len(lines)!=4 or sorted("".join(t.split()) for t in lines)!=sorted("".join(t.split()) for t in check):
        return {}
    level = strict_waystone_level(lines,desired)
    if level is None:
        return {}
    names = [r for r in rows if re.fullmatch(rf"(?:경로석\({desired}등급\)|waystone\(tier{desired}\))","".join(r["text"].lower().split()))]
    levels = [r for r in rows if _tooltip_level(r["text"]) == level]
    cost = [r for r in rows if re.search(r"비용|가격|price|cost|골드|금화|gold|화폐|오브|orb|파편|shard",r["text"],re.I)]
    price = parse_gold_price(cost)
    quantities = [text for text in lines if re.search(r"세트|중첩|묶음|수량|stack|quantity|bundle",text,re.I)]
    if (len(names) != 1 or len(levels) != 1 or not price or len(quantities) != 1 or
            not re.fullmatch(r"(?:수량|quantity)\s*[:：]\s*1",quantities[0].strip(),re.I) or
            not names[0]["y"] <= levels[0]["y"] <= cost[0]["y"] or
            max(abs(names[0]["x"]-r["x"]) for r in (levels[0],cost[0])) > 100):
        return {}
    return dict(tier=desired,level=level,price_gold=price,quantity=1,item_point=point)


def _stash_contents(reader):
    from .vision_score_scene import _grid_axis
    raw = reader.original
    h,w = raw.shape[:2]
    pitch = h * .0452
    g = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    xs = _grid_axis(g[round(h*.34):round(h*.66)].mean(0), w*.02,pitch,12)
    ys = _grid_axis(g[:,round(w*.02):round(w*.306)].mean(1), h*.317,pitch,8)
    return _occupied_cells(raw,xs,ys) if xs is not None and ys is not None else ()


def _best_fallback_tier(desired, stash_counts=None, shop_tiers=None, bag_tiers=None):
    avail = set()
    for t, c in (stash_counts or {}).items():
        if type(t) is int and 1 <= t <= 16 and type(c) is int and c > 0:
            avail.add(t)
    for t in (shop_tiers or ()):
        if type(t) is int and 1 <= t <= 16:
            avail.add(t)
    for t in (bag_tiers or ()):
        if type(t) is int and 1 <= t <= 16:
            avail.add(t)
    if desired in avail or not avail:
        return None
    lower = max((t for t in avail if t < desired), default=None)
    return lower if lower is not None else min(avail)


def _with_bag_marked(scene):
    sigs = tuple(s for s in scene.signals if s != "bag_unmarked")
    if "bag_marked" not in sigs:
        sigs += ("bag_marked",)
    return replace(scene, signals=sigs)


def _without_bag_marked(scene, bag=None):
    sigs = tuple(s for s in scene.signals if s != "bag_marked")
    if bag == 0 and "bag_unmarked" not in sigs:
        sigs += ("bag_unmarked",)
    return replace(scene, signals=sigs) if sigs != scene.signals else scene


def _lower_stock(supply, items, point, tier, total, frame):
    if total != len(items):
        supply.seen_shop_tiers.clear()
        return None
    stamps = {p:cv2.resize(frame[p[1]-6:p[1]+7,p[0]-6:p[0]+7],(8,8)).tobytes() for p in items}
    if point in items and type(tier) is int and 1 <= tier <= 16:
        supply.seen_shop_tiers[point] = (stamps[point],tier)
    readings = [supply.seen_shop_tiers[p][1] if p in supply.seen_shop_tiers and
                supply.seen_shop_tiers[p][0] == stamps[p] else None for p in items]
    if not readings or any(t is None for t in readings) or supply.tier in readings:
        return None
    return max((t for t in readings if t<supply.tier),default=None)


def observe_supply_scene(supply,reader,frame,scene,cursor,detail,private_hub,zone,captured,*,device_confirmed=False,need_supply=True):
    from . import inventory
    from .vision_score_scene import Scene, Target, stash_border_only, landmark_offset
    chat = detail=="채팅 입력창"
    if (supply.tier is None or private_hub is not True or not zone or not zone.startswith("Hideout") or
            detail not in ("","메뉴 또는 패널","NPC 대화","채팅 입력창") or frame is not reader.frame or reader.original is None):
        supply.quote = None
        supply.armed_at = -math.inf
        if (supply.tier is not None and need_supply
                and not (private_hub is True and zone and zone.startswith("Hideout") and supply.hub_zone and zone != supply.hub_zone)):
            supply._save_hub_memory()
        else:
            supply._hub_memory = None
        supply._reset()
        supply.zone = ""
        return None if chat else scene
    if not need_supply and not supply.closing_shop and not supply.pending:
        supply._hub_memory = None
    elif supply._hub_memory is not None:
        if supply._hub_memory[0] != zone:
            supply._hub_memory = None
        else:
            supply._restore_hub_memory(zone, captured)
    screen = scene.screen if scene is not None else ""
    if (screen == "stash" and "non_personal_stash" in scene.signals) or (scene is not None and ("workbench_modal" in scene.signals or "pause_dismiss" in scene.signals)):
        supply.quote = None
        supply.armed_at = -math.inf
        return scene
    if chat:
        supply.quote = None
        supply.armed_at = -math.inf
        if zone!=supply.zone:
            supply._reset()
            supply.zone = zone
        if scene is not None and screen != "stash" and (
                "covered_title" in scene.signals or any(t.name == "close" for t in scene.targets)):
            return scene
        if (screen!="stash" or "personal" not in scene.signals or "covered" in scene.signals
                or not math.isfinite(captured) or captured<=supply.last_frame):
            return None
        close = [t.point for t in scene.targets if t.name=="close" and 282<=t.point[0]<344 and 23<=t.point[1]<54]
        if len(close)!=1 or not stash_border_only(frame,close[0]):
            return None
    if captured <= supply.last_frame:
        return scene
    def leave_dialog():
        if scene is None or screen in ("hideout", "vendor_dialog"):
            rows = _dialog_rows(reader, frame)
            if rows:
                targets = supply.observe("vendor_dialog", zone, captured, merchant_confirmed=True, rows=rows, leave_only=True)
                if targets:
                    supply.dialog_at = -math.inf
                    return Scene("vendor_dialog", targets)
            elif rows is None:
                leave_pt = _generic_npc_leave_point(reader, frame)
                return Scene("vendor_dialog", (Target("close", leave_pt),) if leave_pt else ())
            else:
                leave_pt = _generic_npc_leave_point(reader, frame)
                if leave_pt:
                    return Scene("vendor_dialog", (Target("close", leave_pt),))
        return None
    def purchased():
        close=(475,105) if _combined_shop(reader,frame) else inventory.vendor_close(frame)
        return Scene("vendor",(Target("close",close),),
                     signals=("supplied","purchase_verified",f"purchased_tier_{supply.tier}"))
    if supply.closing_shop:
        if zone != supply.zone:
            supply.closing_shop = False
            return scene
        if _combined_shop(reader,frame) or inventory.vendor_open(frame,{"inventory"}):
            supply.last_frame = captured
            return purchased()
        dialog = leave_dialog()
        if dialog is not None:
            if dialog.targets:
                supply.closing_shop = False
            return dialog
        if screen == "hideout" and scene.inventory_closed and not detail:
            supply.closing_shop = False
        return scene
    if (supply.portal_available or not need_supply) and not supply.pending:
        supply.quote = None
        supply.armed_at = -math.inf
        if not need_supply:
            supply._reset()
            supply.zone = ""
        dialog = leave_dialog()
        return dialog if dialog is not None else scene
    if screen == "atlas":
        selected = "selected" in scene.signals and not {"tier_incompatible","travel_only"}.intersection(scene.signals)
        empty_evidence = not {"slot_empty","bag_tier_mismatch","bag_unmarked"}.isdisjoint(scene.signals)
        empty = False if "occupied" in scene.signals else True if selected and empty_evidence else None
        supply.observe(screen,zone,captured,slot_empty=empty)
        return scene
    if screen == "stash" and "personal" in scene.signals:
        base_targets = tuple(t for t in scene.targets if not (chat and t.name != "close"))
        def with_options(extra=()):
            return tuple(dict.fromkeys((*extra,*base_targets)))
        cached_counts = (supply.stash_counts[2]
                         if (supply.stash_counts and supply.stash_counts[0] == zone
                             and 0 <= captured - supply.stash_counts[1] <= 8.)
                         else None)
        slot = stash_tier_slot(reader.original,supply.tier,reader,cursor)
        counts = cached_counts
        if slot is not None and slot[1] is not None:
            supply._stash_slot_cache = (zone, supply.tier, captured, slot[1])
        elif slot is None and counts is None:
            counts = stash_tier_counts(reader.original, reader)
            if counts is not None:
                supply.stash_counts = (zone, captured, counts)
        cached_slot = (supply._stash_slot_cache[3]
                       if (supply._stash_slot_cache
                           and supply._stash_slot_cache[:2] == (zone, supply.tier)
                           and 0 <= captured - supply._stash_slot_cache[2] <= 30.)
                       else None)
        if slot is not None or counts is not None or _stash_anchors(reader.original):
            base_targets = tuple(
                t for t in base_targets
                if not (t.name == "tab" and isinstance(getattr(t, "point", None), (tuple, list)) and len(t.point) >= 2 and t.point[0] >= 310)
            )
        count = slot[1] if slot else (counts.get(supply.tier) if counts else cached_slot if cached_slot is not None else stash_t1_count(reader.original) if supply.tier == 1 else None)
        if (count is None and "bag_unmarked" in scene.signals and "stock" not in scene.signals
                and not any(t.name in ("tab","unread","stone") for t in base_targets)
                and not _stash_contents(reader)):
            count = 0
        if count is not None and count > 0:
            bag,_,bag_points = _bag_stock(reader,frame,cursor,supply.tier,supply)
            supply.observe(screen,zone,captured,bag_target_count=bag,stash_target_count=count,map_tab_active=True)
            if bag:
                return _with_bag_marked(replace(scene,targets=base_targets))
            clean_scene = _without_bag_marked(scene, bag)
            point = slot[0] if slot else _tier_slot_point(supply.tier)
            if slot and slot[2]:
                supply.stash_tab_ack = (zone, supply.tier, captured)
            acknowledged = supply.stash_tab_ack
            if (slot and slot[2]) or (acknowledged and acknowledged[:2] == (zone,supply.tier) and 0 <= captured-acknowledged[2] <= 20.):
                if bag is None and bag_points:
                    return replace(clean_scene,targets=with_options(Target("unread",p) for p in bag_points),
                                   signals=clean_scene.signals+("supply_stock_available",))
                cells = _stash_contents(reader)
                for cell in cells:
                    if cursor and max(abs(a-b) for a,b in zip(cursor,cell)) <= 7 and (
                            reader.item_tier(frame,cell)==supply.tier or reader.item_tier(frame,cursor)==supply.tier):
                        return replace(clean_scene,targets=with_options((Target("stone",cell),) if bag == 0 else ()),
                                       signals=clean_scene.signals+(f"supply_selected_tier_{supply.tier}","stock"))
                if cells:
                    return replace(clean_scene,targets=with_options(Target("unread",p) for p in cells),signals=clean_scene.signals+("supply_stock_available",))
            supply.stash_tab_offer = (zone,supply.tier,point,captured)
            return replace(clean_scene,targets=with_options((Target("tab",point),)),signals=clean_scene.signals+("supply_stock_available","supply_select_tier"))
        if count == 0:
            bag,_,bag_points = _bag_stock(reader,frame,cursor,supply.tier,supply)
            supply.observe(screen,zone,captured,bag_target_count=bag,stash_target_count=0,map_tab_active=True)
            if bag:
                return _with_bag_marked(replace(scene,targets=base_targets))
            clean_scene = _without_bag_marked(scene, bag)
            if device_confirmed and not supply.slot_occupied and captured - supply.device_at > 180. and supply.stash_at == captured:
                supply.device_at = captured
            if bag is None and bag_points:
                return replace(clean_scene,targets=with_options(Target("unread",p) for p in bag_points))
            if supply.stash_at == captured:
                extra = (("supply_empty_t1",) if supply.tier == 1 else ()) + ("supply_empty_tier",)
                if supply.shop_empty(captured):
                    if counts is None:
                        counts = stash_tier_counts(reader.original, reader)
                        if counts is not None:
                            supply.stash_counts = (zone, captured, counts)
                    if counts is not None:
                        bag_tiers = {v for _, v in supply.bag_readings.values() if type(v) is int and v >= 1}
                        alt = _best_fallback_tier(supply.tier, stash_counts=counts, bag_tiers=bag_tiers)
                        if alt is not None:
                            extra += (f"supply_available_tier_{alt}",)
                            if alt < supply.tier:
                                extra += (f"supply_lower_tier_{alt}",)
                return replace(clean_scene,targets=base_targets,
                               signals=clean_scene.signals+extra)
            if bag is None or bag==0:
                return replace(clean_scene,targets=base_targets)
        else:
            supply.observe(screen,zone,captured)
            if supply.tier != 1:
                return _without_bag_marked(scene)
        return scene
    if supply.zone != zone or (captured-supply.stash_at > 180. and not supply.pending):
        dialog = leave_dialog()
        if dialog is not None:
            if not dialog.targets:
                supply.observe(screen,zone,captured)
            return dialog
        supply.observe(screen,zone,captured)
        return scene
    if screen not in ("","hideout","stash","vendor","vendor_dialog"):
        supply.observe(screen,zone,captured)
        return scene
    recent_shop = 0 <= captured-supply.shop_at <= 6.
    shelf=supply.shelf
    covered=bool(not supply.pending and shelf and cursor and shelf[:2]==(zone,supply.tier)
                 and 0<captured-shelf[2]<=30. and tuple(cursor) in shelf[3]
                 and (supply.shop_entered_at<0 or captured-supply.shop_entered_at<=30.))
    combined = (recent_shop or supply.pending) and _combined_shop(reader,frame,covered)
    inspected=bool(covered and (captured-shelf[2]<=3. or (combined and captured-shelf[2]<=12.
                   and (supply.shop_entered_at<0 or captured-supply.shop_entered_at<=12.))))
    vendor = combined or ((recent_shop or supply.pending) and inventory.vendor_open(frame,{"inventory"}))
    if vendor:
        header=[]
        purchase=combined
        if not combined:
            labeled_shop = any("".join(r["text"].split()).casefold() in ("도리아니","doryani")
                               for r in reader.region(frame,(10,14,370,110),4.))
            header = [r["text"].strip().lower() for r in reader.region(frame,(56,25,280,108),4.)]
            purchase = (labeled_shop and sum(bool(re.fullmatch(r"아이템\s*구매|구매|purchase items|buy items",text))
                                            for text in header)==1
                        and not any(re.fullmatch(r"(?:아이템\s*)?판매|sell(?: items)?",text) for text in header))
        if not purchase:
            supply.shop_at = supply.dialog_at = supply.shop_entered_at = -math.inf
            supply.observe("vendor",zone,captured)
            return Scene("vendor")
        if supply.shop_entered_at < 0:
            supply.shop_entered_at = min(captured, supply.shop_at) if supply.shop_at > 0 else captured
        supply.shop_at = captured
        count_tier = supply.tier
        if supply.pending:
            try:
                count_tier = json.loads(supply.path.read_text(encoding="utf8")).get("tier",1)
            except (OSError,ValueError,AttributeError):
                count_tier = None
        bag,free,bag_marks = _bag_stock(reader,frame,cursor,count_tier,supply)
        fields = dict(merchant_confirmed=True,purchase_tab=purchase,bag_target_count=bag,bag_free=free,
                      count_tier=count_tier,gold=_bag_gold(reader,frame))
        items = () if supply.pending else (_vendor_stock(reader,frame,supply.tier,combined=True) if combined
                                          else _vendor_stock(reader,frame,supply.tier))
        hovered = next((p for p in items if cursor and max(abs(a-b) for a,b in zip(cursor,p))<=5),None)
        observed_tier = None
        shelf_age = captured - supply.shop_entered_at if supply.shop_entered_at >= 0 else 0.
        if combined and items and shelf_age <= 12. and (
                (not hovered and (not shelf or shelf[:2]!=(zone,supply.tier) or captured-shelf[2]>3.))
                or (shelf and shelf[:2]==(zone,supply.tier) and 3.<captured-shelf[2]<=12.)):
            supply.shelf=zone,supply.tier,captured,items
            if not hovered:
                supply.verified_body=None
        if combined and hovered and supply.tier==1:
            if inspected and hovered==tuple(cursor) and reader.item_tier(frame,hovered)==1:
                fields.update(_single_t1_offer(reader,frame,hovered,supply))
        elif hovered:
            fields.update(_vendor_quote(reader,frame,hovered,supply.tier))
            observed_tier = fields.get("tier")
            if not observed_tier and supply.tier > 1:
                observed = reader.item_tier(frame,hovered)
                if type(observed) is int and 0 < observed < supply.tier:
                    if (combined and observed == 1 and inspected and hovered == tuple(cursor)
                            and _single_t1_offer(reader,frame,hovered,supply)):
                        observed_tier = 1
                    elif _vendor_quote(reader,frame,hovered,observed):
                        observed_tier = observed
        totals = [int(m[1]) for line in header if (m:=re.fullmatch(
            r"(?:전체\s*경로석|all\s*waystones)\s*\(\s*1\s*/\s*1\s*\)\s*[:：]\s*(\d{1,2})(?:개)?",line,re.I))]
        full_count = (len(items) if combined and items else totals[0] if len(totals)==1 else None) if purchase and supply.tier > 1 else None
        lower = _lower_stock(supply,items,hovered,observed_tier,full_count,frame)
        if not supply.pending:
            if not items or lower:
                supply.shop_empty_seen += 1
                if supply.shop_empty_seen >= 2 and (lower or captured - supply.shop_entered_at >= .8):
                    supply.shop_empty_at = captured
                    supply.shop_empty_tier = supply.tier
            else:
                supply.shop_empty_seen = 0
                supply.shop_empty_at = -math.inf
                supply.shop_empty_tier = None
        targets = supply.observe("vendor",zone,captured,**fields)
        if supply.closing_shop:
            return purchased()
        if not targets:
            targets = tuple(Target("unread",p) for p in (bag_marks if supply.pending or bag is None else items))
        stalled = supply.shop_entered_at >= 0 and captured - supply.shop_entered_at >= 12.
        if not targets or lower or stalled:
            from .panels import close_point
            from .vision_score_scene import _close_button
            if combined:
                close_pt = _close_button(frame,(465,98,486,118)) or ((475,105) if close_point(frame,475,105) else None)
            else:
                pt = inventory.vendor_close(frame)
                close_pt = pt if pt and close_point(frame,*pt) else None
            if close_pt and not any(t.name == "close" for t in targets):
                targets = (*targets, Target("close", close_pt))
        signals = (f"supply_lower_tier_{lower}",) if lower else ()
        if not lower and supply.shop_empty(captured):
            signals += (("supply_empty_t1",) if supply.tier == 1 else ()) + ("supply_empty_tier",)
            sc = supply.stash_counts[2] if (supply.stash_counts and supply.stash_counts[0] == zone and 0 <= captured - supply.stash_counts[1] <= 180.) else None
            if sc is not None:
                bag_tiers = {v for _, v in supply.bag_readings.values() if type(v) is int and v >= 1}
                alt = _best_fallback_tier(supply.tier, stash_counts=sc, bag_tiers=bag_tiers)
                if alt is not None:
                    signals += (f"supply_available_tier_{alt}",)
        elif not lower:
            if stalled and not any(t.name == "buy_t1" for t in targets):
                signals += ("supply_shop_stalled",)
            elif not supply.pending and not items and not stalled:
                signals += ("supply_shop_pending",)
        return Scene("vendor",targets,signals=signals)
    if screen == "hideout" or screen == "vendor_dialog" or scene is None:
        rows = _dialog_rows(reader,frame)
        if rows or rows is None:
            targets = supply.observe("vendor_dialog",zone,captured,merchant_confirmed=bool(rows),rows=rows or ())
            if any(t.name == "supply_shop" for t in targets):
                supply.dialog_at = captured
            else:
                supply.dialog_at = -math.inf
            signals = ("supply_empty_tier",) if (rows and supply.shop_empty(captured) and not any(t.name == "supply_shop" for t in targets)) else ()
            if not targets:
                leave_pt = _generic_npc_leave_point(reader, frame)
                if leave_pt:
                    targets = (Target("close", leave_pt),)
            return Scene("vendor_dialog",targets,signals=signals)
        leave_pt = _generic_npc_leave_point(reader, frame)
        if leave_pt:
            return Scene("vendor_dialog", (Target("close", leave_pt),))
    if screen == "hideout" and scene.inventory_closed and not detail:
        supply.observe(screen,zone,captured)
        if device_confirmed and not supply.slot_occupied and captured - supply.device_at > 180. and captured - supply.stash_at <= 180.:
            supply.device_at = captured
        supply.shop_at = -math.inf
        if supply.shop_empty(captured) and not supply.pending:
            extra = (("supply_empty_t1",) if supply.tier == 1 else ()) + ("supply_empty_tier",)
            sc = supply.stash_counts[2] if (supply.stash_counts and supply.stash_counts[0] == zone and 0 <= captured - supply.stash_counts[1] <= 180.) else None
            if sc is not None:
                bag_tiers = {v for _, v in supply.bag_readings.values() if type(v) is int and v >= 1}
                alt = _best_fallback_tier(supply.tier, stash_counts=sc, bag_tiers=bag_tiers)
                if alt is not None:
                    extra += (f"supply_available_tier_{alt}",)
                    if alt < supply.tier:
                        extra += (f"supply_lower_tier_{alt}",)
            return replace(scene, signals=scene.signals + tuple(k for k in extra if k not in scene.signals))
        if captured-supply.device_at > 180. and not supply.pending:
            return replace(scene,signals=scene.signals+("supply_check_device",))
        if not supply.pending:
            point = doryani_target(frame,reader,supply,captured)
            available = scene.targets + ((Target("supply_vendor",point),) if point else ())
            return replace(scene,targets=available,
                           offset=landmark_offset(reader.original,"doryani"),signals=scene.signals+("supply_seek_vendor",))
        return scene
    supply.observe(screen,zone,captured)
    return scene
