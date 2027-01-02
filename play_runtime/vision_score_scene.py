from functools import lru_cache
import math
import re
import hashlib
import threading
import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from .vision_ranger import COMBAT_SIGNALS, PREPARATIONS
from .vision_nameplates import LabelBank

from . import panels, vision_io_core
from .vision_atlas_mapping import build_atlas_observation_from_frame, validate_click_point_safety


@dataclass(frozen=True)
class Target:
    name: str
    point: tuple


@dataclass(frozen=True)
class Scene:
    screen: str
    targets: tuple = ()
    life: float = 0.
    mana: float = 0.
    enemy: float = 0.
    stalled: float = 0.
    shift: complex = 0j
    signals: tuple = ()
    motion: tuple = ()
    inventory_closed: bool = False
    offset: tuple | None = None
    waypoint: tuple | None = None
    bars: tuple = ()
    supply_offset: tuple | None = None
    remaining: float | None = None
    frontiers: tuple = ()
    goal_id: int | str | None = None
    zones: object = field(default=None,repr=False,compare=False)
    focus: tuple | None = None
    cursor: tuple | None = None
    boss_point: tuple | None = None
    vortex: tuple | None = None
    life_lost: float = 0.
    frame: object = field(default=None,repr=False,compare=False)
    inventory_left: int = 615
    transfer_points: tuple = ()
    header_point: tuple | None = None
    verified_stock: object=field(default=None,repr=False,compare=False)
    aim_marks: tuple = ()
    tier_tabs: tuple = ()
    carried_tier: int | None = None
    surface: object = field(default=None,repr=False,compare=False)
    field_evidence: object = field(default=None,repr=False,compare=False)
    measured_hud: tuple = ()
    field_review: tuple = ()


@dataclass(frozen=True)
class Option:
    kind: str
    keys: tuple = ()
    point: tuple = ()
    label: str = ""
    duration: float = .58


def _glyph(width, rows):
    data = np.array([int(row,16) for row in rows.split()], np.uint64)
    cols = np.arange(width, dtype=np.uint64)[::-1]
    return ((data[:,None] >> cols) & 1).astype(np.uint8) * 255


_TEXT = {
    "doryani": _glyph(45, "0 0 0 1f87308c030 3fcfb3cc830 3001b26c830 3007b66c830 3fcfb66e833 "
                           "1f88326c837 60ff3ccff4 3fcfb18c630 7fe0300c030 1008090 180 300"),
    "stash": _glyph(30, "40 7d846 1867dbfe 1fe058e7 1fe35d16 18631996 feff8e6 30218fc 1fe210fe 3ff3f086 bf8fc"),
    "waypoint": _glyph(27, "0 0 0 19f60 7d9f60 d84e0 98ee0 1f9b60 119120 618fe0 c18c60 18c60 8fe0 0 0 0"),
    "device": _glyph(47, "0 0 0 18fc1f6118 7f9fe1f67d8 119800477d8 119800e6198 199fe1b6198 "
                         "398fc116398 6d8300fc6d8 479fe084478 1bff084018 80007c008 0 0 0 0"),
}


def _overlay_crop(raw,half_width=375,half_height=264):
    if raw is None:
        return None
    h,w = raw.shape[:2]
    scale = 1351 / h
    if w < 960 or h < 576:
        return None
    cx,cy = w//2, round(.485*h)
    dx,dy = round(half_width/scale),round(half_height/scale)
    if cx<dx or cy<dy:
        return None
    crop = cv2.resize(raw[cy-dy:cy+dy,cx-dx:cx+dx],(2*half_width,2*half_height))
    hsv = cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv[half_height-4:half_height+4,half_width-5:half_width+5],
                         (3,155,146),(27,255,255))
    if not 12 <= cv2.countNonZero(orange) <= 55:
        return None
    return crop,hsv


def has_tab_overlay_map(raw) -> bool:
    return _overlay_crop(raw) is not None


def experience_edge(raw):
    if raw is None or raw.ndim != 3:
        return None
    h,w = raw.shape[:2]
    scale = h / 1351.
    half = round(558*scale)
    if h < 960 or w < 2*half:
        return None
    bar = raw[h-round(12*scale):h-round(9*scale),w//2-half:w//2+half]
    blue,green,red = bar.mean(axis=0).T
    filled = (red>112) & (red-green>=8) & (red-blue>32)
    empty = (red>=22) & (red<100) & (np.abs(red-blue)<20)
    marks = np.flatnonzero(filled)
    index = int(marks[-1])+1 if len(marks) else 0
    if index<20 or index>len(red)-20:
        rim = raw[h-np.rint(np.array([20,18,7,5])*scale).astype(int),
                  w//2-half:w//2+half].mean(axis=(1,2))
        if rim[0]-rim[1]<24 or rim[2]-rim[3]<12 or (index<20 and not filled[:index].all()):
            return None
    elif filled[:20].mean()<.72 or empty[-20:].mean()<.72:
        return None
    if (index and filled[:index].mean()<.86) or (index<len(red) and empty[index:].mean()<.86):
        return None
    return float(index / len(red))


def _scaled_overhead_bars(raw):
    h, w = raw.shape[:2]
    if w < 480 or h < 300:
        return ()
    frame = raw if (h, w) == (576, 960) else cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
    top = 46
    roi = frame[top:469]
    blue, green, red = cv2.split(roi)
    contrast = cv2.subtract(red, cv2.max(blue, green))
    mask = cv2.inRange(roi, (0, 0, 78), (88, 92, 220))
    mask &= cv2.inRange(contrast, 48, 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    bars = []
    for x, y, width, height, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if not (8 <= width <= 33 and 2 <= height <= 5 and area >= .62 * width * height):
            continue
        if x < 4 or x + 34 >= roi.shape[1] or y < 4 or y + height + 4 >= roi.shape[0]:
            continue
        cy = int(y + height // 2)
        body = contrast[cy-1:cy+2, x:x+width]
        filled = roi[cy-1:cy+2, x:x+width].mean(axis=(0, 1))
        if max(filled[0], filled[1]) >= 48 or abs(filled[0] - filled[1]) > 17:
            continue
        upper = contrast[y-4:y-1, x:x+width]
        lower = contrast[y+height+1:y+height+4, x:x+width]
        if body.mean() - max(upper.mean(), lower.mean()) < 30:
            continue
        middle = roi[cy, x:x+28]
        if middle[:, 1].mean() > 65 or middle[:, 0].mean() > 65:
            continue
        if width < 24 and np.mean(middle[width+1:].max(axis=1) < 85) < .70:
            continue
        if np.std(red[cy, x+1:x+width-1]) > 25:
            continue
        bars.append((int(x)+14, top+cy, min(70, round(int(width)*70/28))))
    return tuple(bars)


def _row_stats(mask):
    rows=mask.any(axis=1)
    rows[1:]|=rows[:-1].copy()
    pairs=len(rows)//2*2
    active=rows[:pairs:2]|rows[1:pairs:2]
    rows[:pairs:2]=rows[1:pairs:2]=active
    at=np.flatnonzero(rows)
    if not len(at):
        return np.empty((0,5),np.int32)
    if len(at)==len(rows):
        return cv2.connectedComponentsWithStats(mask)[2][1:]
    stats=cv2.connectedComponentsWithStats(mask[at])[2][1:]
    stats[:,1]=at[stats[:,1]]
    return stats


def _shield_bars(raw,area,top,width,scale):
    h,w=raw.shape[:2]
    gap=round(3*scale)
    rim=cv2.inRange(area,(90,94,75),(218,224,227))
    pairs=rim[:-2*gap]&rim[2*gap:]&cv2.bitwise_not(rim[gap:-gap])
    pairs=cv2.morphologyEx(pairs,cv2.MORPH_CLOSE,np.ones((1,5),np.uint8))
    pairs=cv2.morphologyEx(pairs,cv2.MORPH_OPEN,np.ones((1,width//2),np.uint8))
    for x,y,d,k,_ in _row_stats(pairs).tolist():
        if abs(d-width)>width*.14 or k>4*scale or not 2<x<w-d-3:
            continue
        cy=top+y+gap+k//2
        row=raw[cy,x+1:x+d-1].astype(np.int16)
        fill=(row[:,2]>100)&(row[:,2]-row[:,:2].max(1)>30)
        amount=int(fill.sum())
        if (amount<2 or not fill[:amount].all()
                or np.std(row[:,1])>19 or np.mean(row[:,1])>100):
            continue
        yield round((x+d/2)*960/w),round(cy*576/h),round(amount*70/len(row))


def overhead_bars(raw):
    if raw is None or raw.ndim != 3:
        return ()
    h,w = raw.shape[:2]
    scale = h/1351.
    if h < 960:
        return _scaled_overhead_bars(raw)
    top = int(.08*h)
    area = raw[top:int(.82*h)]
    mask = cv2.inRange(area,(0,5,125),(103,109,235))
    mask &= cv2.threshold(cv2.subtract(area[:,:,2],area[:,:,1]),81,255,cv2.THRESH_BINARY)[1]
    bars = []
    width = round(70*scale)
    for x,y,dx,dy,count in _row_stats(mask):
        if not (1<=dx<=width+2 and 2<=dy<=round(6*scale) and count>=dx*dy*.61):
            continue
        cx,cy = int(x)+width//2,top+int(y)+int(dy)//2
        if not 2<x<w-width-3:
            continue
        stripe = raw[cy-1:cy+2,x:x+width].mean(axis=0)
        blue,green,red = stripe.T
        empty = (red>23)&(red<81)&(green<83)&(blue<84)
        end = width
        if dx<width-2 and empty[dx:].mean()<.88:
            end = int(dx)+int(np.argmax(~empty[dx:]))
            if end<.56*width or end-dx<.13*width or dx<.12*width:
                continue
        edge = raw[cy,x-2:x+width+2,2]
        if edge[1]>72 or (end==width and edge[-2]>72) or min(int(edge[0]),int(edge[-1]))>52:
            continue
        if dx<width-2 and (np.std(red[dx:end])>12 or np.mean(red[dx:end]-blue[dx:end]) < 4.):
            continue
        bounds=raw[cy-round(5*scale):cy+round(5*scale)+1,x:x+end]
        border = np.mean(bounds.max(axis=-1)<78,axis=1)
        if min(border[:2].max(),border[-2:].max())<.85:
            continue
        if dx<width*.2:
            tail=bounds[:,int(dx)+1:end-1].astype(np.int16)
            mid=len(tail)//2
            contrast=np.max(np.abs(tail-tail[mid]),axis=2)
            horizontal=np.mean(contrast>=8,axis=1)
            if min(horizontal[:mid-1].max(),horizontal[mid+2:].max())<.72:
                continue
        bars.append((round(cx*960/w),round(cy*576/h),round(min(dx,width)*70/width)))
    for x,y,health in _shield_bars(raw,area,top,width,scale):
        if not any(abs(x-u)<6 and abs(y-v)<4 for u,v,_ in bars):
            bars.append((x,y,health))
    return tuple(bars)


def _narrow_corridor(edges,ends):
    axis=ends[1]-ends[0]
    axis/=np.linalg.norm(axis)
    normal=np.array([-axis[1],axis[0]])
    for direction in (-1,1):
        support=[]
        for side,end in zip((-1,1),ends):
            for slope in (0.,.5,1.):
                along=(direction*normal+side*slope*axis)/np.hypot(1.,slope)
                across=np.array([-along[1],along[0]])
                grid=end+along*np.arange(6,23)[:,None,None]+across*np.arange(-8,9)[None,:,None]
                x,y=np.rint(grid).astype(int).transpose(2,0,1)
                if x.min()<0 or y.min()<0 or x.max()>=edges.shape[1] or y.max()>=edges.shape[0]:
                    continue
                pixels=edges[y,x]>0
                if pixels.any(axis=1).sum()>=9 and 13<=pixels.sum()<=86:
                    support.append(slope)
                    break
        if len(support)==2 and 0. in support:
            return True
    return False


def _open_corridor_gaps(edges, fog, half_width, half_height, globe_top, half_span, existing):
    sh, sw = edges.shape[0] // 4, edges.shape[1] // 4
    ox, oy = half_width // 4, half_height // 4
    if sh < 32 or sw < 32:
        return ()
    e_mask = edges.copy()
    f_mask = fog.copy()
    if half_span < half_width:
        e_mask[globe_top:, :half_width - half_span] = 0
        e_mask[globe_top:, half_width + half_span:] = 0
        f_mask[globe_top:, :half_width - half_span] = 0
        f_mask[globe_top:, half_width + half_span:] = 0
    e4 = (cv2.resize(e_mask, (sw, sh), interpolation=cv2.INTER_AREA) >= 25).astype(np.uint8)
    f4 = (cv2.resize(f_mask, (sw, sh), interpolation=cv2.INTER_AREA) >= 25).astype(np.uint8)
    top_h, left_w, right_x = round(.26 * sh), round(.23 * sw), round(.88 * sw)
    if top_h and left_w:
        e4[:top_h, :left_w] = 0
        f4[:top_h, :left_w] = 0
    if right_x < sw:
        e4[:, right_x:] = 0
        f4[:, right_x:] = 0
    lines = e4 | f4
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    exp = cv2.dilate(lines, k)
    padded = np.pad(exp, 1, constant_values=0)
    cv2.floodFill(padded, None, (0, 0), 2)
    outside = (padded[1:-1, 1:-1] == 2).astype(np.uint8)
    hull = cv2.erode((1 - outside).astype(np.uint8), k)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(hull & (1 - lines), connectivity=4)
    near = labels[max(0, oy - 8):oy + 9, max(0, ox - 8):ox + 9]
    valid = (stats[:, 4] >= 600) & (stats[:, 4] < hull.size * .55)
    valid[0] = False
    cands = [labels[oy, ox]] if valid[labels[oy, ox]] else np.unique(near[valid[near]])
    if len(cands) != 1:
        return ()
    reg = (labels == cands[0]).astype(np.uint8)
    hull_border = reg - cv2.erode(reg, np.ones((3, 3), np.uint8))
    ext_shell = cv2.dilate(outside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27)))
    sealed = cv2.dilate(lines, np.ones((5, 5), np.uint8))
    fog_near = cv2.dilate(f4, np.ones((15, 15), np.uint8))
    open_gap = hull_border & ext_shell & (1 - sealed) & (1 - fog_near)
    open_gap = cv2.dilate(open_gap, np.ones((3, 3), np.uint8)) & hull_border
    num, _, gstats, gcent = cv2.connectedComponentsWithStats(open_gap, connectivity=8)
    raw_gaps = []
    for gi in range(1, num):
        area = int(gstats[gi, 4])
        if area < 9:
            continue
        dx = int(round((gcent[gi][0] - ox) * 4))
        dy = int(round((gcent[gi][1] - oy) * 4))
        if np.hypot(dx, dy) < 80.:
            continue
        raw_gaps.append((area, dx, dy))
    raw_gaps.sort(reverse=True)
    gaps = []
    for _, dx, dy in raw_gaps:
        if any(np.hypot(dx - px, dy - py) <= 64. for px, py in existing):
            continue
        if any(np.hypot(dx - gx, dy - gy) <= 96. for gx, gy in gaps):
            continue
        gaps.append((dx, dy))
        if len(gaps) >= 6:
            break
    return tuple(gaps)


def frontier_offsets(raw):
    if raw is None or raw.shape[0]<576 or raw.shape[1]<960:
        return ()
    half_width=min(1200,int((raw.shape[1]//2-1)*1351/raw.shape[0]))
    half_height=652
    overlay = _overlay_crop(raw,half_width,half_height)
    if overlay is None:
        return ()
    _,hsv = overlay
    fog = cv2.inRange(hsv,(94,80,108),(106,216,245))
    edges = cv2.inRange(hsv,(107,14,70),(149,103,225))
    joined = cv2.morphologyEx(fog,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    globe_top=half_height+round((.75-.485)*1351)
    half_span=round(raw.shape[1]*.34*1351/raw.shape[0])
    if half_span<half_width:
        joined[globe_top:,:half_width-half_span]=0
        joined[globe_top:,half_width+half_span:]=0
    narrow_edges = None
    points = []
    for component in cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
        if len(component)<30:
            continue
        curve = component[:,0,:].astype(np.float32)
        if np.median(hsv[component[:,0,1],component[:,0,0],2]) < 140:
            continue
        center = curve.mean(axis=0)
        _,_,axes = np.linalg.svd(curve-center,full_matrices=False)
        uv = (curve-center) @ axes.T
        length = np.ptp(uv[:,0])
        if not (15 < length and 1.1 < 2*cv2.contourArea(component)/cv2.arcLength(component,True) < 5.9):
            continue
        ends = [curve[np.argmin(uv[:,0])],curve[np.argmax(uv[:,0])]]
        connected = sum(12<x<edges.shape[1]-12 and 12<y<edges.shape[0]-12 and
                        cv2.countNonZero(edges[int(y)-11:int(y)+12,int(x)-11:int(x)+12]) >= 13
                        for x,y in ends)
        if length<=36 or len(component)<75:
            sx,sy=np.rint(center).astype(int)
            hue=hsv[component[:,0,1],component[:,0,0],0]
            patch=hsv[max(0,sy-28):sy+29,max(0,sx-28):sx+29,2]
            if (connected!=2 or np.mean(patch>230)>.18 or np.ptp(uv[:,1])>.42*length
                    or np.mean((hue>=99)&(hue<=105))<.8):
                continue
            if narrow_edges is None:
                narrow_edges=cv2.inRange(hsv,(112,18,75),(138,110,230))
            if not _narrow_corridor(narrow_edges,ends):
                continue
        if connected < 2:
            if connected != 1 or length<70 or not any(y>=edges.shape[0]-4 or y<4 for x,y in ends):
                continue
            hue = hsv[component[:,0,1],component[:,0,0],0]
            if np.mean((hue>=99)&(hue<=105)) < .88:
                continue
        points.append(tuple(map(int,np.rint(center-(half_width,half_height)))))
    points.extend(_open_corridor_gaps(edges, fog, half_width, half_height, globe_top, half_span, points))
    return tuple(points)


def _landmark_offset_in_crop(overlay, label):
    if overlay is None or label not in _TEXT:
        return None
    crop,hsv = overlay
    gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    glyph = _TEXT[label]
    response = cv2.matchTemplate(cv2.threshold(gray,129,255,cv2.THRESH_BINARY)[1],
                                 glyph,cv2.TM_CCOEFF_NORMED)
    _,s,_,(x,y) = cv2.minMaxLoc(response)
    if s < .72:
        return None
    x += glyph.shape[1]//2
    y += glyph.shape[0]//2
    h,w = hsv.shape[:2]
    bottom,pad = (55,16) if label=="stash" and s>=.9 else (39,14)
    if not 16 <= x <= w-16 or y+39>h:
        return None
    band = hsv[y+5:min(h,y+bottom),x-pad:x+pad]
    bounds = ((91,85,110),(130,255,255)) if label == "waypoint" else ((12,110,110),(38,255,255))
    if label=="stash":
        bounds=((4,32,93),(24,134,215))
    if cv2.countNonZero(cv2.inRange(band,*bounds)) < 12:
        if label == "device" and s >= .80:
            cyan_band = hsv[max(0, y - 4):min(h, y + 48), max(0, x - 28):min(w, x + 28)]
            if cv2.countNonZero(cv2.inRange(cyan_band, (88, 80, 110), (130, 255, 255))) >= 12:
                return x - w // 2, y - h // 2
        return None
    return x-w//2,y-h//2


def landmark_offset(raw, label):
    found = _landmark_offset_in_crop(_overlay_crop(raw, 375, 400), label)
    if found is not None or label not in ("device", "stash"):
        return found
    return _landmark_offset_in_crop(_overlay_crop(raw, 720, 520), label)


def portal_group_offset(raw):
    group = _portal_group(raw)
    return group[0] if group else None


def _portal_group(raw):
    overlay = _overlay_crop(raw)
    if overlay is None:
        return None
    crop, hsv = overlay
    blue = cv2.inRange(hsv, (88,80,160), (114,255,255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(blue)
    centers = []
    for x,y,w,h,area in stats[1:]:
        if not (9 <= w <= 15 and 9 <= h <= 16 and 30 <= area <= 110):
            continue
        if x < 2 or y < 2 or x+w+2 > crop.shape[1] or y+h+2 > crop.shape[0]:
            continue
        b,g,r = crop[y-2:y+h+2,x-2:x+w+2].astype(np.int16).transpose(2,0,1)
        if np.count_nonzero((b>=190) & (g>=173) & (r>=130) & (b>=r+14)) < 15:
            continue
        u,v = x+w//2,y+h//2
        if cv2.countNonZero(cv2.inRange(crop[v-3:v+3,u-3:u+3], (0,0,0), (165,135,100))) < 5:
            continue
        centers.append((u,v))
    if len(centers) < 4:
        return None
    points = np.asarray(centers, np.float32)
    groups = {tuple(np.flatnonzero(np.linalg.norm(points-p,axis=1) <= 55)) for p in points}
    found = None
    for group in groups:
        if not 4 <= len(group) <= 6:
            continue
        marks = points[list(group)]
        center,radius = cv2.minEnclosingCircle(marks)
        distances = np.linalg.norm(marks-center,axis=1)
        if not (17 <= radius <= 29 and distances.min() >= radius-8
                and cv2.contourArea(cv2.convexHull(marks)) >= 360):
            continue
        if found is not None:
            return None
        origin = crop.shape[1]//2, crop.shape[0]//2
        offset = round(center[0])-origin[0], round(center[1])-origin[1]
        found = offset, tuple((int(x)-origin[0],int(y)-origin[1]) for x,y in marks)
    return found


_TRAVEL = _glyph(18, "0 400 64f8 1480 94f8 95fc 1420 64d8 488 470 0 0")


def activation_point(frame, slot):
    x,y = slot
    roi = frame[y+66:y+144, x-25:x+59, 2]
    if roi.shape != (78,84):
        return None
    text = cv2.threshold(roi,117,255,cv2.THRESH_BINARY)[1]
    _,confidence,_,(dx,dy) = cv2.minMaxLoc(cv2.matchTemplate(text,_TRAVEL,cv2.TM_CCOEFF_NORMED))
    if confidence < .56:
        return None
    cx,cy = x-25+dx+9,y+66+dy+6
    button = frame[cy-8:cy+8,cx-22:cx+22]
    b,g,r = button.mean(axis=(0,1))
    if r > b+9 and g > b+6 and r > g+3 and np.max(button[:,:,2]) > 150:
        return cx,cy
    return None


_SCREENS = ("field", "town", "hideout", "atlas", "death", "waypoint", "stash")
_TARGETS = ("button", "ring", "revive", "waypoint", "hideout", "device", "node", "unread",
            "stone", "activate", "close", "stash", "tab", "ladder", "loot", "inventory")
_EXTRA_TARGETS = ("open_atlas_tree", "close_atlas_tree", "supply_vendor", "supply_shop", "buy_t1", "atlas_allocate")
_KEYS = ("move_up", "move_down", "move_left", "move_right", "mouse_right", "dodge",
         "flask", *(f"skill_{i}" for i in range(1, 9)))
_TYPES = ("wait", "play", "click", "hover", "transfer")
_DIRECTIONS = ((), ("move_up",), ("move_down",), ("move_left",), ("move_right",),
               ("move_up", "move_left"), ("move_up", "move_right"),
               ("move_down", "move_left"), ("move_down", "move_right"))
_ALLOWED = {
    "field": {"button", "ring", "ladder", "loot", "close"},
    "town": {"waypoint", "ring", "hideout", "close"},
    "hideout": {"device", "ring", "stash", "waypoint", "supply_vendor", "close"},
    "vendor_dialog": {"supply_shop", "close"},
    "vendor": {"buy_t1", "unread", "close"},
    "atlas_tree": {"atlas_allocate","unread","close"},
    "atlas": {"node", "activate", "unread", "stone", "close", "inventory"},
    "death": {"revive"},
    "waypoint": {"hideout", "unread", "close"},
    "stash": {"unread", "stone", "tab", "close"},
}


def aim_point(x,y, *, right_edge=None):
    if right_edge is not None and x >= right_edge and right_edge > 488:
        scale = (right_edge - 488) / (x - 480)
        return right_edge - 8, round(245 + (y - 245) * scale)
    if x<440 and y>=240:
        return 440,round(245+(y-245)*40./(480-x))
    if x>755:
        return 580,round(245+(y-245)*100./(x-480))
    if x<110 or y<90 or y>442:
        scale=100./max(abs(x-480),abs(y-245))
        return round(480+(x-480)*scale),round(245+(y-245)*scale)
    return x,y


def _same_projected_aim(old,body,frame,edge):
    mark,previous,patch=old
    x,y=body
    point=aim_point(*mark,right_edge=edge)
    if (point==mark or math.dist(body,previous)>32 or patch.shape!=(25,23,3)
            or patch.std(axis=(0,1)).max()<12):
        return None
    search=frame[y-20:y+21,x-19:x+20]
    if search.shape!=(41,39,3):
        return None
    matches=cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED)
    _,confidence,_,(u,v)=cv2.minMaxLoc(matches)
    if not np.isfinite(matches).all() or confidence<.8 or np.count_nonzero(matches>=.8)!=1:
        return None
    if search[v:v+25,u:u+23].std(axis=(0,1)).max()<12:
        return None
    observed=x+u-8,y+v-8
    return observed if aim_point(*observed,right_edge=edge)==point else None


def aim_relation(option,bars):
    if option.kind!="play" or not option.point or "dodge" in option.keys:
        return ""
    px,py=option.point
    if any(abs(px-x)<14 and 8<=py-y<=42 for x,y,_ in bars):
        return "direct"
    if any(aim_point(x,y+24)==option.point for x,y,_ in bars):
        return "projected"
    if px == 580 and any(595<=x<=755 and py==round(245+(y+24-245)*100./(x-480)) for x,y,_ in bars):
        return "projected"
    return ""


def options(scene, bound, *, click_durations=(.58, 2.2), right_edge=None):
    chat_open = "chat_open" in scene.signals
    dismiss_only = "pause_dismiss" in scene.signals
    esc_pause = "esc_pause" in scene.signals
    choices = [Option("wait")]
    if not chat_open and not dismiss_only and not esc_pause and scene.screen in ("field","hideout") and "tab_map_closed" in scene.signals:
        choices.append(Option("panel",label="open_tab_map"))
    if not chat_open and not dismiss_only and not esc_pause and scene.screen=="hideout" and ("atlas_check_available" in scene.signals or "atlas_checked" in scene.signals):
        choices.append(Option("panel",label="open_atlas_tree"))
    if not chat_open and not dismiss_only and not esc_pause and scene.screen=="atlas_tree" and "atlas_close_ready" in scene.signals:
        choices.append(Option("panel",label="close_atlas_tree"))
    for t in () if esc_pause else scene.targets:
        x, y = t.point
        if chat_open and "covered" not in scene.signals:
            if t.name != "close" or (x < 350 and 390 <= y <= 475):
                continue
        if dismiss_only and t.name != "close":
            continue
        if t.name not in _ALLOWED.get(scene.screen, ()):
            continue
        if not (12 <= x <= 947 and 12 <= y <= 563):
            continue
        if x <= 80 and y <= 45:
            continue
        sidebar = (scene.screen == "waypoint" and t.name in ("hideout", "unread")
                   and 903 <= x <= 947 and 84 <= y <= 443)
        landmark = (scene.inventory_closed and scene.screen in ("hideout","town")
                    and t.name in ("waypoint","device","ring","stash")
                    and 65 <= x < 895 and 60 <= y < 435)
        vendor_plate = (scene.inventory_closed and scene.screen == "hideout"
                        and t.name == "supply_vendor" and 65 <= x <= 890 and 45 <= y <= 435)
        wb_modal = (scene.inventory_closed and ("workbench_modal" in scene.signals or dismiss_only) and t.name == "close") or (chat_open and "covered" not in scene.signals and t.name == "close")
        inventory_close = scene.screen == "stash" and t.name == "close" and 929 <= x < 953 and 23 <= y < 54
        field_ring = scene.screen == "field" and scene.inventory_closed and t.name in ("ring", "ladder")
        if not (field_ring or sidebar or landmark or vendor_plate or wb_modal or inventory_close or validate_click_point_safety(x / 960., y / 576.)[0]):
            continue
        kind = {"stone": "transfer", "buy_t1": "transfer", "unread": "hover"}.get(t.name, "click")
        for duration in click_durations if kind == "click" else (.58,):
            choices.append(Option(kind, point=(x, y), label=t.name, duration=duration))
    if chat_open or dismiss_only or esc_pause or scene.screen not in ("field", "town", "hideout"):
        return choices
    moves = [m for m in _DIRECTIONS if set(m).issubset(bound)]
    choices.extend(Option("play", m) for m in moves if m)
    if scene.screen == "field":
        choices.extend(Option("play", m, duration=1.6) for m in moves if m)
        targets = [(x,y+24) for x,y,_ in scene.bars]
        if scene.aim_marks and len(scene.aim_marks)==len(scene.bars):
            targets=[mark if abs(mark[0]-x)<14 and 8<=mark[1]-y<=42 else (x,y+24)
                     for mark,(x,y,_) in zip(scene.aim_marks,scene.bars)]
        if scene.boss_point:
            targets.append(scene.boss_point)
        targets = tuple(dict.fromkeys(targets))
        if isinstance(bound,dict) and bound.get("mouse_left")=="Freezing_Mark":
            for x,y in targets:
                if 12 <= x <= 947 and 12 <= y <= 563 and not (x <= 80 and y <= 45):
                    choices.append(Option("play",("mouse_left",),(x,y)))
        projected = dict.fromkeys(aim_point(x, y, right_edge=right_edge) for x,y in targets)
        visible = tuple((x,y) for x,y in projected if 12 <= x <= 947 and 12 <= y <= 563 and not (x <= 80 and y <= 45))
        if not visible and "boss_visible" in scene.signals:
            visible = ((480,151),(550,175),(580,244),(550,315),
                       (480,339),(440,285),(380,244),(410,175))
            if isinstance(bound,dict) and bound.get("mouse_left")=="Freezing_Mark":
                choices.extend(Option("play",("mouse_left",),p) for p in visible)
        skill_points = visible
        for key in _KEYS[4:]:
            if key not in bound:
                continue
            skill = bound.get(key) if isinstance(bound,dict) else None
            if skill == "weapon_q":
                choices.extend(Option("play",(key,),p) for p in skill_points)
                continue
            if skill == "Freezing_Mark":
                continue
            if skill in PREPARATIONS:
                choices.append(Option("play",(key,)))
                continue
            if skill in ("Ice_Shot","Snipe"):
                durations = (.95,1.45) if skill=="Snipe" else (.58,1.25)
                points = skill_points if skill=="Snipe" else visible
                for point in points:
                    for move in moves:
                        for duration in durations:
                            choices.append(Option("play",move+(key,),point,duration=duration))
                continue
            if key == "mouse_right":
                for move in moves:
                    choices.extend(Option("play", move + (key,), p) for p in visible)
            elif key=="dodge" or skill=="Escape_Shot":
                choices.extend(Option("play",(key,),p) for p in (
                    (480,151),(550,175),(580,244),(550,315),
                    (480,339),(440,285),(380,244),(410,175)))
            elif key=="flask":
                if "flask_empty" not in scene.signals:
                    choices.append(Option("play", (key,)))
            else:
                choices.extend(Option("play", (key,), p) for p in visible)
    return choices


_WORLD_SCREENS = frozenset(("field", "town", "hideout"))
PANEL_SCREENS = frozenset(_ALLOWED).difference(_WORLD_SCREENS,("death",))
_BLOCKED_SIGNALS = frozenset(("chat_open", "pause_dismiss", "esc_pause", "unknown_panel","review_denied"))
_INTERACTIONS = {
    "hideout": {"device", "waypoint", "ring", "stash"},
    "town": {"waypoint", "ring", "hideout"},
    "field": {"button", "ring", "ladder", "loot"},
    "atlas": {"node", "activate"},
    "stash": {"tab"},
    "death": {"revive"},
    "waypoint": {"hideout"},
}


def inventory_boundary(width, height):
    return min(615, int(960 * (1. - .66 * height / width)))


def _guided_pointer(scene, action):
    if not action.point or not is_safe_grid_point(*action.point):
        return False
    x, y = action.point
    if action.kind == "hover":
        return action.label == "unread" and scene.screen in ("atlas", "stash", "waypoint")
    if action.kind == "transfer":
        if action.label != "stone" or action.point not in scene.transfer_points:
            return False
        if scene.screen == "atlas":
            return ({"atlas", "selected", "slot_empty"}.issubset(scene.signals)
                    and "occupied" not in scene.signals and x >= scene.inventory_left and 320 <= y < 463)
        return (scene.screen == "stash" and {"personal", "stock"}.issubset(scene.signals)
                and x < scene.inventory_left)
    if action.kind == "click" and action.label == "close":
        return (scene.frame is not None and y < 46
                and panels._is_red_close_at(scene.frame, x, y, min_y=6))
    if x >= scene.inventory_left and (y < 480 or action.label != "button"):
        return False
    if action.kind == "click" and scene.screen in _WORLD_SCREENS and y < 480:
        if x + LabelBank.SHAPE[1] // 2 > scene.inventory_left:
            return False
    if action.kind == "play":
        return scene.screen == "field" and bool(scene.bars or scene.boss_point or "dodge" in action.keys
                                                or action.label == "preparation")
    if action.label == "activate":
        return (action.kind == "click" and scene.screen == "atlas" and
                {"atlas", "selected", "occupied"}.issubset(scene.signals) and "slot_empty" not in scene.signals)
    return action.kind == "click" and action.label in _INTERACTIONS.get(scene.screen, ())


def _covered_world(frame, *, allow_terrain=False):
    return bool(_cover_reason(frame,allow_terrain))


def _edge_bounds(line,x,width):
    window=16
    stroke=line*np.sign(np.median(line[x:x+width]))>6
    density=np.convolve(stroke,np.ones(window),mode="same")
    body=np.flatnonzero(density[x:x+width]>=window//2)
    if not len(body):
        return None
    center=x+body[len(body)//2]
    left=np.flatnonzero(density[:center]<window//2)
    right=np.flatnonzero(density[center:]<window//2)
    start=int(left[-1]) if len(left) else 0
    end=int(center+right[0]) if len(right) else len(line)
    def limits(point):
        if point in (0,len(line)):
            return point,point
        return point-window//4,point+window//4
    return limits(start),limits(end)


def _opposing_edges(lines,first,last,top,bottom):
    if lines is None or not first or not last:
        return False
    left,right=[sum((*a,*b))/4 for a,b in zip(first,last)]
    if left<16 or right>858:
        return False
    candidates=[[],[]]
    for x,y,u,v in lines.reshape(-1,4):
        if not (top+3<min(y,v) and max(y,v)<bottom-3 and abs(u-x)>=7):
            continue
        slope=(v-y)/(u-x)
        if not .5<=abs(slope)<=1.3:
            continue
        if slope<0 and abs(max(x,u)-left)<=10:
            candidates[0].append((min(y,v),-slope))
        if slope>0 and abs(min(x,u)-right)<=10:
            candidates[1].append((min(y,v),slope))
    return any(abs(a-b)<=6 and abs(s-t)<=.24 for a,s in candidates[0] for b,t in candidates[1])


def _cover_reason(frame,allow_terrain,details=None):
    from ui_header_detector import detect_ui_headers
    from .vision_atlas_mapping import _detect_atlas_top_chrome
    if _detect_atlas_top_chrome(frame, *frame.shape[:2]):
        height, width = frame.shape[:2]
        band = frame[:round(.105 * height), round(.43 * width):round(.57 * width)]
        rows = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY).mean(axis=1)
        if np.any(np.abs(np.diff(rows)) >= 40):
            return "atlas_header"
    if detect_ui_headers(frame).visible_panels:
        return "panel_header"
    gray = cv2.cvtColor(frame[54:467, :875], cv2.COLOR_BGR2GRAY)
    edges = np.diff(gray.astype(np.int16), axis=0)
    width = 176
    def edge_count(mask):
        return cv2.boxFilter(mask.astype(np.uint8), cv2.CV_32S, (width, 1),
                             normalize=False, borderType=cv2.BORDER_CONSTANT)
    counts = np.maximum(edge_count(edges > 6), edge_count(edges < -6))
    rows = counts[:, width//2:-width//2:12] >= width * .80
    lines=None
    uncertain=""
    for column in np.flatnonzero(rows.sum(axis=0) >= 2):
        ys = np.flatnonzero(rows[:, column])
        x = int(column) * 12
        for i, bottom in enumerate(ys):
            eligible = ys[:i][ys[:i] <= bottom - 64]
            if len(eligible):
                top=eligible[-1]
                content = gray[top+4:bottom-4, x:x+width]
                if np.mean(content < 55) < .89:
                    continue
                if details is not None:
                    details.update(left=x,right=x+width,top=int(top)+54,bottom=int(bottom)+54,
                                   spread=round(float(np.ptp(np.percentile(np.median(content,axis=1),(10,90)))),2),
                                   peak=int(content.max()))
                if not allow_terrain:
                    return "covered_panel"
                borders=edges[[top,bottom]]
                first,last=(_edge_bounds(line,x,width) for line in borders)
                aligned_ends=bool(first and last and all(a<=d and c<=b for (a,b),(c,d) in zip(first,last)))
                geometry=""
                if np.median(np.abs(borders[:,x:x+width]))>=18 or np.percentile(content,95)>=55:
                    if not first or not last:
                        return "panel_bounds"
                    if aligned_ends:
                        interior=np.median(content,axis=1)
                        layered=np.ptp(np.percentile(interior,(10,90)))>12
                        if not layered or np.any(content>100) or (first[0][0]==0 and first[1][1]==len(borders[0])):
                            geometry="panel_bounds"
                ink=cv2.morphologyEx(content,cv2.MORPH_TOPHAT,np.ones((9,9),np.uint8))
                row_floor=np.median(content,axis=1,keepdims=True)
                strokes=(ink>max(12.,ink.mean()+3*ink.std())).astype(np.uint8)
                count,labels,glyphs,_=cv2.connectedComponentsWithStats(strokes)
                contrast=np.bincount(labels[content>row_floor+12],minlength=count)
                letters=[(u+w//2,row+h,h) for i,(u,row,w,h,n) in enumerate(glyphs[1:],1)
                         if 1<=w<=36 and 6<=h<=32 and n>=6 and 2*contrast[i]>=n]
                for u,v,size in letters:
                    aligned=[p-u for p,q,h in letters if abs(q-v)<=2 and abs(p-u)<=2*size and size/2<=h<=2*size]
                    if min(aligned)<0<max(aligned):
                        if details is not None:
                            details["glyphs"]=[(int(x+p),int(top+58+q-h/2)) for p,q,h in letters if abs(q-v)<=2]
                        return "panel_text"
                def rim(y):
                    band=edges[max(0,y-6):y+7,x:x+width]
                    return ((band>12).sum(axis=1).max()>=width*.65
                            and (band< -12).sum(axis=1).max()>=width*.65)
                if rim(top) and rim(bottom):
                    geometry="panel_rims"
                sides=np.diff(gray[top+4:bottom-4].astype(np.int16),axis=1)
                if aligned_ends:
                    support=np.maximum((sides>6).mean(axis=0),(sides< -6).mean(axis=0))
                    if all((support[max(0,min(a,c)):max(b,d)+1]>.7).any()
                           for (a,b),(c,d) in zip(first,last)):
                        return "panel_sides"
                def continuous(sign):
                    support=sides*sign>6
                    return (support.mean(axis=0)>.7)&np.logical_and.reduce([
                        section.mean(axis=0)>.5 for section in np.array_split(support,3)])
                vertical=continuous(1)|continuous(-1)
                if vertical[:x+12].any() and vertical[x+width-12:].any():
                    return "panel_sides"
                if geometry:
                    if lines is None:
                        lines=cv2.createLineSegmentDetector(0).detect(gray)[0]
                    if not _opposing_edges(lines,first,last,top,bottom):
                        uncertain=geometry
    return uncertain


def world_input_block(scene,details=None,*,checked_shape=False):
    if not scene.inventory_closed or _is_inventory_panel_open(scene.frame):
        return "inventory"
    if scene.frame is None:
        return ""
    if scene.surface is not None and ((not checked_shape and _confirmation_visible(scene.surface)) or _is_inventory_panel_open(scene.surface)):
        return "protected_panel"
    terrain=scene.screen=="field" and "life_confirmed" in scene.signals and 0.<scene.life<=1.
    reason=_cover_reason(scene.frame,terrain,details)
    if (not terrain or scene.surface is None or reason not in ("","panel_bounds","panel_rims")
            or scene.surface.shape!=scene.frame.shape):
        return reason
    if details is not None:
        details.clear()
        details["resampled"]=True
    return _cover_reason(scene.surface,True,details)


def _registered_motion_only(scene):
    from .vision_field_access import FieldEvidence
    proof=scene.field_evidence
    return (isinstance(proof,FieldEvidence) and proof.motion and proof.consistent and proof.confidence==0.
            and dict(proof.details).get("band_review") is True and proof.matches(scene))


def world_scope(scene,details=None):
    from .vision_field_access import FieldEvidence,MIN_FIELD_LOGIT,WEAK_GEOMETRY
    evidence=scene.field_evidence
    if evidence is None:
        reason=world_input_block(scene,details)
    else:
        if not isinstance(evidence,FieldEvidence) or not evidence.matches(scene):
            return "none","stale_evidence"
        reason=evidence.geometry
        if details is not None:
            details.update(evidence.details)
            details.update(field_logit=round(evidence.confidence,3),confirmed=evidence.consistent)
        if not evidence.confidence>=MIN_FIELD_LOGIT and not (evidence.motion and reason in WEAK_GEOMETRY):
            return "none",reason or "unconfirmed_field"
    if not reason:
        return "normal",""
    if (reason in WEAK_GEOMETRY and evidence is not None
            and evidence.consistent and scene.screen=="field"
            and {"life_confirmed","tab_map_visible"}.issubset(scene.signals)
            and _BLOCKED_SIGNALS.isdisjoint(scene.signals) and "covered" not in scene.signals
            and 0.<scene.life<=1. and scene.inventory_closed
            and (_registered_motion_only(scene) or
                 (not _confirmation_visible(scene.frame) and not _confirmation_visible(scene.surface)))
            and not _is_inventory_panel_open(scene.surface)):
        return "keyboard_motion",reason
    return "none",reason


def guided_options(scene, bound, *, atlas_bound=False):
    wait = Option("wait")
    if (scene is not None and scene.screen=="stash" and scene.header_point
            and set(scene.signals)=={"covered","chat_open"} and scene.frame is not None
            and not _confirmation_visible(scene.frame)):
        x,y=scene.header_point
        if (754<=x<856 and 21<=y<53 and _close_button(scene.frame,(929,23,953,54))
                and is_safe_grid_point(x,y)):
            return [wait,Option("hover",point=scene.header_point,label="unread")]
    if (scene is None or scene.screen not in _ALLOWED or not _BLOCKED_SIGNALS.isdisjoint(scene.signals)
            or (_confirmation_visible(scene.frame) and not _registered_motion_only(scene))):
        return [wait]
    world = scene.screen in _WORLD_SCREENS
    if scene.verified_stock is not None:
        if not isinstance(scene.verified_stock,VerifiedStock) or not scene.verified_stock.current(scene):
            return [wait]
        return [wait]+[a for a in options(scene,(),click_durations=(.58,)) if
                       (a.kind=="transfer" and a.point==scene.verified_stock.point or
                        a.kind=="hover" and a.point==scene.header_point) and _guided_pointer(scene,a)]
    if scene.screen == "stash" and ("personal" not in scene.signals
            or not set(scene.signals).isdisjoint(("non_personal_stash", "inventory_only", "covered"))
            or not personal_stash_visible(scene.frame)):
        return [wait] + [action for action in options(scene, (), click_durations=(.58,))
                         if action.kind=="click" and action.label=="close" and _guided_pointer(scene,action)]
    scope=world_scope(scene)[0] if world else "normal"
    if scope=="none":
        return [wait]
    choices = [wait]
    for action in options(scene, bound, click_durations=(.58,), right_edge=scene.inventory_left):
        if scope=="keyboard_motion" and (action.kind!="play" or action.point or action.label
                or not action.keys or action.keys not in _DIRECTIONS):
            continue
        if action.kind == "play":
            if not world or not action.keys or not set(action.keys).issubset(bound):
                continue
            if not action.point and any(key != "flask" and not key.startswith("move_") for key in action.keys):
                if (not scene.cursor or len(action.keys) != 1 or not isinstance(bound, dict)
                        or bound.get(action.keys[0]) not in PREPARATIONS):
                    continue
                action = replace(action, point=tuple(scene.cursor), label="preparation")
            if action.point and not _guided_pointer(scene, action):
                continue
        elif action.kind == "panel":
            if not (world and action.label == "open_tab_map" and action.label in bound):
                continue
        elif not _guided_pointer(scene, action):
            continue
        choices.append(action)
    return list(dict.fromkeys(choices))


def guided_action_present(action, screen, scene, bound, *, atlas_bound=False):
    return (scene is not None and scene.screen == screen
            and action in guided_options(scene, bound, atlas_bound=atlas_bound))


def _action_vector(frame, option, *, completed_map=False):
    x, y = option.point or (480, 264)
    patch = frame[y-9:y+10, x-10:x+11]
    return [*(float(option.kind == k) for k in _TYPES),
            *(float(k in option.keys or (k=="skill_1" and option.keys==("mouse_left",))) for k in _KEYS),
            *(float((option.label == t and not (completed_map and t == "ring"))
                    or (option.label == "open_tab_map" and t == "tab")) for t in _TARGETS),
            (x - 480) / 480., (y - 264) / 312., option.duration / 2.,
            *(patch.mean(axis=(0, 1)) / 510. if option.point else (0., 0., 0.))]


def tracked_point(action, before, after, scene=None):
    if action.kind != "click" or action.label not in ("device","waypoint","ring","stash","supply_vendor"):
        return None
    if scene is None:
        if action.label == "ring" or not action.point:
            return None
        if (before is None or after is None or getattr(before, "shape", None) != (576, 960, 3)
                or getattr(after, "shape", None) != (576, 960, 3)):
            return None
        x, y = int(action.point[0]), int(action.point[1])
        if not (24 <= x < 936 and 20 <= y < 465):
            return None
        if before is after:
            return (x, y)
        glyph = cv2.cvtColor(before[y - 5:y + 6, x - 12:x + 13], cv2.COLOR_BGR2GRAY)
        if float(glyph.std()) <= 14.:
            if float(np.abs(before[y - 5:y + 6, x - 12:x + 13].astype(np.int16)
                            - after[y - 5:y + 6, x - 12:x + 13].astype(np.int16)).mean()) < 4.:
                return (x, y)
            return None
        sx0, sx1 = max(20, x - 162), min(940, x + 163)
        sy0, sy1 = max(24, y - 135), min(465, y + 136)
        if sx1 - sx0 < 25 or sy1 - sy0 < 11:
            return None
        search = cv2.cvtColor(after[sy0:sy1, sx0:sx1], cv2.COLOR_BGR2GRAY)
        _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(search, glyph, cv2.TM_CCOEFF_NORMED))
        if score < .73:
            return None
        u, v = int(sx0 + loc[0] + 12), int(sy0 + loc[1] + 5)
        if not (35 <= u < 925 and 35 <= v < 455) or float(np.hypot(u - x, v - y)) > 200.:
            return None
        if action.label == "device":
            patch = after[max(0, v - 6):v + 7, max(0, u - 6):u + 7]
            blue = (patch[:, :, 0].astype(np.int16) - patch[:, :, 2] > 28) & (patch[:, :, 0] > 183)
            if float(blue.mean()) >= .25:
                return None
        return (u, v)
    if action.label=="supply_vendor" and "supply_seek_vendor" not in scene.signals:
        return None
    same = [target.point for target in scene.targets if target.name == action.label]
    if len(same) != 1:
        return None
    delta = np.subtract(same[0],action.point)
    distance = np.linalg.norm(delta)
    x,y = action.point
    u,v = same[0]
    y_min, y_max = (45, 436) if action.label == "supply_vendor" else (60, 435)
    if (scene.screen=="hideout" and scene.inventory_closed and action.label in ("device","stash","supply_vendor")
            and 4<distance<=240 and 65<=x<895 and 65<=u<895 and y_min<=y<y_max and y_min<=v<y_max):
        glyph=cv2.cvtColor(before[y-5:y+6,x-12:x+13],cv2.COLOR_BGR2GRAY)
        area=cv2.cvtColor(after[v-9:v+10,u-16:u+17],cv2.COLOR_BGR2GRAY)
        if glyph.std()>20 and cv2.minMaxLoc(cv2.matchTemplate(area,glyph,cv2.TM_CCOEFF_NORMED))[1]>=.73:
            return same[0]
    if action.label in ("stash","supply_vendor") or not 4<distance<90:
        return None
    x0,y0 = max(0,min(x-152,656)),max(0,min(y-104,368))
    def tile(image):
        return cv2.cvtColor(image[y0:y0+208,x0:x0+304],cv2.COLOR_BGR2GRAY).astype(np.float32)
    shift,confidence = cv2.phaseCorrelate(tile(before),tile(after),cv2.createHanningWindow((304,208),cv2.CV_32F))
    if confidence >= .24 and np.linalg.norm(np.subtract(shift,delta)) <= 4.:
        return same[0]
    return None


PRE_BAR_ACTION_DIM = len(_TYPES) + len(_KEYS) + len(_TARGETS) + 6
EXTRA_ACTION_START = PRE_BAR_ACTION_DIM + 1
EXTRA_TARGETS_END = EXTRA_ACTION_START + len(_EXTRA_TARGETS)
ROLE_ACTION_START = EXTRA_TARGETS_END + 1
ROLE_ACTION_END = ROLE_ACTION_START + 4
LEGACY_ACTION_DIM = ROLE_ACTION_END + 2
TARGET_SLICE = np.r_[
    len(_TYPES)+len(_KEYS):len(_TYPES)+len(_KEYS)+len(_TARGETS),
    EXTRA_ACTION_START:EXTRA_TARGETS_END,
    ROLE_ACTION_START:ROLE_ACTION_END,
]
PRE_MAP_STATE_DIM = 96 + len(_SCREENS) + len(_TARGETS) + 8 + PRE_BAR_ACTION_DIM
_SUPPLY_SIGNALS = ("bag_unmarked", "bag_marked", "personal", "stock", "occupied")
_HUB_SIGNALS = ("atlas_check_available", "atlas_checked")
_FLASK_SIGNALS = ("flask_liquid", "flask_empty")
_FIELD_STATE_SIGNALS = ("incomplete_map", "early_exit_pending")
LEGACY_STATE_DIM = (PRE_MAP_STATE_DIM + len(_SUPPLY_SIGNALS) + len(COMBAT_SIGNALS)
                    + len(_HUB_SIGNALS) + len(_FLASK_SIGNALS) + len(_FIELD_STATE_SIGNALS) + 1 + 3)

PURE_TYPES = ("wait", "play", "click", "transfer", "panel", "market_text")
_PURE_ZONE_KINDS = ("hideout", "field", "stash", "atlas", "vendor", "atlas_tree", "death", "other")
_PURE_ZONE_ALIASES = {"combat": "field", "vendor_dialog": "vendor", "town": "hideout", "town_move": "hideout", "hub": "hideout", "exchange": "hideout", "market": "hideout", "map": "field"}
STATE_DIM = 1440
ACTION_DIM = 256


def normalize_zone_kind(zone_kind):
    text = str(zone_kind or "").strip().lower()
    mapped = _PURE_ZONE_ALIASES.get(text, text)
    return mapped if mapped in _PURE_ZONE_KINDS else "other"


PANEL_DOMAINS = frozenset(normalize_zone_kind(screen) for screen in PANEL_SCREENS)


def is_safe_grid_point(x, y):
    px, py = int(x), int(y)
    if not (16 <= px <= 944 and 12 <= py <= 558):
        return False
    if px < 85 and py < 48:
        return False
    if px < 350 and 385 <= py <= 490:
        return False
    if px < 55 and py >= 490:
        return False
    return True


_AIM_5X3_POINTS = tuple(
    (x, y) for y in (144, 288, 432) for x in (160, 320, 480, 640, 800) if is_safe_grid_point(x, y)
)
_DODGE_POINTS = tuple(
    pt for pt in (
        (480, 150), (580, 175), (610, 244), (580, 325),
        (480, 355), (380, 325), (350, 244), (380, 175),
    )
    if is_safe_grid_point(*pt)
)


_GRID_24X14_POINTS = tuple(
    dict.fromkeys(
        (round((c + 0.5) * 960 / 24), round((r + 0.5) * 576 / 14))
        for r in range(14)
        for c in range(24)
        if is_safe_grid_point(round((c + 0.5) * 960 / 24), round((r + 0.5) * 576 / 14))
    )
)
_TOP_MODAL_BAR_POINTS = tuple(
    (x, y)
    for y in (16, 36, 42, 48, 92)
    for x in range(90, 945, 10)
    if is_safe_grid_point(x, y)
)
_CENTER_MODAL_CLOSE_BAR_POINTS = tuple(
    (x, y)
    for y, x0, x1 in ((198, 640, 760), (377, 480, 590))
    for x in range(x0, x1 + 1, 10)
    if is_safe_grid_point(x, y)
)
_PANEL_ACTION_BAR_POINTS = tuple(
    (x, 377)
    for x in range(360, 480, 10)
    if is_safe_grid_point(x, 377)
)
_INVENTORY_ROW_1_POINTS = tuple(
    (x, 330)
    for x in range(660, 935, 15)
    if is_safe_grid_point(x, 330)
)
_MODAL_CLOSE_BAR_POINTS = tuple(dict.fromkeys((*_TOP_MODAL_BAR_POINTS, *_CENTER_MODAL_CLOSE_BAR_POINTS)))
_BASE_CLICK_GRID_POINTS = tuple(dict.fromkeys((
    *_GRID_24X14_POINTS,
    *_MODAL_CLOSE_BAR_POINTS,
    *_PANEL_ACTION_BAR_POINTS,
    *_INVENTORY_ROW_1_POINTS,
)))


def _grid_bucket(x, y):
    xn = np.float32((x - 480.0) / 480.0)
    yn = np.float32((y - 288.0) / 288.0)
    return (
        int(np.clip(np.rint((xn + 1.0) * 48.0), 0, 96)),
        int(np.clip(np.rint((yn + 1.0) * 48.0), 0, 96)),
    )


def _non_colliding_grid_points(candidates, base_points, *, nudge=False):
    seen = {_grid_bucket(*pt) for pt in base_points}
    offsets = ((0, 0), (0, -3), (0, 3), (-3, 0), (3, 0)) if nudge else ((0, 0),)
    added = []
    for x, y in candidates:
        for dx, dy in offsets:
            px, py = x + dx, y + dy
            if not is_safe_grid_point(px, py):
                continue
            key = _grid_bucket(px, py)
            if key not in seen:
                seen.add(key)
                added.append((px, py))
                break
    return tuple(added)


_STASH_MAP_TAB_POINTS = _non_colliding_grid_points(
    ((x, 62) for x in range(60, 221, 10)),
    _BASE_CLICK_GRID_POINTS,
)
_ATLAS_DENSE_GRID_POINTS = _non_colliding_grid_points(
    ((x, y) for y in range(100, 466, 12) for x in range(95, 636, 15)),
    (*_BASE_CLICK_GRID_POINTS, *_STASH_MAP_TAB_POINTS),
    nudge=True,
)
_CLICK_GRID_POINTS = tuple(dict.fromkeys((
    *_BASE_CLICK_GRID_POINTS,
    *_STASH_MAP_TAB_POINTS,
    *_ATLAS_DENSE_GRID_POINTS,
)))
_TRANSFER_GRID_POINTS = tuple(dict.fromkeys((*_GRID_24X14_POINTS, *_INVENTORY_ROW_1_POINTS)))


def pure_options(bound, *, atlas_bound=False, zone_kind="other"):
    choices = [Option("wait", duration=0.5)]
    for pt in _CLICK_GRID_POINTS:
        choices.append(Option("click", point=pt, duration=0.45))
    for pt in _TRANSFER_GRID_POINTS:
        choices.append(Option("transfer", point=pt, duration=0.45))
    moves = [m for m in _DIRECTIONS if set(m).issubset(bound)]
    choices.extend(Option("play", m, duration=0.58) for m in moves if m)
    choices.extend(Option("play", m, duration=1.45) for m in moves if m)
    if "dodge" in bound:
        choices.extend(Option("play", ("dodge",), pt, duration=0.45) for pt in _DODGE_POINTS)
    if "flask" in bound and (not isinstance(bound, dict) or bound.get("flask") != ""):
        choices.append(Option("play", ("flask",), duration=0.25))
    for key in _KEYS[4:]:
        if key in ("dodge", "flask") or key not in bound:
            continue
        if isinstance(bound, dict) and bound.get(key) == "":
            continue
        choices.extend(Option("play", (key,), pt, duration=0.58) for pt in _AIM_5X3_POINTS)
    choices.append(Option("panel", label="open_tab_map", duration=0.3))
    if normalize_zone_kind(zone_kind) != "field":
        choices.append(Option("panel", label="open_market", duration=0.4))
        choices.append(Option("market_text", label="waystone_search", duration=0.4))
    return choices


def _frame_edge_diff_maps(frame, prev_frame=None):
    small = cv2.resize(frame, (24,14), interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
    gy = cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    edge = np.minimum(1., (np.abs(gx)+np.abs(gy))*.5)
    diff = np.zeros((6,12), np.float32)
    if isinstance(prev_frame, np.ndarray) and prev_frame.shape == frame.shape:
        old = cv2.resize(prev_frame,(12,6),interpolation=cv2.INTER_AREA).astype(np.float32)
        current = cv2.resize(frame,(12,6),interpolation=cv2.INTER_AREA).astype(np.float32)
        diff = np.abs(current-old).mean(axis=2)/255.
    return small, edge, diff


def encode_visual_state(
    frame,
    prev_frame=None,
    *,
    zone_kind="other",
    prev_cursor=None,
    prev_action_vec=None,
    dead_hideout_portal=False,
    map_cleared=False,
    map_overtime=False,
    need_waystone_supply=False,
):
    small, edge, diff_12x6 = _frame_edge_diff_maps(frame, prev_frame)
    zk = normalize_zone_kind(zone_kind)
    z_idx = _PURE_ZONE_KINDS.index(zk)
    zone_onehot = np.zeros(len(_PURE_ZONE_KINDS), dtype=np.float32)
    zone_onehot[z_idx] = 1.0
    if prev_cursor is not None and len(prev_cursor) >= 2:
        pc = np.array([(float(prev_cursor[0]) - 480.0) / 480.0, (float(prev_cursor[1]) - 288.0) / 288.0], dtype=np.float32)
    else:
        pc = np.zeros(2, dtype=np.float32)
    act_sum = np.zeros(14, dtype=np.float32)
    if prev_action_vec is not None and len(prev_action_vec) >= ACTION_DIM:
        pv = np.asarray(prev_action_vec, dtype=np.float32)
        act_sum[1:6] = pv[1:6]
        if pv[4] > .5:
            act_sum[1:4] = pv[23:26]
        act_sum[6] = pv[9] - pv[8]
        act_sum[7] = pv[7] - pv[6]
        act_sum[8] = float(pv[2] > 0.5 or pv[3] > 0.5 or abs(pv[21]) > 1e-4 or abs(pv[22]) > 1e-4)
        act_sum[9] = float(pv[10] > 0.5 or pv[13:21].any())
        act_sum[10] = pv[11]
    act_sum[0] = 1.0 if dead_hideout_portal else 0.0
    act_sum[11] = 1.0 if need_waystone_supply else 0.0
    act_sum[12] = 1.0 if map_cleared else 0.0
    act_sum[13] = 1.0 if map_overtime else 0.0
    return np.concatenate([
        (small[..., ::-1] - 0.5).ravel(),
        edge.ravel(),
        diff_12x6.ravel(),
        zone_onehot,
        pc,
        act_sum,
    ]).astype(np.float32)


def _fine_feature_maps(frame, prev_frame=None):
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3
            or frame.shape[2] != 3 or frame.shape[0] <= 0 or frame.shape[1] <= 0):
        return (
            np.zeros((72, 120, 3), dtype=np.float32),
            np.zeros((72, 120), dtype=np.float32),
            np.zeros((72, 120), dtype=np.float32),
        )
    small = cv2.resize(frame, (120, 72), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.minimum(1.0, (np.abs(gx) + np.abs(gy)) * .5)
    if (prev_frame is not None and isinstance(prev_frame, np.ndarray)
            and prev_frame.ndim == 3 and prev_frame.shape[2] == 3 and prev_frame.shape[:2] == frame.shape[:2]):
        prev_small = cv2.resize(prev_frame, (120, 72), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
        diff = cv2.boxFilter(np.abs(small - prev_small).mean(axis=2), -1, (3, 3))
    else:
        diff = np.zeros((72, 120), dtype=np.float32)
    return small, edge, diff


@lru_cache(maxsize=8)
def _option_geometry(choices):
    out = np.zeros((len(choices), ACTION_DIM), np.float32)
    ptr = np.array([i for i, opt in enumerate(choices) if opt.point], dtype=np.intp)
    for i, opt in enumerate(choices):
        if opt.kind in PURE_TYPES:
            out[i, PURE_TYPES.index(opt.kind)] = 1.
        for k in opt.keys:
            if k in _KEYS:
                out[i, 6+_KEYS.index(k)] = 1.
        out[i, 23:27] = (opt.label == "open_tab_map", opt.label == "open_market",
                         opt.label == "open_atlas_tree", opt.duration / 2.)
    xy = np.array([choices[i].point for i in ptr], np.float32).reshape(-1, 2)
    uv = np.clip(xy / np.array((960,576), np.float32), 0., 1.)
    out[ptr,21:23] = 2.*uv - 1.
    click, transfer = out[ptr,2] > .5, out[ptr,3] > .5
    kinds = (click, transfer, ~(click | transfer))
    for mask, cols, rows, sigma, start in ((click,12,8,.038,27),(click,4,3,.11,123),
                                           (transfer,8,5,.052,135),(kinds[2],5,3,.12,175)):
        u, v = np.meshgrid((np.arange(cols,dtype=np.float32)+.5)/cols,(np.arange(rows,dtype=np.float32)+.5)/rows)
        delta = uv[mask,None,:] - np.column_stack((u.ravel(),v.ravel()))
        distance = np.einsum("ijk,ijk->ij",delta,delta)
        if len(distance):
            distance -= distance.min(axis=1, keepdims=True)
            out[ptr[mask],start:start+cols*rows] = np.exp(-distance/(2.*sigma*sigma))
    x, y = np.rint(uv * (120,72) - .5).astype(np.intp).T
    x, y = x.clip(0,119), y.clip(0,71)
    px = (x[:,None] + np.arange(-1,2)).clip(0,119)
    py = (y[:,None] + np.arange(-1,2)).clip(0,71)
    return out, ptr, x, y, px, py, kinds


def pure_features(frame, choices, prev_frame=None):
    geometry, ptr, x, y, px, py, kinds = _option_geometry(tuple(choices))
    out = geometry.copy()
    if len(ptr):
        small, edge, diff = _fine_feature_maps(frame, prev_frame)
        rgb = small[py[:,:,None], px[:,None,:]]
        gradients = edge[py[:,:,None], px[:,None,:]].reshape(-1,9)
        near = cv2.boxFilter(small,-1,(3,3), borderType=cv2.BORDER_REPLICATE)
        contrast = near[y,x] - cv2.boxFilter(small,-1,(9,9))[y,x]
        center = small[y,x]
        b,g,r = center.T
        peak = center.max(axis=1)
        saturation = (peak-center.min(axis=1))/np.maximum(peak,1./255.)
        change = cv2.dilate(diff,np.ones((3,3),np.uint8))[y,x]
        local = np.empty((len(ptr),66),np.float32)
        local[:,:27] = rgb.reshape(-1,27)
        local[:,27:36] = gradients
        local[:,36:39] = contrast
        local[:,39:45] = np.column_stack((b-r,g-r,b-g,saturation,peak**2,change))
        summary = np.column_stack((contrast,b-r,saturation,gradients.max(axis=1),change))
        for i, mask in enumerate(kinds):
            local[:,45+7*i:52+7*i] = mask[:,None]*summary
        out[ptr,190:] = local
    return out


def pure_action_groups(vectors):
    arr = np.asarray(vectors, dtype=np.float32)
    out = np.zeros((len(arr), 26), dtype=np.int32)
    out[:, :6] = (arr[:, :6] > 0.5).astype(np.int32)
    out[:, 6:21] = (arr[:, 6:21] > 0.5).astype(np.int32)
    out[:, 21:24] = (arr[:, 23:26] > 0.5).astype(np.int32)
    click_mask = (arr[:, 2] > 0.5) | (arr[:, 3] > 0.5)
    if click_mask.any():
        out[click_mask, 24] = np.clip(np.rint((arr[click_mask, 21] + 1.0) * 48.0), 0, 96).astype(np.int32)
        out[click_mask, 25] = np.clip(np.rint((arr[click_mask, 22] + 1.0) * 48.0), 0, 96).astype(np.int32)
    return out


def reward_net_action_vec(
    frame,
    opt,
    *,
    dead_hideout_portal=False,
    map_cleared=False,
    map_overtime=False,
    need_waystone_supply=False,
):
    vec = np.zeros(56, dtype=np.float32)
    if opt.kind == "wait":
        vec[0] = 1.0
    elif opt.kind == "click":
        vec[2] = 1.0
    elif opt.kind == "hover":
        vec[3] = 1.0
    elif opt.kind == "transfer":
        vec[4] = 1.0
        vec[len(_TYPES) + len(_KEYS) + _TARGETS.index("stone")] = 1.0
    elif opt.kind == "panel":
        vec[5] = 1.0
    elif opt.kind == "market_text":
        vec[5] = 1.0
        vec[EXTRA_ACTION_START + _EXTRA_TARGETS.index("supply_shop")] = 1.0
    else:
        vec[1] = 1.0
    if opt.label == "open_tab_map":
        vec[PRE_BAR_ACTION_DIM] = 1.0
    elif opt.label == "open_atlas_tree":
        vec[EXTRA_ACTION_START] = 1.0
    elif opt.label == "open_market":
        vec[EXTRA_ACTION_START + _EXTRA_TARGETS.index("supply_vendor")] = 1.0
    for key in opt.keys:
        if key in _KEYS:
            vec[len(_TYPES) + _KEYS.index(key)] = 1.0
    base = len(_TYPES) + len(_KEYS) + len(_TARGETS)
    if opt.point:
        px, py = int(opt.point[0]), int(opt.point[1])
        vec[base] = (px - 480.0) / 480.0
        vec[base + 1] = (py - 264.0) / 312.0
        if isinstance(frame, np.ndarray) and frame.ndim == 3:
            bh, bw = frame.shape[:2]
            cx = int(np.clip(round(px * bw / 960.0), 0, bw - 1))
            cy = int(np.clip(round(py * bh / 576.0), 0, bh - 1))
            patch = frame[max(0, cy - 9):min(bh, cy + 10), max(0, cx - 10):min(bw, cx + 11)]
            if patch.size:
                vec[base + 3:base + 6] = patch.mean(axis=(0, 1)) / 510.0
    vec[base + 2] = float(opt.duration) / 2.0
    vec[52] = 1.0 if need_waystone_supply else 0.0
    vec[53] = 1.0 if dead_hideout_portal else 0.0
    vec[54] = 1.0 if map_cleared else 0.0
    vec[55] = 1.0 if map_overtime else 0.0
    return vec


def action_groups(vectors, state=None, *, collapse_move=None):
    base = len(_TYPES) + len(_KEYS) + len(_TARGETS)
    categorical = vectors[:, :base].copy()
    if collapse_move is None and state is not None and len(state) >= LEGACY_STATE_DIM - 3:
        hideout_bit = 96 + _SCREENS.index("hideout")
        field_bit = 96 + _SCREENS.index("field")
        incomplete_bit = LEGACY_STATE_DIM - 6
        target_start = len(_TYPES) + len(_KEYS)
        if float(state[hideout_bit]) > .5:
            bag_unmarked_bit = PRE_MAP_STATE_DIM + _SUPPLY_SIGNALS.index("bag_unmarked")
            mask = np.ones(len(_TARGETS), bool)
            mask[_TARGETS.index("waypoint")] = False
            mask[_TARGETS.index("ring")] = False
            if float(state[bag_unmarked_bit]) < .5 or float(state[incomplete_bit]) > .5:
                mask[_TARGETS.index("stash")] = False
            has_target = bool((vectors[:, target_start:base][:, mask] > .5).any())
            has_role_target = (vectors.shape[1] >= ROLE_ACTION_END
                               and bool((vectors[:, ROLE_ACTION_START + 3] > .5).any()))
        else:
            has_target = bool((vectors[:, target_start:base] > .5).any())
            has_role_target = (vectors.shape[1] >= ROLE_ACTION_END
                               and bool((vectors[:, ROLE_ACTION_START:ROLE_ACTION_END] > .5).any()))
        has_vendor = (vectors.shape[1] >= EXTRA_TARGETS_END
                      and bool((vectors[:, EXTRA_ACTION_START + _EXTRA_TARGETS.index("supply_vendor")] > .5).any()))
        collapse_move = (float(state[hideout_bit]) > .5
                         or (float(state[field_bit]) > .5 and float(state[incomplete_bit]) < .5)) and (
                             has_target or has_role_target or has_vendor)
    if collapse_move:
        play_mask = categorical[:, _TYPES.index("play")] > .5
        key_start = len(_TYPES)
        categorical[play_mask, key_start:key_start + 4] = 0.
    if vectors.shape[1] >= ROLE_ACTION_END:
        extra = vectors[:, EXTRA_ACTION_START:EXTRA_TARGETS_END].copy()
        if state is not None and len(state) >= LEGACY_STATE_DIM - 3:
            hideout_bit = 96 + _SCREENS.index("hideout")
            atlas_checked_bit = (PRE_MAP_STATE_DIM + len(_SUPPLY_SIGNALS)
                                 + len(COMBAT_SIGNALS) + _HUB_SIGNALS.index("atlas_checked"))
            open_col = _EXTRA_TARGETS.index("open_atlas_tree")
            if float(state[hideout_bit]) > .5 and float(state[atlas_checked_bit]) > .5:
                open_mask = extra[:, open_col] > .5
                if open_mask.any():
                    categorical[open_mask, _TYPES.index("wait")] = 1.
                    extra[open_mask, open_col] = 0.
        return np.column_stack((categorical, extra, vectors[:, ROLE_ACTION_START:ROLE_ACTION_END]))
    if vectors.shape[1] > EXTRA_ACTION_START:
        return np.column_stack((categorical, vectors[:, EXTRA_ACTION_START:EXTRA_TARGETS_END]))
    return categorical


def features(frame, scene, choices, embedding, previous):
    names = {t.name for t in scene.targets}
    completed_map = scene.screen == "field" and ("map_cleared" in scene.signals or "complete" in scene.signals)
    return_map = completed_map or (scene.screen == "field" and "map_overtime" in scene.signals)
    incomplete_map = scene.screen == "field" and not return_map
    stash_checked = (scene.screen == "hideout"
                     and not {"supply_empty_tier", "supply_empty_t1", "supply_seek_vendor", "supply_check_device"}.isdisjoint(scene.signals))
    stale_portal = scene.screen == "hideout" and "stale_portal" in scene.signals
    recoverable = (min(max(0., 1. - scene.life), max(0., float(scene.life_lost)))
                   if scene.screen == "field" and 0. < scene.life <= 1. else 0.)
    steer = scene.waypoint if getattr(scene, "waypoint", None) is not None else scene.offset
    state = np.array([*embedding, *(float(name == scene.screen) for name in _SCREENS),
                      *(float(name in names) for name in _TARGETS),
                      scene.life, scene.mana, scene.enemy, min(1., scene.stalled / 3.),
                      np.clip(scene.shift.real / 48., -1., 1.), np.clip(scene.shift.imag / 48., -1., 1.),
                      float("map_cleared" in scene.signals), min(1., len(scene.motion) / 16.),
                      *(previous[:PRE_BAR_ACTION_DIM] if previous is not None else np.zeros(PRE_BAR_ACTION_DIM)),
                      *(float(flag in scene.signals) for flag in _SUPPLY_SIGNALS),
                      *(float(flag in scene.signals) for flag in COMBAT_SIGNALS),
                      *(float(flag in scene.signals) for flag in _HUB_SIGNALS),
                      *(float(flag in scene.signals) for flag in _FLASK_SIGNALS),
                      float(incomplete_map or stash_checked),
                      float("early_exit_pending" in scene.signals or "stale_portal" in scene.signals),
                      recoverable,
                      float(steer is not None),
                      *(np.asarray(steer or (0.,0.))/160.)], np.float32)
    flask_need = max(0., 1. - scene.life) if 0. < scene.life < .95 else 0.
    flask_full = float(scene.life >= .95)
    actions = np.array([_action_vector(frame, opt, completed_map=return_map)
                        + [float(bool(aim_relation(opt,scene.bars))),
                           *(float(opt.label == t) for t in _EXTRA_TARGETS),
                           float(aim_relation(opt,scene.bars) == "direct"),
                           float((incomplete_map or stale_portal) and opt.label == "ring"),
                           float(incomplete_map and opt.label == "button"),
                           float(return_map and opt.label == "ring"),
                           float(scene.screen == "hideout" and not stale_portal and opt.label == "ring"),
                           flask_need if "flask" in opt.keys else 0.,
                           flask_full if "flask" in opt.keys else 0.]
                        for opt in choices], np.float32)
    return state, actions


def map_complete(lines):
    return any(re.fullmatch(r"(?:지도(?:가)?완료(?:되었습니다|됨)?|mapcomplete[d]?)[.!]?",
                            "".join(text.lower().split())) for text in lines)


def _tooltip_level(text):
    match = re.fullmatch(r"(?:[0-9ivx]{0,2}(?:[^\w\d]|_){0,3}|(?:[^\w\d]|_){0,3})(?:[가-힣]?스터레[벨별]|monsterlevel)[:：](\d{2})", "".join(text.lower().split()))
    return int(match[1]) if match else None


def _tooltip_tier_hint(text):
    matches = re.findall(r"(?<!\d)(\d{1,2})등급|tier(\d{1,2})(?!\d)", "".join(text.lower().split()))
    return int(matches[0][0] or matches[0][1]) if len(matches) == 1 else None


def waystone_tier(lines):
    tiers = set()
    levels = set()
    modified = False
    for text in lines:
        text = "".join(text.lower().split())
        level = _tooltip_level(text)
        if level is not None:
            levels.add(level)
        match = re.fullmatch(r"([가-힣a-z]{1,24})?(?:경로석\((\d{1,2})등급\)|waystone\(tier(\d{1,2})\))"
                             r"([-–—][가-힣a-z]{1,32})?", text)
        if match:
            tiers.add(int(match[2] or match[3]))
            modified |= bool(match[1] or match[4])
    if tiers == {1} and (levels or modified) and levels != {65}:
        return 0
    return next(iter(tiers)) if len(tiers) == 1 and 1 <= min(tiers) <= 16 else 0


_BUTTON = np.array([
    [92, 77, 68, 77, 67, 67, 64, 63, 61, 65, 62, 70, 87, 59],
    [113, 58, 66, 78, 80, 78, 81, 85, 76, 74, 73, 69, 85, 50],
    [73, 34, 23, 26, 38, 77, 92, 70, 56, 28, 21, 25, 30, 53],
    [55, 30, 22, 27, 67, 111, 93, 113, 82, 49, 25, 21, 29, 74],
    [59, 41, 26, 35, 93, 90, 47, 59, 96, 66, 30, 27, 72, 63],
    [54, 34, 26, 55, 81, 103, 42, 64, 108, 65, 31, 24, 44, 66],
    [41, 35, 32, 48, 67, 97, 88, 98, 83, 51, 32, 31, 30, 67],
    [54, 41, 38, 45, 48, 68, 76, 76, 55, 46, 41, 36, 45, 45],
    [46, 40, 42, 51, 51, 55, 57, 56, 51, 51, 50, 53, 69, 40],
    [23, 24, 28, 34, 32, 28, 29, 31, 28, 35, 27, 32, 29, 27],
], np.uint8)


def portal_button(frame):
    roi = cv2.cvtColor(frame[490:544, 670:817], cv2.COLOR_BGR2GRAY)
    small = cv2.resize(roi, (76, 28), interpolation=cv2.INTER_AREA)
    _, confidence, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(small, _BUTTON, cv2.TM_CCOEFF_NORMED))
    if confidence > .74:
        return 670 + round((x + 7) * 147 / 76), 490 + round((y + 5) * 54 / 28)
    return None


def _pixel(point):
    return round(point[0] * 960), round(point[1] * 576)


def _grid_axis(profile, start, pitch, count):
    strength = np.maximum(0., profile - .5 * (np.roll(profile,2) + np.roll(profile,-2)))
    centers = np.arange(round(start-.45*pitch),round(start+.45*pitch))
    steps = np.linspace(pitch*.96, pitch*1.04, 49)
    probes = np.rint(centers[:,None,None] + steps[None,:,None] * np.arange(count+1)).astype(int)
    samples = strength[probes.clip(0,len(profile)-1)]
    quality = np.minimum(samples,42.).mean(axis=-1)
    i,j = np.unravel_index(np.argmax(quality),quality.shape)
    if (samples[i,j] > 8.).sum() < count*.7:
        return None
    return probes[i,j]


def stamped_cells(raw):
    if raw is None:
        return ()
    h,w = raw.shape[:2]
    pitch = h * .0486
    area = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    xs = _grid_axis(area[round(h*.57):round(h*.78)].mean(axis=0), w*.683, pitch, 12)
    ys = _grid_axis(area[:,round(w*.696):round(w*.98)].mean(axis=1), h*.55, pitch, 5)
    return _tier_marks(raw,xs,ys,pitch,10)


def _bag_occupied_cells(raw):
    if raw is None:
        return ()
    h, w = raw.shape[:2]
    pitch = h * .0486
    area = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    xs = _grid_axis(area[round(h * .57):round(h * .78)].mean(axis=0), w * .683, pitch, 12)
    ys = _grid_axis(area[:, round(w * .696):round(w * .98)].mean(axis=1), h * .55, pitch, 5)
    if xs is None or ys is None or xs[-1] > w or ys[-1] > h:
        return ()
    points = []
    for y, y2 in zip(ys, ys[1:]):
        for x, x2 in zip(xs, xs[1:]):
            patch = raw[y + 4:y2 - 4, x + 4:x2 - 4]
            if patch.size and float(np.percentile(patch.max(axis=2), 95)) >= 30:
                cx, cy = round((int(x) + int(x2)) * 480 / w), round((int(y) + int(y2)) * 288 / h)
                if 650 <= cx < 906 and 316 <= cy < 463:
                    points.append((cx, cy))
    return tuple(points)


def stock_cells(raw):
    h,w = raw.shape[:2]
    pitch = h * .0452
    gray = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    xs = _grid_axis(gray[round(h*.34):round(h*.66)].mean(axis=0), w*.02, pitch, 12)
    ys = _grid_axis(gray[:,round(w*.02):round(w*.306)].mean(axis=1), h*.317, pitch, 8)
    return _tier_marks(raw,xs,ys,pitch,12)


def _tier_marks(raw,xs,ys,pitch,cols):
    h,w = raw.shape[:2]
    if xs is None or ys is None or xs[-1] > w or ys[-1] > h:
        return None
    points = []
    for row in range(len(ys)-1):
        for col in range(cols):
            x,y = xs[col+1],ys[row+1]
            tile = raw[y-round(.40*pitch):y-2,x-round(.30*pitch):x-2]
            mask = cv2.inRange(cv2.cvtColor(tile,cv2.COLOR_BGR2HSV),(0,0,144),(180,78,255))
            marks = cv2.connectedComponentsWithStats(mask)[2][1:]
            if any(ww <= .085*pitch and .145*pitch <= hh <= .30*pitch
                   and hh >= 3*ww and count >= .75*hh for _,_,ww,hh,count in marks):
                points.append((round(float(x+xs[col])*480/w),round(float(y+ys[row])*288/h)))
    return tuple(points)


def _close_button(frame, bounds, max_y=None, *, require_red_base=False):
    x1,y1,x2,y2 = bounds
    x1,y1=max(1,x1),max(1,y1)
    x2,y2=min(frame.shape[1]-1,x2),min(frame.shape[0]-1,y2)
    if x2<=x1 or y2<=y1:
        return None
    red=frame[y1-1:y2+1,x1-1:x2+1,2]
    peaks=cv2.dilate(red,None)[1:-1,1:-1]
    ys,xs=np.nonzero(peaks>=135)
    centers=zip((xs+x1).tolist(),(ys+y1).tolist())
    pixels = [(x,y) for x,y in centers if panels._is_red_close_at(frame,x,y,min_y=6,max_y=max_y)]
    if pixels and require_red_base:
        def red_base(x,y):
            patch=frame[y-6:y+7,x-6:x+7].astype(np.int16)
            return int(np.count_nonzero(patch[:,:,2]-patch[:,:,:2].max(axis=2)>40))
        pixels=[p for p in pixels if red_base(*p)>=20]
        if not pixels or any(np.ptp(axis)>12 for axis in zip(*pixels)):
            return None
    if pixels:
        return tuple(map(int,np.median(pixels,axis=0).round()))
    return None


_WORKBENCH_TITLES = frozenset({
    "분해작업대", "부해작업대", "문해작업대", "문하작업대", "제련장인의작업대", "재련작업대",
    "salvagebench", "artificersbench", "artificerbench", "reforgingbench",
})
_WORKBENCH_READER = None
_WORKBENCH_LOCK = threading.Lock()


def _matches_workbench_part(part):
    return part in _WORKBENCH_TITLES or bool(re.search(
        r"(?:분해|부해|문해|문하)작업대|재련작업|제련작업|장인의작|[장상]인의작업|(?:^[가-힣a-z0-9]{2,}작업대$)",
        part,
    ))


def _is_workbench_title(rows):
    kept = []
    for r in rows:
        part = "".join(re.findall(r"[가-힣a-z0-9]", r.get("text", "").lower()))
        if r.get("w", 0) >= 14 and len(part) > 1:
            kept.append((r, part))
    if len(kept) == 1:
        row, part = kept[0]
        if row.get("w", 0) < 34 or not 9 <= row.get("h", 0) <= 21:
            return False
        return _matches_workbench_part(part)
    if len(kept) == 2:
        (r1, p1), (r2, p2) = sorted(kept, key=lambda item: item[0].get("x", 0))
        cy1 = r1.get("y", 0) + r1.get("h", 0) / 2.
        cy2 = r2.get("y", 0) + r2.get("h", 0) / 2.
        if (abs(cy1 - cy2) <= 6. and 9 <= r1.get("h", 0) <= 21 and 9 <= r2.get("h", 0) <= 21
                and r1.get("w", 0) + r2.get("w", 0) >= 34):
            return p1 + p2 in _WORKBENCH_TITLES
    return False


def _has_workbench_chrome(frame, cx, cy):
    h = frame.shape[0]
    x0, x1 = max(0, cx - 190), max(0, cx - 16)
    y0, y1 = max(0, cy - 10), min(h, cy + 10)
    by0, by1 = min(h, cy + 18), min(h, cy + 60)
    if x1 - x0 < 60 or y1 - y0 < 8 or by1 - by0 < 20:
        return False
    hdr = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    body = cv2.cvtColor(frame[by0:by1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(np.percentile(hdr, 90)) >= 95. and float(np.median(body)) < 60. and float((body < 60).mean()) >= .65


def _has_workbench_title_box(rows):
    return _is_workbench_title(rows)


def workbench_modal_close(frame, reader=None):
    if frame is None or getattr(frame, "shape", None) != (576, 960, 3):
        return None
    roi = frame[80:400, 320:860].astype(np.int16)
    b, g, r = cv2.split(roi)
    red_mask = ((r - b > 40) & (r - g > 30) & (r >= 115)).astype(np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, centroids = cv2.connectedComponentsWithStats(red_mask)
    for i in range(1, n):
        _, _, w, h, area = stats[i]
        if not (4 <= w <= 22 and 4 <= h <= 22 and 12 <= area <= 260):
            continue
        cx, cy = round(320 + float(centroids[i][0])), round(80 + float(centroids[i][1]))
        pt = _close_button(frame, (max(8, cx - 6), max(80, cy - 6), min(952, cx + 7), min(400, cy + 7)), max_y=400)
        if pt is None or not _has_workbench_chrome(frame, pt[0], pt[1]):
            continue
        patch = frame[max(0, pt[1] - 7):pt[1] + 8, max(0, pt[0] - 7):pt[0] + 8].astype(np.int16)
        if np.count_nonzero(patch[:, :, 2] - patch[:, :, 1] > 60) < 18:
            continue
        if reader is not None:
            box = (max(0, pt[0] - 260), max(0, pt[1] - 18), max(1, pt[0] - 16), min(576, pt[1] + 18))
            if not any(_has_workbench_title_box(reader.region(frame, box, s)) for s in (2., 4.)):
                continue
        return pt
    return None


def _stash_close(frame):
    for left, right in ((282,306), (310,344)):
        point = _close_button(frame, (left,23,right,54))
        if point:
            x,y = point
            patch = frame[y-7:y+8,x-7:x+8].astype(np.int16)
            if np.count_nonzero(patch[:,:,2] - patch[:,:,1] > 60) >= 18:
                return point
    return None


def atlas_content_visible(frame):
    terrain=cv2.cvtColor(frame[90:440,135:612],cv2.COLOR_BGR2GRAY)
    blocks=[block for row in np.array_split(terrain,2) for block in np.array_split(row,2,axis=1)]
    return sum(np.mean(block>=16)>=.12 and block.std()>=5. for block in blocks)>=3


def paired_storage_panels(frame):
    if not isinstance(frame,np.ndarray) or frame.shape!=(576,960,3) or frame.dtype!=np.uint8:
        return False
    close=_stash_close(frame)
    if not (close and _close_button(frame,(929,23,953,54)) and _is_inventory_panel_open(frame)):
        return False
    if not stash_border_only(frame,close):
        from ui_header_detector import detect_ui_headers
        from .vision_atlas_mapping import _detect_atlas_top_chrome
        if _detect_atlas_top_chrome(frame,576,960) and _close_button(frame,(585,5,632,43),require_red_base=True):
            headers=detect_ui_headers(frame)
            if (headers.visible_panels in ({"world"},{"world","inventory"})
                    and headers.scores.get("world",0.)>=.8):
                return False
    return True


def personal_stash_visible(frame):
    from ui_header_detector import detect_ui_headers
    if not paired_storage_panels(frame):
        return False
    close = _stash_close(frame)
    if (not close or stash_panel_width(frame,close) is None or not stash_border_only(frame,close)
            or _confirmation_visible(frame)):
        return False
    headers = detect_ui_headers(frame)
    if "stash" not in headers.visible_panels or headers.visible_panels - {"stash","inventory"}:
        return False
    x,y,w,h = headers.boxes["stash"]
    return (0 < x < close[0] and x+w < close[0] and y <= close[1] < y+h
            and headers.scores.get("stash",0.) >= .8)


def verified_socket_change(before, after):
    from ui_header_detector import detect_ui_headers
    views = []
    for image in (before, after):
        if (not isinstance(image,np.ndarray) or image.shape!=(576,960,3) or _confirmation_visible(image)
                or detect_ui_headers(image).visible_panels not in ({"world"},{"world","inventory"})):
            return False
        observation = build_atlas_observation_from_frame(image, zone_kind="hideout")
        if not (observation.atlas_ui_open and observation.inventory_open and observation.atlas_node_selected
                and observation.waystone_slot_point):
            return False
        views.append(observation)
    start, end = views
    return bool(start.waystone_inserted is False and end.waystone_inserted and end.activate_button_point
                and end.activate_button_enabled and start.waystone_slot_point == end.waystone_slot_point)


def verified_panel_score(action, before, after, score, *, supply_verified=False):
    if action.kind == "click" and paired_storage_panels(before) and not personal_stash_visible(before):
        return "storage_owner_unverified"
    if action.kind == "click" and (action.label == "stash" or
            (paired_storage_panels(after) and not (action.label == "tab"
             and personal_stash_visible(before) and personal_stash_visible(after)))):
        if action.label != "stash" or not personal_stash_visible(after) or paired_storage_panels(before):
            return "personal_stash_not_confirmed"
        if score is not None and score <= 0:
            return "observed_outcome_conflict"
    if action.kind == "transfer":
        if action.label != "stone":
            return "unverified_transfer_target"
        if paired_storage_panels(before) or paired_storage_panels(after):
            if not (personal_stash_visible(before) and personal_stash_visible(after)):
                return "storage_owner_unverified"
            if not supply_verified:
                return "withdrawal_unverified"
        elif not verified_socket_change(before,after):
            return "insertion_unverified"
        if score is not None and score <= 0:
            return "observed_outcome_conflict"
    return ""


def stable_interaction(first, second, point):
    if first is None or second is None or first.cursor != point or second.cursor != point:
        return False
    if first.frame is None or second.frame is None:
        return False
    if Target("stash",point) in first.targets and Target("stash",point) in second.targets:
        return bool(np.array_equal(first.frame,second.frame) or matching_label(first.frame,second.frame,point))
    return stable_target_patch(first, second, point)


def matching_label(prior, current, point):
    if prior.shape != current.shape:
        return False
    h,w = current.shape[:2]
    x,y = point
    if not (28 < x < 932 and 9 < y < 567):
        return False
    region = np.s_[round((y-5)*h/576):round((y+5)*h/576),round((x-28)*w/960):round((x+12)*w/960)]
    a,b = prior[region],current[region]
    if a.size == 0 or np.count_nonzero(a.min(2)>120) < 12:
        return False
    ink = (a.min(2)>120) | (b.min(2)>120)
    changed = cv2.absdiff(a,b).max(2)
    return bool(changed[ink].max() < 80 and ((changed>30) & ink).mean() < .006)


def stable_target_patch(first, second, point):
    if first.frame is None or second.frame is None or first.frame.shape != second.frame.shape:
        return False
    x,y = point
    area = np.s_[max(0,y-12):y+13,max(0,x-32):x+33]
    patch = first.frame[area]
    if not patch.size:
        return False
    diff = cv2.absdiff(patch,second.frame[area])
    return bool(np.mean(diff.max(axis=2)>20) < .08)


def personal_label(rows, point):
    x, y = point
    if not rows or not all({"x","y","w","h","text"}.issubset(r) for r in rows):
        return False
    same = [r for r in rows if abs(r["y"] + r["h"]/2 - y) <= 6]
    centered = [r for r in same if abs(r["x"] + r["w"]/2 - x) <= 5]
    if len(centered) != 1 or "".join(centered[0]["text"].split()) != "보관함":
        return False
    start = centered[0]["x"]
    return not any(r is not centered[0] and r["x"] < start and
                   start - r["x"] - r["w"] <= 10 and r["w"] > 3 for r in same)


def caption_center(raw,point):
    h,w = raw.shape[:2]
    x,y = point
    left,top = round((x-13)*w/960),round((y-6)*h/576)
    label = raw[top:round((y+6)*h/576),left:round((x+13)*w/960)]
    ys,xs = np.where((label.min(2)>=125)&(label.max(2)-label.min(2)<65))
    if len(xs)<12:
        return point
    return round((left+xs.mean())*960/w),round((top+ys.mean())*576/h)


def verified_stash_caption(reader,frame,point):
    x,y=point
    raw = reader.original if reader.frame is frame else None
    if raw is not None and raw.shape[0] >= 900:
        h,w = raw.shape[:2]
        patch = raw[round((y-5)*h/576):round((y+5)*h/576),round((x-31)*w/960):round((x+13)*w/960)]
        letters = (patch.min(2)>110).astype(np.uint8)*255
        image = cv2.copyMakeBorder(cv2.cvtColor(letters,cv2.COLOR_GRAY2BGR),10,10,24,24,cv2.BORDER_CONSTANT)
        for scale in (1.,2.):
            read=reader.caption_text if isinstance(reader,Reader) else reader.read_text
            text = "".join("".join(q["text"].split()) for q in read(image,scale))
            if any(prefix in text for prefix in ("길드","유물","기드","골드")):
                return False
    for left, right in ((43,86),(34,22)):
        box = max(0,x-left),y-14,min(960,x+right),y+13
        for scale in range(2,8):
            words = reader.region(frame,box,scale)
            if any("x" not in r or "y" not in r for r in words):
                return False
            rows = [dict(r, x=r["x"]+box[0], y=r["y"]+box[1]) for r in words]
            if any(r["x"] <= x+5 and any(prefix in "".join(r["text"].split())
                   for prefix in ("길드","기드","유물","골드")) for r in rows):
                return False
            if personal_label(rows,point):
                break
        else:
            return False
    return True


def stash_panel_width(frame,close):
    start=close[0]+5
    area=cv2.cvtColor(frame[100:int(frame.shape[0]*.4),start:start+12],cv2.COLOR_BGR2GRAY).astype(np.int16)
    edges=np.abs(np.diff(area,axis=1))>10
    upper,lower=np.array_split(edges,2)
    supported=(upper.mean(axis=0)>.9)&(lower.mean(axis=0)>.9)
    positions=np.flatnonzero(supported)
    paired=np.flatnonzero(np.diff(positions)<=3)
    return start+int(positions[paired[0]])+1 if paired.size else None


def stash_border_only(frame, close):
    if not close:
        return False
    width=stash_panel_width(frame,close)
    return _stash_border(frame,width if width is not None else close[0]+12,close[1])


def matching_veiled_label(clear,current):
    if clear.shape!=current.shape or clear.ndim!=3 or clear.size<300:
        return False
    if clear.dtype!=np.uint8 or current.dtype!=np.uint8:
        return False
    source=cv2.cvtColor(clear,cv2.COLOR_BGR2GRAY).astype(np.float32)
    seen=cv2.cvtColor(current,cv2.COLOR_BGR2GRAY).astype(np.float32)
    bright=source>140
    if bright.mean()<.2 or (source<85).mean()<.035 or source.std()<25:
        return False
    gain=float(np.median(seen[bright]/source[bright]))
    if not .12<gain<.7:
        return False
    visible=seen<=255*gain+6.
    core=cv2.erode(visible.astype(np.uint8),None).astype(bool)
    for a,b,exposed,keep in zip(*(np.array_split(v,3,axis=1) for v in (source,seen,visible,core))):
        ink=a<95
        if (ink.sum()<10 or exposed.mean()<.65 or keep.mean()<.4 or (keep&ink).sum()<.55*ink.sum()
                or (np.abs(b[keep]-gain*a[keep])>11).mean()>.08
                or (np.abs(b[keep&ink]-gain*a[keep&ink])>11).mean()>.15):
            return False
        x,y=a[keep],b[keep]
        if x.std()<18 or y.std()<3 or np.corrcoef(x,y)[0,1]<.92:
            return False
    return True


def passive_grid_signature(frame):
    area=frame[285:472,16:348]
    gray=cv2.cvtColor(area,cv2.COLOR_BGR2GRAY).astype(np.int16)
    edges=np.diff(gray,axis=0)
    strong=(np.abs(edges)>18).mean(axis=1)>.72
    if not _grid_bands(edges,np.flatnonzero(strong),area.shape[1]-55):
        return None
    bands=np.stack((strong,(edges>5).mean(axis=1)>.65,(edges<-5).mean(axis=1)>.65))
    text=gray[435-285:,30-16:290-16]>105
    if text.sum()<32 or text.mean()>.35:
        return None
    return hashlib.sha256(bands.tobytes()+text.tobytes()).digest()


@dataclass(frozen=True,eq=False)
class StockIdentity:
    shape: tuple
    point: tuple
    zone: str
    observed: float
    tier: int
    heading: tuple
    cell: tuple
    glyphs: np.ndarray=field(repr=False)
    item: np.ndarray=field(repr=False)
    close: tuple | None=None
    completed: float | None=None
    panel_digest: bytes=b""
    grid_digest: bytes | None=None

    @classmethod
    def observe(cls,scene,raw,action,zone,stamp,tier,reader):
        if (action.kind!="hover" or action.label!="unread" or scene.screen!="stash"
                or set(scene.signals)!={"personal","stock","bag_unmarked"} or not zone
                or not isinstance(raw,np.ndarray) or raw.shape[0]<1080
                or not personal_stash_visible(scene.frame)
                or not is_safe_grid_point(*action.point)
                or action.point not in (stock_cells(raw) or ())):
            return None
        from ui_header_detector import detect_ui_headers
        from .vision_waystone_supply import _bag_stock
        from types import SimpleNamespace
        headers=detect_ui_headers(raw)
        if headers.visible_panels!={"inventory","stash"} or min(headers.scores[k] for k in headers.visible_panels)<.8:
            return None
        bag,free,_=_bag_stock(SimpleNamespace(original=raw),scene.frame,None,tier)
        if bag!=0 or not free:
            return None
        words=reader.region(scene.frame,(98,18,248,53),4.)
        if len(words)!=1 or "".join(words[0]["text"].split())!="보관함":
            return None
        r=words[0]
        if not all(k in r for k in ("x","y","w","h")) or r["w"]<20 or r["h"]<7:
            return None
        x,y,w,h=headers.boxes["stash"]
        sy,sx=raw.shape[0]/576.,raw.shape[1]/960.
        box=tuple(round(n) for n in ((98+r["x"])*sx,(18+r["y"])*sy,r["w"]*sx,r["h"]*sy))
        if not (x<box[0] and box[0]+box[2]<x+w and y<box[1] and box[1]+box[3]<=y+h):
            return None
        identity=cls.capture(raw,box,action.point,zone,stamp,tier)
        return replace(identity,close=_stash_close(scene.frame),
                       grid_digest=passive_grid_signature(scene.frame),
                       panel_digest=hashlib.sha256(scene.frame[285:472,16:348].tobytes()).digest())

    @classmethod
    def capture(cls,raw,box,point,zone,observed,tier):
        x,y,w,h=box
        heading=np.s_[y:y+h,x:x+w]
        sy,sx=raw.shape[0]/576.,raw.shape[1]/960.
        cx,cy=point
        cell=np.s_[round((cy-8)*sy):round((cy+8)*sy),round((cx-8)*sx):round((cx+8)*sx)]
        return cls(raw.shape,point,zone,observed,tier,heading,cell,raw[heading].copy(),raw[cell].copy())

    def matches(self,raw,cursor,zone,stamp,tier):
        if (not isinstance(raw,np.ndarray) or raw.shape!=self.shape or raw.dtype!=np.uint8
                or self.point!=cursor or not zone or zone!=self.zone or tier!=self.tier
                or self.completed is None or not self.observed<self.completed<stamp<=self.observed+3.):
            return False
        patch=raw[self.cell]
        if (patch.size<300 or float(patch.std())<15. or
                float(cv2.matchTemplate(self.item,patch,cv2.TM_CCOEFF_NORMED)[0,0])<.97
                or float((cv2.absdiff(self.item,patch).max(axis=2)>30).mean())>.035):
            return False
        return matching_veiled_label(self.glyphs,raw[self.heading])

    def unchanged_panel(self,frame):
        return (bool(self.panel_digest) and frame.shape==(576,960,3)
                and hashlib.sha256(frame[285:472,16:348].tobytes()).digest()==self.panel_digest)

    def same_passive_grid(self,frame):
        return self.grid_digest is not None and passive_grid_signature(frame)==self.grid_digest

    def readback(self,reader,scene,raw,frame,cursor,zone,stamp,*,checks=None):
        from .vision_waystone_supply import _bag_stock
        checks={} if checks is None else checks
        checks["stage"]="screen"
        if (scene.screen!="stash" or set(scene.signals)!={"covered"} or not self.same_passive_grid(frame)
                or not self.close or not scene.header_point or reader.frame is not frame
                or reader.original is not raw or reader.captured!=stamp):
            return None
        checks["stage"]="identity"
        if not self.matches(raw,cursor,zone,stamp,reader.desired_tier):
            return None
        checks["stage"]="borders"
        if not stash_border_only(frame,self.close) or _confirmation_visible(frame):
            return None
        from .vision_atlas_mapping import _detect_inventory_panel_header
        if not _detect_inventory_panel_header(frame,576,960,client_y=True):
            return None
        width=stash_panel_width(frame,self.close)
        if width is None:
            return None
        checks["stage"]="bag"
        bag,free,_=_bag_stock(reader,frame,None,self.tier)
        checks.update(bag_known=type(bag)is int,free=bool(free))
        if bag!=0 or not free:
            return None
        checks["stage"]="tooltip"
        if not reader.confirmed_waystone(frame,cursor,self.tier,checks):
            return None
        checks["stage"]="confirmed"
        evidence=VerifiedStock(self.point,hashlib.sha256(frame.tobytes()).digest())
        return replace(scene,targets=(Target("stone",self.point),Target("unread",scene.header_point)),
                       signals=("personal","stock","bag_unmarked","verified_tooltip"),frame=frame,
                       cursor=cursor,transfer_points=(self.point,),verified_stock=evidence)


@dataclass(frozen=True)
class VerifiedStock:
    point: tuple
    digest: bytes

    def current(self,scene):
        return (scene.screen=="stash" and scene.frame is not None and self.point==scene.cursor
                and scene.transfer_points==(self.point,)
                and set(scene.signals)=={"personal","stock","bag_unmarked","verified_tooltip"}
                and scene.targets==(Target("stone",self.point),Target("unread",scene.header_point))
                and hashlib.sha256(scene.frame.tobytes()).digest()==self.digest)


def storage_diagnosis(frame):
    from . import demo_recording as demo
    from .vision_atlas_mapping import _detect_inventory_panel_header
    from ui_header_detector import detect_ui_headers
    left=_stash_close(frame)
    right=_close_button(frame,(929,23,953,54))
    edges=np.diff(cv2.cvtColor(frame[285:472,16:348],cv2.COLOR_BGR2GRAY).astype(np.int16),axis=0)
    rows=np.flatnonzero((np.abs(edges)>18).mean(axis=1)>.72)
    width=stash_panel_width(frame,left) if left else None
    limit=(width or left[0]+12)-14 if left else edges.shape[1]
    outside=np.abs(edges[rows,limit:])>12
    coverage=(outside.sum(axis=1)*100//max(1,outside.shape[1])).tolist()
    headers=detect_ui_headers(frame)
    periodic=bool(left and limit<edges.shape[1] and _periodic_grid_edges(edges,rows,limit,frame))
    contrast=np.abs(edges)>5
    weak=(contrast[:,limit:].sum(axis=1)*100)//max(edges.shape[1]-limit,1)
    joins=np.flatnonzero((contrast[:,:limit].mean(axis=1)>.65)&(weak>=40))
    overlay=np.diff(cv2.cvtColor(frame[285:472,348:435],cv2.COLOR_BGR2GRAY).astype(np.int16),axis=0)
    near=(contrast[joins[:12],limit:limit+8].sum(axis=1)).tolist()
    far=((np.abs(overlay[joins[:12]])>5).sum(axis=1)*100//overlay.shape[1]).tolist()
    return dict(left_x=int(left[0]) if left else 0,left_y=int(left[1]) if left else 0,
                right_x=int(right[0]) if right else 0,edge_inside=bool(stash_border_only(frame,left)),
                periodic=periodic,panel_width=width or 0,
                owner_header=bool("stash" in headers.visible_panels and headers.scores.get("stash",0.)>=.8),
                inventory=bool(_detect_inventory_panel_header(frame,576,960,client_y=True)),
                chat_edge=bool(demo._chat(frame)),grid=bool(demo._stash_grid_explains_chat(frame)),
                personal=bool(personal_stash_visible(frame)),rows=(rows[:12]+285).tolist(),
                outside=coverage[:12],total=int(len(rows)),joins=(joins[:12]+285).tolist(),
                continuity=weak[joins[:12]].tolist(),seam_edges=near,sidebar=far)


def _stash_glyphs(raw, x, y, width, height):
    h, w = raw.shape[:2]
    crop = raw[round(y * h / 1351):round((y + height) * h / 1351), round(x * w / 2560):round((x + width) * w / 2560)]
    native = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.int16)
    mask = ((native.min(2) > 105) & (native.max(2) - native.min(2) < 35)).astype(np.uint8)
    groups = cv2.connectedComponentsWithStats(mask)[2][1:]
    return [mask[top:top + gh, left:left + gw] for left, top, gw, gh, n in groups if n >= 8]


def has_map_stash_anchors(raw):
    if not isinstance(raw, np.ndarray) or raw.ndim != 3 or raw.shape[0] < 1080:
        return False
    for index, x in enumerate((75, 168, 254), 1):
        marks = [m for m in _stash_glyphs(raw, x, 203, 65, 45)
                 if 12 <= m.shape[0] <= 16 and 1 <= m.shape[1] <= 3 and m.mean() >= .75]
        if len(marks) != index:
            return False
    return True


def _separate_sidebar(frame,edges,strong,outer,crossing):
    if frame is None or len(crossing)<2 or outer>=edges.shape[1]-12:
        return False
    strip=frame[285:472,16+outer:435].astype(np.int16)
    green=(strip[:,:,1]-strip[:,:,0]>=18)&(strip[:,:,1]>=55)&(strip[:,:,1]>=strip[:,:,2])
    columns=np.flatnonzero(green.mean(axis=0)>.45)
    if not len(columns):
        return False
    width=edges.shape[1]-outer
    seam=int(columns[0])
    if not 4<=seam<=width-8:
        return False
    gradient=np.diff(cv2.cvtColor(strip.astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.int16),axis=0)
    corridor=strip[crossing[0]:crossing[-1]+2,:seam]
    gap=(corridor==corridor[:1]).all(axis=(0,2))
    if not np.any(np.convolve(gap.astype(int),np.ones(4,dtype=int),"valid")==4):
        return False
    for y in crossing:
        if y>strong[-1]+np.median(np.diff(strong[::2])) or not green[y,seam:width].mean()>.6:
            return False
        line=gradient[y]
        sign=np.sign(np.median(line[seam:width]))
        if (np.abs(line[seam:width])>12).mean()>.3 or not sign:
            return False
        same_band=(line*sign>5)&green[y]&green[y+1]
        if not same_band[width-4:width+4].all() or same_band[width:].mean()<=.5:
            return False
    return True


def _grid_bands(edges,strong,outer):
    bands=np.split(strong,np.flatnonzero(np.diff(strong)>3)+1)
    if len(bands)<4 or any(len(band)<2 or band[-1]-band[0]>3 for band in bands):
        return False
    spacing=np.diff([band[0] for band in bands])
    pitch=float(np.median(spacing))
    if pitch<8 or np.max(np.abs(spacing-pitch))>pitch*.2:
        return False
    transitions=np.median(edges[strong,:outer],axis=1)
    if np.any(np.abs(transitions)<=18):
        return False
    for band in bands:
        signs=np.sign(np.median(edges[band,:outer],axis=1))
        if not (signs[0]*signs[-1]<0):
            return False
    return True


def _periodic_grid_edges(edges,strong,outer,frame=None):
    if not _grid_bands(edges,strong,outer):
        return False
    continuous=np.abs(edges)>5
    crossing=(continuous[:,:outer].mean(axis=1)>.65)&(continuous[:,outer:].mean(axis=1)>=.4)
    return not crossing.any() or _separate_sidebar(frame,edges,strong,outer,np.flatnonzero(crossing))


def _stash_border(frame,panel_width,top):
    gray = cv2.cvtColor(frame[285:472,16:348],cv2.COLOR_BGR2GRAY).astype(np.int16)
    edges = np.diff(gray,axis=0)
    strong = np.flatnonzero((np.abs(edges)>18).mean(axis=1) > .72)
    if not len(strong):
        return False
    grid_end = top + round(panel_width * frame.shape[0] / frame.shape[1] * 2.05)
    if np.any(strong+285 > grid_end+8):
        return False
    outer = panel_width-14
    if outer >= edges.shape[1]-12:
        return False
    drop = frame[50:465, 318:435]
    drop_green = ((drop[:, :, 1].astype(np.int16) - drop[:, :, 0].astype(np.int16) >= 18)
                  & (drop[:, :, 1] >= 55) & (drop[:, :, 1] >= drop[:, :, 2])).mean() if drop.size else 0.
    right_end = max(outer + 8, 316 - 16) if drop_green >= .20 else edges.shape[1]
    periodic=right_end<edges.shape[1] and _periodic_grid_edges(edges,strong,outer,frame)
    if periodic:
        right_end=edges.shape[1]
    connected = (np.abs(edges[:,outer:min(right_end, outer+12)])>5).mean(axis=1) >= .25
    if periodic:
        crossing=(np.abs(edges[:,:outer])>5).mean(axis=1)>.65
        crossing&=(np.abs(edges[:,outer:])>5).mean(axis=1)>=.4
        connected[crossing]=False
    if np.any(connected[strong] & ((np.abs(edges[strong,outer:right_end])>12).mean(axis=1) > .40)):
        return False
    for direction in (1,-1):
        step = edges * direction > 5
        for i in np.flatnonzero(connected & (step[:,:right_end].mean(axis=1) > .65) & (step[:,outer:right_end].mean(axis=1) > .62)):
            inner=np.median(direction*edges[i,:outer])
            outside=np.median(direction*edges[i,outer:right_end])
            bevel=(i>0 and i in strong and i-1 in strong and
                   np.median(-direction*edges[i-1,:outer])>18 and inner>2*outside)
            if not bevel:
                return False
    return True


def _portal_ellipses(frame):
    b, g, r = cv2.split(frame)
    blue = (b.astype(np.int16) - r > 28) & (b > 183)
    bright = ((b > 200) & (g > 105) & (blue | ((r > 188) & (g > 215)))).astype(np.uint8)
    mask = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    ellipses = []
    for i, contour in enumerate(contours):
        if tree[0,i,3] < 0 or len(contour) < 5:
            continue
        area = cv2.contourArea(contour)
        if area < 1250:
            continue
        (x,y),(w,h),angle = cv2.fitEllipse(contour)
        if not (32 < w < 115 and 48 < h < 145 and w/h > .42 and
                35 < x < 925 and 44 < y < 449 and .86 < area * 4 / (np.pi * w * h) < 1.12):
            continue
        band = np.zeros_like(mask)
        cv2.ellipse(band, ((x,y), (w+8,h+8), angle), 1, 9)
        if bright[band > 0].mean() >= .6 and blue[band > 0].mean() >= .25:
            ellipses.append((round(x), round(y), float(w), float(h), float(angle)))
    return tuple(ellipses), blue, mask


def _inside_portal_ellipse(px, py, ellipses, pad=16.):
    for rx, ry, rw, rh, angle in ellipses:
        rad = np.deg2rad(angle)
        dx, dy = px - rx, py - ry
        ca, sa = float(np.cos(rad)), float(np.sin(rad))
        ux = dx * ca + dy * sa
        uy = -dx * sa + dy * ca
        if (ux / max(1., rw * .5 + pad)) ** 2 + (uy / max(1., rh * .5 + pad)) ** 2 <= 1.:
            return True
    return False


def _portal_clearance(px, py, ellipses):
    best = 999.
    for rx, ry, rw, rh, _ in ellipses:
        d = float(np.hypot(px - rx, py - ry)) - .5 * min(rw, rh)
        if d < best:
            best = d
    return best


def _clipped_portal_ellipses(frame, ellipses, blue, mask):
    if frame is None or mask is None or blue is None:
        return ()
    clipped = []
    for bx, by, bw, bh, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        bx, by, bw, bh, area = int(bx), int(by), int(bw), int(bh), int(area)
        if not (24 <= bw <= 160 and 20 <= bh <= 180 and 140 <= area <= 20000):
            continue
        if not (by + bh >= 395 or by <= 42 or bx <= 42 or bx + bw >= 918):
            continue
        if np.count_nonzero(blue[by:by + bh, bx:bx + bw]) < max(80, int(.18 * area)):
            continue
        if _inside_portal_ellipse(bx + bw // 2, by + bh // 2, ellipses, pad=8.):
            continue
        ix0, ix1 = bx + max(4, bw // 6), bx + bw - max(4, bw // 6)
        iy0, iy1 = by + max(4, bh // 5), min(576, by + max(bh + 14, 48))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        if (frame[iy0:iy1, ix0:ix1].max(axis=2) < 55).mean() < .15:
            continue
        left_right = (blue[by:by + bh, bx:bx + max(1, bw // 3)].any()
                      and blue[by:by + bh, bx + bw - max(1, bw // 3):bx + bw].any())
        top_bot = (blue[by:by + max(1, bh // 3), bx:bx + bw].any()
                   and blue[by + bh - max(1, bh // 3):by + bh, bx:bx + bw].any())
        if not (left_right or top_bot):
            continue
        if by + bh >= 395 and by > 42:
            rx, ry = bx + bw // 2, min(460, round(by + max(bh * .6, 36.)))
            rw, rh = max(float(bw), 48.), max(float(bh) * 1.25, 72.)
        elif by <= 42:
            rx, ry = bx + bw // 2, max(35, round(by + bh - max(bh * .6, 36.)))
            rw, rh = max(float(bw), 48.), max(float(bh) * 1.25, 72.)
        elif bx <= 42:
            rx, ry = max(35, round(bx + bw - max(bw * .55, 28.))), by + bh // 2
            rw, rh = max(float(bw) * 1.25, 56.), max(float(bh), 64.)
        else:
            rx, ry = min(925, round(bx + max(bw * .55, 28.))), by + bh // 2
            rw, rh = max(float(bw) * 1.25, 56.), max(float(bh), 64.)
        clipped.append((int(rx), int(ry), float(rw), float(rh), 0.0))
    return tuple(clipped)


def _portal_avoid_ellipses(frame, ellipses, blue, mask):
    extra = list(_clipped_portal_ellipses(frame, ellipses, blue, mask))
    if frame is None or mask is None or blue is None:
        return tuple(extra)
    known = ellipses + tuple(extra)
    for bx, by, bw, bh, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        bx, by, bw, bh, area = int(bx), int(by), int(bw), int(bh), int(area)
        if not (8 <= bw <= 130 and 44 <= bh <= 175 and 350 <= area <= 16000):
            continue
        cx, cy = bx + bw // 2, by + bh // 2
        if not (35 <= cx <= 925 and 25 <= cy <= 455 and bx + bw < 918):
            continue
        if _inside_portal_ellipse(cx, cy, known, pad=8.):
            continue
        blue_px = int(np.count_nonzero(blue[by:by + bh, bx:bx + bw]))
        if blue_px < max(160, int(.25 * area)):
            continue
        fill = area / float(bw * bh)
        if bw < 36 and bh >= 1.8 * bw:
            cand = (cx, cy, max(float(bw), 24.), float(bh), 0.0)
        elif bw >= 30 and area >= 650 and .12 <= fill <= .78:
            cand = (cx, cy, float(bw), float(bh), 0.0)
        else:
            continue
        extra.append(cand)
        known = known + (cand,)
    return tuple(extra)


def _dark_portal_void(px, py, blue, frame):
    if frame is None or blue is None:
        return False
    h, w = frame.shape[:2]
    patch = frame[max(0, py - 16):min(h, py + 17), max(0, px - 16):min(w, px + 17)]
    if patch.size == 0 or patch.max(axis=2).mean() >= 55.:
        return False
    sides = (
        (np.count_nonzero(blue[max(0, py - 16):py + 16, max(0, px - 56):max(0, px - 16)]) >= 8)
        + (np.count_nonzero(blue[max(0, py - 16):py + 16, min(960, px + 16):min(960, px + 56)]) >= 8)
        + (np.count_nonzero(blue[max(0, py - 56):max(0, py - 16), max(0, px - 16):px + 16]) >= 8)
        + (np.count_nonzero(blue[min(576, py + 16):min(576, py + 56), max(0, px - 16):px + 16]) >= 8)
    )
    return sides >= 2


def _safe_device_point(x, y, ellipses, blue, frame=None, ring_pts=()):
    near_ring = any(float(np.hypot(x - rx, y - ry)) <= 38. for rx, ry in ring_pts)
    if not ellipses and not near_ring and not _dark_portal_void(x, y, blue, frame):
        return x, y
    near_blue = float(blue[max(0, y - 6):y + 7, max(0, x - 6):x + 7].mean()) if blue is not None else 0.
    if not near_ring and not _inside_portal_ellipse(x, y, ellipses, pad=18.) and near_blue < .08 and not _dark_portal_void(x, y, blue, frame):
        return x, y
    max_r = 64. if (ellipses or ring_pts) else 90.
    pedestal_x = min(894, max(65, x))
    pedestal_y = min(434, max(60, y - 36 if y >= 395 else y + 36))
    candidates = [(pedestal_x, pedestal_y)]
    if len(ellipses) >= 2:
        cx = min(894, max(65, round(sum(e[0] for e in ellipses) / len(ellipses))))
        cy = min(434, max(60, round(sum(e[1] for e in ellipses) / len(ellipses))))
        if abs(cx - x) <= 64 and -48 <= cy - y <= 64 and float(np.hypot(cx - x, cy - y)) <= max_r:
            candidates.append((cx, cy))
    for dy in (24, 42, 56, 0, -24, -44, -56, 76, -76):
        for dx in (0, -24, 24, -44, 44, -64, 64):
            cx, cy = x + dx, y + dy
            if 65 <= cx < 895 and 60 <= cy < 435 and float(np.hypot(cx - x, cy - y)) <= max_r:
                candidates.append((cx, cy))
    candidates = tuple(dict.fromkeys(candidates))
    best_pt = None
    best_score = -1e9
    for cx, cy in candidates:
        if any(float(np.hypot(cx - rx, cy - ry)) <= 38. for rx, ry in ring_pts):
            continue
        if _inside_portal_ellipse(cx, cy, ellipses, pad=14.):
            continue
        bf = float(blue[max(0, cy - 8):cy + 9, max(0, cx - 8):cx + 9].mean()) if blue is not None else 0.
        if bf >= .08 or _dark_portal_void(cx, cy, blue, frame):
            continue
        if (ring_pts or ellipses) and frame is not None and (abs(cx - x) > 16 or abs(cy - y) > 12) and _has_portal_plaque(frame, cx, cy):
            continue
        clear = _portal_clearance(cx, cy, ellipses)
        score = min(clear, 48.) - .15 * float(np.hypot(cx - pedestal_x, cy - pedestal_y))
        if score > best_score:
            best_score = score
            best_pt = (cx, cy)
    return best_pt


def _has_periodic_grid_lines(indices, lo, hi):
    grouped = []
    for v in indices:
        if not grouped or v - grouped[-1] > 4:
            grouped.append(int(v))
    for a in grouped:
        for b in grouped:
            if lo <= b - a <= hi:
                step = b - a
                if any(abs(c - (b + step)) <= 3 for c in grouped):
                    return True
    return False


def _has_inventory_grid_frame(frame):
    if frame is None or getattr(frame, "shape", None) != (576, 960, 3):
        return False
    area = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pitch = 576 * .0486
    pitch_x = 960 * .304 / 12
    x_ok = any(_grid_axis(area[a:b].mean(axis=0), 960 * .683, pitch_x, 12) is not None
               for a, b in ((328, 449), (395, 452)))
    y_ok = (
        _grid_axis(area[:, 668:941].mean(axis=1), 576 * .55, pitch, 5) is not None
        or _grid_axis(area[:, 810:941].mean(axis=1), 576 * .55, pitch, 5) is not None
    )
    if x_ok and y_ok:
        return True
    if float((area[320:460, 660:945] < 45).mean()) < .60:
        return False
    roi = area[315:465, 650:952].astype(np.int16)
    rows = np.flatnonzero((np.diff(roi, axis=0) > 8).mean(axis=1) >= .35)
    cols = np.flatnonzero((np.diff(roi, axis=1) > 7).mean(axis=0) >= .30)
    if len(rows) > 6 * 4 or len(cols) > 13 * 4:
        return False
    return _has_periodic_grid_lines(rows, 22, 30) and _has_periodic_grid_lines(cols, 21, 29)


def _is_inventory_panel_open(frame):
    if frame is None or getattr(frame, "shape", None) != (576, 960, 3):
        return False
    from .vision_atlas_mapping import _detect_inventory_panel_header
    return (
        any(_detect_inventory_panel_header(frame, 576, 960, client_y=m) for m in (False, True))
        or _has_inventory_grid_frame(frame)
    )


def _confirmation_visible(frame):
    return bool(_confirmation_shape(frame))


def _confirmation_shape(frame):
    if frame is None:
        return ""
    if getattr(frame, "shape", None) != (576, 960, 3):
        return "controls"
    band=False
    center = frame[205:377, 336:624].max(axis=2).astype(np.int16)
    gradient = np.diff(center, axis=0)
    paired = (gradient[:, :130] > 9) & (gradient[:, -130:][:, ::-1] > 9)
    starts = np.flatnonzero(paired.sum(axis=1) >= 40)
    for top in starts:
        if top < 30 or (center[top-26:top, 60:-60] < 62).mean() < .6:
            continue
        bottom = gradient[top+13:top+34]
        if not len(bottom):
            continue
        bases = (bottom[:, :130] < -9) & (bottom[:, -130:][:, ::-1] < -9)
        for index in np.flatnonzero((bases & paired[top]).sum(axis=1) >= 35):
            shared=np.flatnonzero(bases[index]&paired[top])
            inner=int(shared[len(shared)//2])
            lower=int(top+13+index)
            baseline=(gradient[lower]<-9).astype(np.uint8)[None,:]
            linked=cv2.morphologyEx(baseline,cv2.MORPH_CLOSE,np.ones((1,5),np.uint8))
            content=center[top+3:lower-1]
            if (not linked[0,inner:len(baseline[0])-inner].all()
                    or np.any(content>=128)):
                return "controls"
            band=True
    if _destroy_confirm_danger_bounds(frame) is not None:
        return "controls"
    return "band" if band else ""


def _destroy_confirm_danger_bounds(frame):
    if frame is None or getattr(frame, "shape", None) != (576, 960, 3):
        return None
    from . import demo_recording as demo
    rects = demo._atlas_button_rects(frame, 235, 355, x0=340, x1=620)
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            if (
                265 <= a[1]
                and b[3] <= 340
                and 365 <= a[0] < a[2] < 480
                and 480 < b[0] < b[2] <= 595
                and abs(a[1] - b[1]) <= 4
                and abs(a[3] - b[3]) <= 4
                and 30 <= (b[0] - a[2]) <= 110
                and abs((a[2] - a[0]) - (b[2] - b[0])) <= 12
            ):
                rim_y0 = max(1, a[1] - 46)
                rim_y1 = max(rim_y0 + 2, a[1] - 18)
                rim_band = frame[rim_y0 - 1:rim_y1, 395:565].max(axis=2).astype(np.int16)
                has_top_rim = bool(rim_band.shape[0] >= 2 and np.any((np.diff(rim_band, axis=0) < -10).mean(axis=1) >= .55))
                y0 = max(0, a[1] - 28)
                y1 = max(y0 + 1, a[1] - 2)
                if has_top_rim and float((frame[y0:y1, 395:565].max(axis=2) < 55).mean()) >= .65:
                    return (
                        b[0] - 10,
                        b[1] - 9,
                        b[2] + 29,
                        b[3] + 9,
                    )
    return None


def _is_destroy_confirm_danger_point(frame, x, y):
    bounds = _destroy_confirm_danger_bounds(frame)
    if bounds is None:
        return False
    x0, y0, x1, y1 = bounds
    return x0 <= float(x) <= x1 and y0 <= float(y) <= y1


def _has_portal_plaque(frame, cx, y):
    h, w = frame.shape[:2]
    y0, y1 = max(0, y - 44), min(h, y + 30)
    x0, x1 = max(0, cx - 46), min(w, cx + 46)
    if y1 - y0 < 11 or x1 - x0 < 28:
        return False
    roi = frame[y0:y1, x0:x1]
    peak = roi.max(axis=2)
    trough = roi.min(axis=2)
    dark = (peak < 73).astype(np.float32)
    bright = ((peak > 120) & (trough > 70)).astype(np.float32)
    dark_avg = cv2.boxFilter(dark, -1, (28, 11), normalize=True, borderType=cv2.BORDER_CONSTANT)
    bright_sum = cv2.boxFilter(bright, -1, (28, 11), normalize=False, borderType=cv2.BORDER_CONSTANT)
    return bool(np.any((dark_avg[5:-5, 14:-13] >= .5) & (bright_sum[5:-5, 14:-13] >= 30)))


def _dim_ellipses(frame):
    b,g,r=(channel.astype(np.int16) for channel in cv2.split(frame))
    dark=(b>r+7)&(b>g+5)&(b<88)
    mask=cv2.morphologyEx(dark.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area=cv2.contourArea(contour)
        if len(contour)<5 or not 750<=area<=10000:
            continue
        (x,y),(w,h),angle=cv2.fitEllipse(contour)
        if not (22<w<110 and 48<h<144 and w/h>.28 and 65<=x<895 and 60<=y<435
                and .82<area*4/(np.pi*w*h)<1.1):
            continue
        theta=np.arange(36)*np.pi/18
        a=np.deg2rad(angle)
        u,v=np.cos(theta)*(.5*w),np.sin(theta)*(.5*h)
        radius=np.linspace(.2,1.45,26)[:,None]
        xx=np.rint(x+radius*(u*np.cos(a)-v*np.sin(a))).astype(int)
        yy=np.rint(y+radius*(u*np.sin(a)+v*np.cos(a))).astype(int)
        if xx.min()<0 or yy.min()<0 or xx.max()>=frame.shape[1] or yy.max()>=frame.shape[0]:
            continue
        if not dark[round(y),round(x)] or dark[yy[:11],xx[:11]].mean()<.72:
            continue
        blue,green,red=(channel[yy[13:],xx[13:]] for channel in (b,g,r))
        halo=(blue>84)&(blue>green+19)&(blue>red+24)
        if halo.any(axis=0).mean()>=.78 and (halo&(blue>145)).any(axis=0).mean()>=.3:
            yield round(x),round(y),w,h,angle


def _dim_portals(frame):
    return (ellipse[:2] for ellipse in _dim_ellipses(frame))


def _hub_rings(frame,matcher,kind):
    locations=list(rings(frame,matcher))
    if kind=="hideout":
        for x,y in _dim_portals(frame):
            if all((cx-x)**2+(cy-y)**2>24**2 for cx,cy in locations):
                locations.append((x,y))
    return locations


def rings(frame,caption=None):
    ellipses, blue, mask = _portal_ellipses(frame)
    locations = [(x, y) for x, y, _, _, _ in ellipses]
    if caption and not locations:
        precheck = getattr(caption, "precheck", None)
        limit = getattr(caption, "limit", None)
        stop_first = bool(getattr(caption, "stop_first", False))
        candidates = []
        for x,y,w,h,n in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if not (60<h<175 and 8<w<1.15*h and n>.12*w*h and y>=42):
                continue
            if np.count_nonzero(blue[y:y+h,x:x+w])<.18*n:
                continue
            cx = int(x + w // 2)
            if precheck and not precheck(frame, cx, int(y)):
                continue
            candidates.append(((cx - 480) ** 2 + (int(y + h // 2) - 245) ** 2, -int(n), cx, int(y)))
        if limit is not None:
            candidates.sort()
            candidates = candidates[:limit]
        for _, _, cx, cy in candidates:
            point = caption(cx, cy)
            if point and point not in locations:
                locations.append(point)
                if stop_first:
                    break
    return locations


def _waypoint(frame, read_region):
    from .poe2_quest_goal_matcher import _label_features
    template = _label_features()["waypoint"]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ink = cv2.morphologyEx((gray < 55).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3,4),np.uint8))
    for left, top, w, h, area in cv2.connectedComponentsWithStats(ink)[2][1:]:
        if not (20 <= w <= 33 and 10 <= h <= 18 and area > .70 * w * h):
            continue
        x, y = int(left + w//2 - 1), int(top + h//2)
        if not (65 < x < 895 and 60 < y < 435):
            continue
        hsv = cv2.cvtColor(frame[y-50:y+50,x-60:x+60], cv2.COLOR_BGR2HSV)
        if cv2.countNonZero(cv2.inRange(hsv,(94,70,115),(130,255,255))) < 1200:
            continue
        for d in (0, 1, -1):
            rows = read_region(frame, (x-20+d, y-11+d, x+20+d, y+11+d), 6.)
            if any(re.fullmatch(r"\W*거\s*점\W*", row["text"]) for row in rows):
                return x,y
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED))
    x, y = x + template.shape[1] // 2, y + template.shape[0] // 2
    if score >= .56 and 65 < x < 895 and 70 < y < 430:
        hsv = cv2.cvtColor(frame[y-50:y+50,x-60:x+60], cv2.COLOR_BGR2HSV)
        if cv2.countNonZero(cv2.inRange(hsv, (94,70,115), (130,255,255))) >= 1200:
            return x, y
    return None


class LifeFlaskHud:
    def __init__(self):
        self.signature = None
        self.empty_frames = 0
        self.last_capture = None
        self.last_state = None

    def read(self, raw, captured):
        if (not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3
                or raw.shape[0] < 720 or not isinstance(captured, (float, int)) or not np.isfinite(captured)):
            self.empty_frames = 0
            self.last_state = None
            return None
        if self.last_capture is not None:
            if captured < self.last_capture:
                self.empty_frames = 0
                self.last_state = None
                return None
            if captured == self.last_capture:
                return self.last_state
            if captured - self.last_capture > 2.:
                self.empty_frames = 0
        self.last_capture = captured
        self.last_state = None
        h, w = raw.shape[:2]
        scale = h / 1351.
        if w < round(358 * scale):
            self.empty_frames = 0
            return None
        patch = raw[h-round(148*scale):h-round(12*scale), round(290*scale):round(358*scale)]
        hud = cv2.resize(patch, (68, 136), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(hud, cv2.COLOR_BGR2HSV)
        cap = cv2.inRange(hsv[8:43, 13:58], (6, 36, 80), (40, 248, 255))
        signature = np.concatenate((hud[8:43, 13:58].ravel(), hud[48:121, 9:14].ravel(),
                                    hud[48:121, 47:53].ravel(), hud[121:132, 15:48].ravel())).astype(np.int16)
        inside = hsv[45:123, 12:53]
        red = cv2.inRange(inside, (0, 135, 48), (9, 255, 255)) | cv2.inRange(inside, (170, 135, 48), (179, 255, 255))
        rows = np.flatnonzero(np.count_nonzero(red, axis=1) >= 12)
        if (len(rows) >= 6 and 68 <= rows[-1] <= 76 and np.mean(cap > 0) >= .08
                and np.std(signature) > 25.):
            self.signature = signature
            self.empty_frames = 0
            self.last_state = "flask_liquid"
        elif (self.signature is not None and cv2.countNonZero(red) <= 3
              and np.mean(np.abs(signature - self.signature) > 12) < .10):
            glass = hsv[60:110, 15:46, 2].astype(np.float32)
            center = glass[:, 12:20].mean(axis=1)
            clear = ((20 < center) & (center < 88) & (glass[:, 1:6].mean(axis=1) > center + 7)
                     & (glass[:, 25:30].mean(axis=1) > center + 14))
            self.empty_frames = self.empty_frames + 1 if np.mean(clear) >= .65 else 0
            if self.empty_frames >= 2:
                self.last_state = "flask_empty"
        else:
            self.empty_frames = 0
        return self.last_state


class Reader:
    def __init__(self):
        self.ocr = None
        self.device_appearance = None
        self.desired_tier = 1
        self.log_loading = False
        self.log_area_tier = None
        self._bag_tier_layout = None
        self._bag_tiers = {}
        self._bag_appearance = {}
        self.frame = self.original = None
        self.captured = None
        self._text_regions = {}
        self._captions={}
        self.frontier = None
        self.frontier_misses = 0
        self.last_life = None
        self.life_boxes=()
        self.measured_hud=()
        self.life_flask_hud = LifeFlaskHud()
        self.supply_sample=self.supply_baseline=None
        self.return_label = ""
        self.missing_mark = False
        self._tooltip_seen = None
        self.empty_frame = None
        self._rings=()
        self._previous_rings=()
        self._aim_marks=self._prior_marks=()
        self._body=self._prior_body=None

    def observe_marks(self,frame,points):
        if frame is not self.frame:
            return
        if points is None:
            self.empty_frame = None
        elif points:
            self.missing_mark = False
            self.empty_frame = None
        else:
            if self.empty_frame is not None and self.empty_frame is not frame:
                self.missing_mark = True
            self.empty_frame = frame

    def supply_position(self,raw,device):
        stash=landmark_offset(raw,"stash")
        if device is None:
            return stash
        waypoint=landmark_offset(raw,"waypoint")
        if waypoint is None:
            return stash
        anchors=np.array([device,waypoint])
        if stash is not None:
            delta=stash-anchors
            if self.supply_sample is not None:
                reference,old=self.supply_sample
                if np.max(np.abs(delta-old))>4:
                    self.supply_baseline=None
                elif np.linalg.norm(np.subtract(reference,device))>=12:
                    self.supply_baseline=(old+delta)/2.
            self.supply_sample=device,delta
            return stash
        if self.supply_baseline is not None:
            projected=anchors+self.supply_baseline
            if np.linalg.norm(projected[0]-projected[1])<=4:
                return tuple(map(int,np.rint(projected.mean(axis=0))))

    def life_ratio(self, frame, estimate):
        self.life_boxes=()
        self.measured_hud=()
        box=(15,425,110,452)
        rows = self.region(frame,box,4.)
        label = "".join("".join(row["text"].split()) for row in rows)
        match = re.search(r"생명력[^\d/]{0,3}(\d{1,3}(?:,\d{3})?|\d{4,6})/(\d{1,3}(?:,\d{3})?|\d{4,6})(?!\d)",label)
        now = time.monotonic()
        if match:
            value,maximum = (int(v.replace(",","")) for v in match.groups())
            comparable = not self.last_life or now - self.last_life[0] > 2. or (
                .75 <= maximum / self.last_life[2] <= 1.25)
            if comparable and 0 < value <= maximum and abs(value/maximum - estimate) < .24:
                self.last_life = (now, value/maximum, maximum)
                measured=[]
                for row in rows:
                    if all(type(row.get(key)) is int for key in ("x","y","w","h")):
                        x,y=box[0]+row["x"],box[1]+row["y"]
                        measured.append((x,y,x+row["w"],y+row["h"]))
                self.life_boxes=tuple(measured)
                if len(rows)==len(measured)==1:
                    x,y,x2,y2=measured[0]
                    expected={f"생명력{sep}{current}/{total}" for sep in ("",":","：")
                              for current in (str(value),f"{value:,}") for total in (str(maximum),f"{maximum:,}")}
                    if (label in expected and not re.search(r"(?<=[0-9,])\s+(?=[0-9,])",rows[0]["text"])
                            and box[0]<=x<x2<=box[2] and box[1]<=y<y2<=box[3]):
                        self.measured_hud=measured[0]
                return value/maximum
        if self.last_life and now - self.last_life[0] < 1.25:
            return self.last_life[1]
        return estimate

    def track_frontier(self, points):
        if self.frontier is not None:
            match = min(points,key=lambda p:np.linalg.norm(np.subtract(self.frontier,p)),default=None)
            if match is not None and np.linalg.norm(np.subtract(self.frontier,match)) < 64:
                self.frontier = match
                self.frontier_misses = 0
                return match
            self.frontier_misses += 1
            if self.frontier_misses < 2:
                return self.frontier
        self.frontier = min(points,key=lambda p:np.linalg.norm(p),default=None)
        self.frontier_misses = 0
        return self.frontier

    def bind(self, frame, original, captured=None):
        self.life_boxes=()
        self.measured_hud=()
        same_sample=(captured is not None and captured==self.captured
                     and frame is self.frame and original is self.original)
        continuous=captured is not None and self.captured is not None and 0<captured-self.captured<=.35
        self._previous_rings=self._rings if continuous else ()
        if not same_sample:
            self._prior_marks=self._aim_marks if continuous else ()
            self._prior_body=self._body if continuous else None
        self._body=None
        self._aim_marks=()
        self._rings=()
        self.frame = frame
        self.original = original
        self.captured = captured
        self._text_regions={k:v for k,v in self._text_regions.items() if k[0]!=(420,1,540,36)}

    def transfer_permits(self, scene, cursor):
        if not cursor or scene.screen not in ("atlas", "stash"):
            return ()
        points = [t.point for t in scene.targets if t.name == "stone" and
                  abs(t.point[0] - cursor[0]) < 8 and abs(t.point[1] - cursor[1]) < 8]
        if len(points) != 1:
            return ()
        x, y = points[0]
        if scene.screen == "atlas":
            if not _is_inventory_panel_open(self.frame) or not _has_inventory_grid_frame(self.frame):
                return ()
            cells = _bag_occupied_cells(self.original)
            if not cells:
                from .vision_atlas_mapping import scan_inventory_slots_summary
                inventory = scan_inventory_slots_summary(self.frame, client_y=True)
                if inventory.get("inventory_open"):
                    cells = tuple(_pixel(pt) for pt in inventory["safe_loot_points"])
        else:
            cells = stock_cells(self.original)
        if not cells or not any(abs(px - x) <= 4 and abs(py - y) <= 4 for px, py in cells):
            return ()
        return ((x, y),) if self._matches_desired_tier(self.item_tier(self.frame, (x, y))) else ()

    def _read_compact_text(self, image, scale, *, contrast=False):
        if not image.size:
            return ()
        if contrast:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
            image = cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)
        padded = cv2.copyMakeBorder(image, 7, 7, 10, 10, cv2.BORDER_REPLICATE)
        return tuple(row["text"] for row in self.read_text(padded, scale))

    def warmup(self):
        self.read_text(np.zeros((36, 96, 3), np.uint8), 1.)

    def region(self, frame, box, scale):
        raw = self.original if frame is self.frame else frame
        sx, sy = raw.shape[1] / 960., raw.shape[0] / 576.
        x, y, x2, y2 = box
        patch = raw[round(y * sy):round(y2 * sy), round(x * sx):round(x2 * sx)]
        cacheable=frame is self.frame and 0<patch.nbytes<=1<<20
        key=(tuple(box),raw.shape,raw.dtype.str,scale)
        entry=self._text_regions.get(key) if cacheable else None
        if entry is not None and np.array_equal(patch,entry[0]):
            rows=[dict(r) for r in entry[1]]
        else:
            rows = self.read_text(patch, max(1., scale / 2 if sx >= 2. else scale / sx))
            if cacheable and rows:
                if key not in self._text_regions and len(self._text_regions)>=12:
                    self._text_regions.pop(next(iter(self._text_regions)))
                self._text_regions[key]=patch.copy(),[dict(r) for r in rows]
        if raw is frame:
            return rows
        return [dict(row, x=round(row["x"]/sx), y=round(row["y"]/sy),
                     w=round(row["w"]/sx), h=round(row["h"]/sy)) for row in rows]

    def read_text(self, image, upscale=2.5):
        if self.ocr is None:
            from .poe2_quest_goal_matcher import PersistentWinRtOcr
            self.ocr = PersistentWinRtOcr("ko")
        return self.ocr.recognize_bgr(image, upscale=upscale)

    def caption_text(self,image,scale):
        key=image.shape,image.dtype.str,scale,image.tobytes()
        if key not in self._captions:
            rows=self.read_text(image,scale)
            if not rows:
                return rows
            if len(self._captions)>=24:
                self._captions.pop(next(iter(self._captions)))
            self._captions[key]=[dict(r) for r in rows]
        return [dict(r) for r in self._captions[key]]

    def close(self):
        self._text_regions.clear()
        self._captions.clear()
        if self.ocr:
            self.ocr.close()
            self.ocr = None

    def _covered_atlas_tree(self, frame, *, rows_4x=None, close=None):
        if close is not None:
            from .vision_atlas_progress import _VETO, _passive_or_refund_header

            raw_rows = list(rows_4x) if rows_4x is not None else self.region(frame, (420, 1, 540, 36), 4.)
            normalized = [("".join(r["text"].lower().split()), r) for r in raw_rows]
            if any(
                _passive_or_refund_header(r)
                or _VETO.search(t) is not None
                or any(token in t for token in ("패시브", "캐릭터", "반환", "passive", "refund"))
                for t, r in normalized
            ):
                return None
            matches = [
                r
                for t, r in normalized
                if re.sub(r"^[^가-힣]+", "", t) in ("틀라스스킬", "라스스킬", "스스킬")
                and 20 <= r["x"] <= 95
                and 6 <= r["y"] <= 24
            ]
            if len(matches) == 1:
                r = matches[0]
                x0 = max(220, 420 + r["x"] - 190)
                x1 = min(505, 420 + r["x"] + 2)
                if x1 <= x0:
                    return None
                tooltip = frame[28:172, x0:x1]
                if tooltip.size == 0 or (cv2.cvtColor(tooltip, cv2.COLOR_BGR2GRAY) < 45).mean() < .65:
                    return None
                return Scene("atlas_tree", (Target("close", close),), signals=("atlas_close_ready", "covered_title"))
            if any(
                any(tok in t for tok in ("세계", "순간", "시브", "world", "waypoint", "teleport"))
                for t, _ in normalized
            ):
                return None
            if not any(20 <= r["x"] <= 95 and 4 <= r["y"] <= 24 and r["w"] >= 12 for _, r in normalized):
                return None
            tip_box = frame[24:172, 395:565]
            if tip_box.size == 0 or (cv2.cvtColor(tip_box, cv2.COLOR_BGR2GRAY) < 45).mean() < .65:
                return None
            tabs = ["".join(r["text"].lower().split()) for r in self.region(frame, (571, 26, 622, 51), 4.)]
            if any(tok in t for t in tabs for tok in ("엔드게임", "endgame")):
                return None
            tip_texts = ["".join(r["text"].lower().split()) for r in self.region(frame, (350, 20, 610, 185), 2.)]
            if not tip_texts or any(
                tok in t
                for t in tip_texts
                for tok in (
                    "패시브", "캐릭터", "반환", "초기화", "할당취소", "무기세트", "무기전문화",
                    "passive", "refund", "respec", "unallocate", "weaponset",
                )
            ):
                return None
            joined = "".join(tip_texts)
            has_domain = any(
                tok in joined
                for tok in (
                    "아틀라스", "경로석", "서판", "지도보스", "지도에서", "지역에적용",
                    "균열", "의식", "탐험", "환영", "우두머리", "선도자", "성소", "금고", "에센스", "타락",
                    "atlas", "waystone", "tablet", "mapboss", "inareas", "breach", "ritual", "expedition", "delirium", "precursor",
                )
            )
            has_state = any(
                tok in joined
                for tok in ("미할당", "할당", "적용", "증가", "allocated", "unallocated", "increased", "more")
            )
            if not (has_domain and has_state):
                return None
            return Scene("atlas_tree", (Target("close", close),), signals=("atlas_close_ready", "covered_title"))
        rows = self.region(frame, (410, 1, 540, 36), 3.)
        normalized = [("".join(r["text"].lower().split()), r) for r in rows]
        if any(token in t for t, _ in normalized for token in ("패시브", "캐릭터", "반환", "passive", "refund")):
            return None
        matches = [
            r for t, r in normalized
            if len(t) >= 3 and "아틀라스스킬".startswith(t) and 35 <= r["x"] <= 95 and 6 <= r["y"] <= 22
        ]
        if len(matches) != 1:
            return None
        r = matches[0]
        x0 = max(450, 410 + r["x"] + r["w"] - 2)
        x1 = min(720, 410 + r["x"] + r["w"] + 190)
        if x1 <= x0:
            return None
        tooltip = frame[6:150, x0:x1]
        if tooltip.size == 0 or (cv2.cvtColor(tooltip, cv2.COLOR_BGR2GRAY) < 45).mean() < .65:
            return None
        return Scene("atlas_tree", (), signals=("atlas_close_ready", "covered_title"))

    def static_hub_screen(
        self,
        frame,
        kind,
        *,
        private_hub=False,
        raw=None,
        atlas_requested=False,
        supply_active=False,
    ):
        if frame is None or getattr(frame, "shape", None) != (576, 960, 3) or kind not in ("hideout", "town"):
            return None
        allowed = {"waypoint"}
        if kind == "hideout" and private_hub:
            allowed.update(("atlas", "atlas_tree", "stash", "vendor", "vendor_dialog"))
        saved = (
            self.frame,
            self.original,
            self.captured,
            dict(self._text_regions),
            self._bag_tier_layout,
            dict(self._bag_tiers),
            self._bag_appearance,
            self.missing_mark,
            self.empty_frame,
        )
        raw_view = raw if raw is not None else (
            self.original if frame is self.frame and self.original is not None else frame
        )
        try:
            self.bind(frame, raw_view, None)
            observed = self.read(frame, kind, "메뉴 또는 패널", None, False, False, private_hub=private_hub)
            if observed is None and kind == "hideout" and private_hub:
                chat_stash = self.read(frame, "hideout", "채팅 입력창", None, False, False, private_hub=True)
                if chat_stash is not None and chat_stash.screen == "stash":
                    observed = chat_stash
            if kind == "hideout" and private_hub and atlas_requested:
                from .vision_atlas_progress import AtlasProgress
                probe = AtlasProgress()
                probe.requested = True
                observed = probe.panel(self, frame, observed, None, "메뉴 또는 패널")
                if observed is not None and observed.screen in allowed and "unknown_panel" not in observed.signals:
                    return observed.screen
            if kind == "hideout" and private_hub and supply_active:
                from . import inventory
                from .vision_waystone_supply import _combined_shop, _dialog_rows
                if _combined_shop(self, frame):
                    return "vendor"
                if inventory.vendor_open(frame, {"inventory"}):
                    labeled = any(
                        "".join(r["text"].split()).casefold() in ("도리아니", "doryani")
                        for r in self.region(frame, (10, 14, 370, 110), 4.)
                    )
                    header = [r["text"].strip().lower() for r in self.region(frame, (56, 25, 280, 108), 4.)]
                    purchase = (
                        labeled
                        and sum(bool(re.fullmatch(r"아이템\s*구매|구매|purchase items|buy items", t)) for t in header) == 1
                        and not any(re.fullmatch(r"(?:아이템\s*)?판매|sell(?: items)?", t) for t in header)
                    )
                    if purchase:
                        return "vendor"
                if (observed is None or observed.screen == "hideout") and _dialog_rows(self, frame):
                    return "vendor_dialog"
            if observed is not None and observed.screen in allowed and "unknown_panel" not in observed.signals:
                return observed.screen
            return None
        finally:
            (
                self.frame,
                self.original,
                self.captured,
                self._text_regions,
                self._bag_tier_layout,
                bag_tiers,
                self._bag_appearance,
                self.missing_mark,
                self.empty_frame,
            ) = saved
            self._bag_tiers.clear()
            self._bag_tiers.update(bag_tiers)

    def read(self, frame, kind, detail, cursor, atlas, poll_banner, *, private_hub=False,map_pool=None,
             verify_movement=False,header_only=False,inspect_cover=False):
        chat_open = detail == "채팅 입력창"
        scene = self._read_scene(frame, kind, cursor, atlas, poll_banner, private_hub=private_hub,
                                 map_pool=map_pool, chat_open=chat_open, verify_movement=verify_movement,
                                 header_only=header_only,inspect_cover=inspect_cover)
        if scene is None or scene.screen!="atlas" or "slot_empty" not in scene.signals:
            self._bag_appearance={}
        if chat_open and scene is not None:
            signals = scene.signals if "chat_open" in scene.signals else scene.signals + ("chat_open",)
            targets = scene.targets
            if "covered" not in signals and not any(t.name == "close" for t in targets):
                targets = targets + (Target("close", (480, 120)),)
            return replace(scene, targets=targets, signals=signals)
        if (scene and scene.screen=="field" and scene.inventory_closed and scene.bars and frame is self.frame
                and _BLOCKED_SIGNALS.isdisjoint(scene.signals)):
            def covers(mark,bar):
                return abs(mark[0]-bar[0])<14 and 8<=mark[1]-bar[1]<=42
            edge=inventory_boundary(self.original.shape[1],self.original.shape[0])
            def locate(bar):
                found=[p for p in self._prior_marks if covers(p,bar)]
                if len(found)==1 and sum(covers(found[0],b) for b in scene.bars)==1:
                    if not verify_movement or aim_point(*found[0],right_edge=edge)==found[0]:
                        return found[0]
                return bar[0],bar[1]+24
            marks=tuple(map(locate,scene.bars))
            if len(scene.bars)==1:
                x,y,_=scene.bars[0]
                y+=24
                if verify_movement and self._prior_body:
                    retained=_same_projected_aim(self._prior_body,(x,y),frame,edge)
                    if retained:
                        marks=(retained,)
                u,v=marks[0]
                self._body=marks[0],(x,y),frame[v-12:v+13,u-11:u+12].copy()
            self._aim_marks=tuple(p for p in marks if sum(covers(p,b) for b in scene.bars)==1)
            return replace(scene,aim_marks=marks)
        return scene

    def _read_scene(self, frame, kind, cursor, atlas, poll_banner, *, private_hub=False, map_pool=None,
                    chat_open=False, verify_movement=False,header_only=False,inspect_cover=False):
        if (kind in ("combat", "field")
                and vision_io_core.estimate_hp_mp_ratio_bgr(frame)[0] == 0.
                and vision_io_core._banner_visible(frame)):
            rows = self.region(frame, (410,375,560,455), 4.)
            matched = any("사망했습니다" in "".join(r["text"].split()) or
                          "you died" in r["text"].lower() for r in rows if r["y"] < 38)
            if matched:
                for row in rows:
                    if row["y"] < 40 or not re.search(r"부활|체크포인트|revive|resurrect", row["text"], re.I):
                        continue
                    p = 410 + round(row["x"] + row["w"]/2), 375 + round(row["y"] + row["h"]/2)
                    if 430 < p[0] < 542 and 414 < p[1] < 445:
                        return Scene("death", (Target("revive", p),))
                if poll_banner:
                    return None
        from . import demo_recording as demo
        if demo.physical_esc_triggered():
            scr = "hideout" if kind == "hideout" else "town" if kind == "town" else "field"
            return Scene(scr, (), signals=("esc_pause",), inventory_closed=True)
        is_pause, dismiss = demo._pause_menu_info(frame, self)
        if is_pause:
            scr = "hideout" if kind == "hideout" else "town" if kind == "town" else "field"
            targets = (Target("close", dismiss),) if dismiss is not None else ()
            return Scene(scr, targets, signals=("pause_dismiss",), inventory_closed=True)
        if kind in ("town", "hideout", "unknown"):
            from .vision_atlas_mapping import _detect_atlas_top_chrome, _detect_inventory_panel_header
            top_chrome = _detect_atlas_top_chrome(frame, 576, 960)
            if top_chrome:
                title_rows = self.region(frame, (420,1,540,36), 4.)
                title = "".join("".join(row["text"].split()).lower() for row in title_rows)
                if not title:
                    title_rows = self.region(frame, (438,5,518,25), 2.)
                    title = "".join("".join(row["text"].split()).lower() for row in title_rows)
                if title not in ("세계", "atlas", "world", "아틀라스스킬", "순간이동", "waypoint", "teleport"):
                    words = self._read_compact_text(frame[4:24,439:519], 3.)
                    title = "".join("".join(word.split()).lower() for word in words)
                if title in ("순간이동", "waypoint", "teleport"):
                    return self.waypoint(frame, cursor)
                if title=="아틀라스스킬" and kind in ("hideout", "unknown") and private_hub:
                    close=_close_button(frame,(585,5,632,43))
                    if close:
                        return Scene("atlas_tree",(Target("close",close),),signals=("atlas_close_ready",))
                if title in ("세계", "world", "atlas") and kind in ("hideout", "unknown") and private_hub:
                    obs = build_atlas_observation_from_frame(frame, zone_kind="hideout" if kind == "unknown" else kind)
                    return self.atlas(frame, obs, cursor)
                if kind in ("hideout", "unknown") and private_hub:
                    close = _close_button(frame, (585, 5, 632, 43))
                    covered = self._covered_atlas_tree(frame, rows_4x=title_rows, close=close)
                    if covered is not None:
                        return covered
            if kind in ("hideout", "unknown") and private_hub:
                close = _close_button(frame,(592,8,616,26))
                if close:
                    tab = self.region(frame,(571,26,622,51),4.)
                    if len(tab) == 1 and "".join(tab[0]["text"].lower().split()) in ("엔드게임","endgame"):
                        return Scene("atlas",(Target("unread",close),),signals=("covered_title",))
            if top_chrome:
                return None
            if (any(_detect_inventory_panel_header(frame,576,960,client_y=m) for m in (False,True))
                    or (_close_button(frame,(929,23,953,54)) is not None and _has_inventory_grid_frame(frame))):
                if private_hub and kind in ("hideout", "unknown"):
                    if (chat_open or inspect_cover) and not _stash_close(frame) and _detect_inventory_panel_header(frame, 576, 960, client_y=True):
                        covered = self.covered_stash(frame)
                        if covered is not None:
                            return covered
                    return self.stash(frame,cursor,header_only=True) if header_only else self.stash(frame,cursor)
                inv_close = _close_button(frame, (929, 23, 953, 54))
                if inv_close:
                    return Scene("stash", (Target("close", inv_close),), signals=("inventory_only",))
                return None
            workbench_close = workbench_modal_close(frame, self)
            if verify_movement and kind=="hideout":
                if workbench_close is not None or chat_open:
                    return None
                return Scene(kind,inventory_closed=True)
            if workbench_close is not None:
                return Scene(
                    "town" if kind == "town" else "hideout",
                    (Target("close", workbench_close),),
                    signals=("workbench_modal",),
                    inventory_closed=True,
                )
            if kind == "unknown":
                bars = overhead_bars(self.original) if frame is self.frame else ()
                if bars:
                    hp, mp = vision_io_core.estimate_hp_mp_ratio_bgr(frame)
                    return Scene("field", (), life=hp, mana=mp, bars=bars, cursor=cursor)
                offset = landmark_offset(self.original, "device" if private_hub else "waypoint") if frame is self.frame else None
                hub = self.hub(frame, "hideout")
                if hub.targets:
                    return replace(hub, inventory_closed=True, offset=offset)
                return None
            offset = landmark_offset(self.original, "device" if private_hub else "waypoint") if frame is self.frame else None
            if kind == "hideout" and not private_hub:
                waypoint = _waypoint(frame, self.region)
                points = (Target("waypoint",waypoint),) if waypoint else ()
                return Scene("hideout",points,inventory_closed=True,offset=offset)
            hub = self.hub(frame,kind)
            if (private_hub and kind=="hideout" and frame is self.frame
                    and not any(t.name=="ring" for t in hub.targets)):
                portals=tuple(Target("ring",p) for p in self._portal_captions(frame)
                              if all(np.linalg.norm(np.subtract(p,t.point))>65 for t in hub.targets if t.name=="waypoint"))
                hub=replace(hub,targets=hub.targets+portals)
            if private_hub and kind=="hideout" and self.missing_mark:
                supply = self.supply_position(self.original,offset) if frame is self.frame else None
                hub = replace(hub,signals=("bag_unmarked",),supply_offset=supply)
            return replace(hub,inventory_closed=True,offset=offset)
        if kind not in ("field", "combat"):
            return None
        from .vision_atlas_mapping import _detect_inventory_panel_header
        inv_open = (
            any(_detect_inventory_panel_header(frame, 576, 960, client_y=m) for m in (False, True))
            or _close_button(frame, (929, 23, 953, 54)) is not None
            or _has_inventory_grid_frame(frame)
            or bool(stamped_cells(self.original) if frame is self.frame else ())
        )
        scan=map_pool.submit(frontier_offsets,self.original) if atlas and map_pool and frame is self.frame and not verify_movement else None
        hp, mp = vision_io_core.estimate_hp_mp_ratio_bgr(frame)
        previous_life = self.last_life
        if frame is self.frame:
            hp = self.life_ratio(frame,hp)
        bars=overhead_bars(self.original) if frame is self.frame else ()
        self._bars_for_frame = (self.original, bool(bars)) if frame is self.frame else None
        try:
            field = Scene("field") if verify_movement else self.field(frame, atlas, poll_banner)
        finally:
            self._bars_for_frame = None
        if bars and "mechanism_visible" in field.signals:
            field = replace(
                field,
                targets=tuple(t for t in field.targets if t.name != "ladder"),
                signals=tuple(s for s in field.signals if s != "mechanism_visible"),
            )
        flask = self.life_flask_hud.read(self.original, self.captured) if frame is self.frame else None
        signals = field.signals + (flask,) if flask else field.signals
        if self.last_life is not previous_life:
            signals += ("life_confirmed",)
        hud=self.measured_hud if self.last_life is not previous_life else ()
        if verify_movement or (bars and scan is None):
            return Scene("field", field.targets, life=hp, mana=mp, signals=signals,
                         inventory_closed=not inv_open,bars=bars,cursor=cursor,measured_hud=hud)
        points = scan.result() if scan else frontier_offsets(self.original) if atlas and frame is self.frame else ()
        return Scene("field", field.targets, life=hp, mana=mp, signals=signals,
                     inventory_closed=not inv_open, offset=self.track_frontier(points),
                     bars=bars,frontiers=points,cursor=cursor,measured_hud=hud)

    def waypoint(self, frame, cursor):
        from .vision_atlas_mapping import _detect_inventory_panel_header
        if any(_detect_inventory_panel_header(frame,576,960,client_y=client) for client in (False,True)):
            return None
        crop = cv2.cvtColor(frame[70:460,886:], cv2.COLOR_BGR2GRAY)
        mask = cv2.morphologyEx((crop > 87).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((4,4),np.uint8))
        centers = []
        for x,y,w,h,area in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if 8 <= w <= 36 and 8 <= h <= 39 and area > 39:
                cx,cy = 885 + int(x + w//2), 69 + int(y + h//2)
                if 927 <= cx <= 947 and 84 <= cy <= 401:
                    centers.append((cx,cy))
        targets = []
        for x,y in centers:
            label = "unread"
            if cursor and abs(cursor[0]-x) < 10 and abs(cursor[1]-y) < 11:
                for margin in (14, 11):
                    rows = self.region(frame,(620,y-margin,x-14,y+margin),4.)
                    text = "".join("".join(r["text"].lower().split()) for r in rows)
                    if "길드" in text or "guild" in text:
                        break
                    if re.fullmatch(r"(?:클릭하(?:면|여)(?:내|개인|자신의)?은신처로이동(?:합니다)?|clicktotraveltoyourhideout)[.!]?", text):
                        label = "hideout"
                        break
            targets.append(Target(label, (x,y)))
        close = _close_button(frame, (592,8,616,26))
        if close:
            targets.append(Target("close",close))
        return Scene("waypoint",tuple(targets))

    def covered_stash(self,frame):
        right = _close_button(frame,(929,23,953,54))
        if not right:
            return None
        gray = cv2.cvtColor(frame[150:381,291:336],cv2.COLOR_BGR2GRAY).astype(np.int16)
        borders = np.flatnonzero((np.abs(np.diff(gray,axis=1))>10).mean(axis=0)>.9)
        if not len(borders) or not _stash_border(frame,int(borders[0])+292,right[1]):
            return None
        title = self.region(frame,(754,21,856,53),4.)
        if not title or "".join(title[0]["text"].split())!="소지품창":
            return None
        for row in self.region(frame,(30,435,290,483),4.):
            if "".join(row["text"].split()).rstrip(".")=="아이템강조하기키워드를입력하십시오":
                point = 30+round(row["x"]+row["w"]/2),435+round(row["y"]+row["h"]/2)
                header=title[0]
                position=None
                if all(k in header for k in ("x","y","w","h")):
                    position=(754+round(header["x"]+header["w"]/2),21+round(header["y"]+header["h"]/2))
                return Scene("stash",(Target("unread",point),),signals=("covered",),header_point=position)

    def stash(self,frame,cursor,*,header_only=False):
        from .vision_atlas_mapping import _detect_inventory_panel_header
        close = _stash_close(frame)
        inventory_close = _close_button(frame, (929,23,953,54))
        if not inventory_close:
            return None
        inv_ok = False
        for area in ((754,21,856,53), (763,20,852,51), (730,17,916,59)):
            bag = self.region(frame,area,4.)
            if bag and "".join(bag[0]["text"].split()) == "소지품창":
                inv_ok = True
                break
            if (bag and re.fullmatch(r"\W*[소수]지품[창상]\W*", "".join(bag[0]["text"].split()))
                    and _detect_inventory_panel_header(frame,576,960,client_y=True)):
                inv_ok = True
                break
        titles_cache = None
        def read_stash_title():
            nonlocal titles_cache
            if titles_cache is None:
                rows = self.region(frame,(98,18,248,53),4.) or self.region(frame,(98,18,248,58),4.)
                titles_cache = (len(rows) == 1 and "".join("".join(r["text"].split()) for r in rows) == "보관함")
            return titles_cache
        def is_occluded_personal():
            return bool(
                not close
                and read_stash_title()
                and (
                    any(stash_border_only(frame, (cx, inventory_close[1])) for cx in (294, 327))
                    or (self.frame is frame and self.original is not None
                        and (has_map_stash_anchors(self.original) or bool(stock_cells(self.original))))
                )
            )
        if not inv_ok:
            if not ((close and stash_border_only(frame, close)
                     and _detect_inventory_panel_header(frame, 576, 960, client_y=True))
                    or (_detect_inventory_panel_header(frame, 576, 960, client_y=True) and is_occluded_personal())):
                return Scene("stash", (Target("close", close or inventory_close),),
                             signals=("non_personal_stash" if close else "inventory_only",))
        if not close:
            if not is_occluded_personal():
                return Scene("stash",(Target("close",inventory_close),),signals=("inventory_only",))
            close = inventory_close
        if not read_stash_title():
            return Scene("stash", (Target("close", close),), signals=("non_personal_stash",))
        targets = [Target("close",close)]
        from .vision_waystone_supply import visible_tier_tabs
        tier_tabs=visible_tier_tabs(self.original) if self.frame is frame else ()
        targets.extend(Target("tab",pt) for pt,_ in tier_tabs)
        if header_only:
            return Scene("stash",tuple(targets),signals=("personal",),tier_tabs=tier_tabs)
        bag_known = True
        if self.frame is frame:
            bag_stones = stamped_cells(self.original)
            self.observe_marks(frame,bag_stones)
            if bag_stones is None:
                bag_known = False
                bag_stones = ()
            if bag_stones:
                pointed=next((p for p in bag_stones if cursor and max(abs(a-b) for a,b in zip(p,cursor))<=5),None)
                if self.desired_tier == 1 and not self._bag_tiers:
                    confirmed=(pointed and self.item_tier(frame,pointed)==1 and self.confirmed_waystone(frame,pointed,1,{}))
                    return Scene("stash",tuple(targets),signals=("personal","bag_marked"),
                                 carried_tier=1 if confirmed else None,tier_tabs=tier_tabs)
                bag = self._bag_candidates(frame,bag_stones,cursor,bag_stones)
                if any(t.name == "stone" for t in bag):
                    confirmed=(pointed and any(t.name=="stone" and t.point==pointed for t in bag)
                               and self.confirmed_waystone(frame,pointed,self.desired_tier,{}))
                    return Scene("stash",tuple(targets),signals=("personal","bag_marked"),
                                 carried_tier=self.desired_tier if confirmed else None,tier_tabs=tier_tabs)
                if bag:
                    return Scene("stash",tuple(targets+bag),signals=("personal",),tier_tabs=tier_tabs)
            stock = stock_cells(self.original)
            if stock:
                for x,y in stock:
                    tier = 0
                    if cursor and abs(cursor[0]-x) < 8 and abs(cursor[1]-y) < 8:
                        tier = self.item_tier(frame,(x,y))
                    targets.append(Target("stone" if self._matches_desired_tier(tier) else "unread",(x,y)))
                sigs = ("personal","bag_unmarked","stock") if bag_known else ("personal","stock")
                return Scene("stash",tuple(targets),signals=sigs,tier_tabs=tier_tabs)
        if self.frame is frame and has_map_stash_anchors(self.original):
            return Scene("stash", tuple(targets), signals=("personal", "bag_unmarked") if bag_known else ("personal",),
                         tier_tabs=tier_tabs)
        drop = frame[50:220, 318:435]
        drop_green = ((drop[:, :, 1].astype(np.int16) - drop[:, :, 0].astype(np.int16) >= 18)
                      & (drop[:, :, 1] >= 55) & (drop[:, :, 1] >= drop[:, :, 2])).mean() if drop.size else 0.
        if drop_green >= .20:
            for row in self.region(frame, (318, 50, 435, 220), 4.):
                if re.fullmatch(r"\W*(?:지도|경로석)(?:\s*[1Il|])?\W*", row["text"]):
                    x = 318 + round(row["x"] + row["w"]/2)
                    y = 50 + round(row["y"] + row["h"]/2)
                    targets.append(Target("tab", (x, y)))
                    break
        if not any(t.name == "tab" for t in targets):
            left = close[0]+25
            tabs = self.region(frame,(left,46,left+63,124),4.)
            for row in tabs:
                if re.fullmatch(r"\W*(?:지도|경로석)(?:\s*[1Il|])?\W*",row["text"]):
                    x = left + round(row["x"] + row["w"]/2)
                    y = 46 + round(row["y"] + row["h"]/2)
                    targets.append(Target("tab",(x,y)))
        if not any(t.name == "tab" for t in targets):
            for x0, x1 in ((0, 95), (70, 165), (140, 235), (210, 295)):
                for row in self.region(frame, (x0, 48, x1, 72), 4.):
                    if re.fullmatch(r"\W*(?:지도|경로석)(?:\s*[1Il|])?\W*", row["text"]):
                        x = x0 + round(row["x"] + row["w"] / 2)
                        y = 48 + round(row["y"] + row["h"] / 2)
                        targets.append(Target("tab", (x, y)))
                        break
                if any(t.name == "tab" for t in targets):
                    break
        return Scene("stash",tuple(targets),signals=("personal","bag_unmarked") if bag_known else ("personal",))

    def _tooltip_box(self, frame, cursor):
        x, y = cursor
        if y <= 24 or frame.shape[1] < 274:
            return None
        center = min(max(x, 137), frame.shape[1] - 137)
        band = frame[8:y-8, center-68:center+68].max(axis=2).astype(np.float32)
        candidates = np.flatnonzero((band.mean(axis=1) > 45) & (band.std(axis=1) < 16))
        ranked = []
        for line in candidates:
            if line + 17 >= len(band):
                continue
            body = band[line+4:line+19]
            ink = np.count_nonzero(body > 105)
            if ink < 16 or (body < 65).mean() < .38:
                continue
            contrast = band[line].mean() - np.median(body)
            if contrast > 0:
                ranked.append((ink * contrast, int(line)))
        if not ranked:
            return None
        top = max(ranked)[1] + 8
        return (center - 137, top - 3, center + 137, min(top + 70, y))

    def _tooltip_scan(self, frame, cursor):
        header_box = self._tooltip_box(frame, cursor)
        if not header_box:
            self._tooltip_seen = False
            return None
        rows = self.region(frame, header_box, 4.)
        title_pattern = re.compile(r"(?:경로석\s*(?:\(|\d+\s*등급)|waystone\s*(?:\(|tier\s*\d+))", re.I)
        titles = [r for r in rows if title_pattern.search(r["text"]) or _tooltip_tier_hint(r["text"]) is not None]
        has_waystone = bool(titles) or any("경로석" in r["text"] or "waystone" in r["text"].lower() for r in rows)
        self._tooltip_seen = (len(titles) == 0 and any(r["text"].strip() for r in rows) and not has_waystone)
        return header_box, rows, titles, title_pattern

    def _has_non_waystone_tooltip(self, frame, cursor):
        self._tooltip_scan(frame, cursor)
        return bool(self._tooltip_seen)

    def confirmed_waystone(self,frame,cursor,tier,checks):
        from .vision_waystone_supply import _WAYSTONE_LEVELS,strict_waystone_level
        scan=self._tooltip_scan(frame,cursor)
        checks["title_count"]=len(scan[2]) if scan else 0
        if not scan or len(scan[2])!=1 or self.frame is not frame:
            return False
        bounds,first,_,_=scan
        if type(tier) is not int or not 1<=tier<=len(_WAYSTONE_LEVELS):
            return False
        expected=_WAYSTONE_LEVELS[tier-1]
        confirmed=set()
        sx=self.original.shape[1]/960.
        divisor=2. if sx>=2. else sx
        sampled=set()
        scales=[value*divisor/sx for value in (4.,3.,5.,3.5,4.5,2.5)]
        for step,scale in enumerate((4.,*scales,3.5,4.5)):
            if step>=4 and len(confirmed)>=2:
                break
            source_width=round(bounds[2]*sx)-round(bounds[0]*sx)
            pixels=round(source_width*max(1.,scale/divisor))
            if pixels in sampled:
                continue
            sampled.add(pixels)
            rows=first if step==0 else self.region(frame,bounds,scale)
            lines=[r["text"] for r in rows]
            hints=[v for v in (_tooltip_tier_hint(t) for t in lines) if v is not None]
            if len(hints)>1 or any(v!=tier for v in hints):
                checks["grade_conflict"]=True
                return False
            for line in lines:
                number=re.search(r"(?:스터레[벨별]|monsterlevel)[:：](\d+)", "".join(line.lower().split()))
                if ((number is not None and number[1]!=str(expected))
                        or _tooltip_level(line) not in (None,expected)):
                    checks["level_conflict"]=True
                    return False
            if strict_waystone_level(rows,tier):
                confirmed.add(pixels)
            checks["reads_ok"]=len(confirmed)
            checks["read_widths"]=sorted(sampled)
        return len(confirmed)>=2

    def item_tier(self, frame, cursor):
        scan = self._tooltip_scan(frame, cursor)
        if not scan:
            return 0
        header_box, rows, titles, title_pattern = scan
        if len(titles) != 1:
            return 0
        x, y = cursor
        lines = [row["text"] for row in rows]
        tier = waystone_tier(lines)
        if not tier and not any(_tooltip_tier_hint(line) for line in lines):
            left, top, right, bottom = header_box
            mid = (left + right) // 2
            title = frame[top+1:min(bottom,top+53), mid-75:mid+75]
            compact = self._read_compact_text(title, 2., contrast=True)
            tier = waystone_tier([*lines, *compact])
        if tier > 1:
            from .vision_waystone_supply import strict_waystone_level
            level = strict_waystone_level(lines,tier)
            if not level or self.frame is not frame:
                return 0
            native = self.region(frame, header_box, 2.)
            native_titles = [r for r in native if title_pattern.search(r["text"])
                             or _tooltip_tier_hint(r["text"]) is not None]
            if len(native_titles) != 1:
                return 0
            if strict_waystone_level(native,tier) == level:
                return tier
            if (waystone_tier([r["text"] for r in native_titles]) != tier
                    or any(_tooltip_level(r["text"]) not in (None, level) for r in native)
                    or not any(re.search(r"(?:[가-힣]?\s*스터\s*레[벨별]|monster\s*level)", r["text"], re.I) for r in native)):
                return 0
            level_rows = [r for r in rows if _tooltip_level(r["text"]) == level]
            if len(level_rows) != 1:
                return 0
            row_y = header_box[1] + level_rows[0]["y"]
            row_box = (header_box[0], max(header_box[1], row_y - 3), header_box[2],
                       min(header_box[3], row_y + level_rows[0]["h"] + 3))
            row = [r["text"] for r in self.region(frame, row_box, 2.)]
            if strict_waystone_level([native_titles[0]["text"], *row], tier) == level:
                return tier
            if frame is self.frame and self.original is not None and self.original.shape[0] > frame.shape[0]:
                raw = self.original
                sx, sy = raw.shape[1] / 960., raw.shape[0] / 576.
                crop = raw[round(row_box[1] * sy):round(row_box[3] * sy), round(row_box[0] * sx):round(row_box[2] * sx)]
                if crop.size:
                    mask = cv2.inRange(crop, (83, 83, 83), (255, 255, 255))
                    masked_rows = [r["text"] for r in self.read_text(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), 2.)]
                    if strict_waystone_level([native_titles[0]["text"], *masked_rows], tier) == level:
                        return tier
            return 0
        if tier or frame is not self.frame:
            return tier
        header=titles[0]
        if _tooltip_tier_hint(header["text"]) == 1 and any(_tooltip_level(line) == 65 for line in lines):
            native = [r["text"] for r in self.region(frame, header_box, 2.)]
            native_titles = [line for line in native if title_pattern.search(line) or _tooltip_tier_hint(line) is not None]
            native_levels = [line for line in native if _tooltip_level(line) == 65]
            if len(native_titles) == 1 and _tooltip_tier_hint(native_titles[0]) == 1 and native_levels:
                if waystone_tier(lines + native) == 1:
                    return 1
                row_y = header_box[1] + header["y"]
                row_box = (header_box[0], max(header_box[1], row_y - 3), header_box[2],
                           min(header_box[3], row_y + header["h"] + 3))
                row = [r["text"] for r in self.region(frame, row_box, 2.)]
                if (len(row) == 1 and waystone_tier(row + native_levels) == 1
                        and waystone_tier(lines + native + row) == 1):
                    return 1
        cx=header_box[0]+header["x"]+round(header["w"]/2)
        cy=header_box[1]+header["y"]+round(header["h"]/2)
        raw=self.original
        sx,sy=raw.shape[1]/960.,raw.shape[0]/576.
        x0,x1 = max(0, cx - 77), min(960, cx + 77)
        if cy+30>=y or x1 - x0 < 80:
            return 0
        level=raw[round((cy+8)*sy):round((cy+30)*sy),round(x0*sx):round(x1*sx)]
        mask=cv2.inRange(level,(83,83,83),(255,255,255))
        text=self.read_text(cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR),1.)
        return 1 if waystone_tier(lines+[row["text"] for row in text]) == 1 else 0

    def _matches_desired_tier(self, tier):
        return type(self.desired_tier) is int and 1 <= self.desired_tier <= 16 and tier == self.desired_tier

    def _bag_candidates(self, frame, points, cursor, layout_key=None):
        points = tuple(dict.fromkeys(points))
        cache_stone = layout_key is not None
        layout = (self.desired_tier, cache_stone, points if layout_key is None else layout_key)
        pointed=next((p for p in points if cursor and max(abs(a-b) for a,b in zip(p,cursor))<8),None)
        covered=bool(cache_stone and pointed and self._tooltip_box(frame,pointed))
        previous=self._bag_appearance
        if (covered and pointed in previous and self._bag_tier_layout
                and self._bag_tier_layout[:2]==layout[:2]):
            points=tuple(previous)
            layout=self._bag_tier_layout
        elif not covered:
            self._bag_appearance={(x,y):frame[y-8:y+11,x-7:x+11].tobytes()
                                  for x,y in points} if cache_stone and not pointed else {}
        if layout != self._bag_tier_layout:
            self._bag_tiers.clear()
            self._bag_tier_layout = layout
        targets = []
        for x, y in points:
            tile = frame[y-8:y+11, x-7:x+11]
            mark = tile.tobytes()
            known = self._bag_tiers.get((x,y))
            if cursor and abs(cursor[0]-x)<8 and abs(cursor[1]-y)<8:
                self._tooltip_seen = None
                tier = self.item_tier(frame,(x,y))
                if self._matches_desired_tier(tier):
                    if cache_stone:
                        self._bag_tiers[(x,y)] = mark, True
                    else:
                        self._bag_tiers.pop((x,y),None)
                    targets.append(Target("stone",(x,y)))
                    continue
                if tier or self._tooltip_seen is True or (
                        self._tooltip_seen is None and self._has_non_waystone_tooltip(frame,(x,y))):
                    if covered and tier and (x,y) in previous:
                        plain=np.frombuffer(previous[x,y],np.uint8).reshape(tile.shape)
                        if cv2.absdiff(plain,tile).mean()<6:
                            mark=previous[x,y]
                    self._bag_tiers[(x,y)] = mark, False
                    continue
                self._bag_tiers.pop((x,y),None)
            elif covered:
                if known and not known[1] and known[0]==previous.get((x,y)):
                    continue
            elif known and known[0] == mark:
                if known[1]:
                    targets.append(Target("stone",(x,y)))
                continue
            targets.append(Target("unread",(x,y)))
        return targets

    def atlas(self, frame, obs, cursor):
        close = _close_button(frame,(592,8,616,26),require_red_base=True)
        if frame is self.frame and not getattr(obs, "atlas_nodes", ()) and not obs.atlas_node_selected:
            terrain=cv2.cvtColor(frame[90:440,135:612],cv2.COLOR_BGR2GRAY)
            if np.mean(terrain<9)>.995:
                return None
            if not _has_inventory_grid_frame(frame) and np.mean(terrain < 16) > .88:
                return Scene("atlas", (Target("close", close),) if close else (), signals=("atlas",))
        targets = []
        signals = ["atlas"]
        if (self.frame is frame and not obs.inventory_open
                and not (obs.waystone_inserted and (not obs.atlas_node_selected or getattr(obs, "waystone_slot_point", None) is not None))
                and not (obs.atlas_node_selected and getattr(obs, "waystone_slot_point", None))):
            point = (
                (_pixel(obs.activate_button_point) if getattr(obs, "activate_button_point", None) else None)
                or activation_point(frame, (frame.shape[1] * 43 // 100, frame.shape[0] // 3))
            )
            if point:
                x, y = point
                lines = self.region(frame, (max(0, x - 40), max(0, y - 13), min(frame.shape[1], x + 40), min(frame.shape[0], y + 14)), 4.)
                if any("".join(line["text"].split()).lower() in ("이동", "travel") for line in lines):
                    travel_targets = []
                    for n in getattr(obs, "atlas_nodes", ()):
                        if n.reachable and not n.completed and .12 < n.y < .79:
                            nx, ny = _pixel((n.x, n.y))
                            if not (x - 115 <= nx <= x + 115 and y - 165 <= ny <= y + 32):
                                travel_targets.append(Target("node", (nx, ny)))
                    if close:
                        travel_targets.append(Target("close", close))
                    return Scene("atlas", tuple(travel_targets), signals=("atlas", "travel_only"))
        if obs.atlas_node_selected:
            loading_transition = (
                frame is self.frame and obs.waystone_inserted and not getattr(obs, "atlas_nodes", ())
                and not obs.inventory_open and not _has_inventory_grid_frame(frame)
                and float((cv2.cvtColor(frame[90:440, 135:612], cv2.COLOR_BGR2GRAY) < 20).mean()) > .75
            )
            if loading_transition:
                return Scene("atlas", (Target("close", close),) if close else (), signals=("atlas",))
            signals.append("selected")
            if getattr(obs,"waystone_slot_point",None) and self.frame is frame:
                x,y=_pixel(obs.waystone_slot_point)
                lines=self.region(frame,(x-99,y-85,x+123,y+7),3.)
                for line in lines:
                    text="".join(line["text"].lower().split())
                    limit=re.search(r"(?:경로석\((\d{1,2})등급\)|waystone\(tier(\d{1,2})\))(이상|이하|orhigher|orlower)?",text)
                    if not limit:
                        continue
                    minimum_or_maximum = limit[3]
                    if not minimum_or_maximum and not re.search(r"입장조건|필요|요구|requires?",text):
                        continue
                    value = int(limit[1] or limit[2])
                    goal = self.desired_tier
                    if (not self._matches_desired_tier(goal) or not 1 <= value <= 16
                            or (minimum_or_maximum in ("이상","orhigher") and goal<value)
                            or (minimum_or_maximum in ("이하","orlower") and goal>value)
                            or (not minimum_or_maximum and goal!=value)):
                        close=_close_button(frame,(592,8,616,26),require_red_base=True)
                        return Scene("atlas",(Target("close",close),) if close else (),
                                     signals=("atlas","selected","tier_incompatible"))
            if obs.waystone_inserted:
                self.missing_mark = False
                self.empty_frame = None
                signals.append("occupied")
                if obs.waystone_slot_point:
                    x,y = _pixel(obs.waystone_slot_point)
                    targets.append(Target("unread",(x,y)))
                    if cursor and abs(cursor[0]-x) <= 8 and abs(cursor[1]-y) <= 8:
                        tier = self.item_tier(frame,(x,y))
                        if self._matches_desired_tier(tier):
                            signals.append(f"slot_tier_{tier}")
                            if tier == 1:
                                signals.append("slot_tier_one")
                        elif tier:
                            close = _close_button(frame,(592,8,616,26),require_red_base=True)
                            return Scene("atlas",(Target("close",close),) if close else (),
                                         signals=tuple(signals)+("tier_incompatible",))
                    button = activation_point(frame,(x,y))
                    if button is None and getattr(obs, "activate_button_point", None) and getattr(obs, "activate_button_enabled", False):
                        bx, by = _pixel(obs.activate_button_point)
                        if 40 <= bx <= frame.shape[1] - 40 and 16 <= by <= frame.shape[0] - 16:
                            b_patch = frame[by - 8:by + 8, bx - 22:bx + 22]
                            if b_patch.size:
                                r_m = float(b_patch[:, :, 2].mean())
                                g_m = float(b_patch[:, :, 1].mean())
                                b_m = float(b_patch[:, :, 0].mean())
                                if r_m > b_m + 10. and r_m > g_m + 3.:
                                    button = (bx, by)
                    if button:
                        targets.append(Target("activate", button))
                    elif not obs.activate_button_enabled and not any(v.startswith("slot_tier_") for v in signals):
                        signals.remove("occupied")
                        signals.append("slot_unverified")
            elif obs.inventory_open:
                if getattr(obs,"waystone_slot_point",None) and obs.waystone_inserted is False:
                    signals.append("slot_empty")
                stamps = stamped_cells(self.original) if self.frame is frame else ()
                tooltip=bool(cursor and 650<=cursor[0]<906 and 316<=cursor[1]<463
                             and self._tooltip_box(frame,cursor))
                self.observe_marks(frame,None if tooltip else stamps)
                stamp_points = tuple((x,y) for x,y in (stamps or ()) if 650 <= x < 906 and 316 <= y < 463)
                slot_points = tuple((x,y) for x,y in map(_pixel,obs.unidentified_slots)
                                    if 650 <= x < 906 and 316 <= y < 463)
                if type(self.desired_tier) is int and self.desired_tier > 1:
                    occ_points = _bag_occupied_cells(self.original) if self.frame is frame else ()
                    cand = list(occ_points)
                    for x, y in (*stamp_points, *slot_points):
                        if all(abs(x - u) >= 8 or abs(y - v) >= 8 for u, v in cand):
                            cand.append((x, y))
                    cand = tuple(cand)
                    layout_key = occ_points if occ_points else (stamp_points if stamp_points else None)
                    bag = self._bag_candidates(frame, cand, cursor, layout_key)
                    targets.extend(bag)
                    base_set = occ_points or stamp_points
                    if not tooltip and base_set and cand and not bag and set(base_set).issubset(cand):
                        signals.append("bag_tier_mismatch")
                else:
                    bag = self._bag_candidates(frame,stamp_points,cursor,stamp_points) if stamp_points else []
                    if bag:
                        targets.extend(bag)
                    else:
                        fallback = list(stamp_points)
                        for x, y in slot_points:
                            if all(abs(x-u)>=8 or abs(y-v)>=8 for u,v in fallback):
                                fallback.append((x, y))
                        fallback = tuple(fallback)
                        bag = self._bag_candidates(frame,fallback,cursor,stamp_points if stamp_points else None)
                        targets.extend(bag)
                        if stamps and fallback and not bag and set(stamps).issubset(fallback):
                            signals.append("bag_tier_mismatch")
        else:
            targets.extend(Target("node", _pixel((n.x, n.y))) for n in obs.atlas_nodes
                           if n.reachable and not n.completed and .12 < n.y < .79)
        close = _close_button(frame,(592,8,616,26),require_red_base=True)
        if close:
            targets.append(Target("close",close))
        if self.missing_mark and "occupied" not in signals:
            signals.append("bag_unmarked")
        return Scene("atlas", tuple(targets), signals=tuple(signals))

    def _landmark_targets(self, frame, ring_pts=()):
        area = frame[32:448,25:890]
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        ink = cv2.inRange(cv2.cvtColor(area, cv2.COLOR_BGR2HSV), (0,0,104), (180,98,255))
        blobs = cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((3,5),np.uint8))
        stats = cv2.connectedComponentsWithStats(blobs)[2][1:]
        small = [(int(l), int(t), int(w), int(h)) for l, t, w, h, n in stats
                 if 4 <= l <= 830 and t >= 4 and 10 <= w <= 19 and 7 <= h <= 12 and n > .48*w*h]
        candidates = [(int(l), int(t), int(w), int(h), False) for l, t, w, h, n in stats
                      if 4 <= l <= 830 and t >= 4 and 20 <= w <= 35 and 7 <= h <= 12 and n > .48*w*h]
        for i, (l1, t1, w1, h1) in enumerate(small):
            for j, (l2, t2, w2, h2) in enumerate(small):
                if j <= i:
                    continue
                left, right = ((l1, t1, w1, h1), (l2, t2, w2, h2)) if l1 <= l2 else ((l2, t2, w2, h2), (l1, t1, w1, h1))
                gap = right[0] - (left[0] + left[2])
                span_w = right[0] + right[2] - left[0]
                if 1 <= gap <= 10 and 20 <= span_w <= 38 and abs((left[1] + left[3] / 2.) - (right[1] + right[3] / 2.)) <= 3.:
                    top = min(left[1], right[1])
                    bottom = max(left[1] + left[3], right[1] + right[3])
                    candidates.append((left[0], top, span_w, bottom - top, True))
        seen_devices = []
        checked_labels = []
        source = self.original if frame is self.frame and self.original is not None else frame
        ellipses = None
        blue_mask = None
        for l, t, w, h, split_pair in candidates:
            patch = gray[t-3:t+h+4,l-4:l+w+4]
            if (patch < 60).mean() < .54 or (patch > 120).sum() < 16:
                continue
            x,y = int(l + w//2 + 25), int(t + h//2 + 32)
            if not 38 < y < 433:
                continue
            rows = self.region(frame,(x-25,y-10,x+25,y+10),4.)
            text = "".join("".join(r["text"].split()) for r in rows)
            if not re.fullmatch(r"\W*지도장[치차지][1|!Il]?\W*", text) and w >= 26:
                crop = frame[y-6:y+7, x-21:x+21]
                if crop.size:
                    padded = cv2.copyMakeBorder(crop, 10, 10, 14, 14, cv2.BORDER_REPLICATE)
                    for scale in (4.5, 5.):
                        words = self.caption_text(padded, scale)
                        label = "".join("".join(row["text"].split()) for row in words)
                        if label == "지도장치":
                            text = label
                            break
            if re.fullmatch(r"\W*지도장[치차지][1|!Il]?\W*", text):
                checked_labels.append((x,y))
                if all(abs(x - dx) > 24 or abs(y - dy) > 12 for dx, dy in seen_devices):
                    seen_devices.append((x, y))
                    if ellipses is None:
                        ellipses, blue_mask, portal_mask = _portal_ellipses(frame)
                        ellipses = ellipses + _portal_avoid_ellipses(frame, ellipses, blue_mask, portal_mask)
                    pt = _safe_device_point(x, y, ellipses, blue_mask, frame=frame, ring_pts=ring_pts)
                    if pt is not None:
                        yield Target("device", pt)
            elif any(bad in text for bad in ("길드", "기드", "골드", "유물")):
                checked_labels.append((x,y))
            elif not split_pair and w <= 26:
                if not re.fullmatch(r"\W*보관함\W*", text):
                    rows = self.region(frame, (max(0, x - 32), y - 10, x + 32, y + 10), 2.)
                    text = "".join("".join(r["text"].split()) for r in rows)
                    if any(bad in text for bad in ("길드", "기드", "골드", "유물")):
                        checked_labels.append((x,y))
                if re.fullmatch(r"\W*보관함\W*", text):
                    checked_labels.append((x,y))
                    wide_rows = self.region(frame, (max(0, x - 64), y - 10, min(960, x + w // 2 + 4), y + 10), 2.)
                    wide_text = "".join("".join(r["text"].split()) for r in wide_rows)
                    if not any(bad in wide_text for bad in ("길드", "기드", "골드", "유물")):
                        yield Target("stash",caption_center(source,(x,y)) if source.shape[0]>=900 else (x,y))

        right_edge = inventory_boundary(source.shape[1],source.shape[0])
        lines = cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((1,5),np.uint8))
        for l,t,w,h,n in cv2.connectedComponentsWithStats(lines)[2][1:]:
            if not (20<=w<=26 and 7<=h<=12 and n>.48*w*h):
                continue
            x,y = int(l+w//2+25),int(t+h//2+32)
            if not (65<=x<right_edge and 60<=y<433):
                continue
            if any(abs(x-u)<15 and abs(y-v)<8 for u,v in checked_labels):
                continue
            if np.any(ink[t:t+h,l-18:l-1],axis=0).sum() >= 4:
                continue
            if source.shape[0]>=900:
                x,y = caption_center(source,(x,y))
            if verified_stash_caption(self,frame,(x,y)):
                yield Target("stash",(x,y))

    def _portal_captions(self, frame):
        group=_portal_group(self.original)
        if group is None:
            return ()
        # Project each map marker into a small search area. Only the visible text is a target.
        groups={}
        for dx,dy in group[1]:
            cx,cy=round(480+4.75*dx),round(144+4.3*dy)
            if not (30<=cx<930 and 20<=cy<454):
                continue
            box=max(0,cx-74),max(0,cy-26),min(960,cx+74),cy+26
            matches=[]
            for row in self.region(frame,box,2.5):
                name="".join(row["text"].split())
                if not re.fullmatch(r"[가-힣]{2,16}",name) or not 6<=row["h"]<=15 or not 12<=row["w"]<=120:
                    continue
                x=box[0]+round(row["x"]+row["w"]/2)
                y=box[1]+round(row["y"]+row["h"]/2)
                if not (65<=x<895 and 35<=y<435 and abs(x-cx)<=39 and abs(y-cy)<=21):
                    continue
                title=frame[y-5:y+6,x-14:x+14].max(axis=2)
                if (title<73).mean()<.5 or (title>120).sum()<30:
                    continue
                b,_,r=frame[y+4:y+128,x-36:x+36].astype(np.int16).transpose(2,0,1)
                if np.count_nonzero((b>175)&(b>r+28))>=75:
                    matches.append((name,x,y))
            if len(matches)==1:
                name,x,y=matches[0]
                points=groups.setdefault(name,[])
                if all((u-x)**2+(v-y)**2>35**2 for u,v in points):
                    points.append((x,y))
        clusters=[pts for pts in groups.values() if len(pts)>=3
                  and cv2.contourArea(cv2.convexHull(np.asarray(pts,np.int32)))>1200]
        return tuple(p for p in clusters[0] if p[1]>=60) if len(clusters)==1 else ()

    def _portal_caption(self, frame, accept, *, dark_plaque=False, scales=(2.,)):
        def caption(x, y):
            left, top = max(0, x - 72), max(0, y - 44)
            box = (left, top, min(960, x + 72), min(frame.shape[0], y + 32))
            for sc in scales:
                match = []
                for row in self.region(frame, box, sc):
                    if not accept(row["text"]):
                        continue
                    px = left + round(row["x"] + row["w"] / 2)
                    py = top + round(row["y"] + row["h"] / 2)
                    if not (abs(px - x) < 32 and -24 <= y - py < 40 and 65 <= px < 895 and 60 <= py < 435):
                        continue
                    if dark_plaque:
                        patch = frame[max(0, py - 5):min(frame.shape[0], py + 6),
                                      max(0, px - 14):min(frame.shape[1], px + 14)]
                        peak = patch.max(axis=2)
                        trough = patch.min(axis=2)
                        if (peak < 73).mean() < .5 or ((peak > 120) & (trough > 70)).sum() < 30:
                            continue
                    match.append((px, py))
                if len(match) == 1:
                    return match[0]
            return None
        return caption

    def _ring_points(self,frame,points):
        if frame is not self.frame or not points:
            return points
        previous=self._previous_rings
        shapes=list(_portal_ellipses(frame)[0])
        def axes(s):
            angle=math.radians(s[4])
            c,d=math.cos(angle),math.sin(angle)
            return np.array(((c*s[2],-d*s[3]),(d*s[2],c*s[3])))*.5
        for shape in _dim_ellipses(frame):
            if not any(s[:2]==shape[:2] and np.linalg.norm(axes(s)-axes(shape),ord=2)<=1. for s in shapes):
                shapes.append(shape)
        anchors=[]
        def covering(point):
            return [s for s in shapes if _inside_portal_ellipse(*point,(s,),pad=0.)]
        def center(p):
            found=covering(p)
            if len(found)!=1 or found[0][:2]!=p:
                return p
            radius=min(found[0][2:4])/8.
            near=[q for q in previous if math.dist(q,p)<=radius]
            if (len(near)==1 and sum(math.dist(near[0],q)<=radius for q in points)==1
                    and covering(near[0])==found):
                p=near[0]
            anchors.append(p)
            return p
        result=tuple(center(p) for p in points)
        self._rings=tuple(anchors)
        return result

    def hub(self, frame, kind):
        targets = []
        waypoint = _waypoint(frame, self.region)
        matcher = (self._portal_caption(frame, lambda text: "".join(text.split()) == "".join(self.return_label.split()))
                   if kind == "hideout" and self.return_label else None)
        ring_pts = tuple(
            point for point in _hub_rings(frame,matcher,kind)
            if not waypoint or np.linalg.norm(np.subtract(point, waypoint)) > 65
        )
        if kind == "hideout":
            ring_pts=tuple(p for p in self._ring_points(frame,ring_pts)
                           if not waypoint or math.dist(p,waypoint)>65)
            self._rings=tuple(p for p in self._rings if p in ring_pts)
            targets.extend(self._landmark_targets(frame, ring_pts=ring_pts))
            if self.device_appearance is not None:
                point = self.device_appearance.locate(frame)
                if point:
                    other_devices = {t.point for t in targets if t.name == "device"}
                    targets = [item for item in targets if item.name != "device"]
                    ellipses, blue, portals = _portal_ellipses(frame)
                    ellipses += _portal_avoid_ellipses(frame, ellipses, blue, portals)
                    safe = _safe_device_point(*point, ellipses, blue, frame=frame, ring_pts=ring_pts)
                    conflicts = [t.point for t in targets]
                    if waypoint:
                        conflicts.append(waypoint)
                    if (safe == point and all(np.linalg.norm(np.subtract(point, p)) <= 12 for p in other_devices)
                            and all(np.linalg.norm(np.subtract(point, p)) > 35 for p in conflicts)):
                        targets.append(Target("device", point))
        if waypoint:
            targets.append(Target("waypoint", waypoint))
        targets.extend(Target("ring", point) for point in ring_pts)
        return Scene(kind, tuple(targets))

    def field(self, frame, atlas, poll_banner, *, combat=None):
        if combat is None:
            cached = getattr(self, "_bars_for_frame", None)
            if cached is not None and cached[0] is self.original and frame is self.frame:
                combat = cached[1]
            else:
                combat = bool(overhead_bars(self.original)) if (frame is self.frame and self.original is not None) else False
        targets = []
        for left,top,w,h in vision_io_core.flat_drop_plates(cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)):
            x,y=left+w//2,top+h//2
            if (not (24 <= x <= 935 and 28 <= y <= 525)
                    or (x < 150 and y >= 455) or (x > 670 and y >= 475) or (x > 820 and y >= 435)):
                continue
            from .economy_evidence import classify_currency_name
            rows=self.region(frame,(left,top,left+w,top+h),3.)
            if not rows:
                continue
            lines=[str(r.get("text") or "").strip() for r in rows if str(r.get("text") or "").strip()]
            if not lines or len(lines) > 3:
                continue
            raw_title=" ".join(lines)
            compact_title="".join(lines)
            title=re.sub(r"^(?:상위|완벽한)\s+","",raw_title)
            no_trade=not re.search(r"팝니다|삽니다|거래|\bwts\b|\bwtb\b",raw_title,re.I)
            curr_match=classify_currency_name(title) not in (None,"scroll") or any(
                classify_currency_name(re.sub(r"^(?:상위|완벽한)\s+","",ln)) not in (None,"scroll") for ln in lines
            )
            if no_trade and (curr_match or re.search(r"경로석|waystone",compact_title,re.I)):
                targets.append(Target("loot",(x,y)))
        area = frame[45:433, 65:880]
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        ink = cv2.inRange(cv2.cvtColor(area, cv2.COLOR_BGR2HSV), (0, 0, 104), (180, 98, 255))
        blobs = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
        stats = cv2.connectedComponentsWithStats(blobs)[2][1:]
        small = [(int(l), int(t), int(w), int(h)) for l, t, w, h, n in stats
                 if 4 <= l and l + w + 4 < area.shape[1] and 4 <= t and t + h + 4 < area.shape[0]
                 and 6 <= w <= 19 and 7 <= h <= 13 and n > .45 * w * h]
        boxes = [(int(l), int(t), int(w), int(h)) for l, t, w, h, n in stats
                 if 4 <= l and l + w + 4 < area.shape[1] and 4 <= t and t + h + 4 < area.shape[0]
                 and 16 <= w <= 56 and 7 <= h <= 13 and n > .45 * w * h]
        for i, (l1, t1, w1, h1) in enumerate(small):
            for l2, t2, w2, h2 in small[i + 1:]:
                left, right = ((l1, t1, w1, h1), (l2, t2, w2, h2)) if l1 <= l2 else ((l2, t2, w2, h2), (l1, t1, w1, h1))
                gap = right[0] - (left[0] + left[2])
                span_w = right[0] + right[2] - left[0]
                if 1 <= gap <= 8 and 16 <= span_w <= 56 and abs((left[1] + left[3] / 2.) - (right[1] + right[3] / 2.)) <= 3.:
                    top = min(left[1], right[1])
                    bottom = max(left[1] + left[3], right[1] + right[3])
                    boxes.append((left[0], top, span_w, bottom - top))
        boxes.sort(key=lambda b: -(b[2] * b[3]))
        cands = []
        for l, t, w, h in boxes:
            patch = gray[t - 3:t + h + 4, l - 4:l + w + 4]
            if (patch < 60).mean() < .54 or (patch > 120).sum() < 16:
                continue
            x, y = l + w // 2 + 65, t + h // 2 + 45
            if (x < 260 and y >= 330) or (x >= 725 and y < 290):
                continue
            if any(abs(x - lx) <= 24 and abs(y - ly) <= 12 for _, _, lx, ly, _ in cands):
                continue
            cands.append(((x - 480) ** 2 + (y - 245) ** 2, -(w * h), x, y, w))
        cands.sort()
        extra_sigs = ()
        for _, _, x, y, w in cands[:3]:
            pad = max(28, w // 2 + 12)
            rows = self.region(frame, (max(0, x - pad), y - 10, min(960, x + pad), y + 10), 4.)
            text = "".join("".join(r["text"].split()) for r in rows)
            if re.fullmatch(r"\W*(?:투기장|아레나)\W*", text):
                targets.append(Target("ladder", (x, y)))
            elif not combat and re.fullmatch(r"\W*(?:레버|스위치|봉인장치|lever|switch)\W*", text, re.I):
                targets.append(Target("ladder", (x, y)))
                if "mechanism_visible" not in extra_sigs:
                    extra_sigs += ("mechanism_visible",)
        button = portal_button(frame)
        if button:
            targets.append(Target("button", button))
        portal = panels.portal_marker(frame, "enter_portal", "")
        if portal:
            targets.append(Target("ring", portal))
        else:
            def accept_field_portal(text):
                if self.return_label and "".join(text.split()) == "".join(self.return_label.split()):
                    return True
                return bool(re.fullmatch(
                    r"\W*(?:[가-힣A-Za-z0-9]{1,12}\s*){0,3}(?:은신[처저]|야영지|카라반|지구라트\s*도시|hideout|encampment|caravan|town)\W*",
                    text.strip(),
                    re.I,
                ))
            scales = (2., 3.) if self.original is not None and frame is self.frame else (2., 3., 2.5)
            matcher = self._portal_caption(frame, accept_field_portal, dark_plaque=True, scales=scales)
            matcher.precheck = _has_portal_plaque
            matcher.limit = 3
            matcher.stop_first = True
            targets.extend(Target("ring", p) for p in rings(frame, matcher))
        signals = ("not_sampled",) if atlas and not poll_banner else ()
        if atlas and poll_banner:
            lines = self.region(frame, (250,40,710,226), 2.)
            if map_complete(row["text"] for row in lines):
                signals = ("complete",)
            else:
                tracker_lines = self.region(frame, (730, 8, 956, 185), 2.)
                if map_complete(row["text"] for row in tracker_lines):
                    signals = ("complete",)
        return Scene("field", tuple(targets), signals=signals + extra_sigs)
