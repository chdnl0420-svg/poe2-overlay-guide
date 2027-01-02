import math
import hashlib
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np


def wall_observation(raw,*,include_fog=False):
    if raw is None or raw.ndim!=3:
        return None
    if raw.shape[:2]!=(1351,2560):
        h,w=raw.shape[:2]
        width=round(1351*w/h)
        if width<1680:
            return None
        middle=cv2.resize(raw,(width,1351))
        raw=np.zeros((1351,2560,3),np.uint8)
        size=min(width//2,1280)
        raw[:,1280-size:1280+size]=middle[:,width//2-size:width//2+size]
    ink,fog=_tab_ink(raw)
    ink=cv2.copyMakeBorder(ink,0,1,0,0,cv2.BORDER_CONSTANT)
    binary=(cv2.resize(ink,(640,338),interpolation=cv2.INTER_AREA)>=25).astype(np.uint8)
    binary[:87,:157]=0
    binary[256:,:97]=0
    binary[272:,448:]=0
    binary[:,549:]=0
    _,labels,stats,_=cv2.connectedComponentsWithStats(binary)
    good=(stats[:,4]>=12)&(stats[:,4]<12000)
    good[0]=False
    walls=good[labels].astype(np.uint8)
    if include_fog:
        marks=cv2.resize(fog,(640,338),interpolation=cv2.INTER_AREA)
        return walls,(marks>=23).astype(np.uint8)
    return walls


def _tab_ink(frame):
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    ink=cv2.inRange(hsv,(110,27,80),(134,105,214))
    ink-=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    fog=cv2.inRange(hsv,(94,80,108),(106,216,245))
    ink|=fog-cv2.morphologyEx(fog,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
    return ink,fog


def map_signature(surface):
    ink,_=_tab_ink(surface)
    reduced=cv2.resize(ink,(640,338),interpolation=cv2.INTER_AREA)
    return (reduced[60:279,160:480]>=25).astype(np.uint8)


def registration(before,after,*,extended=False,partial_reference=False):
    if partial_reference and before.shape != after.shape:
        return None
    h,w=before.shape
    dx,dy=(w-1,h-1) if extended else (w//2,h//2)
    pad=cv2.copyMakeBorder(after,dy,dy,dx,dx,cv2.BORDER_CONSTANT)
    corr=cv2.matchTemplate(pad,before,cv2.TM_CCORR)
    _,peak,_,(x,y)=cv2.minMaxLoc(corr)
    corr[max(0,y-4):y+5,max(0,x-4):x+5]=0
    overlap=before&pad[y:y+h,x:x+w]
    v,u=np.nonzero(overlap)
    reference = before
    if partial_reference:
        sx, sy = x-dx, y-dy
        reference = before[max(0,-sy):min(h,h-sy), max(0,-sx):min(w,w-sx)]
    if (len(u)<210 or len(u)<.40*min(cv2.countNonZero(reference),cv2.countNonZero(after)) or
            peak<1.28*corr.max() or np.ptp(u)<68 or np.ptp(v)<24):
        return None
    return (x-dx)*4,(y-dy)*4


def _boundary_arcs(walls,fog):
    kernel=np.ones((3,3),np.uint8)
    thin=cv2.morphologyEx(fog,cv2.MORPH_CLOSE,kernel)
    plain=walls&~cv2.dilate(fog,kernel)
    h,w=walls.shape
    for contour in cv2.findContours(thin,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
        x,y,bw,bh=cv2.boundingRect(contour)
        if min(x,y,w-x-bw,h-y-bh)<5 or max(bw,bh)<13:
            continue
        points=contour[:,0]
        center=points.mean(axis=0)
        _,_,axes=np.linalg.svd(points-center,full_matrices=False)
        u,v=((points-center)@axes.T).T
        if np.ptp(v)>.5*np.ptp(u) or cv2.contourArea(contour)>5*np.ptp(u):
            continue
        ends=points[[np.argmin(u),np.argmax(u)]]
        if all(cv2.countNonZero(plain[j-5:j+6,i-5:i+6])>=4 for i,j in ends):
            yield center,ends


def frontier_gain(before,fog,after,current,here,there,seen):
    step=np.subtract(there,here)
    if not seen or np.linalg.norm(step)<16:
        return 0.
    moved=list(_boundary_arcs(after,current))
    gain=0.
    for center,ends in _boundary_arcs(before,fog):
        expected=ends+step/4
        matches=[p for p,edge in moved if min(np.linalg.norm(edge-expected),
                 np.linalg.norm(edge[::-1]-expected))<=3. and np.linalg.norm(p-center-step/4)<=2.]
        if len(matches)!=1:
            continue
        origin=(before.shape[1]//2,round(338*.485)-60)
        location=4*(center-origin)-here
        prior=np.linalg.norm(np.asarray(list(seen))+location,axis=1).min()
        distance=max(np.linalg.norm(location+there),4*np.linalg.norm(matches[0]-origin))
        nearest=min(prior,np.linalg.norm(location+here))
        if nearest-distance>=16:
            gain=max(gain,min(1.,(nearest-distance)/np.linalg.norm(step)))
    return float(gain)


def coverage_view(raw):
    if raw is None or raw.ndim!=3 or min(raw.shape[:2])<576:
        return None
    sample=wall_observation(raw,include_fog=True)
    if sample is None:
        return None
    return tuple(mask[60:279,160:480].copy() for mask in sample)


class MapCoverage:
    def __init__(self,folder=None):
        self.folder=folder
        self.maps={}
        self.invalid=set()
        self._last=None
        self._segment=None
        self.partial=False
        self.oscillation=False
        self.displaced=False
        self.bypass=False
        self.frontier=0.
        self.displacement=None

    @staticmethod
    def detour(before,after,approach,delta):
        if math.hypot(approach[0]+delta[0],approach[1]+delta[1])<16:
            return False
        h,w=before.shape
        origin=(w//2,round(338*.485)-60)
        a=(origin[0]+approach[0]//4,origin[1]+approach[1]//4)
        b=(origin[0]-delta[0]//4,origin[1]-delta[1]//4)
        shift=np.array([[1.,0.,-delta[0]/4],[0.,1.,-delta[1]/4]])
        stable=before&cv2.warpAffine(after,shift,(w,h),flags=cv2.INTER_NEAREST)
        direct=np.zeros_like(stable)
        cv2.line(direct,a,b,1)
        travelled=np.zeros_like(stable)
        cv2.line(travelled,a,origin,1,2)
        cv2.line(travelled,origin,b,1,2)
        return not np.any(stable&travelled) and cv2.countNonZero(stable&direct)>=2

    def _path(self,zone):
        return self.folder/"coverage"/(hashlib.sha256(zone.encode()).hexdigest()+".npz")

    def save(self):
        if self.folder is None:
            return
        from .vision_policy_evidence import _atomic_npz
        for zone,(anchors,visited) in self.maps.items():
            masks,origins=zip(*anchors)
            _atomic_npz(self._path(zone),dict(zone=zone,masks=np.packbits(masks,axis=2),
                        origins=np.asarray(origins,np.int32),visited=np.asarray(sorted(visited),np.int32)))

    def _restore(self,zone):
        from .vision_policy_evidence import open_shared
        path=self._path(zone)
        if not path.exists():
            return
        try:
            with open_shared(path) as stream:
                raw=stream.read((4<<20)+1)
            with zipfile.ZipFile(io.BytesIO(raw)) as f:
                if sum(p.file_size for p in f.infolist())>4<<20:
                    raise ValueError
            with np.load(io.BytesIO(raw),allow_pickle=False) as doc:
                masks,origins,visited=doc["masks"],doc["origins"],doc["visited"]
                if (str(doc["zone"])!=zone or masks.dtype!=np.uint8 or not 1<=len(masks)<=4
                        or masks.shape!=(len(masks),219,40) or origins.shape!=(len(masks),2)
                        or visited.ndim!=2 or visited.shape[1]!=2 or not len(visited)
                        or origins.dtype!=np.int32 or visited.dtype!=np.int32):
                    raise ValueError
                points={tuple(map(int,pt)) for pt in visited}
                refs=[(m,tuple(map(int,p))) for m,p in zip(np.unpackbits(masks,axis=2),origins)]
                if not all(p in points for _,p in refs):
                    raise ValueError
                self.maps[zone]=refs,points
        except (OSError,EOFError,ValueError,KeyError,TypeError,zipfile.BadZipFile):
            self.invalid.add(zone)

    def measure(self,zone,before,after):
        last,self._last=self._last,None
        segment,self._segment=self._segment,None
        self.partial=False
        self.displacement=None
        self.oscillation=self.displaced=self.bypass=False
        self.frontier=0.
        fog=current=None
        if isinstance(before,tuple) and isinstance(after,tuple):
            (before,fog),(after,current)=before,after
        elif isinstance(before,tuple) or isinstance(after,tuple):
            return None
        if not zone or before is None or after is None or before.shape!=after.shape:
            return None
        delta=registration(before,after)
        if delta is None or math.hypot(*delta)>min(before.shape):
            return None
        step=delta
        if math.hypot(*delta)<16:
            if delta==(0,0):
                self.displacement=step
                return 0.
            offset=(0,0)
            if (segment is not None and segment[0]==zone and segment[3].shape==before.shape
                    and registration(segment[3],before)==(0,0)):
                _,before,fog,_,offset=segment
                delta=registration(before,after)
                expected=(offset[0]+step[0],offset[1]+step[1])
                if delta is None or math.dist(delta,expected)>6.:
                    return None
            if math.hypot(*delta)<16:
                self.displacement=step
                self.partial=math.hypot(*delta)>math.hypot(*offset)
                self.displaced=self.oscillation=not self.partial
                if delta!=(0,0):
                    self._segment=zone,before,fog,after,delta
                return 0.
        if self.folder is not None and zone not in self.maps and zone not in self.invalid:
            self._restore(zone)
        if zone in self.invalid:
            return None
        if zone not in self.maps:
            self.maps[zone]=([(before,(0,0))],{(0,0)})
        references,seen=self.maps[zone]
        for mask,origin in reversed(references[-4:]):
            if mask.shape!=before.shape:
                continue
            start=(0,0) if mask is before else registration(mask,before)
            if start is None:
                continue
            end=delta if mask is before else registration(mask,after)
            if end is None or math.dist((end[0]-start[0],end[1]-start[1]),delta)>6.:
                continue
            here=(origin[0]+start[0],origin[1]+start[1])
            there=(origin[0]+end[0],origin[1]+end[1])
            seen.add(here)
            distance=min(math.dist(there,p) for p in seen)
            if fog is not None and distance>=16.:
                self.frontier=frontier_gain(before,fog,after,current,here,there,seen)
            seen.add(there)
            self.displaced=True
            self.displacement=step
            reversed_step=bool(last and last[0]==zone and last[1] is before
                               and math.dist(last[2],there)<16 and math.dist(last[3],here)<16)
            self.oscillation=reversed_step and last[4]
            self._last=zone,after,here,there,reversed_step
            if distance<16.:
                if last and last[0]==zone and last[1] is before and math.dist(here,last[3])<8 and not reversed_step:
                    self.bypass=self.detour(before,after,(last[3][0]-last[2][0],last[3][1]-last[2][1]),delta)
                return 0.
            if min(math.dist(there,p) for _,p in references)>=min(before.shape)/2:
                references.append((after,there))
                del references[:-4]
            return min(distance,math.hypot(*delta))/min(before.shape)
        return None


def death_map_walls(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lines = cv2.inRange(hsv, (104, 14, 65), (148, 124, 235))
    lines -= cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    lines[:50] = lines[460:] = 0
    lines[245:, :435] = lines[:, 800:] = 0
    return (cv2.resize(lines, (640, 338), interpolation=cv2.INTER_AREA) > 45).astype(np.uint8)


def remaining_surface(hsv,offset):
    walls=cv2.inRange(hsv,(107,14,70),(149,103,225))
    fog=cv2.inRange(hsv,(94,80,108),(106,216,245))
    return _reachable_surface(walls|fog,offset)


def reach_distance(mask,offset):
    cost=_reachable_surface(mask,offset)
    return cost.distance if cost else None


def _reachable_surface(mask,offset):
    cell=cv2.resize(mask[4:-4,4:-4],(378,324),interpolation=cv2.INTER_AREA)
    walls=cv2.morphologyEx((cell>=32).astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    return _surface(1-walls,(189,162),(189+offset[0]/4,162+offset[1]/4),3)


def _close_unobstructed(mask, origin, visible, max_dist=88.):
    dist = math.hypot(*visible)
    if dist > max_dist:
        return False
    steps = max(4, math.ceil(dist / 2.))
    h, w = mask.shape[:2]
    ox, oy = origin
    px = py = None
    for i in range(steps + 1):
        t = i / steps
        if not .15 <= t <= .80:
            continue
        mx = round(ox + visible[0] / 4. * t)
        my = round(oy + visible[1] / 4. * t)
        if not (0 <= mx < w and 0 <= my < h) or mask[my, mx]:
            return False
        if px is not None and mx != px and my != py and mask[py, mx] and mask[my, px]:
            return False
        px, py = mx, my
    return True


def _clear_line(dist, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    steps = max(abs(dx), abs(dy)) * 2
    if not steps:
        return True
    px, py = x0, y0
    for i in range(1, steps + 1):
        nx = round(x0 + dx * i / steps)
        ny = round(y0 + dy * i / steps)
        if dist[ny, nx] >= 1.e4:
            return False
        if nx != px and ny != py and dist[py, nx] >= 1.e4 and dist[ny, px] >= 1.e4:
            return False
        px, py = nx, ny
    return True


class TravelCost:
    def __init__(self,dist,x,y):
        self.dist=dist
        self.x=x
        self.y=y
        self.distance=float(dist[y,x])

    def gain(self,delta):
        dx,dy=delta
        steps=math.ceil(max(abs(dx),abs(dy))/4)
        if not 0<steps<=32:
            return 0.
        for i in range(1,steps+1):
            x=self.x+round(float(dx)*i/(4*steps))
            y=self.y+round(float(dy)*i/(4*steps))
            if not (0<=x<self.dist.shape[1] and 0<=y<self.dist.shape[0] and self.dist[y,x]<1e4):
                return 0.
        return self.distance-float(self.dist[y,x])

    def waypoint(self, target=None):
        h, w = self.dist.shape
        cx, cy = self.x, self.y
        cur = float(self.dist[cy, cx])
        if cur >= 1.e4:
            return target
        path = [(cx, cy)]
        for _ in range(min(self.dist.size, 512)):
            best = None
            best_d = cur - 1e-3
            for ny in range(max(0, cy - 1), min(h, cy + 2)):
                for nx in range(max(0, cx - 1), min(w, cx + 2)):
                    if nx == cx and ny == cy:
                        continue
                    d = float(self.dist[ny, nx])
                    if d < best_d:
                        best_d = d
                        best = (nx, ny)
            if best is None:
                break
            cx, cy = best
            cur = best_d
            path.append(best)
            if cur <= 4.:
                break
        if len(path) <= 1:
            return target
        los = path[1]
        los_idx = 1
        for i in range(2, len(path)):
            px, py = path[i]
            if not _clear_line(self.dist, self.x, self.y, px, py):
                break
            los = (px, py)
            los_idx = i
        if target is not None and los_idx == len(path) - 1 and math.hypot(*target) < 160.:
            return tuple(map(int, target))
        ox, oy = (los[0] - self.x) * 4., (los[1] - self.y) * 4.
        dist = math.hypot(ox, oy)
        if dist < 1e-3:
            return target
        total_dist = float(self.dist[self.y, self.x])
        desired = min(160., max(dist, total_dist))
        if dist != desired:
            scale = desired / dist
            ox, oy = ox * scale, oy * scale
        return int(round(ox)), int(round(oy))


def _cap_mouths(walls):
    bx, by, bw, bh = cv2.boundingRect(walls)
    if not bw or not bh:
        return walls.copy()
    x0, y0 = max(0, bx - 2), max(0, by - 2)
    x1, y1 = min(walls.shape[1], bx + bw + 2), min(walls.shape[0], by + bh + 2)
    im = np.pad((walls[y0:y1, x0:x1] > 0).astype(np.uint8), 1)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2, p3, p4 = im[:-2, 1:-1], im[:-2, 2:], im[1:-1, 2:]
            p5, p6, p7 = im[2:, 2:], im[2:, 1:-1], im[2:, :-2]
            p8, p9 = im[1:-1, :-2], im[:-2, :-2]
            nbrs = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            trans = (((p2 == 0) & (p3 == 1)).astype(np.uint8) + ((p3 == 0) & (p4 == 1))
                     + ((p4 == 0) & (p5 == 1)) + ((p5 == 0) & (p6 == 1))
                     + ((p6 == 0) & (p7 == 1)) + ((p7 == 0) & (p8 == 1))
                     + ((p8 == 0) & (p9 == 1)) + ((p9 == 0) & (p2 == 1)))
            cond = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0) if step == 0 else (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            drop = (im[1:-1, 1:-1] == 1) & (2 <= nbrs) & (nbrs <= 6) & (trans == 1) & cond
            if np.any(drop):
                im[1:-1, 1:-1][drop] = 0
                changed = True
    nb = (im[:-2, 1:-1] + im[:-2, 2:] + im[1:-1, 2:] + im[2:, 2:]
          + im[2:, 1:-1] + im[2:, :-2] + im[1:-1, :-2] + im[:-2, :-2])
    ys, xs = np.nonzero((im[1:-1, 1:-1] == 1) & (nb == 1))
    ys += 1
    xs += 1
    _, w_lbl, w_stats, _ = cv2.connectedComponentsWithStats(walls, connectivity=8)
    tips = []
    h, w = im.shape
    wh, ww = walls.shape
    for y, x in zip(ys, xs):
        cy, cx = int(y), int(x)
        seen = {(cy, cx)}
        for _ in range(8):
            nxt = next(((cy + dy, cx + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                        if (dy or dx) and 0 <= cy + dy < h and 0 <= cx + dx < w
                        and im[cy + dy, cx + dx] and (cy + dy, cx + dx) not in seen), None)
            if not nxt:
                break
            cy, cx = nxt
            seen.add(nxt)
        vx, vy = float(x - cx), float(y - cy)
        norm = (vx * vx + vy * vy) ** .5
        if norm > 0:
            gx, gy = int(x) - 1 + x0, int(y) - 1 + y0
            if 0 <= gy < wh and 0 <= gx < ww:
                cid = int(w_lbl[gy, gx])
                area = int(w_stats[cid, 4]) if cid > 0 else 0
                tips.append((gx, gy, vx / norm, vy / norm, cid, area))
    capped = walls.copy()
    for gx, gy, tx, ty, _, _ in tips:
        for d in range(3, 13):
            nx = int(round(gx + tx * d))
            ny = int(round(gy + ty * d))
            if 0 <= ny < wh and 0 <= nx < ww and walls[ny, nx]:
                cv2.line(capped, (gx, gy), (nx, ny), 1, 2)
                break
    for i in range(len(tips)):
        x1t, y1t, tx1, ty1, _, _ = tips[i]
        for j in range(i + 1, len(tips)):
            x2t, y2t, tx2, ty2, _, _ = tips[j]
            dx, dy = float(x2t - x1t), float(y2t - y1t)
            dist = (dx * dx + dy * dy) ** .5
            if dist < 4. or dist > 10.:
                continue
            ux, uy = dx / dist, dy / dist
            if (tx1 * ux + ty1 * uy > .45) and (-(tx2 * ux + ty2 * uy) > .45):
                cv2.line(capped, (x1t, y1t), (x2t, y2t), 1, 2)
    _, m_lbl, m_stats, _ = cv2.connectedComponentsWithStats(capped, connectivity=8)
    mtips = [(gx, gy, tx, ty, int(m_lbl[gy, gx]), int(m_stats[m_lbl[gy, gx], 4])) for gx, gy, tx, ty, _, _ in tips]
    same_mouth = set()
    for i in range(len(mtips)):
        x1t, y1t, tx1, ty1, c1, a1 = mtips[i]
        for j in range(i + 1, len(mtips)):
            x2t, y2t, tx2, ty2, c2, _ = mtips[j]
            if c1 != c2 or a1 < 20:
                continue
            dx, dy = float(x2t - x1t), float(y2t - y1t)
            dist = (dx * dx + dy * dy) ** .5
            if not (4. <= dist <= 46.):
                continue
            ux, uy = dx / dist, dy / dist
            if tx1 * tx2 + ty1 * ty2 > .5 and abs(tx1 * ux + ty1 * uy) < .75 and abs(tx2 * ux + ty2 * uy) < .75:
                same_mouth.add(i)
                same_mouth.add(j)
    for i in range(len(mtips)):
        x1t, y1t, tx1, ty1, c1, _ = mtips[i]
        for j in range(i + 1, len(mtips)):
            x2t, y2t, tx2, ty2, c2, _ = mtips[j]
            dx, dy = float(x2t - x1t), float(y2t - y1t)
            dist = (dx * dx + dy * dy) ** .5
            if dist < 4. or dist > 46.:
                continue
            ux, uy = dx / dist, dy / dist
            dot = tx1 * tx2 + ty1 * ty2
            collinear = (tx1 * ux + ty1 * uy > .45) and (-(tx2 * ux + ty2 * uy) > .45)
            parallel = (dot > .2) and (abs(tx1 * ux + ty1 * uy) < .75) and (abs(tx2 * ux + ty2 * uy) < .75)
            if not ((c1 == c2 and dot > .1) or collinear or parallel):
                continue
            if c1 != c2 and (i in same_mouth or j in same_mouth):
                continue
            if dot > 0. and any(
                k != i and k != j
                and mtips[k][5] >= 20
                and (tx1 * mtips[k][2] + ty1 * mtips[k][3]) > .5
                and (tx2 * mtips[k][2] + ty2 * mtips[k][3]) > .5
                and 0.15 * dist <= ((mtips[k][0] - x1t) * ux + (mtips[k][1] - y1t) * uy) <= 0.85 * dist
                and abs((mtips[k][0] - x1t) * uy - (mtips[k][1] - y1t) * ux) <= 12.
                for k in range(len(mtips))
            ):
                continue
            cv2.line(capped, (x1t, y1t), (x2t, y2t), 1, 2)
    return capped


def _sea_opposite_bridges(cap_only, sea):
    h, w = sea.shape
    def within(dy, dx):
        out = np.zeros((h, w), dtype=bool)
        for s in (1, 2, 3):
            sy, sx = dy * s, dx * s
            y0, y1 = max(0, -sy), min(h, h - sy)
            x0, x1 = max(0, -sx), min(w, w - sx)
            out[y0 + sy:y1 + sy, x0 + sx:x1 + sx] |= sea[y0:y1, x0:x1]
        return out
    opp = ((within(1, 0) & within(-1, 0))
           | (within(0, 1) & within(0, -1))
           | (within(1, 1) & within(-1, -1))
           | (within(1, -1) & within(-1, 1)))
    return cap_only & opp


def cost_surface(lines,origin,target):
    walls=cv2.morphologyEx(lines,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    capped=_cap_mouths(walls)
    fl=capped.copy()
    cv2.floodFill(fl,None,(0,0),2)
    bridge=_sea_opposite_bridges((capped==1)&(walls==0),fl==2)
    return _surface(((fl!=2)&(walls==0)&(~bridge)).astype(np.uint8),origin,target,8)


def _surface(reach,origin,target,radius):
    _,labels,stats,_=cv2.connectedComponentsWithStats(reach,connectivity=4)
    x,y=origin
    valid=(stats[:,4]>95)&(stats[:,4]<reach.size*.55)
    valid[0]=False
    near=labels[y-radius:y+radius+1,x-radius:x+radius+1]
    candidates=[labels[y,x]] if valid[labels[y,x]] else np.unique(near[valid[near]])
    if len(candidates)!=1:
        return None
    key=candidates[0]
    igx,igy=int(round(target[0])),int(round(target[1]))
    if 0<=igy<labels.shape[0] and 0<=igx<labels.shape[1]:
        if valid[labels[igy,igx]] and labels[igy,igx]!=key:
            return None
    iy,ix=np.nonzero(near==key)
    j=np.argmin((iy-radius)**2+(ix-radius)**2)
    x+=int(ix[j])-radius
    y+=int(iy[j])-radius
    l,t,w,h,_=stats[key]
    region=labels[t:t+h,l:l+w]==key
    yy,xx=np.nonzero(region)
    gx,gy=target
    d2=16*((xx+l-gx)**2+(yy+t-gy)**2)
    if d2.min()>72**2:return None
    seed=d2<=(np.sqrt(d2.min())+4.5)**2
    dist=np.full(region.shape,1.e4,np.float32)
    dist[yy[seed],xx[seed]]=np.sqrt(d2[seed])
    cross=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    full=np.ones((3,3),np.uint8)
    blocked=~region
    py,px=y-t,x-l
    left,top,width,height=cv2.boundingRect((dist<1.e4).astype(np.uint8))
    for _ in range(min(1024,w+h)):
        x0,y0=max(0,left-1),max(0,top-1)
        area=np.s_[y0:top+height+1,x0:left+width+1]
        window=dist[area]
        val=np.minimum(cv2.erode(window,cross)+4.,cv2.erode(window,full)+5.657)
        val[blocked[area]]=1.e4
        left,top,width,height=cv2.boundingRect(cv2.compare(val,window,cv2.CMP_LT))
        if not width:
            break
        left+=x0
        top+=y0
        np.minimum(val,window,out=window)
    if dist[py,px]<1.e4:
        return TravelCost(dist,int(px),int(py))
    return None


class Survey:
    SWITCH_STREAK = 4
    RETIRE_CLOSE_DIST = 96.
    RETIRE_CLOSE_STREAK = 2
    RETIRE_WORLD_RADIUS = 68.
    RETIRE_STALL_RADIUS = 128.

    def __init__(self, folder):
        self.path=Path(folder)/"survey_v1.npz"
        self.cost=None
        self.zone=""
        self.links=[]
        self.pending=None
        self.pair=()
        self.goals=[]
        self.retired_goals=[]
        self._stalled_world=[]
        self.pair_id=self.goal=None
        self.boss_world = None
        self.boss_death_stamp = 0.
        self._switch_cand=None
        self._goal_progress=None
        self._pending_close=None
        self._retired_local=[]

    def _open(self, zone, shape):
        self.zone=zone
        self.links=[]
        self.pending=None
        self.pair=()
        self.goals=[]
        self.retired_goals=[]
        self._stalled_world=[]
        self.pair_id=self.goal=None
        self.boss_world = None
        self.boss_death_stamp = 0.
        self._switch_cand=None
        self._goal_progress=None
        self._pending_close=None
        self._retired_local=[]
        if not self.path.exists():
            return
        try:
            with np.load(self.path,allow_pickle=False) as saved:
                if str(saved["zone"])!=zone:
                    return
                masks=np.unpackbits(saved["masks"],axis=2)
                points=saved["points"]
                if masks.shape==(2,284,640) and shape==(338,640):
                    masks=np.pad(masks,((0,0),(25,29),(0,0)))
                if (masks.shape!=(2,*shape) or points.shape!=(2,2) or
                        not np.isfinite(points).all() or np.any(np.abs(points)>(1200,652))):
                    return
                self.pair=tuple((a,tuple(map(int,b))) for a,b in zip(masks,points))
                goals=saved.get("goals",np.zeros((1,2)))
                index=int(saved.get("pair_id",0))
                if (goals.ndim==2 and goals.shape[1]==2 and np.isfinite(goals).all()
                        and 0<=index<len(goals)):
                    self.goals=goals.tolist()
                    self.pair_id=index
                    retired = saved.get("retired_goals", np.empty((0, 2)))
                    if retired.ndim == 2 and retired.shape[1] == 2 and np.isfinite(retired).all():
                        self.retired_goals = retired.tolist()
                    boss = saved.get("boss_world", np.empty(0))
                    stamp = np.asarray(saved.get("boss_death_stamp", 0.))
                    if stamp.shape == () and np.isfinite(stamp) and stamp >= 0:
                        self.boss_death_stamp = float(stamp)
                        if self.boss_death_stamp and boss.shape == (2,) and np.isfinite(boss).all():
                            self.boss_world = tuple(map(float, boss))
                    if "links" in saved:
                        offsets=saved["offsets"]
                        refs=np.unpackbits(saved["links"],axis=2)
                        if (len(refs)<=8 and refs.shape==(len(refs),*shape)
                                and offsets.shape==(len(refs),2) and np.isfinite(offsets).all()
                                and np.all(np.abs(offsets)<=4096)):
                            self.links=[(a,tuple(map(int,b))) for a,b in zip(refs,offsets)]
        except (OSError,ValueError,KeyError,IndexError):
            self.pair=()

    def _save(self):
        self.path.parent.mkdir(exist_ok=True,parents=True)
        temp=self.path.with_suffix(".tmp")
        masks,points=zip(*self.pair)
        extra={}
        if self.links:
            refs,offsets=zip(*self.links)
            extra=dict(links=np.packbits(refs,axis=2),offsets=offsets)
        retired = np.asarray(self.retired_goals, np.float32) if self.retired_goals else np.zeros((0, 2), np.float32)
        with temp.open("wb") as out:
            np.savez_compressed(out,zone=self.zone,masks=np.packbits(masks,axis=2),points=points,
                                goals=self.goals,retired_goals=retired,pair_id=self.pair_id,
                                boss_world=self.boss_world or (),boss_death_stamp=self.boss_death_stamp,**extra)
        temp.replace(self.path)

    def _is_retired_world(self, world_pt):
        return (
            any(math.dist(world_pt, rg) <= self.RETIRE_WORLD_RADIUS for rg in self.retired_goals)
            or any(math.dist(world_pt, sg) <= self.RETIRE_STALL_RADIUS for sg in self._stalled_world)
        )

    def _retire_current(self):
        if self.pair_id is None or not 0 <= self.pair_id < len(self.goals):
            return
        g = self.goals[self.pair_id]
        if not any(math.dist(g, rg) <= 48. for rg in self.retired_goals):
            self.retired_goals.append([float(g[0]), float(g[1])])
            self._save()
        self._goal_progress = None
        self._switch_cand = None

    def retire_stalled_frontier(self, mask, offset=None, candidates=()):
        _ = candidates
        if self.pair and self.pair_id is not None and 0 <= self.pair_id < len(self.goals):
            g = self.goals[self.pair_id]
            if not any(math.dist(g, sg) <= 48. for sg in self._stalled_world):
                self._stalled_world.append([float(g[0]), float(g[1])])
            self._retire_current()
            if mask is not None and offset is not None:
                located_now = self._locate(mask)
                if located_now is not None:
                    wp = np.add(g, np.subtract(offset, located_now))
                    if not any(math.dist(wp, sg) <= 48. for sg in self._stalled_world):
                        self._stalled_world.append([float(wp[0]), float(wp[1])])
                    if not any(math.dist(wp, rg) <= 48. for rg in self.retired_goals):
                        self.retired_goals.append([float(wp[0]), float(wp[1])])
                        self._save()
                self._retired_local = [(mask, offset, self.RETIRE_STALL_RADIUS), *self._retired_local[:7]]
        elif mask is not None and offset is not None:
            self._retired_local = [(mask, offset, self.RETIRE_STALL_RADIUS), *self._retired_local[:7]]
        self.goal = self.cost = self.pending = None
        self._switch_cand = self._goal_progress = self._pending_close = None

    def remember_boss_death(self, zone, frame, stamp):
        if (zone != self.zone or self.pair_id is None or frame.shape != (576, 960, 3)
                or stamp <= self.boss_death_stamp):
            return False
        template = death_map_walls(frame)
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        matches = []
        for reference, point in (*self.links, *self.pair):
            shift = registration(template, cv2.dilate(reference, cross), extended=True, partial_reference=True)
            if shift is None:
                continue
            position = np.subtract(self.goals[self.pair_id], point) + shift
            for other, origin in matches:
                if math.dist(point, origin) >= 18 and math.dist(position, other) <= 16:
                    self.boss_world = tuple(map(float, (position + other) / 2.))
                    self.boss_death_stamp = stamp
                    self._save()
                    return True
            matches.append((position, point))
        return False

    def boss_offset(self, zone, mask):
        if zone != self.zone or self.boss_world is None or self.pair_id is None or mask is None:
            return None
        current = self._locate(mask)
        if current is not None:
            offset = np.subtract(self.boss_world, self.goals[self.pair_id]) + current
            return tuple(map(int, np.rint(offset)))

    def finish_boss_return(self):
        if self.boss_world is not None:
            self.boss_world = None
            self.cost = None
            self._save()

    def _remember(self,mask,point):
        if any(math.dist(point,old)<64 for _,old in self.links):
            return False
        self.links=[(mask,tuple(map(int,point))),*self.links[:7]]
        return True

    def _locate(self,mask):
        found=[]
        for anchor,pt in (*self.links,*self.pair):
            shift=registration(anchor,mask,extended=True)
            if shift is None:
                continue
            pos=np.add(pt,shift)
            for previous,old in found:
                if math.dist(old,pt)>=18 and math.dist(previous,pos)<=16:
                    return tuple(map(int,np.rint((pos+previous)/2)))
            found.append((pos,pt))
        return None

    def remember(self,zone,mask):
        if not self.pair or zone!=self.zone or mask is None or mask.shape!=self.pair[0][0].shape:
            return False
        point=self._locate(mask)
        if point is None:
            return False
        if self._remember(mask,point):
            self._save()
        return True

    def _identify(self,mask,visible):
        if self.pair_id is None:
            self.goals=[[0,0]]
            return 0
        if self.pending is self.pair[-1]:
            return self.pair_id
        anchor,old=self.pair[-1]
        delta=registration(anchor,mask,extended=True)
        if delta is None:
            return None
        point=np.add(self.goals[self.pair_id],np.subtract(visible,np.add(old,delta)))
        distances=[math.dist(point,g) for g in self.goals]
        if min(distances)<48:
            return distances.index(min(distances))
        self.goals.append(point.tolist())
        return len(self.goals)-1

    def observe(self,zone,mask,visible,candidates=()):
        self.cost=None
        self.goal=None
        if not zone or mask is None:
            return visible
        if zone!=self.zone:
            self._open(zone,mask.shape)
        origin=(320,164 if mask.shape[0]==338 else 139)
        retry = self.boss_offset(zone, mask)
        if retry is not None:
            if abs(retry[0]) < 1200 and abs(retry[1]) < 625:
                self.cost = cost_surface(mask, origin, (origin[0]+retry[0]/4, origin[1]+retry[1]/4))
            if math.hypot(*retry) > 24. or self.cost is None or self.cost.distance > 24.:
                self.goal = "boss_retry"
                return retry
            self.finish_boss_return()
        retired_active = False
        if self._retired_local:
            kept = []
            local_blocked = []
            located_promote = (
                self._locate(mask)
                if (self.pair and self.pair_id is not None and 0 <= self.pair_id < len(self.goals))
                else None
            )
            for item in self._retired_local:
                rm, rp = item[0], item[1]
                rad = float(item[2]) if len(item) >= 3 else self.RETIRE_WORLD_RADIUS
                lsh = (0, 0) if (rm is mask or np.array_equal(rm, mask)) else registration(rm, mask)
                if lsh is not None:
                    pt = tuple(map(int, np.rint(np.add(rp, lsh))))
                    local_blocked.append((pt, rad))
                    if located_promote is not None:
                        wp = np.add(self.goals[self.pair_id], np.subtract(pt, located_promote))
                        if rad > self.RETIRE_WORLD_RADIUS and not any(math.dist(wp, sg) <= 48. for sg in self._stalled_world):
                            self._stalled_world.append([float(wp[0]), float(wp[1])])
                        if not any(math.dist(wp, rg) <= 48. for rg in self.retired_goals):
                            self.retired_goals.append([float(wp[0]), float(wp[1])])
                            self._save()
                    else:
                        kept.append((mask, pt, rad))
            self._retired_local = kept
            if local_blocked:
                if candidates:
                    candidates = tuple(
                        c for c in candidates
                        if all(math.dist(c, b) > r for b, r in local_blocked)
                    )
                if visible is not None and any(math.dist(visible, b) <= r for b, r in local_blocked):
                    visible = min(candidates, key=lambda pt: math.hypot(*pt)) if candidates else None
        if (self.retired_goals or self._stalled_world) and self.pair and self.pair_id is not None and 0 <= self.pair_id < len(self.goals):
            retired_active = self._is_retired_world(self.goals[self.pair_id])
            located_ref = self._locate(mask)
            if located_ref is None and self.pending is self.pair[-1]:
                sh_est = registration(self.pending[0], mask)
                if sh_est is not None:
                    located_ref = tuple(map(int, np.rint(np.add(self.pending[1], sh_est))))
            if located_ref is not None:
                base_world = self.goals[self.pair_id]
                if candidates:
                    candidates = tuple(
                        c for c in candidates
                        if not self._is_retired_world(np.add(base_world, np.subtract(c, located_ref)))
                    )
                if visible is not None and self._is_retired_world(np.add(base_world, np.subtract(visible, located_ref))):
                    visible = min(candidates, key=lambda pt: math.hypot(*pt)) if candidates else None
                    if retired_active:
                        self._switch_cand = None
            if visible is None and retired_active and candidates:
                visible = min(candidates, key=lambda pt: math.hypot(*pt))
                self._switch_cand = None
        shift=None
        matched_pending=False
        if self.pending is not None and (visible is None and candidates or
                                         visible is not None and math.dist(self.pending[1],visible)>=24):
            shift=registration(self.pending[0],mask)
            if shift and candidates:
                expected=np.add(self.pending[1],shift)
                nearest=min(candidates,key=lambda pt:math.dist(expected,pt))
                if math.dist(nearest,expected)<=12:
                    visible=nearest
                    matched_pending=True
        restored_anchor=False
        if (visible is not None and candidates and self.pair and self.pending is self.pair[-1]
                and not matched_pending and math.dist(self.pending[1],visible)>=24):
            anchor_expected=self._locate(mask)
            if anchor_expected is None:
                anchor_mask,anchor_pt=self.pair[-1]
                anchor_shift=registration(anchor_mask,mask,extended=True)
                if anchor_shift is not None:
                    anchor_expected=tuple(map(int,np.rint(np.add(anchor_pt,anchor_shift))))
            if anchor_expected is not None:
                nearest_anchor=min(candidates,key=lambda pt:math.dist(anchor_expected,pt))
                if math.dist(nearest_anchor,anchor_expected)<=28.0:
                    visible=nearest_anchor
                    self._switch_cand=None
                    restored_anchor=True
        if visible is not None:
            if self.pending is None:
                self._switch_cand=None
                self.pending=mask,visible
            elif math.dist(self.pending[1],visible)>=24:
                current=mask,visible
                continuous=bool(
                    shift and math.hypot(*shift)>=20
                    and math.dist(np.add(self.pending[1],shift),visible)<=12
                )
                if continuous:
                    self._switch_cand=None
                    index=self._identify(mask,visible)
                    if index is not None:
                        if self.pair and self.pair_id is not None:
                            self._remember(*self.pair[-1])
                            delta=np.subtract(self.goals[index],self.goals[self.pair_id])
                            self.links=[(ref,tuple(np.add(pt,delta))) for ref,pt in self.links
                                        if max(abs(np.add(pt,delta)))<=4096]
                        self.pair_id=index
                        self.pair=self.pending,current
                        self._save()
                    self.pending=current
                elif matched_pending or restored_anchor:
                    self._switch_cand=None
                elif (self.pair and self.pending is self.pair[-1]
                        and candidates and not retired_active):
                    if self._switch_cand is not None and math.dist(self._switch_cand[0],visible)<=64.0:
                        streak=self._switch_cand[1]+1
                    else:
                        streak=1
                    self._switch_cand=(visible,streak)
                    if streak<self.SWITCH_STREAK:
                        located=self._locate(mask)
                        if located is not None:
                            self.goal=self.pair_id
                            self.cost=cost_surface(mask,origin,(origin[0]+located[0]/4,origin[1]+located[1]/4))
                            return located
                    self._switch_cand=None
                    self.pending=current
                else:
                    self._switch_cand=None
                    self.pending=current
            else:
                self._switch_cand=None
            if self.pair and self.pending is self.pair[-1] and self.pair_id is not None:
                self.goal=self.pair_id
            self.cost=cost_surface(mask,origin,(origin[0]+visible[0]/4,origin[1]+visible[1]/4))
            cur_dist = self.cost.distance if self.cost is not None else None
            reached = (
                (cur_dist is not None and cur_dist <= self.RETIRE_CLOSE_DIST)
                or (self.cost is None and _close_unobstructed(mask, origin, visible))
            )
            if self.goal is not None and self.pair_id is not None and 0 <= self.pair_id < len(self.goals):
                self._pending_close = None
                if self._goal_progress is None or self._goal_progress[0] != self.pair_id:
                    close_steps = 1 if reached else 0
                else:
                    close_steps = (self._goal_progress[1] + 1) if reached else 0
                self._goal_progress = (self.pair_id, close_steps)
                if close_steps >= self.RETIRE_CLOSE_STREAK:
                    surviving = tuple(c for c in candidates if math.dist(c, visible) > self.RETIRE_WORLD_RADIUS)
                    if surviving:
                        self._retire_current()
                        alt = min(surviving, key=lambda pt: math.hypot(*pt))
                        self.pending = (mask, alt)
                        self.goal = None
                        self.cost = cost_surface(mask, origin, (origin[0] + alt[0] / 4, origin[1] + alt[1] / 4))
                        return alt
            elif reached:
                if self._pending_close is not None and (matched_pending or math.dist(self._pending_close[0], visible) <= 56.):
                    close_steps = self._pending_close[1] + 1
                else:
                    close_steps = 1
                self._pending_close = (visible, close_steps)
                if close_steps >= self.RETIRE_CLOSE_STREAK:
                    surviving = tuple(c for c in candidates if math.dist(c, visible) > self.RETIRE_WORLD_RADIUS)
                    if surviving:
                        located_now = (
                            self._locate(mask)
                            if (self.pair and self.pair_id is not None and 0 <= self.pair_id < len(self.goals))
                            else None
                        )
                        if located_now is not None:
                            wp = np.add(self.goals[self.pair_id], np.subtract(visible, located_now))
                            if not any(math.dist(wp, rg) <= 48. for rg in self.retired_goals):
                                self.retired_goals.append([float(wp[0]), float(wp[1])])
                                self._save()
                        else:
                            self._retired_local = [(mask, visible), *self._retired_local[:3]]
                        self._pending_close = None
                        alt = min(surviving, key=lambda pt: math.hypot(*pt))
                        self.pending = (mask, alt)
                        self.cost = cost_surface(mask, origin, (origin[0] + alt[0] / 4, origin[1] + alt[1] / 4))
                        return alt
            else:
                self._pending_close = None
            return visible
        self._switch_cand=None
        if not self.pair or retired_active:
            return None
        location=self._locate(mask)
        if location is None:
            return None
        x,y=location
        if abs(x)<730 and abs(y)<625:
            return None
        self.goal=self.pair_id
        h,w=mask.shape
        if self._remember(mask,location):
            self._save()
        refs=(*self.pair,*self.links)
        shifts=[np.rint(np.subtract(location,pt)/4).astype(int) for _,pt in refs]
        l,t=-np.minimum(np.min(shifts,axis=0),0)+1
        right,bottom=np.maximum(np.max(shifts,axis=0),0)+1
        canvas=np.zeros((h+t+bottom,w+l+right),np.uint8)
        canvas[t:t+h,l:l+w]=mask
        uncovered=np.ones_like(canvas)
        uncovered[t:t+h,l:l+w]=0
        for index,((ref,_),(ix,iy)) in enumerate(zip(refs,shifts)):
            region=np.s_[t+iy:t+iy+h,l+ix:l+ix+w]
            canvas[region]|=ref if index<2 else ref&uncovered[region]
            uncovered[region]=0
        origin=(l+origin[0],t+origin[1])
        self.cost=cost_surface(canvas,origin,(origin[0]+x/4,origin[1]+y/4))
        return x,y
