import math
from pathlib import Path

import cv2
import numpy as np


def wall_observation(raw):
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
    hsv=cv2.cvtColor(raw,cv2.COLOR_BGR2HSV)
    ink=cv2.inRange(hsv,(110,27,80),(134,105,214))
    ink-=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    fog=cv2.inRange(hsv,(94,80,108),(106,216,245))
    ink|=fog-cv2.morphologyEx(fog,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
    ink=cv2.copyMakeBorder(ink,0,1,0,0,cv2.BORDER_CONSTANT)
    binary=(cv2.resize(ink,(640,338),interpolation=cv2.INTER_AREA)>=25).astype(np.uint8)
    binary[:87,:157]=0
    binary[256:,:97]=0
    binary[272:,448:]=0
    binary[:,549:]=0
    _,labels,stats,_=cv2.connectedComponentsWithStats(binary)
    good=(stats[:,4]>=12)&(stats[:,4]<12000)
    good[0]=False
    return good[labels].astype(np.uint8)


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
        if dist >= 160.:
            scale = 160. / dist
            ox, oy = ox * scale, oy * scale
        return int(round(ox)), int(round(oy))


def cost_surface(lines,origin,target):
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))
    expanded=cv2.dilate(lines,kernel)
    cv2.floodFill(expanded,None,(0,0),2)
    hull=cv2.erode((expanded!=2).astype(np.uint8),kernel)
    return _surface(hull&(1-lines),origin,target,8)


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

    def __init__(self, folder):
        self.path=Path(folder)/"survey_v1.npz"
        self.cost=None
        self.zone=""
        self.links=[]
        self.pending=None
        self.pair=()
        self.goals=[]
        self.pair_id=self.goal=None
        self.boss_world = None
        self.boss_death_stamp = 0.
        self._switch_cand=None

    def _open(self, zone, shape):
        self.zone=zone
        self.links=[]
        self.pending=None
        self.pair=()
        self.goals=[]
        self.pair_id=self.goal=None
        self.boss_world = None
        self.boss_death_stamp = 0.
        self._switch_cand=None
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
        with temp.open("wb") as out:
            np.savez_compressed(out,zone=self.zone,masks=np.packbits(masks,axis=2),points=points,
                                goals=self.goals,pair_id=self.pair_id,boss_world=self.boss_world or (),
                                boss_death_stamp=self.boss_death_stamp,**extra)
        temp.replace(self.path)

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
                        and candidates):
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
            return visible
        self._switch_cand=None
        if not self.pair:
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
