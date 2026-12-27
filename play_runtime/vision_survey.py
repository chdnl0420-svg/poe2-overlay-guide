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


def registration(before,after):
    h,w=before.shape
    dx,dy=w//2,h//2
    pad=cv2.copyMakeBorder(after,dy,dy,dx,dx,cv2.BORDER_CONSTANT)
    corr=cv2.matchTemplate(pad,before,cv2.TM_CCORR)
    _,peak,_,(x,y)=cv2.minMaxLoc(corr)
    corr[max(0,y-4):y+5,max(0,x-4):x+5]=0
    overlap=before&pad[y:y+h,x:x+w]
    v,u=np.nonzero(overlap)
    if (len(u)<210 or len(u)<.40*min(cv2.countNonZero(before),cv2.countNonZero(after)) or
            peak<1.28*corr.max() or np.ptp(u)<68 or np.ptp(v)<24):
        return None
    return (x-dx)*4,(y-dy)*4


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
    for _ in range(min(1024,w+h)):
        val=np.minimum(cv2.erode(dist,cross)+4.,cv2.erode(dist,full)+5.657)
        val[blocked]=1.e4
        if np.min(val-dist)>=0:
            break
        np.minimum(val,dist,out=dist)
    if dist[py,px]<1.e4:
        return TravelCost(dist,int(px),int(py))
    return None


class Survey:
    def __init__(self, folder):
        self.path=Path(folder)/"survey_v1.npz"
        self.cost=None
        self.zone=""
        self.pending=None
        self.pair=()
        self.goals=[]
        self.pair_id=self.goal=None

    def _open(self, zone, shape):
        self.zone=zone
        self.pending=None
        self.pair=()
        self.goals=[]
        self.pair_id=self.goal=None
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
        except (OSError,ValueError,KeyError,IndexError):
            self.pair=()

    def _save(self):
        self.path.parent.mkdir(exist_ok=True,parents=True)
        temp=self.path.with_suffix(".tmp")
        masks,points=zip(*self.pair)
        with temp.open("wb") as out:
            np.savez_compressed(out,zone=self.zone,masks=np.packbits(masks,axis=2),points=points,
                                goals=self.goals,pair_id=self.pair_id)
        temp.replace(self.path)

    def _identify(self,mask,visible):
        if self.pair_id is None:
            self.goals=[[0,0]]
            return 0
        if self.pending is self.pair[-1]:
            return self.pair_id
        anchor,old=self.pair[-1]
        delta=registration(anchor,mask)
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
        shift=None
        if self.pending is not None and (visible is None and candidates or
                                         visible is not None and math.dist(self.pending[1],visible)>=24):
            shift=registration(self.pending[0],mask)
            if shift and candidates:
                expected=np.add(self.pending[1],shift)
                nearest=min(candidates,key=lambda pt:math.dist(expected,pt))
                if math.dist(nearest,expected)<=12:
                    visible=nearest
        if visible is not None:
            if self.pending is None:
                self.pending=mask,visible
            elif math.dist(self.pending[1],visible)>=24:
                current=mask,visible
                if (shift and math.hypot(*shift)>=20 and
                        math.dist(np.add(self.pending[1],shift),visible)<=12):
                    index=self._identify(mask,visible)
                    if index is not None:
                        self.pair_id=index
                        self.pair=self.pending,current
                        self._save()
                self.pending=current
            if self.pair and self.pending is self.pair[-1]:
                self.goal=self.pair_id
            self.cost=cost_surface(mask,origin,(origin[0]+visible[0]/4,origin[1]+visible[1]/4))
            return visible
        if not self.pair:
            return None
        projections=[]
        for anchor,point in self.pair:
            shift=registration(anchor,mask)
            if shift is None:
                return None
            projections.append(np.add(point,shift))
        if math.dist(*projections)>16:
            return None
        x,y=map(int,np.rint(np.mean(projections,axis=0)))
        if abs(x)<730 and abs(y)<625:
            return None
        self.goal=self.pair_id
        h,w=mask.shape
        canvas=np.zeros((h*2,w*2),np.uint8)
        l,t=w//2,h//2
        canvas[t:t+h,l:l+w]=mask
        for (ref,point),projection in zip(self.pair,projections):
            ix,iy=(projection-point)//4
            canvas[t+iy:t+iy+h,l+ix:l+ix+w]|=ref
        origin=(l+origin[0],t+origin[1])
        self.cost=cost_surface(canvas,origin,(origin[0]+x/4,origin[1]+y/4))
        return x,y
