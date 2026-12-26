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
    hsv=cv2.cvtColor(raw[100:1236],cv2.COLOR_BGR2HSV)
    ink=cv2.inRange(hsv,(110,27,80),(134,105,214))
    ink-=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    binary=(cv2.resize(ink,(640,284),interpolation=cv2.INTER_AREA)>=25).astype(np.uint8)
    binary[:62,:157]=0
    binary[181:,:200]=0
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


def remaining_distance(hsv,offset):
    walls=cv2.inRange(hsv,(107,14,70),(149,103,225))
    fog=cv2.inRange(hsv,(94,80,108),(106,216,245))
    return reach_distance(walls|fog,offset)


def reach_distance(mask,offset):
    cell=cv2.resize(mask[4:-4,4:-4],(378,324),interpolation=cv2.INTER_AREA)
    walls=cv2.morphologyEx((cell>=32).astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,labels,stats,_=cv2.connectedComponentsWithStats(1-walls,connectivity=4)
    x,y=189,162
    key=labels[y,x]
    sizes=stats[:,4]
    def valid(group):
        return group>0 and 95<sizes[group]<cell.size*.55
    if not valid(key):
        point=labels[y-3:y+4,x-3:x+4]
        others=[i for i in np.unique(point) if valid(i)]
        if len(others)!=1:return None
        key=others[0]
        py,px=np.nonzero(point==key)
        best=np.argmin((py-3)**2+(px-3)**2)
        y+=int(py[best])-3;x+=int(px[best])-3
    l,t,w,h,_=stats[key]
    region=labels[t:t+h,l:l+w]==key
    xx,yy=np.nonzero(region)[::-1]
    gx,gy=offset
    d2=(gx-4*(xx+l-189))**2+(gy-4*(yy+t-162))**2
    if d2.min()>72**2:return None
    seed=d2<=(np.sqrt(d2.min())+4.5)**2
    dist=np.full(region.shape,1.e4,np.float32)
    dist[yy[seed],xx[seed]]=np.sqrt(d2[seed])
    cross=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    full=np.ones((3,3),np.uint8)
    blocked=~region
    py,px=y-t,x-l
    for _ in range(330):
        val=np.minimum(cv2.erode(dist,cross)+4.,cv2.erode(dist,full)+5.657)
        val[blocked]=1.e4
        prev=dist[py,px]
        np.minimum(val,dist,out=dist)
        if prev<1.e4 and dist[py,px]==prev:
            return float(prev)
    return None


class Survey:
    def __init__(self, folder):
        self.path=Path(folder)/"survey_v1.npz"
        self.zone=""
        self.pending=None
        self.pair=()

    def _open(self, zone):
        self.zone=zone
        self.pending=None
        self.pair=()
        if not self.path.exists():
            return
        try:
            with np.load(self.path,allow_pickle=False) as saved:
                if str(saved["zone"])!=zone:
                    return
                masks=np.unpackbits(saved["masks"],axis=2)
                points=saved["points"]
                if (masks.shape!=(2,284,640) or points.shape!=(2,2) or
                        not np.isfinite(points).all() or np.any(np.abs(points)>760)):
                    return
                self.pair=tuple((a,tuple(map(int,b))) for a,b in zip(masks,points))
        except (OSError,ValueError,KeyError,IndexError):
            self.pair=()

    def _save(self):
        self.path.parent.mkdir(exist_ok=True,parents=True)
        temp=self.path.with_suffix(".tmp")
        masks,points=zip(*self.pair)
        with temp.open("wb") as out:
            np.savez_compressed(out,zone=self.zone,masks=np.packbits(masks,axis=2),points=points)
        temp.replace(self.path)

    def observe(self,zone,mask,visible,candidates=()):
        if not zone or mask is None:
            return visible
        if zone!=self.zone:
            self._open(zone)
        if visible is not None:
            if self.pending is None:
                self.pending=mask,visible
            elif math.dist(self.pending[1],visible)>=24:
                shift=registration(self.pending[0],mask)
                if shift and candidates:
                    expected=np.add(self.pending[1],shift)
                    nearest=min(candidates,key=lambda pt:math.dist(expected,pt))
                    if math.dist(nearest,expected)<=12:
                        visible=nearest
                if (shift and math.hypot(*shift)>=20 and
                        math.dist(np.add(self.pending[1],shift),visible)<=12):
                    self.pair=self.pending,(mask,visible)
                    self._save()
                self.pending=mask,visible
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
        return x,y
