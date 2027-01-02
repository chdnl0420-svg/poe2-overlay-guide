from collections import deque
from dataclasses import dataclass
import hashlib
import io
import math
from pathlib import Path

import cv2
import numpy as np

from .vision_survey import registration


@dataclass(frozen=True)
class TravelValues:
    indices: tuple
    values: np.ndarray
    displacements: np.ndarray
    samples: int
    origin: tuple = ()

    def condition(self,scores,scale):
        idx=list(self.indices)
        old=scores[idx]
        def partition(a):
            peak=a.max()
            return peak+np.log(np.exp(a-peak).sum())
        logits=old+self.values*scale
        scores[idx]=logits-partition(logits)+partition(old)


def _registration(views,current):
    origins=[]
    stable=np.zeros_like(current)
    for mask,origin in views:
        if mask.shape!=current.shape:
            continue
        offset=registration(mask,current)
        if offset is None:
            continue
        h,w=mask.shape
        shift=np.float32([[1,0,offset[0]/4],[0,1,offset[1]/4]])
        aligned=cv2.warpAffine(mask,shift,(w,h),flags=cv2.INTER_NEAREST)
        stable|=current&cv2.dilate(aligned,np.ones((3,3),np.uint8))
        point=np.add(origin,offset)
        if any(np.linalg.norm(point-p)>6 for p in origins):
            return None
        origins.append(point)
    return (origins[0],stable) if origins else None


def _motion(keys,duration,names):
    return np.array([k in keys for k in names],np.float64)*duration/math.sqrt(len(keys))


@dataclass(frozen=True)
class Transition:
    keys: tuple
    duration: float
    displacement: tuple
    outcome: str
    reward: float
    origin: tuple | None
    receipt: tuple | None


class TravelCritic:
    def __init__(self):
        self.zone=""
        self.transitions=deque(maxlen=512)
        self.calibration=None

    @property
    def samples(self):
        return len(self.transitions)+(int(self.calibration['count']) if self.calibration else 0)

    @classmethod
    def calibrated(cls):
        model=cls()
        try:
            raw=Path(__file__).with_name("field_dynamics.npz").read_bytes()
        except OSError:
            return model
        if hashlib.sha256(raw).hexdigest()=="9489d250516b5dcbfafb5c61206f2536aee9b96d288271945a1a509a5e045731":
            with np.load(io.BytesIO(raw),allow_pickle=False) as data:
                model.calibration=dict(data)
        return model

    def begin(self,zone):
        self.transitions.clear()
        self.zone=zone

    def retract(self,receipt):
        if receipt is not None:
            self.transitions=deque((e for e in self.transitions if e.receipt!=receipt),maxlen=512)

    def record(self,zone,action,displacement,outcome,reward,*,origin=None,receipt=None):
        if not zone or action.point or not action.keys or not all(k.startswith("move_") for k in action.keys):
            return
        if self.zone!=zone:
            self.begin(zone)
        if (displacement is not None and len(displacement)==2 and np.isfinite(displacement).all()
                and np.linalg.norm(displacement)<=219):
            placed=(outcome!="detour" and isinstance(origin,(tuple,list)) and len(origin)==2
                    and all(type(v) is int and abs(v)<2**31 for v in origin))
            self.retract(receipt)
            self.transitions.append(Transition(action.keys,action.duration,tuple(displacement),outcome,
                                               reward,tuple(origin) if placed else None,receipt))

    def evaluate(self,survey,zone,view,options):
        if self.zone!=zone or not zone or not self.samples or view is None or zone not in survey.maps:
            return None
        indices=tuple(i for i,a in enumerate(options) if a.kind=="play" and not a.point and a.keys
                      and all(k.startswith("move_") for k in a.keys))
        if len(indices)<2:
            return None
        names=sorted({k for i in indices for k in options[i].keys})
        if self.calibration:
            if not set(names).issubset(self.calibration["keys"]):
                return None
            names=self.calibration["keys"]
        samples=[(_motion(e.keys,e.duration,names),e.displacement) for e in self.transitions
                 if set(e.keys).issubset(names)]
        x=np.asarray([r[0] for r in samples]).reshape(-1,len(names))
        y=np.asarray([r[1] for r in samples]).reshape(-1,2)
        xx,xy=x.T@x,x.T@y
        if self.calibration:
            xx+=self.calibration["xx"]
            xy+=self.calibration["xy"]
        fit,_,rank,_=np.linalg.lstsq(xx,xy,rcond=None)
        if rank!=len(names) or not np.isfinite(fit).all():
            return None
        rates=[e.reward/e.duration for e in self.transitions
               if e.outcome in ("revisit","oscillation","stationary") and e.duration>0]
        gains=[e.reward for e in self.transitions if e.outcome in ("new_position","frontier_progress")]
        costs=np.array([sum(rates),len(rates)],float)
        benefits=np.array([sum(gains),len(gains)],float)
        if self.calibration:
            costs+=self.calibration["costs"]
            benefits+=self.calibration["gains"]
        if not costs[1] or not benefits[1]:
            return None
        views,visited=survey.maps[zone]
        walls,fog=view
        aligned=_registration(views,walls)
        if aligned is None:
            return None
        origin,stable=aligned
        controls=np.stack([_motion(options[i].keys,options[i].duration,names) for i in indices])
        delta=controls@fit
        cost=costs[0]/costs[1]*np.array([options[i].duration for i in indices])
        codes={(frozenset(options[i].keys),options[i].duration):j for j,i in enumerate(indices)}
        if len(codes)!=len(indices):
            return None
        local=[(codes[frozenset(e.keys),e.duration],e.origin,e.displacement) for e in self.transitions
               if e.origin is not None and (frozenset(e.keys),e.duration) in codes]
        values=_returns(origin,visited,stable&~fog,delta,cost,benefits[0]/benefits[1],local)
        if values is None or not np.isfinite(values).all():
            return None
        return TravelValues(indices,values,delta,self.samples,tuple(map(int,origin)))

def _empirical(index,center,origin,local,deltas,n,barriers):
    h,w=index.shape
    occupied=cv2.dilate(barriers,np.ones((3,3),np.uint8))
    locations=np.asarray([p for _,p,_ in local])
    offsets=np.asarray([d for _,_,d in local])
    choices=np.asarray([i for i,_,_ in local])
    shift=center+np.rint((origin-locations)/4).astype(int)
    target=shift-np.rint(offsets/4).astype(int)
    rows,cols=np.mgrid[-3:4,-3:4]
    valid=rows**2+cols**2<16
    side=np.stack((cols[valid],rows[valid]),axis=1)
    cells=shift[:,None,:]+side
    dest=target[:,None,:]+side
    limits=np.array([w,h])
    use=np.all((cells>=0)&(cells<limits)&(dest>=0)&(dest<limits),axis=2)
    use&=np.all((shift>=0)&(shift<limits)&(target>=0)&(target<limits),axis=1)[:,None]
    def check_segment(a,b):
        i,j=np.nonzero(use)
        start=a[i,j]
        change=b[i,j]-start
        steps=np.maximum(1,np.max(np.abs(change),axis=1))
        for step in range(int(steps.max(initial=0))+1):
            path=steps>=step
            u,v=(start[path]+np.rint(change[path]*step/steps[path,None]).astype(int)).T
            use[i[path],j[path]]&=occupied[v,u]==0
    check_segment(np.broadcast_to(shift[:,None,:],cells.shape),cells)
    check_segment(cells,dest)
    check_segment(dest,np.broadcast_to(target[:,None,:],dest.shape))
    i,j=np.nonzero(use)
    src=index[cells[i,j,1],cells[i,j,0]]
    end=index[dest[i,j,1],dest[i,j,0]]
    support=1.-(side[j]**2).sum(axis=1)/16.
    keep=(src<n)&(end<n)
    i=i[keep]
    src,end,support=src[keep],end[keep],support[keep]
    here=src==index[center[1],center[0]]
    totals=np.ones(len(deltas))
    np.add.at(totals,choices[i[here]],support[here])
    np.add.at(deltas,choices[i[here]],offsets[i[here]]*support[here,None])
    deltas/=totals[:,None]
    return choices[i]*n+src,end,support


def _returns(origin,visited,barriers,deltas,cost,gain,local):
    h,w=barriers.shape
    center=np.array([w//2,round(338*.485)-60])
    if not visited or not np.isfinite(deltas).all() or np.abs(deltas).max()>min(w,h):
        return None
    points=center+np.rint((origin-np.array(list(visited)))/4).astype(int)
    u,v=points.T
    valid=(u>=0)&(u<w)&(v>=0)&(v<h)
    prior=np.zeros_like(barriers)
    prior[v[valid],u[valid]]=1
    prior[center[1],center[0]]=1
    y,x=np.ogrid[-3:4,-3:4]
    known=cv2.dilate(prior,((x*x+y*y)<16).astype(np.uint8))
    ys,xs=np.nonzero(known)
    index=np.full_like(known,len(xs),dtype=np.int32)
    index[ys,xs]=np.arange(len(xs))
    start=index[center[1],center[0]]
    reach=[]
    occupied=cv2.dilate(barriers,np.ones((3,3),np.uint8))
    for dx,dy in np.rint(-deltas/4).astype(int):
        a,b=abs(dx),abs(dy)
        shape=np.zeros((2*b+1,2*a+1),np.uint8)
        cv2.line(shape,(a,b),(a+dx,b+dy),1)
        contact=cv2.dilate(occupied,shape)[ys,xs]!=0
        u,v=xs+dx,ys+dy
        valid=(~contact)&(u>=0)&(u<w)&(v>=0)&(v<h)
        dest=np.arange(len(xs),dtype=np.int32)
        dest[valid]=index[v[valid],u[valid]]
        reach.append(dest)
    targets=np.stack(reach)
    rewards=np.where(targets==len(xs),gain,cost[:,None])
    if local:
        bins,dest,weight=_empirical(index,center,origin,local,deltas,len(xs),barriers)
        size=rewards.size
        count=np.bincount(bins,weight,minlength=size).reshape(targets.shape)
        rewards+=count*cost[:,None]
    future=np.zeros(len(xs)+1)
    discount=.94
    for _ in range(math.ceil(1/(1-discount))):
        q=rewards+discount*future[targets]
        if local:
            learned=np.bincount(bins,weight*future[dest],minlength=size).reshape(targets.shape)
            q=(q+discount*learned)/(1.+count)
        future[:-1]=q.max(axis=0)
    return q[:,start].copy()
