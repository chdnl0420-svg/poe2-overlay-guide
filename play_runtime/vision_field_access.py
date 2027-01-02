from dataclasses import dataclass,replace
from functools import lru_cache
from pathlib import Path
import hashlib
import io

import cv2
import numpy as np


MIN_FIELD_LOGIT=3.
WEAK_GEOMETRY=frozenset(("panel_bounds","panel_rims","context_uncertain"))


@lru_cache(maxsize=2)
def _weights(name="field_access.npz",expected="2226ece2787b4db7d2236ae40ddc972429269b60c6565e4164d97f79d564c17b"):
    try:
        data=Path(__file__).with_name(name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected:
            return None
        with np.load(io.BytesIO(data),allow_pickle=False) as model:
            return tuple((model[f"w{i}"],model[f"b{i}"]) for i in range(5))
    except OSError:
        return None


def observe_image(frame):
    area=frame[:480,:876].copy()
    color=cv2.resize(area,(146,80),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(area,cv2.COLOR_BGR2GRAY)
    rows=cv2.blur(gray,(9,1))
    cols=cv2.blur(gray,(1,9))
    def pooling(d):
        return np.minimum(cv2.dilate(d,np.ones((6,6),np.uint8),anchor=(0,0))[::6,::6],64)
    y=np.diff(rows.astype(np.int16),axis=0,prepend=rows[:1])
    x=np.diff(cols.astype(np.int16),axis=1,prepend=cols[:,:1])
    signals=np.stack([pooling(t.clip(min=0)) for t in (x,-x,y,-y)],axis=2)
    return np.concatenate([color,signals*3],axis=2).astype(np.uint8)


def scene_score(inputs,weights):
    x=inputs.astype(np.float32)/64.-.5
    for i in range(4):
        w,b=weights[i]
        x=cv2.copyMakeBorder(x,1,1,1,1,cv2.BORDER_CONSTANT)
        patches=np.lib.stride_tricks.sliding_window_view(x,(3,3),axis=(0,1))[::2,::2]
        rows=patches.transpose(0,1,3,4,2).reshape(-1,w.shape[2]*9)
        x=cv2.gemm(rows,w.reshape(rows.shape[1],-1),1,None,0)
        x=np.maximum(x+b,0).reshape(*patches.shape[:2],-1)
    z=np.concatenate((x.max((0,1)),x.mean((0,1))))
    w,b=weights[4]
    return float((z@w+b)[0])


def _signature(scene):
    digest=hashlib.sha256()
    digest.update(repr((scene.screen,scene.inventory_closed,scene.life,scene.signals)).encode())
    for a in (scene.frame,scene.surface):
        digest.update(repr((a.shape,a.dtype.str)).encode())
        digest.update(np.ascontiguousarray(a))
    return digest.digest()


@dataclass(frozen=True)
class FieldEvidence:
    signature: bytes
    confidence: float
    consistent: bool
    geometry: str
    details: tuple

    def matches(self,scene):
        return (scene.frame is not None and scene.surface is not None
                and self.signature==_signature(scene))


def context_score(features):
    model=_weights("field_context.npz","af1d9497b70984069d5ef7301c351a24d30bc6b22c50c03f052b29cc45ca7072")
    if model is None:
        return 0.
    scores=(scene_score(features,model),scene_score(features[:,::-1],model))
    return min(scores) if np.isfinite(scores).all() else 0.


class FieldObserver:
    def __init__(self):
        self.previous=None

    def score(self,features):
        weights=_weights()
        if weights is None:
            return None
        scores=(scene_score(features,weights),scene_score(features[:,::-1],weights))
        return min(scores) if np.isfinite(scores).all() else None

    def read(self,scene,zone,stamp,*,atlas):
        from .vision_score_scene import _BLOCKED_SIGNALS,_confirmation_visible,world_input_block
        previous,self.previous=self.previous,None
        if scene is not None and scene.field_evidence is not None:
            scene=replace(scene,field_evidence=None)
        if (scene is None or scene.screen!="field" or not zone or not atlas or not np.isfinite(stamp)
                or not {"life_confirmed","tab_map_visible"}.issubset(scene.signals)
                or not _BLOCKED_SIGNALS.isdisjoint(scene.signals) or "covered" in scene.signals
                or not 0.<scene.life<=1. or not scene.inventory_closed
                or scene.frame is None or scene.surface is None or scene.surface.shape!=(576,960,3)
                or scene.frame.shape!=scene.surface.shape):
            return scene
        details={}
        reason=world_input_block(scene,details)
        if _confirmation_visible(scene.frame) or (reason and reason not in WEAK_GEOMETRY):
            return scene
        features=observe_image(scene.surface)
        score=self.score(features)
        if score is None or not np.isfinite(score):
            score=0.
        if score>=MIN_FIELD_LOGIT:
            context=context_score(features)
            details["context_logit"]=round(context,3)
            if context<MIN_FIELD_LOGIT:
                private=features.copy()
                private[38:,:64]=0
                context=context_score(private)
                details["preview_logit"]=round(context,3)
                reason=reason or "context_uncertain"
            score=min(score,context)
        signature=_signature(scene)
        consistent=False
        if score>=MIN_FIELD_LOGIT:
            if previous is not None:
                area,when,pixels=previous
                consistent=area==zone and 0.<stamp-when<=1.5 and not np.array_equal(features,pixels)
            self.previous=(zone,stamp,features)
        return replace(scene,field_evidence=FieldEvidence(signature,score,consistent,reason,tuple(details.items())))
