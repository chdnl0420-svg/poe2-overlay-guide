from dataclasses import dataclass,replace
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import hashlib
import io

import cv2
import numpy as np
from .vision_survey import map_signature,registration


MIN_FIELD_LOGIT=3.
WEAK_GEOMETRY=frozenset(("panel_bounds","panel_rims","context_uncertain"))


@lru_cache(maxsize=3)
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
    area=frame
    color=cv2.resize(area,(160,96),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(area,cv2.COLOR_BGR2GRAY)
    rows=cv2.blur(gray,(9,1))
    cols=cv2.blur(gray,(1,9))
    def pooling(d):
        return np.minimum(cv2.dilate(d,np.ones((6,6),np.uint8),anchor=(0,0))[::6,::6],64)
    y=np.diff(rows.astype(np.int16),axis=0,prepend=rows[:1])
    x=np.diff(cols.astype(np.int16),axis=1,prepend=cols[:,:1])
    signals=np.stack([pooling(t.clip(min=0)) for t in (x,-x,y,-y)],axis=2)
    return np.concatenate([color,signals*3],axis=2).astype(np.uint8)


def _outputs(inputs,weights):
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
    return z@w+b


def scene_score(inputs,weights):
    return float(_outputs(inputs,weights)[0])


SCREEN_CLASSES=("field","inventory","stash","waypoint","skill","loading","hub","overlay")


@lru_cache(maxsize=2)
def _review_weights(group):
    args={"screen":("scene_reader.npz","04cab6dd5c928cfed6814d7a2667d160369fd3f47d7992e5157133e9ed26502d"),
          "region":("region_reviewer.npz","1766a2440c0335c9bf551de996b22410418e364681efc51877e5f0bd2768a283")}
    return _weights(*args[group])


def classify_screen(frame):
    weights=_review_weights("screen")
    if weights is None or frame is None or frame.shape!=(576,960,3):
        return None
    rgb=cv2.resize(frame,(160,96),interpolation=cv2.INTER_AREA)
    light=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    edge=cv2.morphologyEx(light,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    local=cv2.resize(edge,(160,96),interpolation=cv2.INTER_AREA)
    logits=_outputs(np.dstack((rgb,local)),weights)
    if not np.isfinite(logits).all():
        return None
    index=int(logits.argmax())
    return SCREEN_CLASSES[index],float(logits[index]-np.delete(logits,index).max())


def focus_margin(frame,rect):
    weights=_review_weights("region")
    if weights is None or frame is None or frame.shape!=(576,960,3) or len(rect)!=4:
        return None
    x1,y1,x2,y2=rect
    if not (0<=x1<x2<=960 and 0<=y1<y2<=576):
        return None
    w=x2-x1
    u,v=(x1+x2)//2,(y1+y2)//2
    patch=frame[max(0,v-w):min(frame.shape[0],v+w),max(0,u-2*w):min(frame.shape[1],u+2*w)]
    logits=_outputs(cv2.resize(patch,(128,80),interpolation=cv2.INTER_AREA),weights)
    return float(logits[1]-logits[0]) if np.isfinite(logits).all() else None


def _signature(scene):
    digest=hashlib.sha256()
    digest.update(repr((scene.screen,scene.inventory_closed,scene.life,scene.signals,scene.measured_hud,scene.field_review)).encode())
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
    motion: bool = False
    support: tuple = ()
    changed_at: float = 0.

    def matches(self,scene):
        return (scene.frame is not None and scene.surface is not None
                and self.signature==_signature(scene))


def _classify(features,model):
    if model is None:
        return None
    scores=(scene_score(features,model),scene_score(features[:,::-1],model))
    return min(scores) if np.isfinite(scores).all() else None


def context_score(features):
    return _classify(features,_weights("field_context.npz","af1d9497b70984069d5ef7301c351a24d30bc6b22c50c03f052b29cc45ca7072"))


def stability_score(features):
    return _classify(features,_weights("field_stability.npz","956a6630d31aeab8d9cac8c10cc7f71b4447b8f259af866d10926a96603faf0b"))


@lru_cache(maxsize=1)
def _screen_weights():
    try:
        data=Path(__file__).with_name("field_screen.npz").read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest()!="a1e41660807d9aa3534b4dcd09e02e8ea56c60d381bba3679192ec25d797e2e1":
        return None
    with np.load(io.BytesIO(data),allow_pickle=False) as m:
        return float(m["gain"]),tuple(tuple((m[f"{k}_w{i}"],m[f"{k}_b{i}"]) for i in range(5)) for k in range(3))


def screen_scores(features):
    bundle=_screen_weights()
    if bundle is None:
        return (None,)*3
    gain,nets=bundle
    return tuple(None if score is None else score*gain for score in (_classify(features,m) for m in nets))


def oriented(f):
    gray=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
    w,h=160,96
    color=cv2.resize(f,(w,h),interpolation=cv2.INTER_AREA)
    features=[]
    for ax in (1,0):
        d=cv2.Sobel(gray,cv2.CV_32F,ax,1-ax,ksize=1)
        for extent in (24,96):
            size=(1,extent) if ax else (extent,1)
            intensity=cv2.blur(d,size)
            density=cv2.blur(np.abs(d),size)
            signed=intensity/(5.+density)
            top=cv2.dilate(signed,np.ones((6,6),np.uint8),anchor=(0,0))[::6,::6]
            low=cv2.erode(signed,np.ones((6,6),np.uint8),anchor=(0,0))[::6,::6]
            features.extend([np.maximum(top,0),np.maximum(-low,0)])
    return np.concatenate((color,np.stack(features,axis=2)*238.),axis=2).astype(np.uint8)


@lru_cache(maxsize=1)
def _joint_weights():
    try:
        data=Path(__file__).with_name("scene_evidence.npz").read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest()!="c4ef032bce17d661892d9a68f825f22b98ff711746a2492a888ea23763ba80f9":
        return None
    with np.load(io.BytesIO(data),allow_pickle=False) as m:
        def net(group,k):
            return tuple((m[f"{group}_{k}_w{i}"],m[f"{group}_{k}_b{i}"]) for i in range(5))
        return tuple((float(gain),tuple(net(group,k) for k in range(3))) for group,gain in enumerate(m["gains"]))


def joint_evidence(frame,world):
    bundle=_joint_weights()
    if bundle is None:
        return ()
    scores=[]
    geometry=frame if frame.shape==(96,160,11) else oriented(frame)
    for features,(gain,models) in zip((geometry,world),bundle):
        for net in models:
            logit=_classify(features,net)
            if logit is None:
                return ()
            scores.append(logit*gain)
    return tuple(scores)


@lru_cache(maxsize=1)
def _layout_model():
    try:
        data=Path(__file__).with_name("field_layout.npz").read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest()!="b9c7ed6a6d1406bc93b9a29c7ba3a3ef70a44b335bd4324c986b3cef10401a10":
        return None
    with np.load(io.BytesIO(data),allow_pickle=False) as m:
        return tuple((m[f"w{i}"],m[f"b{i}"]) for i in range(5)),m["calibration"]


def layout_score(geometry):
    model=_layout_model()
    return _classify(geometry[:,:,3:],model[0]) if model is not None else None


def registered_view(geometry,full,regional,joint,details):
    model=_layout_model()
    if model is None or min(*regional,*joint[3:])<=0.:
        return False
    layout=layout_score(geometry)
    if layout is None or not np.isfinite(layout):
        return False
    screen=(sum(full)+sum(joint[:3]))/6.
    area=(min(regional)+min(joint[3:]))/2.
    confidence=float(model[1]@np.array((screen,area,layout,1.)))
    details.update(layout_logit=round(layout,3),layout_confidence=round(confidence,3))
    return min(layout,confidence)>=MIN_FIELD_LOGIT


def consensus(scores):
    if len(scores)!=3 or any(v is None or not np.isfinite(v) for v in scores):
        return 0.,False
    return min(sorted(scores)[1],sum(scores)/3.), min(scores)>=MIN_FIELD_LOGIT


@lru_cache(maxsize=1)
def _motion_head():
    try:
        data=Path(__file__).with_name("field_motion.npz").read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest()!="745492f6221539346a482236979881cc62f12e0f4167dd41228fc9e76b6f3e6f":
        return None
    with np.load(io.BytesIO(data),allow_pickle=False) as model:
        return model["weights"]


def movement_reading(full,regional,joint,details=None):
    screens=(full,joint[:3])
    weakest=(min(regional),min(joint[3:]))
    means=tuple(sum(values)/len(values) for values in screens)
    if min(weakest)<=0. or sum(means)<=0.:
        return 0.,0
    support=min(*weakest,MIN_FIELD_LOGIT)
    unanimous=min((*full,*joint[:3]))>0.
    if unanimous and support>=MIN_FIELD_LOGIT:
        return support,2
    model=_motion_head()
    if model is None or model.shape!=(3,) or not np.isfinite(model).all():
        return 0.,0
    score=float(model@np.array((sum(means)/len(means),sum(weakest)/len(weakest),1.)))
    if details is not None:
        details["movement_logit"]=round(score,3)
    if not score>=MIN_FIELD_LOGIT:
        return 0.,0
    if unanimous:
        return support,2
    return support,3 if all(sorted(values)[1]>0. for values in screens) else 4


def update_motion_history(previous,stamp,interior,visual,strength,required,changed):
    if not required:
        return (),False
    history=()
    tier=(required,strength>=MIN_FIELD_LOGIT)
    if previous and previous[-1][4]==tier and 0.<stamp-previous[-1][0]<=1.5:
        history=tuple(item for item in previous if 0.<stamp-item[0]<=3.)
    if not changed or any(interior==item[1] or visual==item[2] for item in history):
        return history,False
    history=(*history,(stamp,interior,visual,strength,tier))
    return history,len(history)>=required


@lru_cache(maxsize=1)
def _review_calibration():
    try:
        blob=Path(__file__).with_name("scene_calibration.npz").read_bytes()
    except OSError:
        return None
    if hashlib.sha256(blob).hexdigest()!="76a4a8bdf9781ae5d853aac9fac7ac83f409ae7cba7f6dba8afb72193a387ff5":
        return None
    with np.load(io.BytesIO(blob),allow_pickle=False) as params:
        return params["weights"]


def reviewed_field(geometry,regional,joint,primary,margin,details):
    if (not primary or primary[0]!="field" or not primary[1]>0 or margin is None
            or not margin>=MIN_FIELD_LOGIT or min(*regional,*joint[3:])<=0.):
        return False
    weights=_review_calibration()
    layout=layout_score(geometry)
    if weights is None or layout is None or not layout>0.:
        return False
    confidence=float(weights@np.array((primary[1],margin,layout,(min(regional)+min(joint[3:]))/2.,1.)))
    if not np.isfinite(confidence):
        return False
    details.update(layout_logit=round(layout,3),review_confidence=round(confidence,3))
    return confidence>=MIN_FIELD_LOGIT


def _review_text(scene,primary,details):
    from .vision_score_scene import _cover_reason
    rect=scene.measured_hud
    if not rect or primary is None or primary[0]!="field" or not primary[1]>0.:
        return None
    margin=scene.field_review[1] if scene.field_review else focus_margin(scene.surface,rect)
    details["region_margin"]=round(margin,3) if margin is not None else None
    if margin is None or not margin>=MIN_FIELD_LOGIT:
        return None
    x,y,right,bottom=rect
    def located(row):
        glyphs=row.get("glyphs")
        return bool(glyphs) and all(x<=u<right and y<=v<bottom for u,v in glyphs)
    if not located(details):
        return None
    second={}
    reason=_cover_reason(scene.surface,True,second)
    return margin if not reason or reason=="panel_text" and located(second) else None


@lru_cache(maxsize=1)
def _motion_consensus_weights():
    try:
        data=Path(__file__).with_name("motion_consensus.npz").read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest()!="7c1fb2f96a36a70871ad9e9e17b1f9574a8f831a965b04620672860ff463047a":
        return None
    with np.load(io.BytesIO(data),allow_pickle=False) as m:
        return m["weights"]


def motion_consensus(review,votes,details):
    if not review or len(votes)!=6 or not np.isfinite(votes).all():
        return False
    primary,secondary=review
    if (not primary or primary[0]!="field" or secondary is None
            or not np.isfinite((primary[1],secondary)).all() or min(primary[1],secondary)<=0.):
        return False
    weights=_motion_consensus_weights()
    if weights is None:
        return False
    confidence=float(weights@np.array((secondary,sorted(votes[3:])[1],sorted(votes[:3])[1],1.)))
    details["motion_confidence"]=round(confidence,3)
    return np.isfinite(confidence) and confidence>=MIN_FIELD_LOGIT


@lru_cache(maxsize=1)
def _image_workers():
    return ThreadPoolExecutor(max_workers=4,thread_name_prefix="field-perception")


def parallel_scores(features,score):
    world=features[:80,:146]
    full=_image_workers().submit(screen_scores,features)
    scores=(score(world),context_score(world),stability_score(world))
    return scores,full.result()


def _geometry_votes(normalized,world):
    geometry=oriented(normalized)
    return geometry,joint_evidence(geometry,world)


def _analyze_image(scene,score,inspect):
    from .vision_policy_evidence import _jpeg_bytes
    details={}
    cover=_image_workers().submit(inspect,scene,details,checked_shape=True)
    encoded=np.frombuffer(_jpeg_bytes(scene.surface),np.uint8)
    normalized=cv2.imdecode(encoded,cv2.IMREAD_COLOR)
    features=observe_image(normalized)
    features.setflags(write=False)
    world=features[:80,:146]
    shape=_image_workers().submit(_geometry_votes,normalized,world)
    scores,full=parallel_scores(features,score)
    geometry,votes=shape.result()
    return cover.result(),details,world,scores,full,geometry,votes


class FieldObserver:
    def __init__(self):
        self.previous=None

    def score(self,features):
        return _classify(features,_weights())

    def read(self,scene,zone,stamp,*,atlas):
        from .vision_score_scene import _BLOCKED_SIGNALS,_confirmation_shape,world_input_block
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
        if previous is not None and previous[0]==zone and previous[1]==stamp and previous[5].matches(scene):
            self.previous=previous
            return replace(scene,field_evidence=previous[5])
        primary=scene.field_review[0] if scene.field_review else classify_screen(scene.frame)
        shapes=(_confirmation_shape(scene.frame),_confirmation_shape(scene.surface))
        if "controls" in shapes:
            return scene
        band="band" in shapes
        reason,details,world,scores,full,geometry,votes=_analyze_image(scene,self.score,world_input_block)
        if primary is not None:
            details.update(scene_prediction=primary[0],scene_margin=round(primary[1],3))
        review=reason=="panel_text" or band
        details["verification_source"]="consensus" if scene.field_review else "layout"
        if review:
            if band:
                details["band_review"]=True
            if reason=="panel_text":
                margin=_review_text(scene,primary,details)
            elif not reason and scene.measured_hud and scene.field_review:
                margin=scene.field_review[1]
            else:
                margin=None
            if margin is None or not margin>=MIN_FIELD_LOGIT:
                return replace(scene,field_evidence=FieldEvidence(_signature(scene),0.,False,reason,tuple(details.items())))
            details["review_box"]=scene.measured_hud
            reason="context_uncertain"
        elif reason and reason not in WEAK_GEOMETRY:
            return scene
        details["screen_votes"]=tuple(None if s is None or not np.isfinite(s) else round(s,3) for s in full)
        details["field_votes"]=tuple(None if s is None or not np.isfinite(s) else round(s,3) for s in scores)
        score,unanimous=consensus(scores)
        risk,clear=consensus(full)
        score=min(score,risk)
        agreement=unanimous and clear
        confirmed=False
        strength=0.
        required=0
        chart=None
        matched=()
        registered=False
        if all(x is not None and np.isfinite(x) for x in (*scores,*full)):
            if len(votes)==6 and np.isfinite(votes).all():
                confirmed=not agreement and min(votes)>=MIN_FIELD_LOGIT
                strength,required=movement_reading(full,scores,votes,details)
                if required and strength<MIN_FIELD_LOGIT:
                    required+=1
                if scene.field_review:
                    trusted=(not reason or review) and motion_consensus(scene.field_review,votes,details)
                elif review:
                    trusted=reviewed_field(geometry,scores,votes,primary,margin,details)
                else:
                    trusted=not reason and registered_view(geometry,full,scores,votes,details)
                if trusted:
                    chart=map_signature(scene.surface)
                details["joint_votes"]=tuple(round(n,3) for n in votes)
                score=max(score,min(votes))
        signature=_signature(scene)
        consistent=False
        paired=False
        motion=False
        support=()
        changed_at=stamp
        eligible=score>=MIN_FIELD_LOGIT or strength>0. or chart is not None
        if eligible:
            interior=hashlib.sha256(scene.surface[:480,:876].tobytes()).digest()
            visual=hashlib.sha256(world.tobytes()).digest()
            if previous is not None:
                area,when,prior,inputs,other,last,prior_chart,series=previous
                if area==zone and (interior==prior or visual==inputs):
                    changed_at=last.changed_at
                recent=area==zone and when<stamp and 0.<stamp-last.changed_at<=1.5
                distinct=recent and changed_at==stamp
                consistent=(distinct and score>=MIN_FIELD_LOGIT and last.confidence>=MIN_FIELD_LOGIT)
                paired=consistent and confirmed and other
                if recent and all(dict(last.details).get(key)==details.get(key)
                                  for key in ("verification_source","review_box","band_review")):
                    support=last.support
                    if chart is not None and prior_chart is not None and registration(prior_chart,chart) is not None:
                        matched=series
            support,motion=update_motion_history(support,stamp,interior,visual,strength,required,changed_at==stamp)
            if chart is not None:
                outline=hashlib.sha256(chart.tobytes()).digest()
                matched,registered=update_motion_history(matched,stamp,outline,visual,MIN_FIELD_LOGIT,5,changed_at==stamp)
                if not matched or matched[-1][0]!=stamp:
                    chart=None
                    matched=()
                details.update(registered_views=len(matched),registered_motion=registered)
                motion=motion or registered
        weight=sum(item[3] for item in support)
        details["required_observations"]=required
        details["motion_observations"]=len(support)
        details["motion_support"]=round(weight,3)
        consistent=consistent or motion
        if review:
            consistent=motion=registered
            confirmed=paired=False
            support=()
            score=0.
        if not (agreement or paired) and (score>=MIN_FIELD_LOGIT or motion):
            reason=reason or "context_uncertain"
        details["paired"]=paired
        details["motion_confirmed"]=motion
        evidence=FieldEvidence(signature,score,consistent,reason,tuple(details.items()),motion,support,changed_at)
        if eligible and (previous is None or previous[0]!=zone or previous[1]<stamp):
            self.previous=(zone,stamp,interior,visual,confirmed,evidence,chart,matched)
        return replace(scene,field_evidence=evidence)
