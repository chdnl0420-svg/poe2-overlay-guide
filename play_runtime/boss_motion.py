"""Boss-local wind-up observations. Only verified frame matches enter combat."""
import json
import math
import time
import uuid
from collections import deque

import cv2
import numpy as np

from .state import read, log_event
from .poe2_boss_patterns import AttackPattern


def descriptor(first, second, third):
    # Subtract common translation so that scrolling alone cannot teach a wind-up.
    parts=[]
    for a,b in ((first,second),(second,third)):
        flow=cv2.calcOpticalFlowFarneback(a,b,None,.5,2,13,3,5,1.1,0)
        flow-=np.median(flow.reshape(-1,2),axis=0)
        parts.append(cv2.resize(flow,(4,4),interpolation=cv2.INTER_AREA).ravel())
    vector=np.concatenate(parts)
    norm=np.linalg.norm(vector)
    return vector/norm if norm>4 else None


def locate(gray,tile):
    scores=cv2.matchTemplate(gray,tile,cv2.TM_CCOEFF_NORMED)
    _,peak,_,(x,y)=cv2.minMaxLoc(scores)
    if peak<.65:
        return None
    h,w=tile.shape
    scores[max(0,y-h//2):y+h//2,max(0,x-w//2):x+w//2]=-1
    if cv2.minMaxLoc(scores)[1]>peak-.07:
        return None
    return x+w//2,y+h//2


class MotionMemory:
    def __init__(self,root):
        self.path=root/"boss_motion.json"
        self.rows=read(self.path).get("samples",[])

    def identity(self,zone,name,title):
        packed=np.packbits(title>0).tobytes().hex()
        candidates={row["key"][2] for row in self.rows
                    if len(row["key"])==3 and row["key"][:2]==[zone,name]}
        matches=[]
        for candidate in candidates:
            if len(candidate)!=len(packed):
                continue
            old=np.unpackbits(np.frombuffer(bytes.fromhex(candidate),np.uint8))[:title.size]
            mask=title.ravel()>0
            if 2*(old & mask).sum()>=.90*(old.sum()+mask.sum())>0:
                matches.append(candidate)
        return zone,name,matches[0] if len(matches)==1 else packed

    def matches(self,key,vector,distance):
        for row in self.rows:
            if (row["key"]==list(key) and abs(row["distance"]-distance)<max(30,distance*.3)
                    and np.dot(row["vector"],vector)>.83):
                yield row

    def record(self,key,vector,distance,now):
        if any(row["key"]==list(key) and now-row["time"]<2 for row in self.rows):
            return False
        self.rows=self.rows[-127:]+[dict(key=list(key),time=now,distance=distance,vector=vector.tolist())]
        temp=self.path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps({"samples":self.rows}),encoding="utf8")
            temp.replace(self.path)
        except OSError:
            log_event("audit","motion_save_failed")
        return True

    def predict(self,key,vector,distance):
        return sum(1 for _ in self.matches(key,vector,distance))>=2


def same_title(bar, title):
    if not bar or len(bar) < 3 or bar[0] not in ("boss", "rare") or title is None:
        return False
    a = bar[2]
    if a is None or a.shape != title.shape:
        return False
    a_bin = a > 0
    t_bin = title > 0
    total = int(np.count_nonzero(a_bin)) + int(np.count_nonzero(t_bin))
    if total <= 0:
        return False
    return 2 * int(np.count_nonzero(a_bin & t_bin)) >= 0.80 * total


class BossMotion:
    def __init__(self,root):
        self.root=root
        self.memory=MotionMemory(root)
        self.frames=deque(maxlen=4)
        self.reset()

    def reset(self):
        self.zone=self.title=self.name=self.template=self.request=None
        self.bar_kind=None
        self.next_request=self.last_seen=self.last_alarm=0
        self.last_bar_seen_ts=0.0
        self.streak=0
        self.shots=0
        self.last_health=None
        self.frames.clear()

    def _seed_from_boxes(self, gray, boxes, bar_kind, now, forbidden=None):
        fh_g, fw_g = gray.shape[:2]
        candidates = []
        for b in boxes or ():
            if b.get("kind") != "motion":
                continue
            ax = int(b.get("aimX", int(b.get("x", 0)) + int(b.get("w", 0)) // 2))
            ay = int(b.get("aimY", int(b.get("y", 0)) + int(b.get("h", 0)) // 2))
            if not (40 < ax < min(920, fw_g - 32) and 80 < ay < min(470, fh_g - 32)):
                continue
            if ax - 32 < 0 or ay - 32 < 0 or math.dist((ax, ay), (480, 271)) <= 48:
                continue
            if forbidden is not None and 0 <= ay < forbidden.shape[0] and 0 <= ax < forbidden.shape[1] and forbidden[ay, ax]:
                continue
            candidates.append((int(b.get("blobArea") or 0), int(b.get("w", 0)) * int(b.get("h", 0)), ax, ay))
        if not candidates:
            return False
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, ax, ay in candidates:
            tile = gray[ay - 32:ay + 32, ax - 32:ax + 32]
            if tile.shape == (64, 64) and tile.std() > 12:
                self.shots = 0
                self.template = tile.copy()
                self.name = self.name or ("local_rare" if bar_kind == "rare" else "local_boss")
                self.last_seen = now
                self.streak = 0
                return True
        return False

    def _sync_target_bar(self, bar, zone, now):
        if not bar or len(bar) < 3 or bar[0] not in ("boss", "rare"):
            if not self.last_bar_seen_ts or (now - self.last_bar_seen_ts) >= 2.5:
                self.reset()
            else:
                self.streak = 0
                self.frames.clear()
            return False
        switched = (
            (zone is not None and self.zone != zone)
            or (self.bar_kind is not None and self.bar_kind != bar[0])
            or (self.title is not None and not same_title(bar, self.title))
            or (self.bar_kind is not None and self.title is None and bar[2] is not None)
        )
        if switched:
            self.reset()
        if zone is not None:
            self.zone = zone
        self.bar_kind = bar[0]
        if bar[2] is not None:
            self.title = bar[2].copy()
        self.last_bar_seen_ts = now
        return True

    def locate(self, frame, bar, boxes=None, *, now=None, zone=None, forbidden=None):
        cur_now = time.time() if now is None else float(now)
        if not self._sync_target_bar(bar, zone, cur_now):
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.template is None or (cur_now - self.last_seen > 1.5):
            self._seed_from_boxes(gray, boxes, bar[0], cur_now, forbidden=forbidden)
        if self.template is None:
            return None
        point = locate(gray, self.template)
        if not point and self.streak and cur_now - self.last_seen < 0.5:
            lower = locate(gray, self.template[32:])
            if lower:
                candidate = (lower[0], lower[1] - 16)
                if math.dist(candidate, self.point) < 38:
                    point = candidate
        return point

    def observe(self,frame,bar,zone,now,hp,analysis):
        if not zone:
            self.reset()
            return None
        if not self._sync_target_bar(bar, zone, now):
            return None
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        seeded_external=False
        if self.request:
            answer=read(self.root/"boss_location.json")
            if now>self.request["expires"]:
                self.request=None
            elif answer.get("id")==self.request["id"]:
                self.request=None
                x,y=answer.get("x"),answer.get("y")
                name=answer.get("name")
                if (isinstance(name,str) and 1<len(name)<=60 and type(x)==type(y)==int
                        and 40<x<920 and 75<y<475 and math.dist((x,y),(480,271))>48):
                    tile=self.reference[y-32:y+32,x-32:x+32]
                    if tile.shape==(64,64) and tile.std()>12:
                        if name!=self.name:
                            self.frames.clear()
                        self.shots=0
                        self.template,self.name=tile.copy(),name
                        self.last_seen=now
                        self.streak=0
                        seeded_external=True
        forb=getattr(getattr(analysis,"zones",None),"forbidden",None)
        if not seeded_external and (self.template is None or now-self.last_seen>1.5):
            self._seed_from_boxes(gray, getattr(analysis, "boxes", None), bar[0], now, forbidden=forb)
        if now>=self.next_request and (self.template is None or now-self.last_seen>1):
            key=uuid.uuid4().hex[:8]
            self.reference=gray
            if cv2.imwrite(str(self.root/"boss_reference.jpg"),frame):
                self.request=dict(id=key,expires=now+8)
            self.next_request=now+9
        point=locate(gray,self.template) if self.template is not None else None
        if not point and self.template is not None and self.streak and now-self.last_seen<.5:
            # Keep the lower torso as an anchor while the upper body winds up.
            lower=locate(gray,self.template[32:])
            if lower:
                candidate=(lower[0],lower[1]-16)
                if math.dist(candidate,self.point)<38:
                    point=candidate
        if not point or not (40<point[0]<920 and 75<point[1]<475) or math.dist(point,(480,271))<46 or (forb is not None and forb[point[1],point[0]]):
            self.streak=0
            self.frames.clear()
            return None
        x,y=point
        if self.streak and (now-self.last_seen>.65 or math.dist(point,self.point)>70):
            self.streak=0
            self.frames.clear()
        self.streak+=1
        self.last_seen=now
        self.point=point
        if self.streak<2:
            return None
        if self.streak >= 3 and self.name == "local_boss" and not any(
                math.dist((b["aimX"],b["aimY"]),point) < 40 for b in analysis.boxes):
            patch=gray[y-32:y+32,x-32:x+32]
            if patch.shape == self.template.shape and cv2.absdiff(patch,self.template).mean() < 4:
                self.template=None
                self.streak=0
                self.frames.clear()
                log_event("audit","boss_static_rejected",point=point)
                return None
        if self.streak==2:
            log_event("audit","boss_tracked",zone=zone,name=self.name,point=point)
        # A matched torso supplies a target even when the overhead bar is hidden.
        boss=dict(x=x-23,y=y-23,w=46,h=46,aimX=x,aimY=y,kind="motion",
                  trackId=-1,hits=self.streak,confirmed=True)
        if self.title is not None:
            boss["bossTitle"]=self.title
        if self.last_health is not None and bar[1]<self.last_health:
            self.shots=0
        self.last_health=bar[1]
        others=analysis.boxes.copy()
        if self.shots<2:
            analysis.boxes.insert(0,boss)
        elif now>=self.next_request:
            self.template=None
        if self.title is None:
            self.frames.clear()
            return None
        key=self.memory.identity(zone,self.name,self.title)
        distance=math.dist(point,(480,271))
        own_effect=any(r["x"]<=x<=r["x"]+r["w"] and r["y"]<=y<=r["y"]+r["h"]
                       for r in getattr(analysis,"effects",[]))
        if (own_effect or analysis.danger or any(p.kind!="charge" for p in analysis.patterns) or len(others)>1 or distance>235
                or any(math.dist((b["aimX"],b["aimY"]),point)>45 for b in others)):
            self.frames.clear()
            return None
        if y-32<0 or y+32>gray.shape[0] or x-32<0 or x+32>gray.shape[1]:
            self.frames.clear()
            return None
        tile=gray[y-32:y+32,x-32:x+32].copy()
        if len(self.frames)>=3 and .03<hp<self.frames[-1][1]-.07:
            previous=list(self.frames)[-3:]
            vector=descriptor(*(r[0] for r in previous))
            if vector is not None and self.memory.record(key,vector,previous[-1][2],now):
                path=self.root/f"motion_{int(now*1000)}.jpg"
                ok=cv2.imwrite(str(path),np.hstack([r[0] for r in previous]+[tile]))
                log_event("audit","motion_sample",zone=zone,name=self.name,hpDrop=self.frames[-1][1]-hp,
                          image=path.name if ok else None)
                for old in sorted(self.root.glob("motion_*.jpg"))[:-128]:
                    old.unlink(missing_ok=True)
            self.frames.clear()
        self.frames.append((tile,hp,distance))
        if len(self.frames)<3 or now-self.last_alarm<1.2:
            return None
        vector=descriptor(*(r[0] for r in list(self.frames)[-3:]))
        if vector is None or not self.memory.predict(key,vector,distance):
            return None
        self.last_alarm=now
        outline=cv2.ellipse2Poly(point,(30,30),0,0,360,20)
        area=cv2.convexHull(np.vstack([outline,outline+np.int32([480-x,271-y])]))
        log_event("audit","motion_alert",zone=zone,name=self.name,distance=distance)
        return AttackPattern("windup",outline,point,30,eta=0.,forecast=area,track_id=-1)
