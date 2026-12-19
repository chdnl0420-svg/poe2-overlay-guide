import math
import os
from datetime import datetime

import cv2
import numpy as np

from .state import log_event


def special_bar(frame):
    if frame is None or frame.shape[:2]!=(576,960):
        return None
    hud=frame[20:55,260:700]
    hsv=cv2.cvtColor(hud,cv2.COLOR_BGR2HSV)
    title=cv2.inRange(hsv[9:20,158:282],(6,70,100),(37,255,255))
    if cv2.countNonZero(title)<26:
        return None
    red=cv2.inRange(hsv[9:21],(0,95,43),(5,255,255))|cv2.inRange(hsv[9:21],(168,95,43),(180,255,255))
    line=(np.count_nonzero(red,axis=0)>=4).astype(np.uint8)[None,:]
    line=cv2.morphologyEx(line,cv2.MORPH_CLOSE,np.ones((1,14),np.uint8))[0]
    for kind,start,width in (("boss",33,374),("rare",126,188)):
        if np.count_nonzero(line[start:start+13])<10 or line[start-10:start-3].sum()>3:
            continue
        lead=int(np.argmax(line[start:start+5]))
        length=lead+int(np.argmax(np.r_[line[start+lead:start+width],0]==0))
        if length>=16:
            return kind,round(length/width*100),title,hud.copy()
    return None


class PlayAudit:
    def __init__(self,root):
        self.folder=root/"combat_evidence"
        self.encounters=root/"encounters"
        self.last_encounter={}
        self.pending={}
        self.counts=dict(hit=0,kill=0,suspect=0,unknown=0,unchanged=0,detected=0,
                         rareShots=0,rareDamage=0,bossShots=0,bossDamage=0)
        self.seen=set()
        self.quest=None
        self.anchor=None
        self.reason=""
        self.last=None
        self.serial=0
        self.wait_since=None
        self.target_wait=0
        self.last_damage={}

    def progress(self,zone,goal,now,position,mode,no_path):
        if self.quest!=(zone,goal):
            self.quest=zone,goal
            self.started=self.moved=now
            self.anchor=None
            self.blocked=None
            log_event("audit","objective",zone=zone,goal=goal)
        if position and (not self.anchor or math.dist(self.anchor,position)>38):
            self.anchor=position
            self.moved=now
            self.blocked=None
        if mode!="MOVE":
            self.moved=now
            self.blocked=None
            reason="combat" if mode in ("COMBAT","EVADE") else "paused"
        else:
            if no_path and self.blocked is None:
                self.blocked=now
            if not no_path:
                self.blocked=None
            if self.blocked is not None and now-self.blocked>=10:
                reason="no_path"
            elif now-self.moved>=60:
                reason="loop" if position else "unmapped"
            else:
                reason="exploring"
        report=dict(reason=reason,goalSeconds=int(now-self.started),sameAreaSeconds=int(now-self.moved),
                    position=position,goal=goal,zone=zone)
        if reason!=self.reason:
            log_event("audit","progress",**report)
            self.reason=reason
        return report

    @staticmethod
    def crop(frame,point):
        x,y=map(int,point)
        h,w=frame.shape[:2]
        x=max(0,min(w-160,x-80))
        y=max(0,min(h-160,y-100))
        tile=frame[y:y+160,x:x+160].copy()
        cv2.drawMarker(tile,(point[0]-x,point[1]-y),(40,215,255),cv2.MARKER_CROSS,12,1)
        return tile

    def shot(self,frame,box,skill,now):
        self.wait_since=None
        self.target_wait=0
        target=box["trackId"]
        point=int(box["aimX"]),int(box["aimY"])
        old=self.pending.pop(target,None)
        repeats=1
        if old:
            if old["stable"] and now-old["sent"]<2 and old["targetKind"]=="motion" and old["after"] is None:
                repeats=old["repeats"]+1
            self.finish(old,frame,"superseded")
        self.serial+=1
        bar=box.get("barPixels")
        hud=special_bar(frame)
        if hud:
            self.counts[hud[0]+"Shots"]+=1
        self.pending[target]=dict(special=hud[0] if hud else None,specialBefore=hud[1] if hud else None,
            specialAfter=None,specialDamage=False,hud=hud,id=self.serial,target=target,skill=skill,targetKind=box["kind"],
            before=bar,after=bar,point=point,sent=now,stable=True,missing=0,samples=0,
            hit=False,repeats=repeats,tile=self.crop(frame,point))

    def observe(self,frame,boxes,now,shift):
        current={b["trackId"]:b for b in boxes if not b.get("misses")}
        self.counts["detected"]+=len(current.keys()-self.seen)
        self.seen.update(current)
        if not current:
            self.wait_since=None
        elif self.wait_since is None:
            self.wait_since=now
        seconds=int(now-self.wait_since) if self.wait_since is not None else 0
        if self.target_wait<5<=seconds:
            log_event("audit","target_wait",targets=list(current),seconds=seconds)
        self.target_wait=seconds
        hud=special_bar(frame)
        if hud and now-self.last_encounter.get(hud[0],-10)>=5:
            self.last_encounter[hud[0]]=now
            try:
                self.encounters.mkdir(exist_ok=True)
                path=self.encounters/(datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S_")+hud[0]+".jpg")
                if cv2.imwrite(str(path),frame,[cv2.IMWRITE_JPEG_QUALITY,92]):
                    log_event("audit","encounter_frame",kind=hud[0],health=hud[1],image=path.name)
                    for old in sorted(self.encounters.glob("????????_??????_*.jpg"))[:-180]:
                        old.unlink(missing_ok=True)
            except (OSError,cv2.error):
                pass
        for target,s in list(self.pending.items()):
            age=now-s["sent"]
            if age<.12:
                continue
            if hud and s["special"]==hud[0] and age<=1.5:
                first=s["hud"][2]
                overlap=2*cv2.countNonZero(first & hud[2])/(cv2.countNonZero(first)+cv2.countNonZero(hud[2]))
                if overlap>=.65 and (s["specialAfter"] is None or hud[1]<s["specialAfter"]):
                    s["specialAfter"]=hud[1]
                    s["hudAfter"]=hud[3]
            box=current.get(target)
            x,y=s["point"]
            if shift is None or math.hypot(*shift)>4 or not (80<x<frame.shape[1]-80 and 100<y<frame.shape[0]-80):
                s["stable"]=False
            if box:
                point=int(box["aimX"]),int(box["aimY"])
                delta=math.dist(point,(x,y))
                if delta>65 or (s["targetKind"]=="motion" and delta>9):
                    s["stable"]=False
                s["point"]=point
                s["missing"]=0
                bar=box.get("barPixels")
                if bar is not None:
                    s["after"]=bar
                    s["samples"]+=1
                    if (s["before"] and 0<bar<=s["before"]-3 and delta<48 and age<=1.5):
                        if not s["hit"] or bar<s["damageWidth"]:
                            s["damageTile"]=self.crop(frame,point)
                            s["damageWidth"]=bar
                        s["hit"]=True
                        self.last_damage[target]=now
            else:
                s["missing"]+=1
                if any(math.dist((x,y),(b["aimX"],b["aimY"]))<60 for b in current.values()):
                    s["stable"]=False
            low=s["after"] is not None and 0<s["after"]<=9
            if (s["stable"] and low and s["missing"]>=3 and .8<=age<=2
                    and now-self.last_damage.get(target,-10)<2):
                self.finish(s,frame,"low_bar_lost",kill=True)
            elif age>=1.8:
                self.finish(s,frame,"timeout")
            else:
                continue
            del self.pending[target]
        self.last_damage={k:t for k,t in self.last_damage.items() if now-t<2}

    def finish(self,s,frame,reason,kill=False):
        if s["hit"]:
            outcome="hit"
        elif reason=="timeout" and s["stable"] and s["repeats"]>=2 and s["after"] is None and not s["missing"]:
            outcome="suspect"
        elif reason=="timeout" and s["samples"]>=2 and s["before"] and not s["missing"] and s["after"]==s["before"]:
            outcome="unchanged"
        else:
            outcome="unknown"
        hud=s.pop("hud")
        hud_after=s.pop("hudAfter",None)
        if s["hit"] and hud_after is not None and s["specialBefore"]-s["specialAfter"]>=3:
            s["specialDamage"]=True
            self.counts[s["special"]+"Damage"]+=1
        self.counts[outcome]+=1
        self.counts["kill"]+=int(kill)
        tile=s.pop("tile")
        damage=s.pop("damageTile",None)
        if damage is not None:
            s["after"]=s.pop("damageWidth")
        image=None
        if frame is not None or damage is not None:
            try:
                self.folder.mkdir(exist_ok=True)
                path=self.folder/f"shot_{s['id']%100:02d}.jpg"
                pair=np.hstack((tile,damage if damage is not None else self.crop(frame,s["point"])))
                if hud:
                    both=np.vstack((hud[3],hud_after if hud_after is not None else np.zeros_like(hud[3])))
                    pair=np.vstack((pair,cv2.resize(both,(320,50),interpolation=cv2.INTER_AREA)))
                cv2.putText(pair,f"#{s['id']} {outcome}"+(" kill?" if kill else ""),(4,154),0,.45,(255,255,255),1)
                ok,data=cv2.imencode(".jpg",pair)
                if ok:
                    temp=path.with_suffix(".tmp")
                    temp.write_bytes(data.tobytes())
                    os.replace(temp,path)
                    image=path.name
            except (OSError,cv2.error):
                pass
        self.last=dict(**s,outcome=outcome,killLikely=kill,reason=reason,image=image)
        log_event("audit","shot_result",**self.last)

    def interrupt(self):
        for s in self.pending.values():
            self.finish(s,None,"interrupted")
        self.pending.clear()
        self.wait_since=None
        self.target_wait=0
        self.seen.clear()
        self.last_damage.clear()

    def summary(self):
        return dict(**self.counts,targetWait=self.target_wait,pending=len(self.pending),last=self.last)
