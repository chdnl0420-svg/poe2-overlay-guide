import math
import os
from datetime import datetime

import cv2
import numpy as np

import json
from .state import log_event, read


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
            if kind=="boss":
                title=cv2.inRange(hsv[9:20,44:396],(6,70,100),(37,255,255))
            return kind,round(length/width*100),title,hud.copy()
    return None


class BossPolicy:
    """A death suggests a timing change, never an executable patch."""
    def __init__(self,root):
        self.path=root/"boss_policy.json"
        rules=read(self.path).get("rules")
        self.rules=[r for r in rules if isinstance(r,dict) and isinstance(r.get("title"),str)
                    and len(r["title"])==968 and all(c in "0123456789abcdef" for c in r["title"])
                    and isinstance(r.get("kind"),str) and "zone" in r and r.get("lead") in (.1,.16)] if isinstance(rules,list) else []
        self.pending=None
        self.samples=[]

    @staticmethod
    def same(rule,zone,title):
        if rule["zone"]!=zone:
            return False
        return title.shape==(11,352) and cv2.countNonZero(title)>=26 and rule["title"]==np.packbits(title>0).tobytes().hex()

    def match(self,zone,bar):
        if zone and bar and bar[0]=="boss":
            return {r["kind"]:r["lead"] for r in self.rules
                    if self.same(r,zone,bar[2])}
        return {}

    def observe(self,zone,bar,kind,hp,now):
        if not zone or not bar or bar[0]!="boss":
            return
        if self.samples and not self.same(self.samples[-1],zone,bar[2]):
            self.samples.clear()
        self.samples=self.samples[-11:]+[dict(zone=zone,title=np.packbits(bar[2]>0).tobytes().hex(),
                                             kind=kind,hp=hp,t=now)]

    def learn(self,now):
        if len(self.samples)<2:
            return False
        end=self.samples[-1]
        for a,b in reversed(list(zip(self.samples,self.samples[1:]))):
            if (not 0<=now-a["t"]<=3 or b["t"]-a["t"]>.85 or a["hp"]-b["hp"]<.07
                    or a["kind"] not in ("charge","projectile","circle","expanding","line","cone","ground")
                    or a["zone"]!=b["zone"] or a["zone"]!=end["zone"]):
                continue
            if a["title"]==b["title"]==end["title"]:
                self.pending=dict(a,id=str(int(now*1000)),drop=round(a["hp"]-b["hp"],3))
                return True
        return False

    def apply(self,token,choice):
        p=self.pending
        if not p or p["id"]!=token or choice not in ("early","earlier","skip"):
            return False
        if choice!="skip":
            rule=dict(zone=p["zone"],title=p["title"],kind="circle" if p["kind"]=="expanding" else p["kind"],lead=.1 if choice=="early" else .16)
            rules=(self.rules+[rule])[-64:]
            try:
                temp=self.path.with_suffix(".tmp")
                temp.write_text(json.dumps(dict(rules=rules)),encoding="utf8")
                if read(temp).get("rules")!=rules:
                    return False
                temp.replace(self.path)
            except OSError:
                return False
            self.rules=rules
        self.pending=None
        return True


UNCONFIRMED_REASONS = (
    "worker_http_error",
    "precheck_target_lost",
    "camera_shifted",
    "occluded_by_effect",
    "offscreen_exit",
    "no_hp_baseline",
    "corpse_suspect",
    "frozen_preserved",
    "superseded",
    "interrupted",
    "short_track",
    "inconclusive_bar",
)


class PlayAudit:
    def __init__(self,root):
        self.folder=root/"combat_evidence"
        self.encounters=root/"encounters"
        self.last_encounter={}
        self.pending={}
        self.counts=dict(hit=0,kill=0,suspect=0,unknown=0,unchanged=0,detected=0,
                         rareShots=0,rareDamage=0,bossShots=0,bossDamage=0,
                         input_accepted=0,cast_confirmed=0,hit_confirmed=0,
                         damage_confirmed=0,kill_confirmed=0,unconfirmed=0)
        self.unconfirmed_reasons={r:0 for r in UNCONFIRMED_REASONS}
        self.escapes=[]
        self.last_escape=None
        self.counts.update(escapeChecked=0,escapeDamage=0,escapeClear=0,escapeInside=0)
        self.seen=set()
        self.quest=None
        self.anchor=None
        self.reason=""
        self.last=None
        self.serial=0
        self.wait_since=None
        self.target_wait=0
        self.last_damage={}
        self.last_ice_damage_ts=-math.inf
        self.corpse_zones={}

    def replan_due(self,now):
        if self.reason not in ("loop","no_path") or now < self.next_replan:
            return False
        if self.reason=="no_path" and (self.blocked is None or now-self.blocked<30):
            return False
        self.next_replan=now+30
        return True

    def progress(self,zone,goal,now,position,mode,no_path,stage_id=None):
        quest_key=(zone,stage_id if stage_id is not None else goal)
        if self.quest!=quest_key:
            self.quest=quest_key
            self.next_replan=now
            self.started=self.moved=now
            self.anchor=None
            self.blocked=None
            payload=dict(zone=zone,goal=goal)
            if stage_id is not None:
                payload["stageId"]=stage_id
            log_event("audit","objective",**payload)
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
        if stage_id is not None:
            report["stageId"]=stage_id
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

    def record_input_stage(self,target,skill,now,*,accepted=True,cast=False,reason="",point=None,cmd_seq=None):
        """워커 입력 수락(input_accepted) · 실제 발사(cast_confirmed) · 발사 전 실패(unconfirmed)를 분리 집계합니다."""
        if not accepted:
            norm_reason=self._normalize_unconfirmed_reason(reason or "worker_http_error")
            self.counts["unconfirmed"]+=1
            self.unconfirmed_reasons[norm_reason]=self.unconfirmed_reasons.get(norm_reason,0)+1
            log_event("audit","shot_stage",stage="unconfirmed",reason=norm_reason,target=target,
                      skill=skill,point=point,cmdSeq=cmd_seq)
            return "unconfirmed"
        self.counts["input_accepted"]+=1
        if cast:
            self.counts["cast_confirmed"]+=1
            s=self.pending.get(target)
            if s is not None:
                s["castConfirmed"]=True
                if cmd_seq is not None:
                    s["cmdSeq"]=cmd_seq
        return "cast_confirmed" if cast else "input_accepted"

    def confirm_cast(self,target=None,*,cmd_seq=None):
        """스킬 쿨다운 진입·마나 감소·워커 iceHeld/channelHeld=True 확인 시 실제 발사(cast_confirmed)로 승격합니다."""
        s=self.pending.get(target) if target is not None else None
        if s is not None:
            if not s.get("castConfirmed"):
                s["castConfirmed"]=True
                self.counts["cast_confirmed"]+=1
            if cmd_seq is not None:
                s["cmdSeq"]=cmd_seq
        else:
            self.counts["cast_confirmed"]+=1

    def is_corpse_suppressed(self,point,now,radius=36.0):
        """사체 의심(corpse_suspect)으로 판정된 월드/화면 보정 좌표 반경 내 재공격 억제 여부를 반환합니다."""
        if point is None or not self.corpse_zones:
            return False
        px,py=float(point[0]),float(point[1])
        expired=[k for k,v in self.corpse_zones.items() if now>=v["until"]]
        for k in expired:
            self.corpse_zones.pop(k,None)
        return any(math.hypot(px-v["x"],py-v["y"])<=float(v.get("radius",radius)) for v in self.corpse_zones.values())

    def clear_corpse_suppression_near(self,point,radius=42.0):
        """같은 자리에 독립적인 새 적(실제 체력바 등)이 등장했을 때 사체 억제를 즉시 해제합니다."""
        if point is None or not self.corpse_zones:
            return
        px,py=float(point[0]),float(point[1])
        for k in [k for k,v in self.corpse_zones.items() if math.hypot(px-v["x"],py-v["y"])<=radius]:
            self.corpse_zones.pop(k,None)

    def _shift_corpse_zones(self,shift):
        if not shift or not self.corpse_zones:
            return
        dx,dy=float(shift[0]),float(shift[1])
        if not (math.isfinite(dx) and math.isfinite(dy)):
            return
        for v in self.corpse_zones.values():
            v["x"]+=dx
            v["y"]+=dy

    @staticmethod
    def _normalize_unconfirmed_reason(reason):
        r=str(reason or "").strip()
        low=r.lower()
        if "http" in low or "no_worker" in low or "worker" in low or "timeout_http" in low:
            return "worker_http_error"
        if "target_lost" in low or "lock_lost" in low or "stale_frame" in low:
            return "precheck_target_lost"
        if "camera" in low or "origin_changed" in low:
            return "camera_shifted"
        if "occlud" in low or "effect" in low:
            return "occluded_by_effect"
        if "offscreen" in low or "outside" in low:
            return "offscreen_exit"
        if "corpse" in low or "suspect" in low:
            return "corpse_suspect"
        if "frozen" in low:
            return "frozen_preserved"
        if "no_baseline" in low or "no_hp" in low:
            return "no_hp_baseline"
        if r in UNCONFIRMED_REASONS:
            return r
        return "inconclusive_bar"

    def shot(self,frame,box,skill,now,*,cast_confirmed=True,cmd_seq=None):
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
        self.counts["input_accepted"]+=1
        if cast_confirmed:
            self.counts["cast_confirmed"]+=1
        bar=box.get("barPixels")
        if bar is not None and bar>0:
            self.clear_corpse_suppression_near(point)
        hud=special_bar(frame)
        if hud:
            self.counts[hud[0]+"Shots"]+=1
        is_ice=any(tok in str(skill or "").lower() for tok in ("ice","frost","freez","glacial","arctic","rmb"))
        self.pending[target]=dict(special=hud[0] if hud else None,specialBefore=hud[1] if hud else None,
            specialAfter=None,specialDamage=False,hud=hud,id=self.serial,target=target,skill=skill,targetKind=box["kind"],
            before=bar,after=bar,point=point,sent=now,stable=True,missing=0,samples=0,
            bossFocus="bossTitle" in box, hit=False,damageConfirmed=False,castConfirmed=bool(cast_confirmed),
            cmdSeq=cmd_seq,isIce=is_ice,cameraShifted=False,offscreenExit=False,occludedByEffect=False,
            wasFrozen=bool(box.get("frozen")),repeats=repeats,tile=self.crop(frame,point))

    def observe(self,frame,boxes,now,shift,*,effects=None):
        self._shift_corpse_zones(shift)
        current={b["trackId"]:b for b in boxes if not b.get("misses")}
        self.counts["detected"]+=len(current.keys()-self.seen)
        self.seen.update(current)
        if len(self.seen)>4096:
            self.seen=set(list(self.seen)[-2048:])|set(current.keys())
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
            s["observedMs"]=round(age*1000)
            if age<.12:
                continue
            if hud and s["special"]==hud[0] and age<=1.5:
                first=s["hud"][2]
                overlap=2*cv2.countNonZero(first & hud[2])/(cv2.countNonZero(first)+cv2.countNonZero(hud[2]))
                if overlap>=.65 and (s["specialAfter"] is None or hud[1]<s["specialAfter"]):
                    s["specialAfter"]=hud[1]
                    s["hudAfter"]=hud[3]
                    if s["bossFocus"] and overlap>=.80 and hud[1]<s["specialBefore"]:
                        s["hit"]=True
                        if s["specialBefore"]-hud[1]>=1:
                            s["damageConfirmed"]=True
                            if s.get("isIce"):
                                self.last_ice_damage_ts=now
                        s["damageTile"]=self.crop(frame,s["point"])
                        s["damageWidth"]=None
            box=current.get(target)
            x,y=s["point"]
            h_img,w_img=frame.shape[:2]
            if shift is None or math.hypot(*shift)>4:
                s["stable"]=False
                s["cameraShifted"]=True
            if not (80<x<w_img-80 and 100<y<h_img-80):
                s["stable"]=False
                s["offscreenExit"]=True
            if box:
                point=int(box["aimX"]),int(box["aimY"])
                delta=math.dist(point,(x,y))
                if delta>65 or (s["targetKind"]=="motion" and delta>9):
                    s["stable"]=False
                s["point"]=point
                s["missing"]=0
                if box.get("frozen"):
                    s["wasFrozen"]=True
                bar=box.get("barPixels")
                if bar is not None:
                    s["after"]=bar
                    s["samples"]+=1
                    if (s["before"] and 0<bar<=s["before"]-3 and delta<48 and age<=1.5):
                        if not s["hit"] or (s.get("damageWidth") is not None and bar<s["damageWidth"]):
                            s["damageTile"]=self.crop(frame,point)
                            s["damageWidth"]=bar
                        s["hit"]=True
                        s["damageConfirmed"]=True
                        self.last_damage[target]=now
                        if s.get("isIce"):
                            self.last_ice_damage_ts=now
            else:
                s["missing"]+=1
                if effects and any(
                    (ef.get("x",0)-18)<=x<=(ef.get("x",0)+ef.get("w",0)+18)
                    and (ef.get("y",0)-18)<=y<=(ef.get("y",0)+ef.get("h",0)+18)
                    for ef in effects
                ):
                    s["occludedByEffect"]=True
                if any(math.dist((x,y),(b["aimX"],b["aimY"]))<60 for b in current.values()):
                    s["stable"]=False
            low=s["after"] is not None and 0<s["after"]<=9
            # 동결(wasFrozen)·일시 이펙트 가림(occludedByEffect)·화면 밖 이탈(offscreenExit)·카메라 급이동(cameraShifted)은
            # 절대 kill_confirmed로 집계하지 않고, 직전 실제 피해 근거가 있던 화면 내 표적의 저체력 연속 소실만 처치로 확정!
            can_confirm_kill=(
                s["stable"]
                and not s.get("cameraShifted")
                and not s.get("offscreenExit")
                and not s.get("occludedByEffect")
                and not (s.get("wasFrozen") and not s.get("damageConfirmed"))
            )
            if (can_confirm_kill and low and s["missing"]>=3 and .8<=age<=2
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
        s.setdefault("observedMs",0)
        evidence=outcome
        unconfirmed_reason=None
        if outcome=="hit":
            stage="kill_confirmed" if kill else ("damage_confirmed" if s.get("damageConfirmed",True) else "hit_confirmed")
        elif outcome=="suspect":
            stage="unconfirmed"
            unconfirmed_reason="corpse_suspect"
            evidence="corpse_suspect"
            pt=s.get("point")
            if pt is not None:
                self.corpse_zones[s["target"]]=dict(x=float(pt[0]),y=float(pt[1]),radius=38.0,until=float(s["sent"])+4.3)
        elif outcome=="unchanged":
            stage="unconfirmed"
            unconfirmed_reason="inconclusive_bar"
        else:
            stage="unconfirmed"
            if reason!="timeout":
                evidence=reason
                unconfirmed_reason=reason if reason in ("superseded","interrupted") else self._normalize_unconfirmed_reason(reason)
            elif s.get("cameraShifted"):
                evidence="target_lost"
                unconfirmed_reason="camera_shifted"
            elif s.get("offscreenExit") and s["missing"]:
                evidence="target_lost"
                unconfirmed_reason="offscreen_exit"
            elif s.get("occludedByEffect") and s["missing"]:
                evidence="target_lost"
                unconfirmed_reason="occluded_by_effect"
            elif s.get("wasFrozen") and s["missing"]:
                evidence="target_lost"
                unconfirmed_reason="frozen_preserved"
            elif s["missing"]:
                evidence="target_lost"
                unconfirmed_reason="precheck_target_lost" if s["samples"]==0 else "offscreen_exit"
            elif s["before"] is None:
                evidence="no_baseline"
                unconfirmed_reason="no_hp_baseline"
            elif s["samples"]<2:
                evidence="short_track"
                unconfirmed_reason="short_track"
            else:
                evidence="inconclusive_bar"
                unconfirmed_reason="inconclusive_bar"
        s["evidence"]=evidence
        s["stage"]=stage
        s["unconfirmedReason"]=unconfirmed_reason
        hud=s.pop("hud")
        hud_after=s.pop("hudAfter",None)
        if s["hit"] and hud_after is not None and s["specialBefore"]-s["specialAfter"]>=(1 if s["bossFocus"] else 3):
            s["specialDamage"]=True
            s["damageConfirmed"]=True
            self.counts[s["special"]+"Damage"]+=1
        self.counts[outcome]+=1
        self.counts["kill"]+=int(kill)
        if outcome=="hit":
            self.counts["hit_confirmed"]+=1
            if s.get("damageConfirmed",True):
                self.counts["damage_confirmed"]+=1
            if kill:
                self.counts["kill_confirmed"]+=1
        else:
            self.counts["unconfirmed"]+=1
            if unconfirmed_reason:
                self.unconfirmed_reasons[unconfirmed_reason]=self.unconfirmed_reasons.get(unconfirmed_reason,0)+1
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

    def escape(self,frame,action,threat,hp,now):
        self.escapes.append(dict(action=action,threat=threat,hp=hp,minimum=hp,sent=now,
                                 before=frame.copy(),position="unknown",clearFrames=0,observedMs=0,frames=0,matchedFrames=0))

    def check_escape(self,frame,patterns,group,boxes,hp,now):
        if not self.escapes:
            return
        h,w=frame.shape[:2]
        center=(w*.5,h*.47)
        for e in self.escapes[:]:
            age=now-e["sent"]
            e["frames"]+=1
            e["observedMs"]=round(age*1000)
            e["lastHp"]=hp
            e["minimum"]=min(hp,e["minimum"])
            if age<.35:
                continue
            if age<=1.8:
                relevant=[p for p in patterns if p.kind==e["threat"]]
                if relevant:
                    inside=any(cv2.pointPolygonTest(p.area,center,True)>=-h*.038 for p in relevant)
                elif e["threat"]=="surrounded" and boxes:
                    inside=bool(group)
                    if group:
                        hull=cv2.convexHull(np.float32(group))
                        distance=cv2.pointPolygonTest(hull,center,True)
                        e["packDistance"]=round(distance,1)
                        e["packCount"]=len(group)
                        if distance < -h*.038:
                            e["position"]="one_sided_pack"
                            e["clearFrames"]=0
                            e["after"]=frame.copy()
                            inside=None
                else:
                    inside=None
                if inside is not None:
                    e["matchedFrames"]+=1
                    e["clearFrames"]=0 if inside else e["clearFrames"]+1
                    e["position"]="inside" if inside else "clear" if e["clearFrames"]>=2 else "unknown"
                    e["after"]=frame.copy()
            if age<1.15:
                continue
            self.escapes.remove(e)
            e["evidence"]=e["position"]
            if e["position"]=="unknown":
                e["evidence"]=("single_clear_frame" if e["matchedFrames"] else
                               "frame_gap" if age>1.8 else
                               "hp_only" if e["threat"] in ("retreat","hp_drop") else "threat_lost")
            before,after=e.pop("before"),e.pop("after",frame)
            e["hpDrop"]=round(e["hp"]-e["minimum"],3)
            self.counts["escapeDamage"]+=int(e["hpDrop"]>=.07)
            self.counts["escapeClear"]+=int(e["position"]=="clear")
            self.counts["escapeInside"]+=int(e["position"]=="inside")
            self.counts["escapeChecked"]+=1
            folder=self.folder.parent/"escape_evidence"
            try:
                folder.mkdir(exist_ok=True)
                path=folder/f"escape_{int(e['sent']*1000)}.jpg"
                if cv2.imwrite(str(path),np.hstack((before,after)),[cv2.IMWRITE_JPEG_QUALITY,89]):
                    e["image"]=path.name
                    for old in sorted(folder.glob("escape_*.jpg"))[:-60]:
                        old.unlink(missing_ok=True)
            except (OSError,cv2.error):
                pass
            self.last_escape=e
            log_event("audit","escape_result",**e)

    def interrupt(self):
        for e in self.escapes:
            e.pop("before")
            e.pop("after",None)
            log_event("audit","escape_interrupted",**e,evidence="interrupted",hpDrop=round(e["hp"]-e["minimum"],3))
        self.escapes.clear()
        for s in self.pending.values():
            self.finish(s,None,"interrupted")
        self.pending.clear()
        self.wait_since=None
        self.target_wait=0
        self.seen.clear()
        self.last_damage.clear()

    def summary(self):
        return dict(**self.counts,unconfirmedReasons=dict(self.unconfirmed_reasons),
                    lastIceDamageTs=(self.last_ice_damage_ts if math.isfinite(self.last_ice_damage_ts) else None),
                    corpseZones=len(self.corpse_zones),
                    lastEscape=self.last_escape,targetWait=self.target_wait,pending=len(self.pending),last=self.last)
