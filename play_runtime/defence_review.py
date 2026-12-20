"""Read-only gear observations for the app's Gemini session."""
import base64
import json
import re
import time
import uuid

import cv2

from . import poe2_local_reflex_bot as bot
from .panels import close_point, same_gear, passive_text
from .skill_bar import CONFIG
from .state import read, log_event
from ui_header_detector import detect_ui_headers


def resistance_rows(rows):
    pairs=[]
    for row in sorted(rows,key=lambda r:r["y"]):
        match=re.fullmatch(r"([+-]?\d+)%\(최대(\d+)%\)",row["text"].replace(" ",""))
        if match:
            pairs.append(tuple(map(int,match.groups())))
    if len(pairs)==4:
        return [n for n,_ in pairs[:3]],[cap for _,cap in pairs[:3]]


def dodge_profile(text):
    # Base cooldown by level, https://poe2db.tw/us/Shadowstep
    joined="".join(text).replace(" ","")
    unknown=dict(mode="unknown",interval=2.2)
    if "장화" not in text[:5]:
        return unknown
    match=re.search(r"(\d+)레벨그림자걸음",joined)
    if match:
        level=int(match[1])
        intervals=(6,5.8,5.8,5.6,5.6,5.4,5.4,5.2,5.2,5,5,4.8,4.8,4.6,4.6,4.4,4.4,4.2,4.2,4)
        if 1<=level<=len(intervals):
            return dict(mode="shadowstep",level=level,interval=intervals[level-1])
    if len(text)<5 or any(k in joined for k in ("그림자걸음","밤의방랑자","스킬부여","점멸","구르기")):
        return unknown
    return dict(mode="roll",interval=.7)


def refresh_dodge(root):
    path=root/"defence_inventory.jpg"
    if not path.is_file():
        return
    image=cv2.imread(str(path))
    if image is None:
        return
    h,w=image.shape[:2]
    rows=passive_text(image[round(h*.031):round(h*.434),round(w*.619):round(w*.858)])
    profile=dodge_profile([row["text"] for row in sorted(rows,key=lambda r:r["y"])])
    profile["observed"]=path.stat().st_mtime
    if bot.write_json_safe(root/"dodge_profile.json",profile):
        log_event("session","dodge_profile",**profile)


def verify_defence(root,args):
    stats=cv2.imread(str(root/"defence_character.jpg"))
    inventory=cv2.imread(str(root/"defence_inventory.jpg"))
    if stats is None or inventory is None:
        return None
    h,w=stats.shape[:2]
    values=resistance_rows(passive_text(stats[h//5:4*h//5,w//4:round(w*.35)]))
    if not values:
        return None
    h,w=inventory.shape[:2]
    tooltip=passive_text(inventory[round(h*.031):round(h*.434),round(w*.619):round(w*.858)])
    text=[row["text"] for row in sorted(tooltip,key=lambda r:r["y"])]
    if len(text)<3 or "장화" not in text[:5]:
        return None
    if "저항" in " ".join(text) and not any(args.get("equipped") or []):
        return None
    total,caps=values
    return dict(args,total=total,caps=caps,boots=text[0])


def panel_x(frame,panel):
    if frame is None or frame.shape[:2]!=(576,960):
        return None
    panels=detect_ui_headers(frame).visible_panels
    if panel=="inventory":
        return (938,51) if panels=={"inventory"} and close_point(frame,938,51) else None
    if panels=={"stash"} and close_point(frame,327,51):
        labels={r["text"].replace(" ","") for r in passive_text(frame[65:445,:330])}
        if "저항" in labels and len(labels & {"격노","회피","플라스크","상태이상보호","방어도"})>=2:
            return 327,51
    if panels-{"character"}:
        return None
    # Character sheet can be on either side depending on panel layout.
    points=[p for p in ((327,51),(938,51)) if close_point(frame,*p)]
    return points[0] if len(points)==1 else None


class PendingReview:
    def __init__(self):
        self.pending=False
        self.next_try=0
        self.attempts=0
        self.recover=False
        self.full_set=False

    def restore(self,root):
        try:
            with (root/"session.jsonl").open("rb") as stream:
                stream.seek(max(0,stream.seek(0,2)-16384))
                events=[json.loads(line) for line in stream.read().splitlines()[-4:]]
            failed,attempt,end=events[-3:]
            self.recover=bool(end.get("resume") and end["event"]=="end"
                       and failed["event"]=="defence_close_unverified" and failed.get("panel")=="character"
                       and attempt["event"]=="defence_attempt" and attempt.get("pending")
                       and failed["pid"]==attempt["pid"]==end["pid"])
            self.pending=self.recover
        except (KeyError,ValueError,OSError):
            return

    def request(self):
        if not self.pending:
            self.pending=True
            self.attempts=0
            log_event("session","defence_requested")

    def poll(self,app,now):
        if not self.pending or now<self.next_try or app.stop.is_set() or app.busy():
            return None
        state=read(app.root/"reflex_bot_status.json")
        recovery=self.recover and state.get("mode")=="UI_OPEN_SAFE_PAUSE"
        if not recovery and (state.get("mode")!="MOVE" or state.get("detectedMonsters") or state.get("bossPattern")
                or state.get("lastHpRatio",0)<.85):
            return None
        self.next_try=now+30
        self.attempts+=1
        result=inspect(app,recover=recovery,full_set=True) if self.full_set else inspect(app,recover=True) if recovery else inspect(app)
        if result:
            self.recover=False
        self.pending=not result and self.attempts<4
        log_event("session","defence_attempt",attempt=self.attempts,success=bool(result),pending=self.pending)
        return result


def inspect(app,recover=False,full_set=False):
    state=read(app.root/"reflex_bot_status.json")
    if app.busy() or app.stop.is_set() or (not recover and (state.get("mode")!="MOVE" or state.get("detectedMonsters")
            or state.get("bossPattern") or state.get("lastHpRatio",0)<.85)):
        return None
    try:
        config=CONFIG.read_text(encoding="utf8",errors="ignore")
    except OSError:
        return None
    if not all(set(re.findall(r"^open_"+name+r"_panel=(\d+)\s*$",config,re.M))=={key}
               for name,key in (("character","67"),("inventory","73"))):
        return None
    app.review_until=time.monotonic()+(30 if full_set else 12)
    token=uuid.uuid4().hex[:10]
    parts=[]
    def capture():
        if app.manual or app.stop.is_set() or not app.ready():
            return None,None
        return app.capture()

    def close(panel):
        for _ in range(3):
            shot,frame=capture()
            point=panel_x(frame,panel)
            if not point:
                if frame is not None and not close_point(frame,938,51) and not close_point(frame,327,51) and not detect_ui_headers(frame).visible_panels and not bot.detect_any_ui_panel_open_bgr(frame):
                    return True
                if app.stop.wait(.12):
                    break
                continue
            def guard(action,args):
                if not app.ready() or app.manual or app.stop.is_set() or not bot.game_window_matches(shot):
                    return {"ok":False}
                if action=="click" and panel_x(capture()[1],panel)!=point:
                    return {"ok":False}
                return bot.call_worker(action,args)
            bot.smooth_click(guard,*bot.img_to_screen_xy(*point,shot),native=True)
            if app.stop.wait(.28):
                break
        return False

    try:
        for _ in range(15):
            if app.stop.wait(.08) or app.manual:
                return None
            if app.ready():
                break
        for panel in ("character","inventory"):
            log_event("session","defence_stage",panel=panel,stage="check_field")
            shot,frame=capture()
            if recover and panel=="character":
                if not panel_x(frame,panel):
                    return None
            else:
                if (frame is None or not app.safe_field(frame) or not bot.game_window_matches(shot)
                        or detect_ui_headers(frame).visible_panels):
                    return None
                log_event("session","defence_stage",panel=panel,stage="opening")
                if not bot.call_worker("game_panel",{"panel":panel}).get("ok"):
                    return None
            try:
                if app.stop.wait(.45):
                    return None
                shot,frame=capture()
                if not panel_x(frame,panel):
                    if frame is not None:
                        cv2.imwrite(str(app.root/("defence_unreadable_"+panel+".jpg")),frame)
                    log_event("session","defence_panel_unreadable",panel=panel)
                    return None
                if panel=="inventory":
                    if app.gear_reference is not None and not same_gear(app.gear_reference,frame):
                        return None
                    if full_set:
                        from .gear_advice import SLOTS
                        for slot,point in SLOTS.items():
                            if slot=="boots":
                                continue
                            if app.manual or app.stop.is_set() or not app.ready() or not bot.game_window_matches(shot):
                                return None
                            pos=bot.img_to_screen_xy(*point,shot)
                            if bot.smooth_move_cursor(bot.call_worker,*pos,native=True)!=pos or app.stop.wait(.45):
                                return None
                            detail=bot.call_worker("screenshot",dict(hwnd=shot["gameHwnd"],gemDetail=True,inlineImage=False),timeout=1.3)
                            if not detail.get("ok") or not bot.game_window_matches(shot):
                                return None
                            photo=cv2.imread(detail["path"])
                            if photo is None:
                                return None
                            jpg=cv2.imencode(".jpg",photo,[cv2.IMWRITE_JPEG_QUALITY,93])[1].tobytes()
                            (app.root/("defence_"+slot+".jpg")).write_bytes(jpg)
                            parts.extend([{"text":slot},{"inlineData":{"mimeType":"image/jpeg","data":base64.b64encode(jpg).decode("ascii")}}])
                        parts.append({"text":"boots"})
                    # Hover only. The boot slot is never a click target.
                    dest=bot.img_to_screen_xy(854,220,shot)
                    if bot.smooth_move_cursor(bot.call_worker,*dest,native=True)!=dest or app.stop.wait(.42):
                        return None
                if not app.ready() or not bot.game_window_matches(shot):
                    return None
                log_event("session","defence_stage",panel=panel,stage="detail")
                detail=bot.call_worker("screenshot",dict(hwnd=shot["gameHwnd"],gemDetail=True,inlineImage=False),timeout=1.3)
                if panel=="inventory":
                    neutral=bot.img_to_screen_xy(480,268,shot)
                    if bot.smooth_move_cursor(bot.call_worker,*neutral,native=True)!=neutral or app.stop.wait(.3):
                        return None
                _,after=capture()
                if not detail.get("ok") or not panel_x(after,panel):
                    return None
                if panel=="inventory" and not same_gear(frame,after):
                    return None
                image=cv2.imread(detail["path"])
                if image is None:
                    return None
                ok,jpg=cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,93])
                if not ok:
                    return None
                (app.root/("defence_"+panel+".jpg")).write_bytes(jpg.tobytes())
                parts.append({"inlineData":{"mimeType":"image/jpeg","data":base64.b64encode(jpg).decode("ascii")}})
            finally:
                closed=close(panel)
                if not closed:
                    log_event("session","defence_close_unverified",panel=panel)
                    if panel=="inventory":
                        app.inventory_opened=True
            if not closed:
                if full_set and panel=="inventory" and len(parts)==13:
                    log_event("session","loadout_captured",id=token,closePending=True)
                    return token,parts
                return None
            for _ in range(10):
                if read(app.root/"reflex_bot_status.json").get("mode")=="MOVE":
                    break
                if app.stop.wait(.12):
                    return None
        refresh_dodge(app.root)
        log_event("session","defence_captured",id=token)
        return token,parts
    finally:
        app.review_until=time.monotonic()+.5
