import math
import time

import cv2

from ui_header_detector import detect_ui_headers
from . import vision_io_core as bot
from .panels import close_point, marsh_camp, passive_text, service_label
from .poe2_quest_goal_matcher import normalize_ko_text, _match_local_labels
from .state import read,log_event


def town_marker(frame):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    points=[]
    for c in cv2.findContours(cv2.Canny(gray,95,190),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(c)
        if not (18<=w<=30 and abs(w-h)<=3 and 45<x<885 and 76<y<445):
            continue
        if len(cv2.approxPolyDP(c,2,True))!=4 or cv2.contourArea(c)<.71*w*h:
            continue
        point=x+w//2,y+h//2
        if not any(math.dist(point,other)<4 for other in points):
            points.append(point)
    return points[0] if len(points)==1 else None


def destination_visible(frame,name,point,trade=False):
    x,y=point
    if trade:
        for offset in (20,19,21):
            area=frame[y+offset:y+offset+32,max(0,x-129):x+129]
            if area.size==0:
                continue
            for channel,threshold in ((1,95),(2,110)):
                binary=cv2.threshold(area[:,:,channel],threshold,255,cv2.THRESH_BINARY_INV)[1]
                rows=passive_text(cv2.cvtColor(binary,cv2.COLOR_GRAY2BGR))
                if any(normalize_ko_text(row["text"])==normalize_ko_text(name) for row in rows):
                    return True
        return False
    lines=passive_text(frame[max(20,y-210):y+66,max(0,x-200):x+200])
    return any(normalize_ko_text(r["text"])==normalize_ko_text(name) for r in lines)


def waypoint_name(frame,verified=None):
    labels=_match_local_labels(frame)[1]
    for row in labels:
        if row["text"]!="거점":
            continue
        x=row["x"]+row["w"]//2
        y=row["y"]+row["h"]//2
        if not 65<x<895 or not 95<y<444:
            continue
        blue=cv2.inRange(cv2.cvtColor(frame[y-50:y+50,x-60:x+60],cv2.COLOR_BGR2HSV),(94,70,115),(130,255,255))
        blue_px=cv2.countNonZero(blue)
        if blue_px<=420:
            continue
        if verified is not None:
            if math.dist(verified,(x,y))<=3:
                return x,y
            continue
        if row["score"]>=.72 or (row["score"]>=.56 and blue_px>=1200) or any(normalize_ko_text(t["text"])=="거점" for dy in (0,1,-1) for t in passive_text(frame[y-15+dy:y+15+dy,x-36:x+36])):
            return x,y
    # Fallback: locate blue waypoint pillar blob and match waypoint label template locally
    fh,fw=frame.shape[:2]
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(94,70,115),(130,255,255))
    num,_,stats,centroids=cv2.connectedComponentsWithStats(mask)
    tpl=None
    try:
        from .poe2_quest_goal_matcher import _label_features
        feats=_label_features()
        if isinstance(feats,dict):
            tpl=feats.get("waypoint")
    except Exception:
        tpl=None
    if tpl is not None:
        forbidden=("체크포인트","보관함","작업대","상인","차원문")
        for i in range(1,num):
            x1,y1,bw,bh,area=stats[i]
            if area<1500 or bw<30 or bh<50:
                continue
            cx,cy=int(round(centroids[i][0])),int(round(centroids[i][1]))
            if not (65<cx<895 and 95<cy<444):
                continue
            ry1,ry2=max(0,y1-20),min(fh,y1+bh+35)
            rx1,rx2=max(0,x1-30),min(fw,x1+bw+30)
            crop=frame[ry1:ry2,rx1:rx2]
            if tpl.ndim==2:
                src=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
            else:
                src=crop
            th,tw=tpl.shape[:2]
            if src.shape[0]<th or src.shape[1]<tw:
                continue
            res=cv2.matchTemplate(src,tpl,cv2.TM_CCOEFF_NORMED)
            _,max_val,_,max_loc=cv2.minMaxLoc(res)
            if max_val<0.52:
                continue
            wx=rx1+max_loc[0]+tw//2
            wy=ry1+max_loc[1]+th//2
            if not (65<wx<895 and 95<wy<444):
                continue
            if verified is not None and math.dist(verified,(wx,wy))>6:
                continue
            try:
                nearby=passive_text(frame[max(0,wy-20):min(fh,wy+20),max(0,wx-50):min(fw,wx+50)])
            except Exception:
                nearby=[]
            if any(any(bad in normalize_ko_text(t.get("text","")) for bad in forbidden) for t in nearby):
                continue
            return wx,wy
    return None


def same_waypoint(frame,point):
    return waypoint_name(frame,verified=point) is not None


def prompt(app,info,now):
    target=info.get("farmDestination")
    if not target or info.get("resting") or app.manual or app.storage or app.inventory_opened or app.passive_open or app.stop.is_set():
        return
    state=read(app.root/"reflex_bot_status.json")
    if state.get("mode") not in ("MOVE","UI_OPEN_SAFE_PAUSE") or state.get("detectedMonsters") or state.get("bossPattern"):
        return
    if now<app.farm_next:
        return
    app.farm_next=now+6
    app.review_until=now+5
    reset=bool(info.get("instanceResetNeeded"))
    msg="이전 사냥터 반복" if not info.get("farmReturning") else "원래 퀘스트 지역 복귀"
    return [{"text":f"{msg}. 목적지는 {target}만 허용됩니다. 새 인스턴스 필요={reset}. computer_farm으로 화면을 확인하고 한 단계씩 실행하세요. 필드에서는 귀환 포털 생성(portal), 마을 포털 입장(enter), 거점 열기(waypoint) 순서입니다. 순간이동 창에서 필요한 장을 선택(act1~act3)한 뒤 파란 거점에 hover로 이름을 확인하고 정확히 일치할 때 travel하세요. 새 인스턴스일 때만 new를 선택하세요. 확인 불가 시 close하세요. 좌표는 960×576입니다."}]


def step(app,action,x=None,y=None,*,trade_target=None,death_info=None):
    denied={"ok":False,"reason":"travel_unverified"}
    info=read(bot.STREAM_STATUS_FILE)
    target=trade_target or info.get("farmDestination")
    def still_due(current):
        return death_travel_due(current,app) and all(current.get(k)==death_info.get(k)
            for k in ("farmDestination","farmReturning","instanceResetNeeded"))
    if death_info and not still_due(info):
        return denied
    if trade_target:
        if app.storage!="purchase" or action not in ("waypoint","act1","act2","act3","hover","travel","close"):
            return denied
        info=dict(info,instanceResetNeeded=False)
    if not target or info.get("resting") or app.manual or (app.storage and not trade_target) or app.stop.is_set() or app.passive_open:
        return denied
    if info.get("instanceResetNeeded") and (not info.get("farmingFallback") or info.get("farmReturning") or target!=info.get("fallbackZone")):
        return denied
    app.review_until=time.monotonic()+4
    if not app.ready():
        return denied
    shot,f=app.capture()
    if f is None:
        return denied
    agent=read(app.root/"reflex_bot_status.json")
    zone=agent.get("currentZone") or ""
    reservation=getattr(app,"death_portal_wait",None) if death_info else None
    def town(z):
        low = (z or "").strip().lower()
        return not low or any(k in low for k in ("아르두라", "아르듀라", "야영지", "은신처", "encampment", "caravan", "hideout"))
    def map_open(v):
        return v is not None and detect_ui_headers(v).visible_panels=={"waypoint"} and close_point(v,612,32)
    def field(v):
        return app.safe_field(v) and not detect_ui_headers(v).visible_panels
    def valid():
        if death_info:
            latest=read(app.root/"reflex_bot_status.json")
            if reservation and (reservation is not getattr(app,"death_portal_wait",None)
                    or zone!=reservation[1] or latest.get("currentZone")!=zone
                    or time.monotonic()>=reservation[3]):
                return False
            if (not still_due(read(bot.STREAM_STATUS_FILE)) or (latest.get("lastHpRatio") or 0)<.8
                    or latest.get("mode") in ("COMBAT","EVADE") or latest.get("detectedMonsters")
                    or latest.get("bossPattern")):
                return False
        return (not app.manual and not app.stop.is_set() and app.ready() and bot.game_window_matches(shot)
                and (app.storage=="purchase" if trade_target else read(bot.STREAM_STATUS_FILE).get("farmDestination")==target))
    if agent.get("mode") in ("COMBAT","EVADE") or agent.get("detectedMonsters") or agent.get("bossPattern"):
        return denied
    if trade_target and not map_open(f) and action!="waypoint":
        return {"ok":False,"reason":"map_closed","instruction":"거점 창이 닫혀 있습니다. waypoint만 요청하고 새 화면을 확인하세요."}
    if trade_target and map_open(f):
        cv2.imwrite(str(app.root/"trade_waypoint.jpg"),f)
        if action=="travel" and not app.farm_hover:
            return {"ok":False,"reason":"hover_required","instruction":"먼저 hover를 요청하세요. 마을 아이콘을 자동으로 찾습니다."}
        if action=="waypoint":
            return {"ok":False,"reason":"map_open","instruction":f"거점 창이 열려 있습니다. {target}가 있는 장을 선택하고 파란 마을 거점에 hover를 요청하세요."}
    if action=="portal":
        if (town(zone) or not zone or not field(f) or not valid() or marsh_camp(f,zone)
                or agent.get("lastHpRatio",0)<.8 or service_label(f,"enter_portal",zone)):
            return denied
        return {"ok":bool(bot.call_worker("game_panel",{"panel":"town_portal"}).get("ok"))}
    ctrl=False
    if action in ("waypoint","enter"):
        locate=waypoint_name if action=="waypoint" else lambda v:service_label(v,"enter_portal",zone)
        if not field(f) or not (point:=locate(f)):
            return {"ok":False,"reason":"field_or_label_unverified","instruction":"현재 화면에서 거점 이름이 보이는지 확인하세요."}
        def _verify_enter(v):
            if not field(v):
                return False
            if action=="waypoint":
                return same_waypoint(v,point)
            found=locate(v)
            return found is not None and math.dist(found,point)<=10
        verify=_verify_enter
    elif action=="new":
        if not info.get("instanceResetNeeded") or type(x)!=int or type(y)!=int or not (130<x<830 and 90<y<470):
            return denied
        point=x,y
        def verify(v):
            lines=passive_text(v[30:512,95:865])
            return (any(normalize_ko_text(r["text"])==normalize_ko_text(target) for r in lines)
                    and any("인스턴스" in r["text"] for r in lines)
                    and any(normalize_ko_text(r["text"]) in ("신규","새로만들기","새로생성","새인스턴스","새로만들기신규")
                            and math.dist((r["x"]+95+r["w"]/2,r["y"]+30+r["h"]/2),point)<15 for r in lines))
    elif not map_open(f):
        return denied
    elif action in ("act1","act2","act3","close"):
        point={"act1":(438,53),"act2":(480,53),"act3":(522,53),"close":(612,32)}[action]
        verify=map_open
    elif action=="hover":
        marker=town_marker(f) if trade_target else None
        if marker:
            x,y=marker
        if type(x)!=int or type(y)!=int or not (45<x<908 and 76<y<469) or not valid():
            return denied
        patch=cv2.cvtColor(f[y-10:y+11,x-10:x+11],cv2.COLOR_BGR2HSV)
        if not marker and cv2.countNonZero(cv2.inRange(patch,(85,65,142),(132,255,255)))<10:
            return denied
        dest=bot.img_to_screen_xy(x,y,shot)
        if bot.smooth_move_cursor(bot.call_worker,*dest,native=True)!=dest or app.stop.wait(.33):
            return denied
        _,v=app.capture()
        ok=map_open(v) and destination_visible(v,target,(x,y),trade=bool(trade_target))
        app.farm_hover=(target,(x,y),time.monotonic()) if ok else None
        if trade_target:
            if v is not None:
                cv2.imwrite(str(app.root/"trade_hover.png"),v)
            log_event("session","trade_hover",target=target,matched=bool(ok),point=(x,y))
            return {"ok":bool(ok),"destination":target if ok else None,"instruction":"travel로 이동하세요." if ok else f"{target} 이름이 확인되지 않았습니다. 다른 마을 거점을 확인하세요."}
        return {"ok":bool(ok),"destination":target if ok else None}
    elif action=="travel" and app.farm_hover and app.farm_hover[0]==target and time.monotonic()-app.farm_hover[2]<20:
        point=app.farm_hover[1]
        ctrl=bool(info.get("instanceResetNeeded"))
        verify=lambda v:map_open(v) and destination_visible(v,target,point,trade=bool(trade_target))
    else:
        return denied
    if not verify(f) or not valid():
        return denied
    def guard(name,args):
        if not valid():
            return {"ok":False}
        if name=="click":
            _,latest=app.capture()
            if latest is None or not verify(latest) or not valid():
                return {"ok":False}
            if ctrl:
                return bot.call_worker("ctrl_click",dict(x=args["x"],y=args["y"]))
        return bot.call_worker(name,args)
    success=bool(bot.smooth_click(guard,*bot.img_to_screen_xy(*point,shot),native=True).get("ok"))
    app.farm_hover=None
    app.farm_next=time.monotonic()+2
    log_event("session","trade_travel" if trade_target else "farm_travel",destination=target,action=action,ok=success)
    if success and trade_target and action.startswith("act"):
        return {"ok":True,"destination":target,"instruction":"이제 hover만 요청하세요. 앱이 사각 마을 아이콘을 찾고 이름을 검증합니다."}
    return {"ok":success,"destination":target}


def new_instance_point(rows,target):
    names=[normalize_ko_text(r["text"]) for r in rows]
    if normalize_ko_text(target) not in names or not any("인스턴스" in name for name in names):
        return
    points=[(round(r["x"]+95+r["w"]/2),round(r["y"]+30+r["h"]/2))
            for r,name in zip(rows,names) if name in ("신규","새로만들기","새로생성","새인스턴스","새로만들기신규")]
    if len(points)==1:
        return points[0]


def death_travel_due(info, app):
    destination = info.get("farmDestination")

    return bool(
        (info.get("farmingFallback") or info.get("farmReturning"))
        and isinstance(destination, str)
        and destination.strip()
        and not info.get("goldFarming")
        and not getattr(app, "death_cancelled", None)
        and destination == info.get("originZone" if info.get("farmReturning") else "fallbackZone", destination)
        and not info.get("resting")
        and not info.get("tradeActive")
        and not (info.get("farmReturning") and info.get("instanceResetNeeded"))
        and not getattr(app, "passive_open", False)
        and not getattr(app, "storage", False)
        and not getattr(app, "inventory_opened", False)
        and not getattr(app, "manual", False)
    )


def destination_tab(target):
    from .controller import _load_acts_zones
    rows=[z for z in _load_acts_zones() if isinstance(z,dict) and z.get("name_ko")==target]
    if len(rows)==1 and rows[0].get("is_town") is False:
        act=rows[0].get("act")
        if type(act) is int and act in (1,2,3):
            return f"act{act}"


def _travel_danger(state):
    return bool(state.get("detectedMonsters") or state.get("bossPattern")
                or state.get("mode") in ("COMBAT","EVADE"))


def cancel_portal(app, source):
    app.death_cancelled = source
    app.death_portal_wait = app.death_ack = app.death_tab = app.farm_hover = None
    app.travel_failures = app.farm_next = app.review_until = 0
    return False


def sync_portal(app, zone, now):
    zone = (zone or "").strip()
    cancelled = getattr(app, "death_cancelled", None)
    if cancelled and zone and zone != cancelled:
        app.death_cancelled = cancelled = None
    wait = getattr(app, "death_portal_wait", None)
    if wait:
        _, source, _, deadline = wait
        if zone and zone != source:
            app.death_portal_wait = app.death_tab = app.farm_hover = None
            app.farm_next = app.review_until = 0
        elif now >= deadline:
            cancel_portal(app, source)
            cancelled = source
    return cancelled


def local_reset(app,info,now):
    death=not info.get("goldFarming") and (info.get("farmingFallback") or info.get("farmReturning"))
    target=info.get("farmDestination")
    key=(target,bool(info.get("farmReturning")),bool(info.get("instanceResetNeeded")))
    state=read(app.root/"reflex_bot_status.json")
    zone=(state.get("currentZone") or "").strip()
    if death and sync_portal(app,zone,now):
        return False
    wait=getattr(app,"death_portal_wait",None) if death else None
    if wait and wait[0]!=key:
        return cancel_portal(app,wait[1])

    def defer(reason,hold=False):
        if death:
            if getattr(app,"death_deferred",None)!=(key,reason):
                app.death_deferred=(key,reason)
                log_event("session","local_reset_deferred",destination=target,reason=reason,
                          next_in=max(0,app.farm_next-now))
            if not hold:
                app.death_ack=None
                app.review_until=0
        return hold

    if info.get("resting") or app.manual or app.passive_open or app.stop.is_set():
        return defer("travel_paused")
    if _travel_danger(state):
        app.review_until=0
        return defer("danger")
    if death and (not death_travel_due(info,app) or (state.get("lastHpRatio") or 0)<.8):
        app.review_until=0
        return defer("unsafe_transition")
    if death and (wait and not zone or zone==target and not info.get("instanceResetNeeded")):
        return defer("loading_or_arrived")
    if wait:
        _,source,phase,deadline=wait
        if now<deadline:
            app.review_until=deadline
            if phase=="zone_change":
                return defer("await_zone_change",True)
            if now<app.farm_next:
                return defer("next_timer",True)
            app.farm_next=now+.25
            if not zone or not app.ready():
                return defer("unsafe_transition",True)
            _,frame=app.capture()
            if frame is None or not service_label(frame,"enter_portal",zone):
                return defer("await_portal_label",True)
            # step captures again and verifies the label immediately before clicking.
            try:
                result=step(app,"enter",death_info=info)
            except Exception:
                return cancel_portal(app,source)
            if wait is not getattr(app,"death_portal_wait",None):
                app.review_until=0
                return False
            app.review_until=deadline
            if not result or not result.get("ok"):
                app.farm_next=now+.25
                latest=read(app.root/"reflex_bot_status.json")
                if _travel_danger(latest):
                    return defer("danger")
                if (latest.get("lastHpRatio") or 0)<.8 or app.stop.is_set() or not death_travel_due(info,app):
                    return defer("unsafe_transition")
                return defer((result or {}).get("reason") or "unsafe_transition",True)
            _portal_wait(app,key,zone,"zone_change",now)
            return True
    if now<app.farm_next:
        if not death:
            app.review_until=now+4
        return defer("next_timer",not death or now<getattr(app,"review_until",0))
    if death:
        ack=getattr(app,"death_ack",None)
        if not ack or ack[0]!=key:
            app.death_ack=ack=(key,now+1.2)
        if now>=ack[1]:
            if not zone:
                app.farm_next=now+2
                return defer("ack_timeout")
            return cancel_portal(app,zone)
        app.review_until=ack[1]
        if not app.ready():
            return defer("not_ready",True)
        app.death_ack=app.death_deferred=None
        app.review_until=now+4
    else:
        app.review_until=now+4
        if not app.ready():
            return True
    _,frame=app.capture()
    if frame is None:
        return defer("frame_missing",not death)
    if death and not zone:
        return defer("loading")
    app.farm_next=now+1
    tab=destination_tab(target) if death else None
    if death and detect_ui_headers(frame).visible_panels!={"waypoint"}:
        app.death_tab=None
    if point:=new_instance_point(passive_text(frame[30:512,95:865]),target):
        action,args="new",point
    elif detect_ui_headers(frame).visible_panels=={"waypoint"}:
        if tab and getattr(app,"death_tab",None)!=(target,tab):
            app.marker_index=0
            app.farm_hover=None
            action,args=tab,()
        elif app.farm_hover and app.farm_hover[0]==target and now-app.farm_hover[2]<20:
            action,args="travel",()
        else:
            mask=cv2.inRange(cv2.cvtColor(frame,cv2.COLOR_BGR2HSV),(85,65,142),(132,255,255))
            components=cv2.connectedComponentsWithStats(cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))))
            points=[(round(x+w/2),round(y+h/2)) for x,y,w,h,area in components[2][1:].tolist()
                    if 45<x<900 and 76<y<460 and 7<w<50 and 7<h<50 and area>60]
            index=getattr(app,"marker_index",0)
            if not points or index>=len(points):
                app.marker_index=0
                if death:
                    return cancel_portal(app,zone)
                app.block_storage("목적지 거점 이름을 확인하지 못해 반복 사냥 이동을 중단했습니다.")
                return True
            app.marker_index=index+1
            action,args="hover",points[index]
    elif death and service_label(frame,"enter_portal",zone):
        action,args="enter",()
    elif waypoint_name(frame):
        app.marker_index=0
        action,args="waypoint",()
    elif not death and service_label(frame,"enter_portal",state.get("currentZone","")):
        action,args="enter",()
    else:
        action,args="portal",()
        app.farm_next=now+5
    if death and action in ("portal","enter"):
        # Reserve before dispatch. A missing worker reply cannot prove B was lost.
        _portal_wait(app,key,zone,"portal" if action=="portal" else "zone_change",now)
        reservation=app.death_portal_wait
        try:
            result=step(app,action,*args,death_info=info)
        except Exception:
            result=None
        if reservation is not app.death_portal_wait:
            app.review_until=0
            return False
        if not result or not result.get("ok"):
            return cancel_portal(app,zone)
        app.review_until=now+5
        app.farm_next=now+.25 if action=="portal" else now+5
        return True
    result=step(app,action,*args,death_info=info) if death else step(app,action,*args)
    if death and not result.get("ok"):
        if _travel_danger(read(app.root/"reflex_bot_status.json")):
            return defer("danger")
        defer(result.get("reason") or "unsafe_transition",True)
    if tab and action==tab and result.get("ok"):
        app.death_tab=(target,tab)
    app.travel_failures=0 if result.get("ok") or action=="hover" else getattr(app,"travel_failures",0)+1
    if app.travel_failures>=3:
        if death:
            return cancel_portal(app,zone)
        app.travel_failures=0
        app.farm_next=now+20
        app.review_until=0
        if detect_ui_headers(frame).visible_panels:
            app.block_storage("반복 사냥 이동 조건을 확인하지 못해 입력을 중단했습니다.")
        else:
            log_event("session","local_reset_deferred",destination=target,reason="field_travel_retry")
    log_event("session","local_reset_step",action=action,destination=target,ok=result.get("ok"))
    return True


def _portal_wait(app,key,zone,phase,now):
    deadline=now+5
    app.death_portal_wait=(key,zone,phase,deadline)
    app.review_until=deadline
    app.farm_next=now+.25 if phase=="portal" else deadline
