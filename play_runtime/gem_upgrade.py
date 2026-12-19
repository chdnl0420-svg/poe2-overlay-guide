import re

import cv2
import numpy as np

from gem_cutting_overlay import detect_gem_cutting_panel, detect_skills_panel, get_gem_card_rel_rect
from ui_header_detector import detect_ui_headers
from . import poe2_local_reflex_bot as bot
from .panels import bag_mask, close_point, same_bag_item, same_gear
from .poe2_quest_goal_matcher import PersistentWinRtOcr, normalize_ko_text
from .state import read


def new_cell(before,after):
    if not same_gear(before,after):
        return None
    first,last=bag_mask(before),bag_mask(after)
    if first is None or last is None or (first & ~last).any():
        return None
    added=np.argwhere(~first & last)
    if len(added)==1:
        y,x=added[0]
        return int(x),int(y)
    return None


def uncut(lines):
    values=set()
    for text in lines:
        match=re.fullmatch(r"미가공스킬젬(\d{1,2})레벨",normalize_ko_text(text))
        if match:
            values.add(int(match[1]))
    if len(values)==1 and 1<=min(values)<=20:
        return min(values)
    return None


def choose(levels,active,level):
    roles={"primary":0,"retreat":1,"channel":2,"mark":3,"buff":4}
    ordered=sorted(active.values(),key=lambda s:roles.get(s.get("role"),5))
    return [s["name"] for s in ordered if 0<levels.get(s.get("name"),99)<level<=20
            and get_gem_card_rel_rect(s["name"])]


def upgrade_line(text,level):
    m=re.fullmatch(r"(?:레벨:?)?(\d{1,2})(?:레벨)?[→➜›>▶»]+(?:레벨:?)?(\d{1,2})(?:레벨)?",re.sub(r"\s","",text))
    return bool(m and 0<int(m[1])<int(m[2])==level<=20)


def skill_levels(lines,active):
    out={}
    for name in {s["name"] for s in active.values() if s.get("name")}:
        matches=[r for r in lines if normalize_ko_text(r["text"])==normalize_ko_text(name)]
        if len(matches)!=1:
            continue
        label=matches[0]
        values=[]
        for r in lines:
            if r["x"]<=label["x"] or abs(r["y"]-label["y"])>max(5,label["h"]*.7):
                continue
            m=re.fullmatch(r"레벨(\d{1,2})",normalize_ko_text(r["text"]))
            if m:
                values.append(int(m[1]))
        if len(values)==1:
            out[name]=values[0]
    return out


def small(frame):
    return cv2.resize(frame,(960,576),interpolation=cv2.INTER_AREA)


def cutting(frame):
    state=detect_ui_headers(small(frame))
    if state.gem_cutting_mode!="skill":
        return None
    return detect_gem_cutting_panel(frame)


def card(frame,reader,names,level):
    rect=cutting(frame)
    if not rect:
        return None
    x,y,w,h=rect
    for name in names:
        a,b,c,d=get_gem_card_rel_rect(name)
        left,top=x+round(a*w),y+round(b*h)
        patch=frame[top:top+round(d*h),left:left+round(c*w)]
        lines=reader.recognize_bgr(patch,upscale=3)
        if (any(normalize_ko_text(r["text"])==normalize_ko_text(name) for r in lines)
                and any(upgrade_line(r["text"],level) for r in lines)):
            return name,(left+round(c*w/2),top+round(d*h*.35))
    return None


def run(app,point,reference):
    reader=PersistentWinRtOcr("ko")
    def capture():
        if app.manual or app.stop.is_set() or not app.ready():
            return None,None
        hwnd=bot.foreground_game_hwnd()
        shot=bot.call_worker("screenshot",dict(hwnd=hwnd,gemDetail=True),timeout=1.2)
        shot["gameHwnd"]=hwnd
        if not shot.get("ok") or not bot.game_window_matches(shot):
            return None,None
        frame=cv2.imread(shot["path"])
        if frame is None or round(frame.shape[0]*960/frame.shape[1])!=576:
            return None,None
        return shot,frame

    def click(shot,xy,verify,button="left"):
        def guard(action,params):
            if action=="click":
                _,fresh=capture()
                if fresh is None or not verify(fresh):
                    return {"ok":False}
            if app.manual or not app.ready() or app.stop.is_set() or not bot.game_window_matches(shot):
                return {"ok":False}
            return bot.call_worker(action,params)
        return bot.smooth_click(guard,*bot.img_to_screen_xy(*xy,shot),button=button,native=True).get("ok")

    def open_panel(panel):
        shot,f=capture()
        if f is None or not app.safe_field(small(f)) or not bot.game_window_matches(shot):
            return None,None
        if not bot.call_worker("game_panel",dict(panel=panel)).get("ok") or app.stop.wait(.4):
            return None,None
        return capture()

    def skill_page(f):
        return close_point(small(f),327,51) and (detect_skills_panel(f) is not None or "skills" in detect_ui_headers(f).visible_panels)

    def screen(f,x,y):
        return round(x*f.shape[1]/960),round(y*f.shape[0]/576)

    def read_levels(active):
        shot,f=open_panel("skills")
        if f is None or not skill_page(f):
            return {}
        crop=f[:,0:round(f.shape[1]*.245)]
        levels=skill_levels(reader.recognize_bgr(crop,upscale=2),active)
        if not click(shot,screen(f,327,51),skill_page) or app.stop.wait(.4):
            return {}
        return levels

    def tooltip(f):
        h,w=f.shape[:2]
        area=f[int(h*.20):int(h*.88),int(w*.40):]
        return uncut([r["text"] for r in reader.recognize_bgr(area,upscale=2)])

    def close_own_panel():
        for _ in range(2):
            shot,f=capture()
            if f is None:
                return
            view=small(f)
            if detect_ui_headers(view).visible_panels=={"inventory"} and close_point(view,938,51):
                if not same_gear(reference,view):
                    return
                verify=lambda v:detect_ui_headers(small(v)).visible_panels=={"inventory"} and close_point(small(v),938,51) and same_gear(reference,small(v))
                pos=screen(f,938,51)
            elif skill_page(f):
                pos=screen(f,327,51)
                verify=skill_page
            elif (rect:=cutting(f)):
                x,y,w,h=rect
                pos=round(x+.974*w),round(y-.023*h)
                def verify(v):
                    return cutting(v)==rect and close_point(small(v),round(pos[0]*960/v.shape[1]),round(pos[1]*576/v.shape[0]))
            else:
                return
            if not click(shot,pos,verify) or app.stop.wait(.35):
                return

    try:
        active=(read(app.root/"reflex_bot_status.json").get("skills") or {})
        levels=read_levels(active)
        if not levels:
            return dict(reason="equipped_levels_unreadable")
        shot,f=open_panel("inventory")
        if f is None:
            return dict(reason="bag_unavailable")
        x,y=636+27*point[0],334+27*point[1]
        box=np.s_[y-10:y+10,x-10:x+10]
        view=small(f)
        if (detect_ui_headers(view).visible_panels!={"inventory"} or not same_gear(reference,view)
                or not same_bag_item(reference[box],view[box])):
            return dict(reason="bag_changed")
        pos=screen(f,x,y)
        dest=bot.img_to_screen_xy(*pos,shot)
        if bot.smooth_move_cursor(bot.call_worker,*dest,native=True)!=dest or app.stop.wait(.3):
            return dict(reason="hover_failed")
        shot,f=capture()
        level=tooltip(f) if f is not None else None
        if not level:
            return dict(reason="not_verified_uncut_skill")
        names=choose(levels,active,level)
        if not names:
            return dict(reason="not_higher",gemLevel=level,equipped=levels)
        def same_gem(v):
            return detect_ui_headers(small(v)).visible_panels=={"inventory"} and tooltip(v)==level
        if not click(shot,pos,same_gem,"right") or app.stop.wait(.45):
            return dict(reason="gem_not_opened")
        shot,f=capture()
        choice=card(f,reader,names,level) if f is not None else None
        if not choice:
            return dict(reason="no_upgrade_card",gemLevel=level,equipped=levels)
        name,xy=choice
        if not click(shot,xy,lambda v:card(v,reader,[name],level)==choice) or app.stop.wait(.4):
            return dict(reason="upgrade_card_changed")
        shot,f=capture()
        def confirm(v):
            if not cutting(v):
                return None
            lines=reader.recognize_bgr(v,upscale=1.5)
            if not any(normalize_ko_text(r["text"])==normalize_ko_text(name) for r in lines):
                return None
            buttons=[r for r in lines if normalize_ko_text(r["text"]) in ("레벨업","레벨올리기","젬레벨업","스킬레벨업")]
            if len(buttons)==1:
                r=buttons[0]
                return round(r["x"]+r["w"]/2),round(r["y"]+r["h"]/2)
        button=confirm(f) if f is not None else None
        if button:
            click(shot,button,lambda v:confirm(v)==button)
            app.stop.wait(.4)
        close_own_panel()
        after=read_levels(active).get(name)
        return dict(skill=name,gemLevel=level,before=levels[name],after=after,
                    reason="upgraded" if after and after>levels[name] else "unconfirmed")
    finally:
        reader.close()
        if not app.stop.is_set() and not app.manual:
            close_own_panel()
