import re

import cv2
import numpy as np
from ui_header_detector import detect_ui_headers

from . import poe2_local_reflex_bot as bot
from .boot_purchase import guarded_click,settle
from .panels import bag_mask,bag_fits,same_gear,close_point
from .state import log_event


def parse(text):
    text=re.sub(r"\s+","",text)
    if re.search("미확인|미식별|식별되지|감소|소실|잃|소모증가|타락",text):
        return
    recovery=re.findall(r"(\d+(?:\.\d+)?)초동안(\d+)(생명력|마나)회복",text)
    charge=re.findall(r"충전(?:량)?(\d+)중(\d+)소모",text)
    level=re.findall(r"요구사항[:：]?레벨(\d+)",text)
    if len(recovery)!=1 or len(charge)!=1 or len(level)!=1 or "플라스크" not in text:
        return
    duration,amount,kind=recovery[0]
    cap,cost=map(int,charge[0])
    bonus=re.search(r"처치시(\d+?)(?:%|0/0)의확[률휼]로충전획득",text)
    if not bonus and ("처치시" in text or "위생병" in text):
        return
    if 0<cost<=cap<=100 and 0<float(duration)<=15 and 0<int(amount)<5000:
        return kind,int(amount),float(duration),cap,cost,int(level[0]),int(bonus[1]) if bonus else 0,"제거" in text


def upgrade(old,new,level):
    if not new or not old or new[7] or old[0]!=new[0] or new[5]>level:
        return False
    return (new[1]>old[1] and new[1]*old[2]>=old[1]*new[2] and new[4]<=old[4]
            and new[3]//new[4]>=old[3]//old[4] and new[6]>=old[6])


def inspect_drop(app,reader,box):
    from .computer import locate_label
    shot,frame=app.capture()
    if not app.safe_field(frame) or not (located:=locate_label(app.image,frame,box)):
        return
    def hover(point):
        if not app.ready() or app.manual or not bot.game_window_matches(shot):
            return
        dest=bot.img_to_screen_xy(*point,shot)
        if bot.smooth_move_cursor(bot.call_worker,*dest,native=True)!=dest or app.stop.wait(.35):
            return
        detail=bot.call_worker("screenshot",dict(hwnd=bot.foreground_game_hwnd(),gemDetail=True),timeout=1.2)
        if not detail.get("ok") or not detail.get("path") or not app.ready():
            return
        image=cv2.imread(detail["path"])
        if image is None:
            return
        scale=image.shape[1]/960
        x,y=point
        crop=image[max(0,int((y-275)*scale)):int((y+245)*scale),max(0,int((x-255)*scale)):int((x+255)*scale)]
        return parse(" ".join(row["text"] for row in reader.recognize_bgr(crop,upscale=2)))
    x,y,w,h=located
    point=x+w//2,y+h//2
    new=hover(point)
    if not new or new[5]>app.level or hover(point)!=new:
        return
    slot=(717 if new[0]=="생명력" else 852,280)
    old=None
    def compare(bag):
        nonlocal old
        old=hover(slot)
        return settle(app,shot)
    baseline=app.read_bag(inspect=compare)
    if baseline is None or not upgrade(old,new,app.level) or not bag_fits(bag_mask(baseline),1,2):
        return
    result=app.send_click(app.image,box)
    if not result.get("newItemObserved"):
        return
    def equip(bag):
        mask=bag_mask(bag)
        previous=bag_mask(baseline)
        added=np.argwhere(mask & ~previous)
        if len(added)!=2 or (added[1]-added[0]).tolist()!=[1,0] or (previous & ~mask).any():
            return bag
        row,col=map(int,added[0])
        source=(636+27*col,334+27*row)
        if hover(source)!=new or hover(slot)!=old:
            return settle(app,shot)
        def panel(f):
            return (f is not None and detect_ui_headers(f).visible_panels=={"inventory"}
                    and close_point(f,938,51) and bag_mask(f) is not None)
        current=settle(app,shot)
        for index,target in enumerate((source,slot,source)):
            def verify(f):
                return panel(f) and np.array_equal(bag_mask(f),mask if index==0 else previous) and (index==2 or same_gear(bag,f))
            if not guarded_click(app,shot,current,target,verify,stable=False):
                return None
            current=settle(app,shot)
        if not panel(current) or not np.array_equal(bag_mask(current),mask) or hover(slot)!=new or hover(source)!=old:
            return None
        log_event("session","flask_equipped",kind=new[0],before=old[1],after=new[1])
        return settle(app,shot)
    app.read_bag(inspect=equip)
