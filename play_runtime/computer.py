import base64
import time
import uuid

import cv2
import numpy as np

from . import poe2_local_reflex_bot as bot
from .poe2_quest_goal_matcher import find_poe2_log_path, read_latest_zone_from_log
from .state import log_event, read
from .guide_control import PANEL_ACTIONS
from .panels import bag_mask, close_point, marsh_camp, same_gear


CATEGORIES = ("gem", "currency", "unique", "rare", "quest", "supplies")



def town(zone):
    return any(k in (zone or "").lower() for k in ("야영지", "은신처", "아르두라", "아르듀라", "지구라트 도시", "hideout", "encampment", "caravan"))


def find_labels(frame):
    h,w = frame.shape[:2]
    value = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    r = max(4,round(h*.0105))
    center = cv2.dilate(value, np.ones((3,5),np.uint8))
    line = np.zeros_like(value)
    line[r:-r] = ((value[:-2*r] < 61) & (value[2*r:] < 61) & (center[r:-r] > 78))*255
    line = cv2.morphologyEx(line,cv2.MORPH_CLOSE,np.ones((1,10),np.uint8))
    line = cv2.morphologyEx(line,cv2.MORPH_OPEN,np.ones((1,max(16,round(w*.02))),np.uint8))
    labels=[]
    for c in cv2.findContours(line,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,bw,bh = cv2.boundingRect(c)
        cy=y+bh//2
        if not (.38*w < x+bw/2 < .62*w and .16*h < cy < .74*h and w*.026<=bw<w*.22 and bh<=r+2):continue
        mid=value[cy-r+2:cy+r-1,x:x+bw]
        edges=value[[cy-r,cy-r+1,cy+r-1,cy+r],x:x+bw]
        lit=(mid>80)
        if (edges<61).mean()<.91 or not .1<lit.mean()<.75 or lit.any(axis=0).mean()<.53:continue
        if np.count_nonzero(lit[:,1:]!=lit[:,:-1]) < bw*1.15:continue
        labels.append((x,cy-r,bw,2*r+1))
    return labels


def same_label(before, after, box):
    if before is None or after is None or before.shape != after.shape:
        return False
    x, y, w, h = box
    first = cv2.cvtColor(before[y:y+h,x:x+w], cv2.COLOR_BGR2GRAY)
    current = cv2.cvtColor(after[y-2:y+h+2,x-2:x+w+2], cv2.COLOR_BGR2GRAY)
    if not first.size or first.std() < 12 or current.std() < 12:
        return False
    score = cv2.matchTemplate(current, first, cv2.TM_CCOEFF_NORMED)
    return cv2.minMaxLoc(score)[1] > .78


class GameComputer:
    def __init__(self, root, stop):
        self.root, self.stop = root, stop
        self.manual = (root / "panel_hold.flag").is_file()
        self.until = self.next_scan = 0.
        self.passive_open = self.selected = False
        self.hover = None
        self.gear_reference = None
        self.cards = {}
        self.image = None

    def busy(self):
        return self.manual or (self.until > 0 and time.monotonic() < self.until)

    def reset(self):
        self.cards.clear()
        self.image = None
        self.until = 0.

    def offer(self, frame, now):
        if self.manual or now < self.until or self.stop.is_set() or now < self.next_scan:
            return {}
        self.reset()
        boxes = find_labels(frame)
        if not boxes:
            return {}
        zones = bot.build_interaction_zones_bgr(frame)
        for x,y,w,h in boxes:
            if not zones.forbidden[y+h//2,x+w//2]:
                self.cards[uuid.uuid4().hex[:7]] = (x,y,w,h)
        if self.cards:
            self.image = frame.copy()
            self.until = now+8
            self.next_scan = now+14
        return self.cards.copy()

    def ready(self):
        if self.stop.is_set() or not self.busy() or not bot.foreground_game_hwnd():
            return False
        if any(p.exists() for p in (bot.PAUSE_FLAG, bot.STOP_FLAG, bot.STREAM_STOP_FLAG, bot.OVERLAY_STOP_FLAG)):
            return False
        tools = bot.load_tools_state()
        if tools["auto_move"] or tools["auto_attack"] or not bot.check_all_modules_ready(tools)[0]:
            return False
        agent = read(self.root / "reflex_bot_status.json")
        return bool(agent.get("running") and -.1 <= time.time()-agent.get("updatedAt",0) < 1.25)

    def capture(self):
        if not self.ready():
            return None, None
        hwnd = bot.foreground_game_hwnd()
        shot = bot.call_worker("screenshot", dict(hwnd=hwnd,maxWidth=960,quality=90,inlineImage=False))
        shot["gameHwnd"] = hwnd
        if not shot.get("ok") or shot.get("emergencyStopped") or not bot.game_window_matches(shot):
            return None, None
        return shot, cv2.imread(shot["path"])

    def safe_field(self, frame):
        if frame is None or not bot.is_active_ingame_hud_bgr(frame) or bot.detect_any_ui_panel_open_bgr(frame):
            return False
        agent = read(self.root / "reflex_bot_status.json")
        return (agent.get("mode") == "MOVE" and not agent.get("detectedMonsters") and not agent.get("bossPattern")
                and not bot.detect_monsters_with_boxes_bgr(frame)[1])

    def send_click(self, before, box):
        x,y,w,h = box
        point = x+w//2,y+h//2
        def verify():
            from ui_header_detector import detect_ui_headers
            shot, frame = self.capture()
            if not self.safe_field(frame) or not same_label(before, frame, box) or detect_ui_headers(frame).visible_panels:
                return None
            zones = bot.build_interaction_zones_bgr(frame)
            if zones.forbidden[point[1],point[0]]:
                return None
            return bot.img_to_screen_xy(*point, shot)
        dest = verify()
        if not dest:
            return {"ok": False, "reason": "label_changed_or_unsafe"}
        def guarded(action, params):
            if not self.ready() or (action=="click" and verify()!=dest):
                return {"ok": False}
            return bot.call_worker(action,params)
        bot._LAST_CURSOR_XY = None
        reply = bot.smooth_click(guarded,*dest)
        if not reply.get("ok") or reply.get("emergencyStopped"):
            return {"ok": False, "reason": "input_blocked"}
        self.stop.wait(.7)
        _, frame = self.capture()
        return {"ok": True, "clicked": True, "labelGone": None if frame is None else not same_label(before,frame,box)}

    def pick(self, target_id, category, now):
        if (not isinstance(target_id,str) or target_id not in self.cards or category not in CATEGORIES
                or now >= self.until or self.stop.is_set() or self.manual):
            return {"ok": False, "reason": "invalid_or_stale_target"}
        frame, box = self.image, self.cards[target_id]
        self.cards.clear()
        self.until = now+2.5
        try:
            result = self.send_click(frame, box)
            log_event("session", "computer_click", category=category, rect=box, **result)
            return result
        finally:
            self.reset()

    def inspect(self, image):
        if self.manual or self.stop.is_set():
            return None
        now = time.monotonic()
        agent = read(self.root / "reflex_bot_status.json")
        if agent.get("mode") != "MOVE" or agent.get("detectedMonsters") or town(agent.get("currentZone")):
            self.reset()
            return None
        if now < self.next_scan:
            return None
        frame = cv2.imdecode(np.frombuffer(base64.b64decode(image), np.uint8), 1)
        if frame is None or not self.safe_field(frame):
            return None
        cards = self.offer(frame, now)
        if not cards:
            return None
        parts = [{"text":"방금 받은 게임 화면의 바닥 이름표 후보입니다. 가치 있는 드롭이면 직접 computer_click을 호출하세요. 없으면 skip_drop을 호출하세요. 좌표는 화면 픽셀입니다."}]
        for key,(x,y,w,h) in cards.items():
            patch = frame[y-4:y+h+4,max(0,x-5):x+w+5]
            ok, jpg = cv2.imencode(".jpg", cv2.resize(patch,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC))
            if ok:
                parts.extend([{"text":f"target_id={key} ({x+w//2},{y+h//2})"},
                              {"inlineData":{"mimeType":"image/jpeg","data":base64.b64encode(jpg).decode("ascii")}}])
        log_event("session","drop_candidates",count=len(cards))
        return parts

    def panel_action(self, action, x, y, frame, shot, panels):
        from ui_header_detector import detect_ui_headers
        if type(x) != int or type(y) != int or not (8<x<frame.shape[1]-8 and 24<y<frame.shape[0]-12):
            return {"error":"패널 좌표를 확인하세요."}
        if action == "close_panel":
            if not panels or "stash" in panels or not close_point(frame,x,y):
                return {"error":"상단 닫기 버튼을 확인할 수 없습니다."}
        elif action == "filter_click":
            if panels != {"options"}:
                return {"error":"설정 창을 확인할 수 없습니다."}
        elif action in ("passive_hover","passive_select","passive_apply"):
            if panels != {"passive"} or not self.passive_open:
                return {"error":"안전한 곳에서 연 패시브 트리에서만 사용할 수 있습니다."}
            if action == "passive_select":
                if not self.hover or self.hover[:2] != (x,y) or time.monotonic()-self.hover[2] > 60:
                    return {"error":"같은 노드에 마우스를 올려 설명을 먼저 확인하세요."}
            if action == "passive_apply" and not self.selected:
                return {"error":"선택한 노드가 없습니다."}
        else:
            return {"error":"게임 패널이 열려 있습니다."}
        def guarded(name, params):
            if not self.ready():
                return {"ok":False}
            if name == "click":
                _, fresh = self.capture()
                if (fresh is None or not bot.game_window_matches(shot)
                        or detect_ui_headers(fresh).visible_panels != panels):
                    return {"ok":False}
                if action == "close_panel" and not close_point(fresh,x,y):
                    return {"ok":False}
            return bot.call_worker(name,params)
        bot._LAST_CURSOR_XY = None
        dest = bot.img_to_screen_xy(x,y,shot)
        if action == "passive_hover":
            ok = bot.smooth_move_cursor(guarded,*dest) == dest
            self.hover = (x,y,time.monotonic()) if ok else None
        else:
            ok = bot.smooth_click(guarded,*dest).get("ok")
            if ok:
                self.hover = None
                self.selected = action == "passive_select"
                if action == "close_panel":
                    self.passive_open = False
        log_event("session","panel_control",action=action,accepted=bool(ok))
        return {"state":"sent"} if ok else {"error":"패널 또는 창 상태가 바뀌었습니다."}

    def control(self, action, x=None, y=None):
        if action not in PANEL_ACTIONS or self.stop.is_set():
            return {"error": "지원하지 않거나 정지된 동작입니다."}
        flag = self.root / "panel_hold.flag"
        if action == "resume":
            flag.unlink(missing_ok=True)
            self.manual = False
            self.reset()
            return {"state":"resuming"}
        self.manual = True
        flag.touch()
        self.reset()
        if action == "hold":
            return {"state":"held"}
        for _ in range(12):
            if self.ready():
                break
            self.stop.wait(.05)
        shot, frame = self.capture()
        if frame is None:
            return {"error":"게임 창과 모듈 응답을 확인할 수 없습니다."}
        zone = read_latest_zone_from_log(find_poe2_log_path())
        in_town = town(zone)
        from ui_header_detector import detect_ui_headers
        panels = detect_ui_headers(frame).visible_panels
        if action == "bag_status":
            cells = bag_mask(frame)
            if cells is None or "inventory" not in panels:
                return {"error":"소지품 패널을 확인할 수 없습니다."}
            unchanged = None
            if self.gear_reference is None:
                self.gear_reference = frame.copy()
            else:
                unchanged = bool(same_gear(self.gear_reference,frame))
            return {"free":int((~cells).sum()),"gearUnchanged":unchanged}
        if panels or action in ("close_panel","filter_click","passive_hover","passive_select","passive_apply"):
            return self.panel_action(action,x,y,frame,shot,panels)
        self.passive_open = self.selected = False
        self.hover = None
        if not self.safe_field(frame) and not (in_town and not bot.detect_any_ui_panel_open_bgr(frame)):
            return {"error":"적 또는 열린 패널이 있어 입력을 보류했습니다."}
        if action in ("town_portal","inventory","passives","options"):
            if action=="town_portal" and in_town:
                return {"state":"in_town","zone":zone}
            if action in ("passives","options") and not (in_town or marsh_camp(frame,zone)):
                return {"error":"마을이나 귀환한 안전 지점에서만 열 수 있습니다."}
            reply = bot.call_worker("game_panel", {"panel":action})
            self.passive_open = bool(reply.get("ok") and action == "passives")
        else:
            if (action=="open_stash" and not in_town) or type(x)!=int or type(y)!=int:
                return {"error":"지역 또는 좌표를 확인하세요."}
            h,w = frame.shape[:2]
            if not .15*w<x<.82*w or not .14*h<y<.72*h:
                return {"error":"게임 조작 영역 바깥입니다."}
            roi = frame[y-9:y+10,x-27:x+28]
            if roi.mean()>108 or roi.std()<18:
                return {"error":"이름표 확인 실패"}
            def guarded(name, params):
                if not self.ready():
                    return {"ok":False}
                if name=="click":
                    again, fresh = self.capture()
                    if fresh is None or not same_label(frame,fresh,(x-24,y-6,48,13)) or not bot.game_window_matches(shot):
                        return {"ok":False}
                return bot.call_worker(name,params)
            bot._LAST_CURSOR_XY = None
            reply = bot.smooth_click(guarded,*bot.img_to_screen_xy(x,y,shot))
        log_event("session","panel_control",action=action,accepted=bool(reply.get("ok")))
        return {"state":"sent","zone":zone} if reply.get("ok") else {"error":"입력이 차단됐습니다."}
