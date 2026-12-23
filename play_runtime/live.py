import base64
import json
import math
import queue
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .state import read, log_event
from .computer import GameComputer, label_hint
from . import computer, inventory, panels as panel_mod

_DEFAULT_PASSIVE_TOOLTIP = panel_mod.passive_tooltip


_WAYPOINT_MODES=("UI_OPEN_SAFE_PAUSE","LOADING_SAFE_PAUSE","MODULES_NOT_READY_PAUSE")


def accidental_waypoint(app,agent,info,moved,now):
    return bool(info and type(moved) in (float,int) and 0<=now-moved<=3
                and agent.get("uiAutoMoveAt")==moved and agent.get("mode") in _WAYPOINT_MODES
                and not any(agent.get(k) or info.get(k) for k in ("manual","travel","waypoint","menu","menuOpen","interrupted"))
                and _waypoint_safe(app,dict(agent,mode="UI_OPEN_SAFE_PAUSE"),info))


def _waypoint_safe(app,agent,info):
    return bool(not getattr(app,"story_until",0) and agent.get("running")
                and agent.get("mode")=="UI_OPEN_SAFE_PAUSE"
                and not agent.get("detectedMonsters") and not agent.get("bossPattern")
                and not app.manual and not app.stop.is_set() and not app.storage
                and not app.inventory_opened and not app.passive_open and not app.cards
                and not app.farm_hover and not getattr(app,"death_portal_wait",None)
                and info and not any(info.get(k) for k in (
                    "farmDestination","farmReturning","instanceResetNeeded","pendingTownTask",
                    "pendingTrade","manual","waypoint","travel","resting")))


def travel_blocked(app, status):
    blocked = bool(status.get("bossFight") or status.get("deathTravelBlocked"))
    if blocked:
        app.review_until = 0
    if blocked != getattr(app, "_boss_travel_blocked", False):
        app._boss_travel_blocked = blocked
        log_event("session", "death_travel_gate", blocked=blocked,
                  reason="boss_encounter" if blocked else "encounter_clear")
    return blocked


class Decisions:
    def __init__(self):
        self.pending = None

    def ask(self, uid, prompt, options):
        if self.pending or not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 400:
            return False
        if not isinstance(options, list) or len(options) > 6 or not all(
                isinstance(s, str) and 0 < len(s.strip()) <= 80 for s in options):
            return False
        self.pending = (uid, prompt, options or ["승인"])
        return True

    def answer(self, uid, choice):
        if not self.pending or self.pending[0] != uid:
            return None
        if choice is not None and choice not in self.pending[2]:
            return None
        self.pending = None
        return {"approved": False} if choice is None else {"approved": True, "choice": choice}


def _is_scroll_drop(text):
    name=re.sub(r"\s+","",text or "")
    return bool(name and (re.search(r"감정주[문믄몬]서|scrollofwisdom",name,re.I) or name.endswith("주문서")))


def _is_flask_drop(text):
    name=re.sub(r"\s+","",text or "")
    return bool(name and re.search(r"플라스[크그]|플래스크|flask",name,re.I))


def category(hint,text):
    name=re.sub(r"\s+","",text)
    if re.fullmatch(r"(?:[가-힣]+)?(?:주얼|쥬얼|에메랄드|사파이어|루비|다이아몬드)|(?:[a-z]+)*(?:jewel|emerald|sapphire|ruby|diamond)",name,re.I):
        return "jewel"
    if _is_scroll_drop(name) or _is_flask_drop(name):
        return None
    if not name or hint.startswith("파랑") or re.search(r"거점|체크포인트|포털|전이문|보관함|상인|야영지|은신처|골드|퀘스트목표",name,re.I):
        return None
    if "미가공" in name or "스킬젬" in name:
        return "gem"
    if name.endswith(("오브","파편","에센스","연마석","숫돌","방어구장인의고철")):
        return "currency"
    if name=="보급품":
        return "supplies"
    if not re.search(r"[가-힣]{2,}",name):
        return None
    if hint.startswith("노랑"):
        return "rare"
    if hint.startswith("주황"):
        return "unique"
    return None


class Live(threading.Thread):
    def __init__(self, root, stop, events):
        super().__init__(daemon=True)
        self.root, self.stop, self.events = root, stop, events
        self.messages = queue.Queue()
        self.decisions = Decisions()
        self.computer = GameComputer(root, stop)
        self.computer.local_only=True
        from .market_search import MarketSearch
        self.market_search = MarketSearch(self)
        self.computer.loot_filter=self.filter_loot
        self.loot_kinds={}
        self.local_skipped=[]
        self.protected_names=set()
        self.computer.notice = lambda text:self.events.put(("notice",text))
        self.connected = False
        self.connection_issue=None
        self.frames = self.sessions = 0
        self.policy_update=threading.Event()
        self.review_id=None
        self.applied_id=None
        from .defence_review import PendingReview
        self.defence_review=PendingReview()
        self.last_frame=None
        self.reader=None
        from .boot_purchase import Purchase
        self.order=Purchase(root)
        from .gear_advice import Advice
        self.advice=Advice(root,events)
        self.order_next=0.
        self.order_failures=0
        self.protected=False
        self.review_requested=False
        self.instance_key=""
        self.gold_target=read(root/"gold_goal.json").get("target",0)
        self.gold_next=0.
        self.passive_tried = []
        self.passive_zooms = 0
        self.passive_searched = False
        self.passive_pre_search = None
        self.passive_tf_logged = set()
        self.passive_tracker = None
        self.passive_next = 0.0
        self.passive_verify_deadline = 0.0

    def set_gold(self,target):
        from . import poe2_local_reflex_bot as bot
        bot.write_json_safe(self.root/"gold_goal.json",dict(target=target))
        if target:
            self.computer.verified_gold=None
        self.gold_target=target
        self.gold_next=0.

    def passive_events(self, events):
        for event in events:
            if event.kind=="instance" and isinstance(event.value,dict):
                self.instance_key=event.value.get("instance_key","")
            if event.kind=="level" and re.search(r"\[INFO(?: Client \d+)?\]\s*:\s*",event.raw_line):
                self.computer.level=int(event.value)
        for event in events:
            if not re.search(r"\[INFO(?: Client \d+)?\]\s*:\s*",event.raw_line):
                continue
            if event.kind=="level":
                reason=f"{event.value}레벨 도달"
            elif event.kind=="quest" and re.search(r"패시브\s*스킬\s*포인트|passive skill point",str(event.value),re.I):
                reason="패시브 포인트 획득"
            else:
                continue
            self.events.put(("notice",reason+" · 패시브 포인트는 직접 확인 후 배분하세요."))
            break

    def review_policy(self,prompt):
        data=read(self.root/"reflex_bot_status.json")
        if not 0<=time.time()-data.get("updatedAt",0)<2:
            return
        review=data.get("bossReview")
        if review and review["id"]!=self.review_id:
            prompt("사망 직전 보스 패턴과 체력 감소 비율입니다. 원인 확정은 아닙니다. review_boss로 검토하세요. "+json.dumps(review))
            self.review_id=review["id"]
        token=data.get("policyUpdate")
        if (token and token==self.review_id and token!=self.applied_id and data.get("mode")=="MOVE"
                and not data.get("detectedMonsters") and data.get("lastHpRatio",0)>.84):
            self.applied_id=token
            self.policy_update.set()

    def state(self):
        data = read(self.root / "reflex_bot_status.json")
        return {k: data.get(k) for k in ("mode", "currentZone", "moves", "attacks", "dodges", "deaths", "detectedMonsters", "stuckCount", "skills", "skillUses")}

    def frame(self):
        from .poe2_local_reflex_bot import foreground_game_hwnd
        data = read(self.root / "reflex_debug_boxes.json")
        if data.get("mode") not in ("MOVE", "COMBAT", "EVADE", "UI_OPEN_SAFE_PAUSE") or not 0 <= time.time()-data.get("ts", 0) < 1:
            return None
        if data["ts"]==self.last_frame:
            return None
        shot = data.get("gameFrame") or {}
        if not isinstance(shot, dict) or not isinstance(shot.get("path"), str):
            return None
        path = Path(shot["path"])
        if ".." in path.parts or path.suffix != ".jpg":
            return None
        if path.parent == self.root / "live_capture_cache":
            if not re.fullmatch(r"live_[0-9]+_[0-9]+[.]jpg", path.name):
                return None
        elif path.parent != self.root / "reflex_live_frames":
            return None
        try:
            expected = self.root.resolve(strict=True) / path.parent.name / path.name
            resolved = path.resolve(strict=True)
            if resolved != expected or not foreground_game_hwnd():
                return None
            image = resolved.read_bytes()
        except (OSError, RuntimeError, ValueError):
            return None
        if not image.endswith(b"\xff\xd9"):
            return None
        if data["mode"]!="UI_OPEN_SAFE_PAUSE":
            self._startup_until=0
        self.last_frame=data["ts"]
        return base64.b64encode(image).decode("ascii")

    def _local_skipped_before(self,frame,x,y,w,h):
        if not self.local_skipped:
            return False
        region=frame[max(0,y-3):y+h+3,max(0,x-8):x+w+8]
        for _,patch in self.local_skipped:
            if region.shape[0]>=patch.shape[0] and region.shape[1]>=patch.shape[1] and min(patch.shape[:2])>=4:
                if cv2.minMaxLoc(cv2.matchTemplate(region,patch,cv2.TM_CCOEFF_NORMED))[1]>.78:
                    return True
        return False

    def _loot_diagnostic(self, now, reason):
        deadlines = self.__dict__.setdefault("_loot_log_after", {})
        if now >= deadlines.get(reason, 0):
            deadlines[reason] = now + 5
            log_event("session", "loot_ocr", reason=reason)

    def _classify_loot(self, hint, rows, now):
        text = "".join(row["text"] for row in rows)
        if _is_flask_drop(text):
            reason = "flask"
        elif _is_scroll_drop(text):
            reason = "scroll"
        elif not text.strip():
            reason = "empty"
        else:
            kind = category(hint, text)
            if kind:
                self._loot_diagnostic(now, kind)
                return kind
            reason = "blue" if hint.startswith("파랑") else "unclassified"
        self._loot_diagnostic(now, reason)
        return None

    def filter_loot(self,frame,candidates,now):
        if self.stop.is_set() or not candidates:
            return {}
        if self.reader is None:
            from .poe2_quest_goal_matcher import PersistentWinRtOcr
            self.reader=PersistentWinRtOcr("ko")
        self.local_skipped=[s for s in self.local_skipped if now<s[0]]
        self.loot_kinds={k:v for k,v in self.loot_kinds.items() if k in candidates}
        kept={}
        for key,(x,y,w,h) in candidates.items():
            if self.stop.is_set():
                return {}
            if self._local_skipped_before(frame,x,y,w,h):
                self._loot_diagnostic(now, "cached_skip")
                continue
            inner=frame[y+2:y+h-2,x+2:x+w-2] if h>4 and w>4 else frame[y:y+h,x:x+w]
            hint=label_hint(inner)
            patch=frame[max(0,y-4):y+h+4,max(0,x-5):x+w+5]
            rows=self.reader.recognize_bgr(patch,upscale=4)
            joined="".join(row["text"] for row in rows)
            kind=self._classify_loot(hint,rows,now)
            if kind:
                kept[key]=(x,y,w,h)
                self.loot_kinds[key]=kind
            else:
                if inner.size:
                    self.local_skipped.append((now+6.0,inner.copy()))
                    if hint.startswith(("흰색","파랑")) or _is_scroll_drop(joined) or _is_flask_drop(joined):
                        self.computer.skipped.append((now+30,inner.copy()))
        self.local_skipped=self.local_skipped[-16:]
        self.computer.skipped=self.computer.skipped[-12:]
        return kept

    def local_loot(self,app):
        if not app.cards or app.image is None or not app.ready():
            return
        if self.reader is None:
            from .poe2_quest_goal_matcher import PersistentWinRtOcr
            self.reader=PersistentWinRtOcr("ko")
        cards=list(app.cards.items())
        if self.gold_target:
            def priority(card):
                x,y,w,h=card[1]
                return not label_hint(app.image[y+2:y+h-2,x+2:x+w-2]).startswith("노랑")
            cards.sort(key=priority)
        for key,(x,y,w,h) in cards:
            kind=self.loot_kinds.pop(key,None)
            inner=app.image[y+2:y+h-2,x+2:x+w-2] if h>4 and w>4 else app.image[y:y+h,x:x+w]
            if kind=="flask":
                if inner.size:
                    now_m=time.monotonic()
                    self.local_skipped.append((now_m+6.0,inner.copy()))
                    app.skipped.append((now_m+30.0,inner.copy()))
                continue
            if kind is None:
                patch=app.image[max(0,y-4):y+h+4,max(0,x-5):x+w+5]
                hint=label_hint(inner)
                rows=self.reader.recognize_bgr(patch,upscale=4)
                joined="".join(row["text"] for row in rows)
                kind=self._classify_loot(hint,rows,time.monotonic())
                if _is_flask_drop(joined):
                    if inner.size:
                        now_m=time.monotonic()
                        self.local_skipped.append((now_m+6.0,inner.copy()))
                        app.skipped.append((now_m+30.0,inner.copy()))
                    continue
            if kind and not self.stop.is_set() and app.ready():
                app.pick(key,kind,time.monotonic())
                return
        app.skip(time.monotonic())

    def local_storage(self,app):
        if self.stop.is_set() or not app.service_cards or app.manual or not app.ready() or time.monotonic()>=app.next_service:
            return
        cards=dict(app.service_cards)
        for key,(action,point) in cards.items():
            if self.order.stage=="town" and self.order.owns_portal and action not in ("town_portal","enter_portal","portal_approach"):
                continue
            if self.order.stage=="storage_pending" and self.order.item.get("approvalKey"):
                from .boot_purchase import verify_private_deposit
                if action=="deposit":
                    self.order.deposit_verified=verify_private_deposit(self.order,app,key,point)
                    if not self.order.deposit_verified:
                        self.order.halt(app,"기존 장화 개인 보관함 입고 미확인")
                    return
                if action not in ("open_stash","stash_tab","close_stash","close_bag","balance"):
                    continue
                if action=="close_stash" and not self.order.deposit_verified:
                    self.order.halt(app,"기존 장화 미보관 · 가방 유지")
                    return
            if action=="classify":
                tab=app.local_tab(app.service_image,point)
                if not self.stop.is_set():
                    app.route_items([key],tab or "보류")
                return
            if action=="balance":
                app.report_balance(key,"로컬 화폐 확인")
                return
            if action in ("sell","keep"):
                if not app.candidate or app.candidate[0]!=point:
                    return
                item=inventory.classify(app.candidate[1],app.level)
                text=re.sub(r"\s","",str(item.name)+app.candidate[1])
                protected=any(name and re.sub(r"\s","",name) in text for name in self.protected_names)
                decision="sell" if item.action=="review" and not protected and not self.order.stage else "keep"
                if action!=decision:
                    continue
            elif action not in ("check_bag","town_portal","enter_portal","camp_approach","vendor_approach","camp_depart","portal_approach",
                                "identify","leave_identifier","leave_vendor","open_vendor","vendor_trade","close_vendor",
                                "open_stash","stash_tab","deposit","close_stash","close_bag","return",
                                "return_waypoint","waypoint_hover","waypoint_travel","waypoint_tab","waypoint_close"):
                continue
            app.storage_step(key)
            return

    def local_passive(self, app):
        now = time.monotonic()
        if now < self.passive_next or not app.ready():
            return
        _, frame = app.capture()
        if frame is None or frame.shape[:2] != (576, 960):
            return
        from ui_header_detector import detect_ui_headers
        panels = detect_ui_headers(frame).visible_panels
        if not app.passive_open or "passive" not in panels:
            self.passive_searched = False
            self.passive_pre_search = None
            self.passive_tf_logged.clear()
            app.passive_step("open")
            self.passive_next = now + 0.8
            return
        if app.applied:
            if app.points_before is not None:
                if self.passive_verify_deadline <= 0.0:
                    self.passive_verify_deadline = now + 6.0
                if now >= self.passive_verify_deadline:
                    log_event("session", "passive_verify_timeout", node=app.passive_choice)
                    app.points_before = None
                else:
                    zone = computer.read_latest_zone_from_log(computer.find_poe2_log_path())
                    app.next_service = 0.0
                    app.service_prompt(frame, now, zone)
                if app.points_before is not None:
                    self.passive_next = now + 0.4
                    return
            closed = app.passive_step("close")
            if closed.get("ok"):
                self.events.put(("notice", "패시브 배분 및 적용 확인 완료"))
                self.passive_tried.clear()
                self.passive_zooms = 0
                self.passive_searched = False
                self.passive_pre_search = None
                self.passive_tf_logged.clear()
                self.passive_verify_deadline = 0.0
            self.passive_next = now + 0.6
            return
        if app.selected and not app.applied:
            res = app.passive_step("apply")
            if res.get("ok"):
                self.passive_verify_deadline = now + 6.0
            self.passive_next = now + 0.6
            return
        if app.passive_open and not app.selected and not app.applied:
            pts = panel_mod.passive_points(frame)
            if pts == 0:
                self.events.put(("notice", "사용 가능한 패시브 포인트가 없어 트리를 닫습니다."))
                self.passive_tried.clear()
                self.passive_zooms = 0
                self.passive_searched = False
                self.passive_pre_search = None
                self.passive_tf_logged.clear()
                app.passive_step("close")
                self.passive_next = now + 0.6
                return
            if not self.passive_searched:
                try:
                    cv2.imwrite(str(self.root / "passive_open_latest.jpg"), frame)
                except Exception:
                    pass
                self.passive_pre_search = frame.copy()
                self.passive_searched = True
                sr = app.passive_step("search")
                log_event("session", "passive_search_typed", query=app.passive_choice, ok=bool(sr.get("ok")))
                self.passive_next = now + 0.45
                return
            if app.hover:
                hx, hy, _ = app.hover
                if panel_mod.passive_tooltip is _DEFAULT_PASSIVE_TOOLTIP:
                    matched, lines = panel_mod.passive_tooltip_detail(frame, int(hx), int(hy), app.passive_choice)
                    if lines:
                        log_event(
                            "session",
                            "passive_hover_tooltip",
                            x=int(hx),
                            y=int(hy),
                            matched=bool(matched),
                            lines=[r["text"] for r in lines[:5] if isinstance(r, dict) and "text" in r],
                        )
                else:
                    matched = bool(panel_mod.passive_tooltip(frame, int(hx), int(hy), app.passive_choice))
                if matched:
                    app.passive_step("select", int(hx), int(hy))
                    self.passive_next = now + 0.5
                    return
            def _not_tried(cx, cy):
                return all(math.hypot(cx - tx, cy - ty) > 12.0 for tx, ty in self.passive_tried)
            if self.passive_tracker is None:
                try:
                    from passive_vision import PassiveVisionTracker
                    from poe2_full_tree import resolve_full_tree_json_path
                    self.passive_tracker = PassiveVisionTracker(resolve_full_tree_json_path().parent)
                except Exception:
                    self.passive_tracker = False
            b, g, r = cv2.split(frame)
            gold = ((b < 140) & (g > 115) & (r > 165) & ((r.astype(np.int16) - b.astype(np.int16)) > 55)).astype(np.uint8)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            bright = (gray > 115).astype(np.uint8)
            diff = None
            if self.passive_pre_search is not None and self.passive_pre_search.shape == frame.shape:
                pre_gray = cv2.cvtColor(self.passive_pre_search, cv2.COLOR_BGR2GRAY).astype(np.int16)
                diff = np.clip(gray.astype(np.int16) - pre_gray, 0, 255)
            resp = None
            peaks = ()
            try:
                from passive_vision import PassiveVisionTracker
                if self.passive_tracker and hasattr(self.passive_tracker, "build_node_response_map"):
                    resp = self.passive_tracker.build_node_response_map(frame)
                else:
                    resp = PassiveVisionTracker.build_node_response_map(frame)
                peaks = PassiveVisionTracker.detect_node_peaks(resp, max_peaks=60)
            except Exception:
                peaks = ()
            h, w = frame.shape[:2]
            peak_scored = []
            diff_scored = []
            for px_f, py_f, _ in peaks:
                cx, cy = int(round(px_f)), int(round(py_f))
                if not (121 <= cx <= 809 and 101 <= cy <= 449):
                    continue
                if not _not_tried(cx, cy):
                    continue
                y0, y1 = max(0, cy - 95), min(h, cy + 96)
                x0, x1 = max(0, cx - 95), min(w, cx + 96)
                yy, xx = np.ogrid[y0:y1, x0:x1]
                d2 = (xx - cx) ** 2 + (yy - cy) ** 2
                sub_gold = gold[y0:y1, x0:x1]
                sub_bright = bright[y0:y1, x0:x1]
                near_gold = int(sub_gold[(d2 >= 14**2) & (d2 <= 95**2)].sum())
                if near_gold <= 0:
                    continue
                near_gold_diff = int(sub_gold[(d2 >= 14**2) & (d2 <= 85**2)].sum())
                inner_gold = int(sub_gold[d2 <= 7**2].sum())
                ring_bright = int(sub_bright[(d2 >= 5**2) & (d2 <= 18**2)].sum())
                if diff is not None and near_gold_diff > 0:
                    search_diff_px = int((diff[y0:y1, x0:x1][d2 <= 16**2] >= 24).sum())
                    if search_diff_px >= 6:
                        diff_scored.append((inner_gold >= 14, -search_diff_px, -near_gold_diff, cx, cy))
                peak_scored.append((inner_gold >= 14, -ring_bright, -near_gold, ring_bright, cx, cy))
            diff_scored.sort(key=lambda item: (item[0], item[1], item[2]))
            priority_diff = []
            for _, _, _, cx, cy in diff_scored:
                if all(math.hypot(cx - ox, cy - oy) > 12.0 for ox, oy in priority_diff):
                    priority_diff.append((cx, cy))
            peak_scored.sort(key=lambda item: (item[0], item[1], item[2]))
            candidates = list(priority_diff)
            for _, _, _, ring_bright, cx, cy in peak_scored:
                if ring_bright >= 12 and all(math.hypot(cx - ox, cy - oy) > 12.0 for ox, oy in candidates):
                    candidates.append((cx, cy))
            if self.passive_tracker:
                try:
                    tf = self.passive_tracker.estimate_transform(frame)
                except Exception:
                    tf = None
                if self.passive_zooms not in self.passive_tf_logged:
                    self.passive_tf_logged.add(self.passive_zooms)
                    log_event(
                        "session",
                        "passive_transform",
                        zoom=self.passive_zooms,
                        method=getattr(tf, "method", None) if tf else None,
                    )
                if tf is not None:
                    try:
                        from poe2_full_tree import load_full_passive_tree
                        from .poe2_quest_goal_matcher import normalize_ko_text
                        target = normalize_ko_text(app.passive_choice)
                        scored = []
                        for n in load_full_passive_tree().get("nodes", {}).values():
                            matched = panel_mod.passive_text_matches(n.get("name_ko", ""), target)
                            if not matched:
                                matched = any(panel_mod.passive_text_matches(st, target) for st in (n.get("stats") or ()))
                            if not matched:
                                continue
                            px_f, py_f = tf.tree_to_img(n["x"], n["y"])
                            cx, cy = int(round(px_f)), int(round(py_f))
                            if not (121 <= cx <= 809 and 101 <= cy <= 449):
                                continue
                            if resp is not None:
                                y0s, y1s = max(101, cy - 10), min(450, cy + 11)
                                x0s, x1s = max(121, cx - 10), min(810, cx + 11)
                                patch = resp[y0s:y1s, x0s:x1s]
                                if patch.size and float(patch.max()) > 0.0:
                                    py_rel, px_rel = np.unravel_index(int(np.argmax(patch)), patch.shape)
                                    cx = max(121, min(809, x0s + int(px_rel)))
                                    cy = max(101, min(449, y0s + int(py_rel)))
                            if not _not_tried(cx, cy):
                                continue
                            y0, y1 = max(0, cy - 95), min(h, cy + 96)
                            x0, x1 = max(0, cx - 95), min(w, cx + 96)
                            yy, xx = np.ogrid[y0:y1, x0:x1]
                            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
                            sub_gold = gold[y0:y1, x0:x1]
                            donut_gold = int(sub_gold[(d2 >= 25**2) & (d2 <= 95**2)].sum())
                            center_gold = int(sub_gold[d2 <= 10**2].sum())
                            scored.append((center_gold >= 12, -donut_gold, cx, cy))
                        scored.sort(key=lambda item: (item[0], item[1]))
                        for _, _, cx, cy in scored:
                            if all(math.hypot(cx - ox, cy - oy) > 12.0 for ox, oy in candidates):
                                candidates.append((cx, cy))
                    except Exception:
                        pass
            for _, _, _, ring_bright, cx, cy in peak_scored:
                if ring_bright < 12 and all(math.hypot(cx - ox, cy - oy) > 12.0 for ox, oy in candidates):
                    candidates.append((cx, cy))
            if candidates and len(self.passive_tried) < 16:
                cx, cy = candidates[0]
                self.passive_tried.append((cx, cy))
                app.passive_step("hover", int(cx), int(cy))
                self.passive_next = now + 0.38
                return
            if self.passive_zooms < 3:
                self.passive_zooms += 1
                zr = app.passive_step("zoom_out", 480, 280)
                if zr.get("ok"):
                    self.passive_tried.clear()
                    self.passive_pre_search = None
                self.passive_next = now + 0.55
                return
            try:
                cv2.imwrite(str(self.root / "passive_not_found_latest.jpg"), frame)
            except Exception:
                pass
            log_event("session", "passive_not_found", node=app.passive_choice)
            self.events.put(("notice", f"패시브 ‘{app.passive_choice}’ 노드를 화면에서 확정하지 못해 보류하고 사냥을 재개합니다."))
            app.passive_step("close")
            self.passive_searched = False
            self.passive_pre_search = None
            self.passive_tried.clear()
            self.passive_zooms = 0
            self.passive_tf_logged.clear()
            self.passive_next = now + 0.6
            return

    def order_step(self,app,image):
        p=self.order
        now=time.monotonic()
        if app.manual or self.stop.is_set() or now<self.order_next:
            return
        self.order_next=now+.65
        if time.time()>p.expires:
            p.halt(app,"장비 승인 만료")
            return
        if p.stage in ("results","seller_wait") or p.owns_portal:
            p.prompt(app,now)
            if p.owns_portal and app.storage in ("town_portal","enter_portal"):
                if app.inspect(image) and app.storage in ("town_portal","enter_portal"):
                    self.local_storage(app)
            return
        if p.stage=="town" and app.busy():
            return
        if p.stage in ("waypoint","make_space"):
            p.halt(app,"거래 마을 또는 가방 2×2 빈칸 필요 · 구매 중단")
            return
        if p.stage not in ("town","lookup") and not app.ready():
            return
        action={"market":"market","seller":"buy","search":p.search_action()}.get(p.stage,p.stage)
        result=p.step(app,p.token,action)
        if not result.get("ok"):
            reason=result.get("reason") or "화면 확인 실패"
            self.events.put(("notice",f"장화 주문 {action} 차단 · {reason}"))
            if p.stage and not app.manual and not self.stop.is_set():
                p.halt(app,reason)
        else:
            self.events.put(("notice",f"장화 주문 · {action} 확인"))

    def paid_step(self,app):
        from ui_header_detector import detect_ui_headers
        from .boot_purchase import merchant_visible,read_zone
        now=time.monotonic()
        if not app.ready() or now<self.order_next or app.manual or self.stop.is_set():
            return
        self.order_next=now+1
        if time.time()>self.order.expires:
            self.order.halt(app,"장비 정비 시간 초과 · 기존 장화 보존")
            return
        _,frame=app.capture()
        if frame is None:
            return
        panels=detect_ui_headers(frame).visible_panels
        if self.order.stage=="bought":
            if merchant_visible(frame):
                action="close"
            elif panels=={"inventory"}:
                action="equip"
            elif not panels:
                action="close" if inventory.vendor_exit(frame,read_zone()) else "inventory"
            else:
                return
        elif self.order.stage=="equipped":
            from .boot_purchase import in_hideout,trade_zone
            if self.order.item.get("approvalKey") and not panels and (in_hideout() or not trade_zone()):
                if not getattr(self.order,"town_notice",False):
                    self.order.town_notice=True
                    self.events.put(("notice","기존 장화는 가방에 보존 중 · 마을 이동 확인 후 개인 보관함에 보관합니다."))
                return
            if panels and panels!={"inventory"}:
                return
            action="close" if panels else "stash"
        else:
            return
        result=self.order.step(app,self.order.token,action)
        if not result.get("ok"):
            self.events.put(("notice",f"장화 {action} 차단 · "+result.get("reason","화면 확인 실패")))
        log_event("session","local_equipment",action=action,result=result)
        self.order_failures=0 if result.get("ok") else self.order_failures+1
        if self.order_failures>=3 and not app.manual:
            app.block_storage("장화 상태를 확인하지 못했습니다. 현재 장비와 가방을 유지합니다.")

    def request_paid_review(self):
        self.review_requested=True

    def focus_allowed(self):
        return not self.stop.is_set() and (not self.computer.manual or self.review_requested)

    def _startup_safe(self,agent,order,deadline):
        if not (self.connected and self.sessions==1 and time.monotonic()<deadline
                and not self.stop.is_set() and not self.order.stage and self.messages.empty()
                and order.get("stage") not in ("buy_sent","bought","swap_sent","equipped","storage_pending")):
            return False
        info=read(self.root/"continuous_stream_status.json")
        return (_waypoint_safe(self.computer,agent,info)
                and not any(source.get(key) for source in (agent,info)
                            for key in ("menu","menuOpen","interrupted","interruption","storage",
                                        "travel","waypoint","manual")))

    def _startup_allowed(self,agent,order,message):
        deadline=getattr(self,"_startup_until",0)
        if not deadline or message is not None or not self._startup_safe(agent,order,deadline):
            self._startup_until=0
            return False
        return True

    def _try_startup_waypoint(self,shot,frame):
        deadline=self._startup_until
        self._startup_until=0
        def eligible():
            return self._startup_safe(read(self.root/"reflex_bot_status.json"),
                                      read(self.root/"boot_order.json"),deadline)
        if not eligible() or not panel_mod.waypoint_map(frame):
            return False
        if self.computer.close_accidental_waypoint(shot,frame,eligible):
            log_event("session","startup_waypoint_closed")
        return True

    def tick(self,image):
        app=self.computer
        order=read(self.root/"boot_order.json")
        self.protected_names={order.get("previous"),(order.get("item") or {}).get("name")}
        self.protected_names.update(read(self.root/"gear_changes.json").get("protected",[]))
        if self.stop.is_set():
            return
        message=self.messages.get_nowait() if not self.messages.empty() else None
        agent=read(self.root/"reflex_bot_status.json")
        from .gear_advice import PROTECTED
        self.protected_names.update(PROTECTED)
        if message and isinstance(message[1],str) and message[1].startswith("장비 구매 승인"):
            match=re.fullmatch(r"장비 구매 승인\|([a-f0-9]{32})",message[1])
            if (not match or message[0] is not None or app.manual or app.storage or app.busy()
                    or app.passive_choice or self.order.stage or self.stop.is_set()
                    or (self.root/"continuous_stream_stop.flag").exists()):
                self.events.put(("notice","장비 승인 차단 · 요청 형식, 중지 또는 다른 작업 진행 상태 확인 필요"))
                return
            result=self.order.approve(match[1],app.level)
            self.events.put(("notice","장화 개별 승인 접수 · 매물 재검증 예정" if result["ok"]
                             else "장비 승인 차단 · "+result["reason"]))
            return
        if message == (None, "마우스 이동으로 변경"):
            from .input_settings import change
            if self.order.stage or order.get("stage") in ("buy_sent","bought","swap_sent","equipped","storage_pending"):
                result = "장비 거래 진행 중에는 이동 설정을 변경할 수 없습니다."
            else:
                result = change(app, agent)
            log_event("session", "input_settings", reason=result)
            self.events.put(("notice", result))
            return
        if message and self.order.stage:
            self.events.put(("notice","장비 주문 처리 중 · 다른 작업 요청을 차단했습니다."))
            return
        startup=self._startup_allowed(agent,order,message)
        moved=agent.get("uiAutoMoveAt")
        token=agent.get("autoMoveAt") or moved
        intent=read(self.root/"continuous_stream_status.json") if token else {}
        if (app.manual or message or self.order.stage or app.storage or app.passive_open
                or any(intent.get(k) for k in ("manual","travel","waypoint","farmDestination",
                                               "farmReturning","pendingTownTask","pendingTrade","menu"))):
            self._seen_move=token or getattr(self,"_seen_move",None)
        pending=bool(moved and moved!=getattr(self,"_seen_move",None)
                     and 0<=time.time()-moved<=3 and agent.get("mode") in _WAYPOINT_MODES)
        if self.order.stage=="storage_pending":
            self.order.prompt(app,time.monotonic())
            if self.order.stage and not app.manual and not self.stop.is_set():
                if app.inspect(image) and app.storage:
                    self.local_storage(app)
            return
        elif self.order.stage in ("bought","equipped"):
            self.paid_step(app)
            return
        elif self.order.stage:
            self.order_step(app,image)
            return
        elif order.get("stage") in ("buy_sent","bought","swap_sent","equipped","storage_pending"):
            if not self.protected:
                self.protected=True
                self.events.put(("notice","구매 장비 보호 중 · 기존 구매품을 대조하고 장착하려면 ‘구매 장화 장착’을 입력하세요. 새 구매는 하지 않습니다."))
            if message==(None,"구매 장화 장착"):
                self.review_requested=True
            if (self.review_requested and order.get("stage")=="buy_sent"
                    and order.get("id") and app.manual and app.ready()):
                self.review_requested=False
                ok=self.order.resume_paid(app,order["id"])
                self.events.put(("notice","가방 실물 확인 완료 · 장착 진행 중" if ok else "구매 내역 또는 장착 상태를 확인하지 못했습니다."))
                if ok:
                    return
            app.manual=True
            return
        if app.manual:
            if time.monotonic()>=self.order_next and app.field_travel_hold():
                self.order_next=time.monotonic()+2
                if app.recover_field_travel_hold().get("ok"):
                    self.events.put(("notice","반복 사냥 이동 보류 자동 해제 · 전투와 탐색을 재개합니다."))
                    return
            if time.monotonic()>=self.order_next and app.vendor_sale_hold():
                self.order_next=time.monotonic()+2
                if app.recover_vendor_sale_hold().get("ok"):
                    self.events.put(("notice","상점 판매 지연 보류 자동 복구 · 장착품 대조 후 정리를 이어갑니다."))
                    return
            if time.monotonic()>=self.order_next and app.stash_full_hold():
                self.order_next=time.monotonic()+2
                if app.recover_stash_full_hold().get("ok"):
                    self.events.put(("notice","보관함 가득참 보류 자동 복구 · 장착품 확인 후 창을 닫고 복귀합니다."))
                    return
            if time.monotonic()>=self.order_next and app.field_bag_hold():
                self.order_next=time.monotonic()+2
                if app.gear_reference is None and (self.root/"verified_bag.png").is_file():
                    import cv2
                    app.gear_reference=cv2.imread(str(self.root/"verified_bag.png"))
                if app.gear_reference is not None and app.finish_bag_review(True).get("ok"):
                    app.check_bag_after=time.monotonic()+15
                    app.cleanup_checked=False
                    self.events.put(("notice","장착품 재확인 완료 · 가방을 닫고 진행을 재개합니다."))
            return
        if self.advice.result is not None:
            self.advice.local_review(app.level,agent.get("deaths") or 0)
        if message:
            _,value=message
            if value.startswith("장비 추천"):
                from .gear_card import SLOTS
                if app.level<=1:
                    from .controller import latest_player_level
                    from .poe2_quest_goal_matcher import find_poe2_log_path
                    app.level=latest_player_level(find_poe2_log_path()) or 1
                slot=value[len("장비 추천"):].strip() or "boots"
                slot=next((k for k,v in SLOTS.items() if v==slot),slot)
                self.advice.local_review(app.level,agent.get("deaths") or 0,slot)
                return
            if match:=re.fullmatch(r"골드 목표 ([0-9]{1,9}|취소)",value):
                target=int(match[1]) if match[1].isdigit() else 0
                self.set_gold(target)
                self.events.put(("notice",f"골드 목표 {target:,} · 안전할 때 잔액을 확인합니다." if target else "골드 목표 해제"))
            elif value in ("정리","가방 정리","보관","인벤토리 정리"):
                app.authorize_task("정리")
                result=app.start_stash(False)
                self.events.put(("notice","가방 정리 요청을 받았습니다." if result.get("ok") else "안전한 가방 점검 시점에 다시 시도하세요."))
            elif (match := re.fullmatch(r"패시브\s+([가-힣A-Za-z0-9%+\- ]{2,40})", value.strip())) and match[1].strip() not in ("변경", "초기화", "환불"):
                choice = match[1].strip()
                if choice == "취소":
                    app.passive_choice = None
                    self.passive_tried.clear()
                    self.passive_zooms = 0
                    self.passive_searched = False
                    self.passive_pre_search = None
                    self.passive_tf_logged.clear()
                    self.events.put(("notice", "패시브 배분 요청을 취소했습니다."))
                else:
                    app.passive_choice = choice
                    self.passive_tried.clear()
                    self.passive_zooms = 0
                    self.passive_searched = False
                    self.passive_pre_search = None
                    self.passive_tf_logged.clear()
                    self.passive_next = 0.0
                    self.passive_verify_deadline = 0.0
                    self.events.put(("notice", f"패시브 ‘{choice}’ 로컬 배분 예약 · 안전 지점에서 확인 후 적용합니다."))
            else:
                self.events.put(("notice","실행, 정지, 상태, 가방 정리, 골드 목표 숫자, 골드 목표 취소를 지원합니다."))
        def eligible():
            return (not self.order.stage and not message and self.messages.empty()
                    and accidental_waypoint(app,read(self.root/"reflex_bot_status.json"),
                        read(self.root/"continuous_stream_status.json"),moved,time.time()))
        from .farm_travel import sync_portal
        sync_portal(app, agent.get("currentZone"), time.monotonic())
        from .story_travel import StoryTravel
        if not hasattr(self,"story"):
            self.story=StoryTravel()
        if self.story.tick(self,agent,message):
            self._seen_move=token or getattr(self,"_seen_move",None)
            return
        if ((pending or agent.get("mode")=="UI_OPEN_SAFE_PAUSE") and not app.manual
                and not self.stop.is_set() and not agent.get("detectedMonsters")
                and not agent.get("bossPattern")):
            now=time.monotonic()
            deadline=getattr(app,"checkpoint_until",0)
            if not deadline or now>=deadline+1:
                app.checkpoint_until=now+1.2
            if not app.ready():
                return
            shot,frame=app.capture()
            if frame is None:
                return
            if self.story.adopt_world(self,agent,message,shot,frame):
                self._startup_until=0
                app.checkpoint_until=0
                self._seen_move=token or getattr(self,"_seen_move",None)
                return
            if pending:
                self._startup_until=0
                if panel_mod.waypoint_layout(frame):
                    if eligible():
                        def consume():
                            self._seen_move=moved
                        if app.close_accidental_waypoint(shot,frame,eligible,consume):
                            computer.bot.write_json_safe(self.root/"waypoint_closed.json",
                                                         dict(at=moved,closed=time.time()))
                            log_event("session","accidental_waypoint_closed")
                    return
                if agent.get("mode")!="UI_OPEN_SAFE_PAUSE":
                    return
            elif startup and self._try_startup_waypoint(shot,frame):
                return
            if panel_mod.checkpoint_map(frame):
                if app.close_checkpoint(shot,frame):
                    self._seen_move=token
                    log_event("session","checkpoint_map_closed")
                return
        app.checkpoint_until=0
        if app.cards:
            status=read(self.root/"reflex_bot_status.json")
            from .loot_return import pickup_allowed
            if not pickup_allowed(status):
                app.reset()
                return
            if time.monotonic()>=app.until:
                app.reset()
            else:
                self.local_loot(app)
                return
        if app.storage == "passive" and app.passive_choice and not app.manual and not self.stop.is_set():
            self.local_passive(app)
            return
        if (app.storage and app.service_cards and not app.inventory_opened and time.monotonic()<app.next_service
                and not self.state().get("detectedMonsters")):
            self.local_storage(app)
            return
        app.gold_check=bool(self.gold_target)
        if not self.gold_target and not self.order.stage and not app.storage and not app.inventory_opened:
            from .farm_travel import death_travel_due, local_reset
            info=read(self.root/"continuous_stream_status.json")
            if death_travel_due(info,app):
                if travel_blocked(app, read(self.root/"reflex_bot_status.json")):
                    return
                if local_reset(app,info,time.monotonic()):
                    return
        if self.gold_target and not app.storage and not app.inventory_opened:
            now=time.monotonic()
            if app.verified_gold is None and now>=self.gold_next:
                app.cleanup_checked=False
                self.gold_next=now+60
            info=read(self.root/"continuous_stream_status.json")
            if (app.cleanup_checked and info.get("instanceResetNeeded") and info.get("goldFarming")
                    and info.get("farmDestination") and info.get("fallbackZone")==info.get("farmDestination")):
                from .farm_travel import local_reset
                if travel_blocked(app, read(self.root/"reflex_bot_status.json")):
                    return
                if local_reset(app,info,now):
                    return
        parts=app.inspect(image)
        if app.storage == "passive" and app.passive_choice and not app.manual and not self.stop.is_set():
            self.local_passive(app)
            return
        if parts and app.storage:
            self.local_storage(app)

    def run_local(self):
        self.connected=True
        self.sessions=1
        self._startup_until=time.monotonic()+30
        log_event("session","local_started")
        try:
            while not self.stop.wait(.18):
                if hasattr(self,"story"):
                    self.story.poll(self.computer)
                if self.market_search.step():
                    continue
                image=self.frame()
                if image:
                    self.frames+=1
                    self.tick(image)
        except Exception as exc:
            self.computer.manual=True
            self.connection_issue=type(exc).__name__
            import traceback
            log_event("session","local_error",reason=type(exc).__name__,trace=traceback.format_exc(limit=6))
            self.events.put(("notice","로컬 처리 오류로 입력을 중지했습니다. "+type(exc).__name__))
            self.stop.set()
        finally:
            self.connected=False
            if self.reader is not None:
                self.reader.close()

    def run(self):
        self.run_local()
