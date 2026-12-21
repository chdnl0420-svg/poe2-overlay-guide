import base64
import json
import queue
import re
import threading
import time
from pathlib import Path

from .state import read, log_event
from .computer import GameComputer, label_hint
from . import inventory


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


def category(hint,text):
    name=re.sub(r"\s+","",text)
    if re.fullmatch(r"(?:[가-힣]+)?(?:주얼|쥬얼|에메랄드|사파이어|루비|다이아몬드)|(?:[a-z]+)*(?:jewel|emerald|sapphire|ruby|diamond)",name,re.I):
        return "jewel"
    if not name or hint.startswith("파랑") or re.search(r"플라스[크그]|플래스크|flask|거점|체크포인트|포털|전이문|보관함|상인|야영지|은신처|골드|퀘스트목표",name,re.I):
        return None
    if "미가공" in name or "스킬젬" in name:
        return "gem"
    if name.endswith(("오브","주문서","파편","에센스","연마석","숫돌","방어구장인의고철")):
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
        self.order_next=0.
        self.order_failures=0
        self.protected=False
        self.review_requested=False
        self.instance_key=""
        self.gold_target=read(root/"gold_goal.json").get("target",0)
        self.gold_next=0.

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
        path = Path(shot.get("path", ""))
        if path.parent != self.root / "reflex_live_frames" or path.suffix != ".jpg" or not foreground_game_hwnd():
            return None
        try:
            image = path.read_bytes()
        except OSError:
            return None
        if not image.endswith(b"\xff\xd9"):
            return None
        self.last_frame=data["ts"]
        return base64.b64encode(image).decode("ascii")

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
            patch=app.image[max(0,y-4):y+h+4,max(0,x-5):x+w+5]
            hint=label_hint(app.image[y+2:y+h-2,x+2:x+w-2])
            rows=self.reader.recognize_bgr(patch,upscale=4)
            if re.search(r"플라스[크그]|플래스크|flask","".join(row["text"] for row in rows),re.I):
                from .flask_upgrade import inspect_drop
                inspect_drop(app,self.reader,(x,y,w,h))
                app.skip(time.monotonic())
                return
            kind=category(hint," ".join(row["text"] for row in rows))
            if kind and not self.stop.is_set() and app.ready():
                app.pick(key,kind,time.monotonic())
                return
        app.skip(time.monotonic())

    def local_storage(self,app):
        if self.stop.is_set() or not app.service_cards or app.manual or not app.ready() or time.monotonic()>=app.next_service:
            return
        cards=dict(app.service_cards)
        for key,(action,point) in cards.items():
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
                decision="sell" if item.action=="review" and not any(name and (name in item.name or name in app.candidate[1]) for name in self.protected_names) else "keep"
                if action!=decision:
                    continue
            elif action not in ("check_bag","town_portal","enter_portal","camp_approach","vendor_approach","camp_depart",
                                "identify","leave_identifier","leave_vendor","open_vendor","vendor_trade","close_vendor",
                                "open_stash","stash_tab","deposit","close_stash","close_bag","return"):
                continue
            app.storage_step(key)
            return

    def paid_step(self,app):
        from ui_header_detector import detect_ui_headers
        from .boot_purchase import merchant_visible,read_zone
        now=time.monotonic()
        if not app.ready() or now<self.order_next or app.manual or self.stop.is_set():
            return
        self.order_next=now+1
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
            if panels and panels!={"inventory"}:
                return
            action="close" if panels else "stash"
        else:
            return
        result=self.order.step(app,self.order.token,action)
        log_event("session","local_equipment",action=action,result=result)
        self.order_failures=0 if result.get("ok") else self.order_failures+1
        if self.order_failures>=3 and not app.manual:
            app.block_storage("장화 상태를 확인하지 못했습니다. 현재 장비와 가방을 유지합니다.")

    def request_paid_review(self):
        self.review_requested=True

    def focus_allowed(self):
        return not self.stop.is_set() and (not self.computer.manual or self.review_requested)

    def tick(self,image):
        app=self.computer
        order=read(self.root/"boot_order.json")
        self.protected_names={order.get("previous"),(order.get("item") or {}).get("name")}
        self.protected_names.update(read(self.root/"gear_changes.json").get("protected",[]))
        if self.stop.is_set():
            return
        message=self.messages.get_nowait() if not self.messages.empty() else None
        if self.order.stage=="storage_pending":
            self.order.prompt(app,time.monotonic())
        elif self.order.stage in ("bought","equipped"):
            self.paid_step(app)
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
        if message:
            _,value=message
            if match:=re.fullmatch(r"골드 목표 ([0-9]{1,9}|취소)",value):
                target=int(match[1]) if match[1].isdigit() else 0
                self.set_gold(target)
                self.events.put(("notice",f"골드 목표 {target:,} · 안전할 때 잔액을 확인합니다." if target else "골드 목표 해제"))
            elif value in ("정리","가방 정리","보관","인벤토리 정리"):
                app.authorize_task("정리")
                result=app.start_stash(False)
                self.events.put(("notice","가방 정리 요청을 받았습니다." if result.get("ok") else "안전한 가방 점검 시점에 다시 시도하세요."))
            else:
                self.events.put(("notice","실행, 정지, 상태, 가방 정리, 골드 목표 숫자, 골드 목표 취소를 지원합니다."))
        if app.cards:
            status=read(self.root/"reflex_bot_status.json")
            if status.get("detectedMonsters") or status.get("bossPattern") or status.get("mode")!="MOVE":
                app.reset()
                return
            if time.monotonic()>=app.until:
                app.reset()
            else:
                self.local_loot(app)
                return
        if (app.storage and app.service_cards and not app.inventory_opened and time.monotonic()<app.next_service
                and not self.state().get("detectedMonsters")):
            self.local_storage(app)
            return
        app.gold_check=bool(self.gold_target)
        if self.gold_target and not app.storage and not app.inventory_opened:
            now=time.monotonic()
            if app.verified_gold is None and now>=self.gold_next:
                app.cleanup_checked=False
                self.gold_next=now+60
            info=read(self.root/"continuous_stream_status.json")
            if (app.cleanup_checked and info.get("instanceResetNeeded") and info.get("goldFarming")
                    and info.get("farmDestination") and info.get("fallbackZone")==info.get("farmDestination")):
                from .farm_travel import local_reset
                if local_reset(app,info,now):
                    return
        parts=app.inspect(image)
        if parts and app.storage:
            self.local_storage(app)

    def run_local(self):
        self.connected=True
        self.sessions=1
        log_event("session","local_started")
        try:
            while not self.stop.wait(.18):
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
