from pathlib import Path
from functools import lru_cache
import os
import time
import atexit
import re
import threading
import subprocess

import cv2
from . import poe2_local_reflex_bot as bot
from .state import log_event


@lru_cache(maxsize=1)
def _button():
    return cv2.imread(str(Path(__file__).with_name("checkpoint_button.png")), 0)


_life_label = re.compile(r"^(?:생\s*명\s*력|life)\s*[:：]?\s*", re.I)
_reader = None
_busy = threading.Lock()


def _zero_life(lines):
    values = [_life_label.sub("", line.strip()) for line in lines
              if _life_label.match(line.strip())]
    return len(values) == 1 and bool(re.fullmatch(
        r"0\s*/\s*[1-9](?:[0-9]{0,5}|[0-9]{0,2},[0-9]{3})", values[0]))


@atexit.register
def _close_reader():
    global _reader
    reader, _reader = _reader, None
    if reader is not None:
        try:
            reader.close()
        except (OSError, subprocess.TimeoutExpired):
            pass


def _life_lines(crop):
    # WinRT startup and pipe reads can hang. Allow only one in-flight crop,
    # never reuse a late result for another frame.
    global _reader
    if not _busy.acquire(False):
        return []
    done = threading.Event()
    lines = []
    try:
        if _reader is None or _reader._closed:
            from .poe2_quest_goal_matcher import PersistentWinRtOcr
            _reader = PersistentWinRtOcr("ko")
        reader = _reader
        image = crop.copy()

        def abort_stalled_read():
            if not done.is_set():
                try:
                    reader.close()
                except (OSError, subprocess.TimeoutExpired):
                    pass

        def read():
            try:
                rows = reader.recognize_bgr(image, upscale=max(2, 720/image.shape[1]))
                for row in rows:
                    if (row["x"] <= 0 or row["x"] + row["w"] >= image.shape[1]
                            or row["y"] <= 0 or row["y"] + row["h"] >= image.shape[0]):
                        if _life_label.match(row["text"]):
                            lines.clear()
                            return
                        continue
                    lines.append(row["text"])
            except Exception:
                lines.clear()
            finally:
                done.set()
                _busy.release()

        threading.Thread(target=read, daemon=True).start()
    except Exception:
        _busy.release()
        return []
    if done.wait(.35):
        return lines
    watchdog = threading.Timer(4, abort_stalled_read)
    watchdog.daemon = True
    watchdog.start()
    return []


def death_banner(frame):
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return False
    h, w = frame.shape[:2]
    if h < 120 or w < 160:
        return False
    hp, mp = bot.estimate_hp_mp_ratio_bgr(frame)
    if hp > .15 or (mp < .02 and _button_point(frame) is None):
        return False
    return _zero_life(_life_lines(frame[int(.71*h):int(.79*h), :int(.15*w)]))


def _banner_visible(frame):
    red=cv2.inRange(frame[384:410,423:539],(0,0,100),(80,80,255))
    return cv2.countNonZero(red)>50


def revive_point(image, *, recap=False):
    if image is None or bot.estimate_hp_mp_ratio_bgr(image)[0] > .02:
        return None
    point = _button_point(image)
    if point and (recap or _banner_visible(cv2.resize(image,(960,576)))):
        if death_banner(image):
            return point
    return revive_point_from_overlay(image)


def revive_point_from_overlay(image):
    """Fallback death-screen detector using red '사망했습니다' banner + center revive button OCR/fallback."""
    if image is None or getattr(image, "ndim", 0) != 3 or image.shape[2] != 3:
        return None
    frame = cv2.resize(image, (960, 576)) if image.shape[:2] != (576, 960) else image
    hp_ratio = float(bot.estimate_hp_mp_ratio_bgr(frame)[0])
    if hp_ratio > 0.18:
        return None
    if not _banner_visible(frame):
        return None
    rows = []
    try:
        from . import panels as _panels
        crop = frame[375:455, 410:560]
        rows = _panels.passive_text(crop) or []
    except Exception:
        rows = []
    has_death = False
    death_row = None
    revive_pt = None
    for row in rows:
        txt = str(row.get("text") or "")
        low = txt.lower()
        if any(k in txt for k in ("사망", "죽었")) or any(k in low for k in ("died", "dead")):
            has_death = True
            death_row = row
        if any(k in txt for k in ("부활", "체크", "은신처", "마을")) or any(k in low for k in ("revive", "checkpoint", "resurrect")):
            rx = 410 + int(round(float(row["x"]) + float(row["w"]) * 0.5))
            ry = 375 + int(round(float(row["y"]) + float(row["h"]) * 0.5))
            revive_pt = (rx, ry)
    if has_death and revive_pt is None and death_row is not None:
        # 8px-tall revive button text can be mangled by OCR; place click directly below '사망했습니다'.
        rx = max(430, min(530, 410 + int(round(float(death_row["x"]) + float(death_row["w"]) * 0.5)) + 10))
        ry = max(418, min(442, 375 + int(round(float(death_row["y"]) + float(death_row["h"]))) + 26))
        revive_pt = (rx, ry)
    # If HP is definitively 0.0 and red death banner is visible, fall back to center revive button even if OCR mangles Korean glyphs
    if revive_pt is None and hp_ratio <= 0.02:
        revive_pt = (480, 430)
        has_death = True
    if (has_death or hp_ratio <= 0.02) and revive_pt is not None:
        ih, iw = image.shape[:2]
        return (
            round(revive_pt[0] * iw / 960),
            round(revive_pt[1] * ih / 576),
        )
    return None


def _button_point(image):
    if _button() is None:
        return None
    frame = cv2.resize(image,(960,576))
    text = _button()[:,26:-26]
    row = cv2.cvtColor(frame[415:445,342:650],cv2.COLOR_BGR2GRAY)
    _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(row,text,cv2.TM_CCOEFF_NORMED))
    if score<=.82:
        return None
    return round((342+x+text.shape[1]/2)*image.shape[1]/960),round((415+y+text.shape[0]/2)*image.shape[0]/576)


def _confirmed(image):
    return revive_point(image) is not None


def return_to_checkpoint(worker, capture, ready):
    if not ready():
        return False
    frame, point = capture()
    if not _confirmed(frame):
        return False

    def guarded(action, args):
        if not ready():
            return {"ok": False}
        if action == "click":
            fresh, target = capture()
            if target != point or not _confirmed(fresh) or not ready():
                return {"ok": False}
        return worker(action, args)

    reply = bot.smooth_click(guarded, *point, button="left", settle_fn=time.sleep)
    return bool(reply.get("ok") and not reply.get("emergencyStopped"))


def chart_point(frame):
    point=revive_point(frame)
    if not point or frame.shape[:2]!=(576,960):
        return None
    x,y=point
    expected=409 if abs(x-480)<8 else 337 if abs(x-551)<8 else None
    if expected is None:
        return None
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    for cx in (expected,expected-1,expected+1):
        bars=(gray[y-7:y+6,cx-8:cx+8]>115).sum(axis=0)
        if (bars[2:4].max()>=4 and bars[5:7].max()>=9 and bars[9:11].max()>=2 and
                bars[12:14].max()>=6 and bars[[0,4,8,11,15]].max()<4):
            return expected,y
    return None


def recap_close(frame):
    from .panels import close_point,passive_text
    from .poe2_quest_goal_matcher import normalize_ko_text
    if frame is None or bot.estimate_hp_mp_ratio_bgr(frame)[0]>.02:
        return None
    if (frame.shape[:2]==(576,960) and revive_point(frame,recap=True)
            and close_point(frame,643,206,recap=True)):
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        panel = gray[231:401,310:646]
        heading = gray[199:213,454:504]
        damage = gray[254:399,314:470]
        if ((panel < 60).mean() > .84 and 50 <= (heading > 90).sum() <= 145
                and 450 <= (damage > 75).sum() <= 3200):
            return 643,206
    lines=passive_text(frame[20:134,40:921])
    titles=[r for r in lines if normalize_ko_text(r["text"]) in
            ("사망통계","사망정보","사망원인","사망요약","죽음통계","죽음요약","사망분석","deathrecap")]
    if len(titles)!=1:
        return None
    title=titles[0]
    y=20+round(title["y"]+title["h"]/2)
    x=40+title["x"]+title["w"]
    mask=cv2.inRange(frame,(0,0,75),(100,110,255))
    points=[]
    for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        u,v,w,h=cv2.boundingRect(contour)
        pt=u+w//2,v+h//2
        if 7<=w<=20 and 7<=h<=20 and pt[0]>x and abs(pt[1]-y)<8 and close_point(frame,*pt):
            points.append(pt)
    return points[0] if len(points)==1 else None


def recap_toggle(frame,before):
    point=chart_point(before)
    if not point or frame.shape!=before.shape or revive_point(frame,recap=True)!=revive_point(before):
        return None
    x,y=point
    template=cv2.cvtColor(before[y-10:y+11,x-10:x+11],cv2.COLOR_BGR2GRAY)
    patch=cv2.cvtColor(frame[y-10:y+11,x-10:x+11],cv2.COLOR_BGR2GRAY)
    if cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)[0,0]>.80:
        return point
    return None


class DeathRecap:
    def __init__(self,root):
        self.root=root
        self.started=self.clicked=None
        self.before=self.saved=None
        self.finished=False

    def advance(self,frame,click,now,detail=None):
        if self.finished:
            return True
        if frame is None:
            return False
        if self.started is None:
            self.started=now
        if self.clicked is None:
            if now-self.started>=.65 and revive_point(frame,recap=True) and not revive_point(frame):
                opened=recap_close(frame)
                if opened:
                    self.before=frame.copy()
                    self.clicked=now-.65
                    photo=detail() if detail else None
                    self.root.mkdir(parents=True,exist_ok=True)
                    path=self.root/f"death_stats_{int(self.clicked*1000)}.png"
                    if cv2.imwrite(str(path),photo if photo is not None else frame):
                        self.saved=path
                        log_event("session","death_stats_saved",image=str(path),recovered=True)
                    return False
                for path in sorted((self.root.parent/"screenshots").glob("screen_*.jpg"),reverse=True)[:12]:
                    before=cv2.imread(str(path))
                    if before is None:
                        continue
                    point=recap_toggle(frame,before)
                    if point:
                        self.before=before
                        self.clicked=now-.65
                        return False
            point=chart_point(frame)
            if point and click(point,lambda f:chart_point(f)==point):
                self.before=frame.copy()
                self.clicked=now
                log_event("session","death_stats_open",point=point)
            elif now-self.started>=2 and revive_point(frame):
                log_event("session","death_stats_unavailable",reason="chart_not_confirmed")
                self.finished=True
            return self.finished
        elapsed=now-self.clicked
        if elapsed<.65:
            return False
        if self.saved is None:
            delta=cv2.absdiff(frame[35:380],self.before[35:380])
            changed=(cv2.cvtColor(delta,cv2.COLOR_BGR2GRAY)>35).sum()>14000
            changed=bool(changed)
            if not changed and elapsed<2:
                return False
            photo=detail() if detail else None
            if photo is None:
                photo=frame
            view=cv2.resize(photo,(960,576))
            if _banner_visible(view) or not changed:
                if now-self.started<4:
                    self.before=self.clicked=None
                    log_event("session","death_stats_retry",reason="panel_not_open")
                    return False
                log_event("session","death_stats_unavailable",reason="panel_not_open")
                self.finished=True
                return True
            try:
                self.root.mkdir(parents=True,exist_ok=True)
                path=self.root/f"death_stats_{int(self.clicked*1000)}.png"
                if not cv2.imwrite(str(path),photo) or not path.stat().st_size:
                    raise OSError("save")
                self.saved=path
                log_event("session","death_stats_saved",image=str(path),panelChanged=changed)
            except (OSError,cv2.error):
                if elapsed<4:
                    return False
                log_event("session","death_stats_unavailable",reason="save_failed")
                self.finished=True
                return True
        if revive_point(frame):
            self.finished=True
            return True
        point=recap_close(frame)
        if point is None and self.before is not None:
            point=recap_toggle(frame,self.before)
            if point and click(point,lambda f:recap_toggle(f,self.before)==point):
                log_event("session","death_stats_closed")
            return False
        if point and click(point,lambda f:recap_close(f)==point):
            log_event("session","death_stats_closed")
        return False


def recover(call, hwnd, processes,recap=None):
    overlay, worker, agent = processes
    checks = ((bot.OVERLAY_HEARTBEAT_FILE, overlay.pid), (bot.STREAM_STATUS_FILE, os.getpid()),
              (bot.STATUS_FILE, agent.pid))
    reason = "screen_or_button"

    def ready():
        nonlocal reason
        if any(p.poll() is not None for p in processes) or bot.foreground_game_hwnd() != hwnd:
            reason = "process_or_focus"
            return False
        if any(f.exists() for f in (bot.STOP_FLAG, bot.STREAM_STOP_FLAG, bot.OVERLAY_STOP_FLAG, bot.PAUSE_FLAG)):
            reason = "stopped"
            return False
        tools = bot.load_tools_state()
        if tools["auto_move"] or tools["auto_attack"]:
            reason = "inputs_active"
            return False
        for path, pid in checks:
            state = bot.read_json_safe(path) or {}
            try:
                age = time.time()-path.stat().st_mtime
            except OSError:
                age = float("inf")
            if not state.get("running") or state.get("pid") != pid or not -.1 <= age <= 1.25:
                reason = path.stem
                return False
        return True

    def capture():
        shot = call("screenshot", hwnd=hwnd, maxWidth=960, quality=90, inlineImage=False)
        shot["gameHwnd"] = hwnd
        if not shot.get("ok") or shot.get("emergencyStopped") or not bot.game_window_matches(shot):
            return None, None
        image = cv2.imread(shot["path"])
        point=revive_point(image)
        return image,bot.img_to_screen_xy(*point,shot) if point else None

    status = call("status")
    if not status.get("ok") or status.get("emergencyStopped") or status.get("pid") != worker.pid:
        log_event("session", "revive_blocked", reason="worker_status")
        return False
    bot._LAST_CURSOR_XY = status["mouseX"], status["mouseY"]
    if recap and not recap.finished:
        def snap(detail=False):
            shot=call("screenshot",hwnd=hwnd,gemDetail=detail,inlineImage=False)
            shot["gameHwnd"]=hwnd
            if not shot.get("ok") or shot.get("emergencyStopped") or not bot.game_window_matches(shot):
                return None,None
            return shot,cv2.imread(shot["path"])
        if not ready():
            return False
        shot,frame=snap()
        def click(point,verify):
            def guard(name,args):
                if not ready() or not bot.game_window_matches(shot):
                    return {"ok":False}
                if name=="click":
                    _,current=snap()
                    if current is None or not verify(current) or not ready():
                        return {"ok":False}
                return call(name,**args)
            return bot.smooth_click(guard,*bot.img_to_screen_xy(*point,shot),native=True).get("ok")
        if not recap.advance(frame,click,time.time(),lambda:snap(True)[1]):
            return False
    success = return_to_checkpoint(lambda name, params: call(name, **params), capture, ready)
    log_event("session", "revive_click" if success else "revive_blocked", reason=None if success else reason)
    return success
