from pathlib import Path
from functools import lru_cache
import os
import time

import cv2
from . import poe2_local_reflex_bot as bot
from .state import log_event


@lru_cache(maxsize=1)
def _button():
    return cv2.imread(str(Path(__file__).with_name("checkpoint_button.png")), 0)


def revive_point(image):
    if image is None or _button() is None or bot.estimate_hp_mp_ratio_bgr(image)[0] > .02:
        return None
    frame = cv2.resize(image,(960,576))
    red = cv2.inRange(frame[384:410,423:539],(0,0,100),(80,80,255))
    if cv2.countNonZero(red)<=50:
        return None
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


def recover(call, hwnd, processes):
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
    success = return_to_checkpoint(lambda name, params: call(name, **params), capture, ready)
    log_event("session", "revive_click" if success else "revive_blocked", reason=None if success else reason)
    return success
