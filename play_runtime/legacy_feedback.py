"""Passive tap on the legacy loop. Never issues worker requests."""
import os
from pathlib import Path
import time

from .vision_feedback import Feedback


def valid(reply):
    return reply.get("ok") is True and not any(reply.get(k) for k in (
        "error", "pause", "staleEpoch", "emergencyStopped", "nativeFatal", "noop",
        "noOp", "skipped", "blocked")) and reply.get("accepted", True) is True


def acknowledged(event, params, reply, bindings):
    if not valid(reply):
        return []
    keys = reply.get("keys", "")
    if event == "walk_pulse" and keys and not reply.get("iceHeld"):
        labels = [bindings.get(ord(k)) if len(k) == 1 else None for k in keys.split("+")]
        direction = params.get("direction", "")
        if direction in ("up", "down", "left", "right", "up+left", "up+right",
                         "down+left", "down+right") and labels == [
                             "move_"+d for d in direction.split("+")]:
            return labels
    if event == "press_key" and keys and keys == params.get("keys"):
        label = bindings.get(32 if keys == "Space" else ord(keys) if len(keys) == 1 else -1)
        if label and (label == "dodge" if params.get("dodge") else label.startswith("skill_")):
            return [label]
    if reply.get("rightDownMs", 0) > 0 and (
            event == "click" and params.get("button") == "right" and params.get("aimed")
            or event == "ice_start" and reply.get("iceHeld") is True and reply.get("iceEpoch", 0) > 0):
        return ["mouse_right"]
    return []


class Legacy(Feedback):
    legacy = True
    scope = receipt = held = None
    complete = armed = False
    waiting = previous = None

    def prepare(self, payload, actions, cursor):
        from . import demo_recording as demo
        shot, image = payload
        if (self.bot.PAUSE_FLAG.exists() or self.bot.STOP_FLAG.exists()
                or not self.bot.game_window_matches(shot)):
            raise ValueError
        rect = demo._client(shot["gameHwnd"])
        frame, _ = demo._crop(shot, image, rect)
        demo._check_screen(self.bot, frame)
        if actions:
            event, params, reply = actions
            actions = acknowledged(event, params, reply,
                                   demo._load_bindings() if event in ("walk_pulse", "press_key") else {})
            if not actions:
                raise ValueError
            if actions == ["mouse_right"]:
                x, y, w, h = rect
                cursor = [(params["x"]-x)/w, (params["y"]-y)/h]
                if not all(0 <= v < 1 for v in cursor):
                    raise ValueError
        return frame, actions, cursor

    def tick(self):
        if not self.complete:
            self.reset()
        self.complete = self.armed = False
        self.receipt = None

    def reset(self):
        self.scope = self.held = None
        self.waiting = self.previous = None
        self.epoch += 1

    def received(self, event, params, reply):
        if self.armed and event not in ("mouse_curve", "mouse_move", "status", "screenshot"):
            self.receipt = (event, params, reply) if self.receipt is None else False

    def observe(self, shot, image, zone, instance, status, stream, reply=None):
        self.complete = True
        self.armed = False
        if not self.enabled or self.done.is_set():
            self.reset()
            return
        try:
            now = time.monotonic()
            t = shot["captureStart"]
            if (not zone or not instance or self.bot._is_town_or_camp_zone(zone)
                    or not stream or stream.get("live", {}).get("guard")
                    or self.bot.is_town_or_ui_safe_pause(stream)
                    or not valid(status) or not valid(shot) or status["channelHeld"]
                    or status["moveHeld"] or not self.bot.game_window_matches(shot)
                    or not t <= shot["scanTime"] <= now or not 0 <= now-t <= .45):
                raise ValueError
            scope = (zone, instance, shot["gameHwnd"], shot["cropX"], shot["cropY"],
                     shot["cropWidth"], shot["cropHeight"], status["userInputSeq"],
                     status["userMouseTouchSeq"])
            if scope != self.scope:
                self.reset()
                self.scope = scope
            if self.previous is not None and not 0 < t - self.previous <= .6:
                raise ValueError
            self.previous = t
            end = None
            if status["iceHeld"]:
                if self.held != status["iceEpoch"] or reply is not None:
                    raise ValueError
            elif self.held is not None:
                raise ValueError
            if reply is not None:
                if not t <= shot["scanTime"] <= self.dispatched <= now:
                    raise ValueError
                event, params, ack = self.receipt
                if not valid(reply) or not valid(ack) or event not in (
                        "walk_pulse", "click", "ice_start", "press_key"):
                    raise ValueError
                if event in ("click", "ice_start"):
                    if not self.sent <= ack["rightDownMs"]/1000 <= time.time():
                        raise ValueError
                    if event == "ice_start":
                        self.held = ack["iceEpoch"]
                end = now
            elif self.receipt is not None:
                raise ValueError
            # The collector replaces the pending action on each receipt.
            # Keep checking guards every tick without queuing 60 images/s.
            elif self.waiting is None or t - self.waiting < .25:
                return
            self.waiting = end
            self.offer((dict(shot), image), t, end, self.receipt)
        except Exception:
            self.reset()


def start(bot):
    try:
        return Legacy(Path(os.environ["LOCALAPPDATA"]) / "Poe2Guide/training", bot)
    except Exception:
        return None
