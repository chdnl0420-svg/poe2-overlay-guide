"""Passive tap on the legacy loop. Never issues worker requests."""
import os
from pathlib import Path
import time
from time import monotonic as report_clock

from .vision_feedback import Feedback


def valid(reply):
    return reply.get("ok") is True and not any(reply.get(k) for k in (
        "error", "pause", "staleEpoch", "emergencyStopped", "nativeFatal", "noop",
        "noOp", "skipped", "blocked")) and reply.get("accepted", True) is True


def acknowledged(event, params, reply, bindings):
    if not valid(reply):
        return []
    keys = reply.get("keys", "")
    if event == "walk_pulse" and keys:
        labels = [bindings.get(ord(k)) if len(k) == 1 else None for k in keys.split("+")]
        direction = params.get("direction", "")
        if direction in ("up", "down", "left", "right", "up+left", "up+right",
                         "down+left", "down+right") and labels == [
                             "move_"+d for d in direction.split("+")]:
            if reply.get("iceHeld") or "iceEpoch" in params:
                epoch = params.get("iceEpoch")
                if (reply.get("iceHeld") is not True or type(epoch) is not int
                        or epoch <= 0 or reply.get("iceEpoch") != epoch):
                    return []
                labels.append("mouse_right")
            return labels
    if event == "press_key" and keys and keys == params.get("keys"):
        code = 32 if keys == "Space" else ord(keys) if len(keys) == 1 else -1
        if keys in {f"F{i}" for i in range(1, 13)}:
            code = 111 + int(keys[1:])
        label = bindings.get(code)
        if label and (label == "dodge" if params.get("dodge") else label.startswith("skill_")):
            return [label]
    if reply.get("rightDownMs", 0) > 0 and (
            event == "click" and params.get("button") == "right"
            and reply.get("button", "right") == "right"
            and (params.get("aimed") or (reply.get("button") == "right"
                 and "x" in params and "y" in params))
            or event == "ice_start" and reply.get("iceHeld") is True and reply.get("iceEpoch", 0) > 0):
        return ["mouse_right"]
    return []


class Legacy(Feedback):
    legacy = True
    scope = receipt = held = None
    complete = armed = False
    waiting = previous = None
    report_at = 0

    def report(self):
        try:
            self.bot.log_event("agent", "legacy_feedback", enabled=self.enabled,
                               counters=dict(self.stats))
        except Exception:
            pass

    def close(self):
        super().close()
        self.report()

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
                raise ValueError("unverified")
            if actions == ["mouse_right"]:
                x, y, w, h = rect
                cursor = [(params["x"]-x)/w, (params["y"]-y)/h]
                if not all(0 <= v < 1 for v in cursor):
                    raise ValueError
        return frame, actions, cursor

    def tick(self):
        self.stats["ticks"] += 1
        if report_clock() >= self.report_at:
            self.report_at = report_clock() + 60
            self.report()
        if not self.complete and self.scope is not None:
            self.stats["missed_observation"] += 1
            self.reset()
        self.complete = self.armed = False
        self.receipt = None

    def reset(self):
        self.scope = self.held = None
        self.waiting = self.previous = None
        # Break pairing in FIFO order. Already completed observations may
        # still be encoding. Consent and queue loss invalidate the whole epoch.
        self.continuity += 1

    def before_dispatch(self, shot, image, zone, instance, status, stream):
        if self.waiting is not None:
            self.observe(shot, image, zone, instance, status, stream, boundary=True)
            if self.waiting is not None:
                self.stats["interrupted"] += 1
                self.reset()
            # This same capture can start the next independent pair.
            self.previous = None
        self.sent = time.time()
        self.dispatched = time.monotonic()
        self.armed = True

    def received(self, event, params, reply):
        if event in ("status", "screenshot", "capture_secondary"):
            return
        if self.armed and event not in ("mouse_curve", "mouse_move"):
            self.ack_at = time.monotonic()
            self.receipt = (event, params, reply) if self.receipt is None else False
        elif not self.armed and self.waiting is not None:
            if event == "ice_keep" and self.held is not None and valid(reply) and (
                    reply.get("iceEpoch") == self.held and params and not params.get("x") and not params.get("y")):
                return
            self.stats["other_input"] += 1
            self.reset()

    def observe(self, shot, image, zone, instance, status, stream, reply=None, *, boundary=False):
        self.complete = True
        self.armed = False
        if not self.enabled or self.done.is_set():
            self.reset()
            return
        try:
            reason = "guard"
            now = time.monotonic()
            t = shot["captureStart"]
            if (not zone or not instance or self.bot._is_town_or_camp_zone(zone)
                    or not stream or stream.get("live", {}).get("guard")
                    or self.bot.is_town_or_ui_safe_pause(stream)
                    or not valid(status) or not valid(shot) or status["channelHeld"]
                    or status["moveHeld"] or not self.bot.game_window_matches(shot)
                    or self.bot.PAUSE_FLAG.exists() or self.bot.STOP_FLAG.exists()):
                raise ValueError
            reason = "timing"
            if not t <= shot["scanTime"] <= now or not 0 <= now-t <= .45:
                raise ValueError
            scope = (zone, instance, status.get("pid"), shot["gameHwnd"], shot["cropX"], shot["cropY"],
                     shot["cropWidth"], shot["cropHeight"], status["userInputSeq"],
                     status["userMouseTouchSeq"])
            if scope != self.scope:
                if self.scope is not None:
                    self.stats["identity_changed"] += 1
                self.reset()
                self.scope = scope
            if self.previous is not None and t <= self.previous:
                if t == self.previous and reply is None and self.receipt is None:
                    self.stats["duplicate"] += 1
                    return
                raise ValueError
            self.previous = t
            reason = "hold"
            end = None
            if status["iceHeld"]:
                if self.held is None or self.held != status["iceEpoch"]:
                    raise ValueError
                if reply is not None and (not self.receipt or self.receipt[0] != "walk_pulse"
                        or self.receipt[1].get("iceEpoch") != self.held
                        or self.receipt[2].get("iceHeld") is not True
                        or self.receipt[2].get("iceEpoch") != self.held):
                    raise ValueError
            elif self.held is not None:
                raise ValueError
            if reply is not None:
                reason = "receipt"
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
                end = self.ack_at
                if not self.dispatched <= end <= now:
                    raise ValueError
                self.stats["ack"] += 1
            elif self.receipt is not None:
                raise ValueError
            # Prefer 250 ms on idle ticks. At the last clean frame before
            # another command, require at least 80 ms after worker return.
            elif self.waiting is None or t - self.waiting < (.08 if boundary else .25):
                return
            elif t - self.waiting > 1:
                reason = "expired"
                raise ValueError
            self.waiting = end
            self.offer((dict(shot), image), t, end, self.receipt, boundary=boundary)
        except Exception as exc:
            self.stats["missing_" + str(exc.args[0]) if isinstance(exc, KeyError) else reason] += 1
            self.reset()


def start(bot):
    try:
        return Legacy(Path(os.environ["LOCALAPPDATA"]) / "Poe2Guide/training", bot)
    except Exception as exc:
        bot.log_event("agent", "legacy_feedback_init_failed", reason=type(exc).__name__)
        return None
