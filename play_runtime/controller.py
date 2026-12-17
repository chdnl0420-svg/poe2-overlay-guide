import ctypes
import ctypes.wintypes as wt
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import psutil

from . import poe2_local_reflex_bot as bot
from .live import Live
from .poe2_checkpoint import recover
from .state import ROOT, ASSETS, read, initialize, log_event


def game_target():
    user = ctypes.windll.user32
    user.FindWindowW.restype = wt.HWND
    hwnd = user.FindWindowW(None, "Path of Exile 2")
    pid = wt.DWORD()
    if hwnd:
        user.GetWindowThreadProcessId(wt.HWND(hwnd), ctypes.byref(pid))
        try:
            if psutil.Process(pid.value).name().lower() in ("pathofexile_kg.exe", "pathofexile.exe", "pathofexilesteam.exe"):
                return hwnd, pid.value
        except psutil.Error:
            pass
    return None


def command(role):
    prefix = [sys.executable]
    if not getattr(sys, "frozen", False):
        prefix.append(str(ASSETS.parent / "main.py"))
    return prefix + ["--play-" + role, "--managed"]


class Heartbeats:
    def __init__(self, now):
        self.started = now
        self.seen = {"오버레이": now, "플레이": now}

    def check(self, now, overlay_ok, bot_ok):
        lost = []
        for name, ok in (("오버레이", overlay_ok), ("플레이", bot_ok)):
            if ok:
                self.seen[name] = now
            elif now-self.started > 10 and now-self.seen[name] >= 3:
                lost.append(name)
        return lost


class FocusRecovery:
    def __init__(self):
        self.next_try = 0
        self.attempts = 0

    def due(self, now, foreground):
        if foreground:
            self.attempts = 0
            self.next_try = 0
        if foreground or now < self.next_try:
            return False
        self.attempts += 1
        self.next_try = now + (2 if self.attempts < 3 else 10)
        return True


class Session(threading.Thread):
    def __init__(self, events, *, resuming=False):
        super().__init__(daemon=True)
        self.resuming = resuming
        self.resume_file = ROOT / "resume_play.flag"
        self.keep_resume = False
        self.events = events
        self.stop_event = threading.Event()
        self.live = Live(ROOT, self.stop_event, events)
        self._stale_panel_hold = bool(self.live.computer.manual)
        self.children = []
        self.worker = None
        self.last_fault = None
        self.flags = (bot.STOP_FLAG, bot.OVERLAY_STOP_FLAG, bot.STREAM_STOP_FLAG)

    def _clear_stale_panel_hold(self, reason):
        self._stale_panel_hold = False
        self.live.computer.manual = False
        (ROOT / "panel_hold.flag").unlink(missing_ok=True)
        log_event("session", "panel_hold_cleared", reason=reason)

    def notice(self, text):
        self.events.put(("notice", text))

    def fault(self, reason, restart):
        self.last_fault = {"time": time.time(), "reason": reason, "restart": restart}
        bot.write_json_safe(ROOT / "last_fault.json", self.last_fault)
        self.notice(reason + (" 모듈을 다시 시작합니다." if restart else ""))
        return restart

    def stop(self, *, closing=False):
        if not self.stop_event.is_set():
            self.keep_resume = closing and not any(flag.exists() for flag in self.flags)
        self.stop_event.set()
        if not closing:
            self.keep_resume = False
            self.resume_file.unlink(missing_ok=True)
        if ROOT.exists():
            bot.STOP_FLAG.touch()

    def tools(self, detect, enabled):
        bot.write_json_safe(bot.TOOLS_STATE_FILE, dict(auto_detect_monsters=detect,
                            auto_move=enabled, auto_attack=enabled, move_direction=self.live.direction))

    def spawn(self, args):
        return subprocess.Popen(args, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW)

    def start_worker(self, hwnd, pid):
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        self.worker = self.spawn([str(shell), "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                                  "-File", str(ASSETS / "game_worker.ps1"), "-StateDir", str(ROOT),
                                  "-GameHwnd", str(hwnd), "-GamePid", str(pid), "-OwnerPid", str(os.getpid())])
        for _ in range(120):
            if self.worker.poll() is not None or self.stop_event.wait(.1):
                break
            if read(bot.WORKER_FILE).get("pid") == self.worker.pid:
                info = bot.call_worker("status")
                return info.get("pid") == self.worker.pid and not info.get("emergencyStopped")
        return False

    def close_children(self):
        self.tools(False, False)
        for flag in self.flags:
            flag.touch()
        for proc in self.children:
            try:
                proc.wait(1.5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(2)
        self.children.clear()

    def run(self):
        try:
            self._run_session()
        finally:
            if not self.keep_resume:
                self.resume_file.unlink(missing_ok=True)
            log_event("session", "end", resume=self.keep_resume, fault=bool(self.last_fault))

    def _run_session(self):
        initialize(ROOT)
        if not self.resuming and self._stale_panel_hold:
            self._clear_stale_panel_hold("manual_start")
        log_event("session", "start", automatic=self.resuming)
        target = game_target()
        if not target and self.resuming:
            self.notice("게임 창을 기다립니다. 정지 또는 Esc를 누르면 자동 재개를 취소합니다.")
            while not target:
                if self.stop_event.wait(.1) or ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000:
                    return
                target = game_target()
        if not target:
            self.notice("Path of Exile 2 게임 창을 연 다음 실행해 주세요.")
            return
        previous = read(Path.home() / ".gemini/antigravity/computer-use/reflex_bot_status.json")
        if previous.get("running") and psutil.pid_exists(previous.get("pid", 0)):
            self.notice("기존 외부 플레이 모듈이 실행 중입니다. 중복 입력을 막기 위해 시작을 보류했습니다.")
            return
        try:
            self.tools(False, False)
            if not self.start_worker(*target):
                self.notice("게임 워커를 시작하지 못했습니다. Windows PowerShell 실행 상태를 확인하세요.")
                return
            if self.stop_event.is_set():
                return
            self.live.start()
            self.resume_file.touch()
            failures = 0
            while not self.stop_event.is_set():
                started = time.monotonic()
                try:
                    if not self.cycle(*target):
                        break
                finally:
                    self.close_children()
                failures = 1 if time.monotonic()-started > 120 else failures+1
                if failures > 3:
                    self.notice("모듈 오류가 반복되어 안전하게 정지했습니다.")
                    break
                self.stop_event.wait(2 ** (failures-1))
        except Exception as exc:
            self.notice("게임 연결 오류로 정지했습니다. " + type(exc).__name__)
        finally:
            self.stop_event.set()
            self.close_children()
            if self.worker and self.worker.poll() is None:
                if read(bot.WORKER_FILE).get("pid") == self.worker.pid:
                    bot.call_worker("shutdown")
                try:
                    self.worker.wait(2)
                except subprocess.TimeoutExpired:
                    self.worker.terminate()
            bot.write_json_safe(bot.STREAM_STATUS_FILE, {"running": False, "lastFault": self.last_fault})
            self.notice("자동 진행을 종료했습니다.")

    def cycle(self, hwnd, pid):
        for f in self.flags:
            f.unlink(missing_ok=True)
        self.tools(True, False)
        for role in ("overlay", "bot"):
            self.children.append(self.spawn(command(role)))
        overlay, agent = self.children
        started = time.monotonic()
        watch = Heartbeats(started)
        focus = FocusRecovery()
        handled = 0
        awaiting_revive = False
        retry_revive = 0.
        last = {"1": 0., "2": 0.}
        armed = False
        bad = 0
        while not self.stop_event.wait(.1):
            if self.worker.poll() is not None or not psutil.pid_exists(pid):
                self.notice("게임 또는 워커가 종료됐습니다.")
                return False
            status = bot.call_worker("status", timeout=.85)
            if status.get("emergencyStopped"):
                self.keep_resume = False
                self.resume_file.unlink(missing_ok=True)
                log_event("session", "emergency_stop")
                return False
            if any(f.exists() for f in self.flags):
                return False
            if not status.get("ok"):
                bad += 1
                self.tools(True, False)
                if bad >= 3:
                    return self.fault("캡처 워커가 상태 조회에 연속 3회 실패했습니다.", False)
                continue
            bad = 0
            for role, proc in (("오버레이", overlay), ("플레이", agent)):
                if proc.poll() is not None:
                    return self.fault(f"{role} 프로세스가 종료됐습니다. (코드 {proc.returncode})", True)
            now = time.monotonic()
            data = read(bot.STATUS_FILE)
            hb = read(bot.OVERLAY_HEARTBEAT_FILE)
            wall = time.time()
            overlay_ok = (hb.get("pid") == overlay.pid and hb.get("running") and
                          -.1 <= wall-hb.get("ts", 0) < 1.25)
            bot_ok = (data.get("pid") == agent.pid and data.get("running") and
                      -.1 <= wall-data.get("updatedAt", 0) < 1.25)
            missing = watch.check(now, overlay_ok, bot_ok)
            if missing:
                return self.fault("·".join(missing) + " 상태가 3초 이상 갱신되지 않았습니다.", True)
            bot.write_json_safe(bot.STREAM_STATUS_FILE, dict(running=True, pid=os.getpid(), supervisorMode="local",
                live=dict(state="streaming" if self.live.connected else "reconnecting",
                          guard=self.live.computer.busy(),
                          sessions=self.live.sessions, frames=self.live.frames)))
            foreground = bot.foreground_game_hwnd() == hwnd
            if not foreground:
                self.tools(True, False)
            if self.live.decisions.pending is None and focus.due(now, foreground):
                if self.stop_event.is_set() or any(f.exists() for f in self.flags):
                    return False
                if game_target() == (hwnd, pid):
                    user = ctypes.windll.user32
                    window = wt.HWND(hwnd)
                    if user.IsIconic(window):
                        user.ShowWindowAsync(window, 9)
                    user.SetForegroundWindow(window)
                    if bot.foreground_game_hwnd() != hwnd and not self.stop_event.is_set():
                        bot.call_worker("focus_window")
                if focus.attempts == 3 and bot.foreground_game_hwnd() != hwnd:
                    self.notice("게임 창 활성화를 기다리고 있습니다. 입력을 멈추고 10초마다 다시 시도합니다.")
            if not foreground:
                continue
            if not (overlay_ok and bot_ok and hb.get("captureExcluded")):
                self.tools(True, False)
                continue
            if data.get("deathFrame") and (data.get("deaths", 0) > handled or (awaiting_revive and now >= retry_revive)):
                self.tools(False, False)
                if recover(lambda name, **args: bot.call_worker(name, args), hwnd, [overlay, self.worker, agent]):
                    handled = data["deaths"]
                    awaiting_revive = True
                    retry_revive = time.monotonic() + 3
                    self.notice("사망을 확인했습니다. 체크포인트 복귀 후 새 화면을 확인합니다.")
                    self.stop_event.wait(1)
                    self.tools(True, False)
                else:
                    self.tools(True, False)
                    self.stop_event.wait(.3)
                continue
            if self._stale_panel_hold and data.get("mode") in ("MOVE", "EVADE", "COMBAT"):
                self._clear_stale_panel_hold("resumed_in_field")
            if self.live.computer.busy():
                self.tools(True, False)
                continue
            if not self.live.connected and not armed:
                continue
            zone = data.get("currentZone", "")
            if not zone or any(t in zone.lower() for t in ("아르두라", "아르듀라", "야영지", "은신처", "encampment", "caravan", "hideout")):
                self.tools(True, False)
                continue
            if data.get("mode") not in ("MOVE", "EVADE", "COMBAT"):
                continue
            if awaiting_revive and data.get("lastHpRatio", 0) > .02:
                log_event("session", "revived", deaths=handled, hp=data["lastHpRatio"], zone=zone)
                awaiting_revive = False
            if not armed:
                self.notice("화면과 모듈 확인을 마쳤습니다. " + zone + "에서 시작합니다.")
                armed = True
                log_event("session", "armed", zone=zone, agent=agent.pid, overlay=overlay.pid, worker=self.worker.pid)
            self.tools(True, True)
            tuning = bot.load_tuning()
            for key, stat, threshold, cooldown in (("1", "lastHpRatio", "hp_flask_threshold", 1.6),
                                                   ("2", "lastMpRatio", "mp_flask_threshold", 2.5)):
                if .01 < data.get(stat, 1) < tuning[threshold] and now-last[key] > cooldown and not self.stop_event.is_set():
                    result = bot.call_worker("press_key", {"keys": key})
                    log_event("session", "flask", key=key, value=data[stat], accepted=bool(result.get("ok")))
                    last[key] = now
        return False
