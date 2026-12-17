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
from .state import ROOT, ASSETS, read, initialize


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


class Session(threading.Thread):
    def __init__(self, events):
        super().__init__(daemon=True)
        self.events = events
        self.stop_event = threading.Event()
        self.live = Live(ROOT, self.stop_event, events)
        self.children = []
        self.worker = None
        self.flags = (bot.STOP_FLAG, bot.OVERLAY_STOP_FLAG, bot.STREAM_STOP_FLAG)

    def notice(self, text):
        self.events.put(("notice", text))

    def stop(self):
        self.stop_event.set()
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
        initialize(ROOT)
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
            self.live.start()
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
                self.notice("응답이 멈춘 모듈을 다시 시작합니다.")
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
            bot.write_json_safe(bot.STREAM_STATUS_FILE, {"running": False})
            self.notice("자동 진행을 종료했습니다.")

    def cycle(self, hwnd, pid):
        for f in self.flags:
            f.unlink(missing_ok=True)
        self.tools(True, False)
        for role in ("overlay", "bot"):
            self.children.append(self.spawn(command(role)))
        overlay, agent = self.children
        started = time.monotonic()
        handled = 0
        last = {"1": 0., "2": 0.}
        armed = False
        bad = 0
        while not self.stop_event.wait(.1):
            if self.worker.poll() is not None or not psutil.pid_exists(pid):
                self.notice("게임 또는 워커가 종료됐습니다.")
                return False
            status = bot.call_worker("status", timeout=.22)
            if status.get("emergencyStopped") or any(f.exists() for f in self.flags):
                return False
            if not status.get("ok"):
                bad += 1
                self.tools(True, False)
                if bad >= 3:
                    return False
                continue
            bad = 0
            if any(p.poll() is not None for p in self.children):
                return True
            now = time.monotonic()
            data = read(bot.STATUS_FILE)
            hb = read(bot.OVERLAY_HEARTBEAT_FILE)
            if now-started > 10 and (time.time()-hb.get("ts", 0) > 3 or
                                     not bot.STATUS_FILE.exists() or time.time()-bot.STATUS_FILE.stat().st_mtime > 3):
                return True
            bot.write_json_safe(bot.STREAM_STATUS_FILE, dict(running=True, pid=os.getpid(), supervisorMode="local",
                live=dict(state="streaming" if self.live.connected else "reconnecting",
                          guard=self.live.guard or self.live.decisions.pending is not None,
                          sessions=self.live.sessions, frames=self.live.frames)))
            if not (hb.get("pid") == overlay.pid and hb.get("captureExcluded") and hb.get("running") and
                    time.time()-hb.get("ts", 0) < 1.25 and data.get("pid") == agent.pid and data.get("running")):
                continue
            if bot.foreground_game_hwnd() != hwnd:
                if now-started < 2:
                    bot.call_worker("focus_window")
                continue
            if data.get("deaths", 0) > handled and data.get("deathFrame"):
                self.tools(False, False)
                if recover(lambda name, **args: bot.call_worker(name, args), hwnd, [overlay, self.worker, agent]):
                    handled = data["deaths"]
                    self.notice("사망을 확인했습니다. 체크포인트 복귀 후 새 화면을 확인합니다.")
                    self.stop_event.wait(1)
                    self.tools(True, False)
                else:
                    self.stop_event.wait(.3)
                continue
            if not self.live.connected and not armed:
                continue
            zone = data.get("currentZone", "")
            if not zone or any(t in zone.lower() for t in ("아르두라", "아르듀라", "야영지", "은신처", "encampment", "caravan", "hideout")):
                self.tools(True, False)
                continue
            if data.get("mode") not in ("MOVE", "EVADE", "COMBAT"):
                continue
            if not armed:
                self.notice("화면과 모듈 확인을 마쳤습니다. " + zone + "에서 시작합니다.")
                armed = True
            self.tools(True, True)
            tuning = bot.load_tuning()
            for key, stat, threshold, cooldown in (("1", "lastHpRatio", "hp_flask_threshold", 1.6),
                                                   ("2", "lastMpRatio", "mp_flask_threshold", 2.5)):
                if .01 < data.get(stat, 1) < tuning[threshold] and now-last[key] > cooldown and not self.stop_event.is_set():
                    bot.call_worker("press_key", {"keys": key})
                    last[key] = now
        return False
