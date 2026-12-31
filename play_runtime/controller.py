import ctypes
import ctypes.wintypes as wt
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time

import psutil

from . import vision_io_core as bot
from .vision_io_core import DeathRecap
from .poe2_quest_goal_matcher import read_latest_zone_from_log, find_poe2_log_path
from .state import ROOT, ASSETS, read, initialize, log_event


class _NullComputer:
    manual = False
    level = None
    verified_gold = None
    inventory_opened = False

    def busy(self):
        return False


class _NullLive:
    def __init__(self, *_args, **_kwargs):
        self.computer = _NullComputer()
        self.connection_issue = None
        self.gold_target = None
        self.connected = False
        self.review_requested = False
        self.sessions = 0
        self.frames = 0
        self.decisions = type("_NullDecisions", (), {"pending": None})()

    def focus_allowed(self):
        return True

    def is_alive(self):
        return False

    def join(self, *_args, **_kwargs):
        return None

    def set_gold(self, *_args, **_kwargs):
        return None


def _noop_recover(*_args, **_kwargs):
    return False


SAFE_TOWN_KEYWORDS = ("아르두라", "아르듀라", "야영지", "은신처", "encampment", "caravan", "hideout")

CAMPAIGN_COMBAT_ORDER = (
    "강둑",
    "클리어펠",
    "진흙 토굴",
    "그렐우드",
    "붉은 골짜기",
    "으스스한 덩굴",
    "영원한 자의 공동묘지",
    "영묘",
    "집정관의 무덤",
    "사냥터",
    "프레이쏜",
    "오검 농지",
    "오검 마을",
    "저택 성벽",
    "오검 저택",
    "바스티리 외곽",
    "모우둔 채석장",
    "모우둔 광산",
    "배신자의 통로",
    "할라니 관문",
    "케스",
    "잊힌 도시",
    "매장된 신전",
    "마스토돈 황무지",
    "뼈 구덩이",
    "거신의 계곡",
    "거신의 동굴",
    "데샤르",
    "통곡의 길",
    "데샤르의 첨탑",
    "드레드노트",
    "모래에 휩쓸린 습지",
    "정글 유적",
    "독액 지하실",
    "침수된 도시",
    "혼돈의 사원",
    "아자크 습지대",
    "마틀란 수로",
    "검은 내실",
)


def _is_town_zone(zone: str) -> bool:
    low = (zone or "").strip().lower()
    return not low or any(k in low for k in SAFE_TOWN_KEYWORDS)


def _load_acts_zones():
    for base in (ASSETS.parent, Path(__file__).resolve().parent.parent):
        p = base / "data" / "acts_zones.json"
        if p.is_file():
            try:
                raw = json.loads(p.read_text(encoding="utf-8-sig"))
                return raw.get("zones", []) if isinstance(raw, dict) else []
            except Exception:
                pass
    return []


def latest_player_level(path):
    from log_watcher import PoeLogParser
    if not path:
        return None
    parser=PoeLogParser()
    try:
        with Path(path).open("rb") as f:
            pos=f.seek(0,os.SEEK_END)
            carry=b""
            while pos:
                size=min(pos,262144)
                pos-=size
                f.seek(pos)
                lines=(f.read(size)+carry).split(b"\n")
                carry=lines.pop(0) if pos else b""
                for raw in reversed(lines):
                    if b"] : " not in raw or b"[INFO" not in raw:
                        continue
                    event=parser.parse_line(raw.decode("utf8",errors="ignore"))
                    if event and event.kind=="level":
                        return int(event.value)
    except OSError:
        return None


def previous_combat_zone(zone_name: str, zones_data=None, visited=None) -> str:
    target = (zone_name or "").strip()
    if not target:
        return ""
    zones = zones_data if zones_data is not None else _load_acts_zones()
    rows = [z for z in zones if isinstance(z, dict) and z.get("name_ko")]
    if not any(z["name_ko"] == target for z in rows):
        rows = [{"name_ko": name} for name in CAMPAIGN_COMBAT_ORDER]
    seen = set(visited) if visited is not None else None
    candidates = []
    for row in rows:
        name = row["name_ko"]
        if name == target:
            act = row.get("act")
            for prior in reversed(candidates):
                prior_act = prior.get("act")
                if not (isinstance(act, int) and isinstance(prior_act, int) and prior_act > act):
                    return prior["name_ko"]
            break
        if (not row.get("is_town") and not _is_town_zone(name)
                and (seen is None or name in seen)):
            candidates.append(row)
    return ""


class RestScheduler:
    def __init__(self, play_range=(50 * 60.0, 60 * 60.0), rest_range=(5 * 60.0, 10 * 60.0), safe_quiet_sec=2.0, rng=None):
        self.play_range = play_range
        self.rest_range = rest_range
        self.safe_quiet_sec = float(safe_quiet_sec)
        self._rng = rng or random.Random()
        self.play_elapsed = 0.0
        self.play_target = self._rng.uniform(*self.play_range)
        self.resting = False
        self.rest_end_at = 0.0
        self.rest_duration = 0.0
        self.last_tick = None
        self.last_threat_at = 0.0

    def update(self, now: float, *, mode: str, detected_monsters: int, in_field: bool, threat: bool = False):
        dt = 0.0 if self.last_tick is None else max(0.0, min(2.0, now - self.last_tick))
        self.last_tick = now
        is_combat = (mode in ("COMBAT", "EVADE")) or int(detected_monsters or 0) > 0 or bool(threat)
        if is_combat:
            self.last_threat_at = now
        if self.resting:
            if now >= self.rest_end_at:
                self.resting = False
                self.play_elapsed = 0.0
                self.play_target = self._rng.uniform(*self.play_range)
                self.rest_end_at = 0.0
                return False, ("rest_end", {"nextPlayMinutes": round(self.play_target / 60.0, 1)})
            if is_combat:
                return False, None
            return True, None
        if in_field:
            self.play_elapsed += dt
        if (self.play_elapsed >= self.play_target and not is_combat
                and mode == "MOVE" and (now - self.last_threat_at) >= self.safe_quiet_sec):
            self.resting = True
            self.rest_duration = self._rng.uniform(*self.rest_range)
            self.rest_end_at = now + self.rest_duration
            return True, ("rest_start", {
                "playMinutes": round(self.play_elapsed / 60.0, 1),
                "restMinutes": round(self.rest_duration / 60.0, 1),
            })
        return False, None

    def status(self, now: float):
        return {
            "resting": bool(self.resting),
            "restRemainingSec": max(0, int(round(self.rest_end_at - now))) if self.resting else 0,
            "nextRestInSec": 0 if self.resting else max(0, int(round(self.play_target - self.play_elapsed))),
        }


class FallbackFarmTracker:
    INSTANCE_LIMIT=15*60

    def __init__(self, death_threshold=3, death_window_sec=15 * 60.0, map_clear_stall_sec=25.0):
        self.death_threshold = int(death_threshold)
        self.death_window_sec = float(death_window_sec)
        self.map_clear_stall_sec = float(map_clear_stall_sec)
        self._deaths = {}
        self.cancelled_zone = ""
        self.active = False
        self.origin_zone = ""
        self.fallback_zone = ""
        self.instance_resets = 0
        self.instance_reset_needed = False
        self.start_level = None
        self.arrived=False
        self.instance_key=""
        self.returning=False
        self._reset_timer()

        self.gold_target=0
        self.allow_gold_reset=True

    def gold_update(self,zone,target,balance,*,allow_reset=True):
        if self.active and not self.gold_target or self.returning:
            return
        if not target and not self.gold_target:
            return
        if not target or balance is not None and balance>=target:
            self.active=False
            self.gold_target=0
            self.allow_gold_reset=True
            self.instance_reset_needed=False
            self._reset_timer()
            return "complete" if target else "cancel"
        if self.active:
            self.gold_target=target
            if self.origin_zone==self.fallback_zone:
                self.allow_gold_reset=bool(allow_reset)
                if not self.allow_gold_reset:
                    self.instance_reset_needed=False
                    self.reset_reason=""
        elif balance is not None and not _is_town_zone(zone):
            self.gold_target=target
            self.allow_gold_reset=bool(allow_reset)
            self.active=True
            self.origin_zone=self.fallback_zone=zone
            self.arrived=True
            self.instance_key=""
            self.instance_resets=0
            self.start_level=None
            self._reset_timer()
            return "start"

    def _reset_timer(self):
        self.elapsed=0.
        self.last_tick=None
        self.reset_reason=""
        self._empty_since = None

    def sync_travel(self, app, zone, now):
        try:
            from .farm_travel import sync_portal
        except ImportError:
            return
        cancelled = sync_portal(app, zone, now)
        if zone and zone != self.cancelled_zone:
            self.cancelled_zone = ""
        if cancelled and not self.gold_target and (self.active or self.returning):
            self.cancelled_zone = cancelled
            self._deaths.pop(cancelled, None)
            self.active = self.returning = self.arrived = self.instance_reset_needed = False
            self._reset_timer()

    def record_death(self, zone: str, now: float, zones_data=None,visited=None):
        if zone == self.cancelled_zone:
            return None
        if _is_town_zone(zone) or self.active or self.returning:
            return None
        hist = [ts for ts in self._deaths.get(zone, []) if now - ts <= self.death_window_sec]
        hist.append(now)
        self._deaths[zone] = hist
        if len(hist) >= self.death_threshold and not (self.active and self.origin_zone == zone):
            prev = previous_combat_zone(zone, zones_data,visited)
            if prev:
                self.active = True
                self.arrived=False
                self.start_level=None
                self.instance_key=""
                self.origin_zone = zone
                self.fallback_zone = prev
                self.instance_resets = 0
                self.instance_reset_needed = False
                self._reset_timer()
                return ("fallback_farming_start", {
                    "originZone": zone,
                    "fallbackZone": prev,
                    "zoneDeaths": len(hist),
                })
        return None

    def destination(self):
        if self.returning:
            return self.origin_zone
        if self.active and (not self.arrived or self.instance_reset_needed):
            return self.fallback_zone
        return ""

    def update_progress(self, zone: str, now: float, *, mode: str, detected_monsters: int, has_frontier: bool, level=None, paused=False):
        if self.returning and zone==self.origin_zone and mode in ("MOVE","COMBAT","EVADE"):
            self.returning=False
            self._deaths.pop(zone,None)
            return "fallback_return_verified",{"zone":zone}
        if not self.active or zone!=self.fallback_zone or mode not in ("MOVE","COMBAT","EVADE") or paused:
            self.last_tick=None
            self._empty_since=None
            return None
        self.arrived=True
        if not self.gold_target and level is not None and int(level)>1:
            if self.start_level is None:
                self.start_level = int(level)
            elif int(level) > self.start_level:
                info = {
                    "reason": "level_up",
                    "originZone": self.origin_zone,
                    "fallbackZone": self.fallback_zone,
                    "instanceResets": self.instance_resets,
                }
                self.active = False
                self.returning=True
                self.instance_reset_needed = False
                self._reset_timer()
                return ("fallback_farming_complete", info)
        if self.instance_reset_needed:
            return None
        if self.gold_target and not self.allow_gold_reset and self.origin_zone==self.fallback_zone:
            self.last_tick=None
            self._empty_since=None
            return None
        if self.last_tick is not None:
            self.elapsed+=max(0.,now-self.last_tick)
        self.last_tick=now
        if self.elapsed>=self.INSTANCE_LIMIT:
            self.instance_reset_needed=True
            self.reset_reason="time_limit"
        elif mode=="MOVE" and int(detected_monsters or 0)==0 and not has_frontier:
            if self._empty_since is None:
                self._empty_since = now
            elif now - self._empty_since >= self.map_clear_stall_sec:
                self.instance_reset_needed = True
                self.reset_reason="area_clear"
        else:
            self._empty_since = None
        if self.instance_reset_needed:
            return "farm_reset_requested",{"zone":zone,"reason":self.reset_reason,"elapsed":round(self.elapsed)}
        return None

    def confirm_instance(self,zone,key,now):
        if not self.active or zone!=self.fallback_zone or not key or "__" not in key:
            return None
        if self.instance_key and self.instance_key.split("__")[0]!=key.split("__")[0]:
            return None
        changed=bool(self.instance_key and key!=self.instance_key)
        self.instance_key=key
        if changed:
            return self.mark_instance_reset(zone,now)
        return None

    def mark_instance_reset(self, zone: str, now: float):
        self.instance_resets += 1
        self.instance_reset_needed = False
        self._reset_timer()
        self.last_tick=now
        return ("map_instance_reset", {
            "zone": zone,
            "instanceResets": self.instance_resets,
            "originZone": self.origin_zone,
        })

    def status(self, current_zone: str = ""):
        return {
            "farmingFallback": bool(self.active),
            "farmDestination":self.destination(),
            "farmReturning":self.returning,
            "farmStartLevel":self.start_level,
            "farmRemainingSec":max(0,self.INSTANCE_LIMIT-int(self.elapsed)) if self.active and self.arrived else None,
            "resetReason":self.reset_reason,
            "fallbackZone": self.fallback_zone if self.active else "",
            "originZone": self.origin_zone if self.active or self.returning else "",
            "zoneDeaths": len(self._deaths.get(current_zone, [])),
            "instanceResets": self.instance_resets,
            "instanceResetNeeded": bool(self.instance_reset_needed),
        }


def game_target():
    user = ctypes.windll.user32
    user.FindWindowW.restype = wt.HWND
    hwnd = user.FindWindowW("POEWindowClass", "Path of Exile 2") or user.FindWindowW(None, "Path of Exile 2")
    pid = wt.DWORD()
    if hwnd:
        user.GetWindowThreadProcessId(wt.HWND(hwnd), ctypes.byref(pid))
        try:
            if psutil.Process(pid.value).name().lower() in ("pathofexile_kg.exe", "pathofexile.exe", "pathofexilesteam.exe"):
                return int(hwnd), int(pid.value)
        except psutil.Error:
            pass
    try:
        from win_utils import find_poe2_window
        info = find_poe2_window()
        if info and info.hwnd:
            user.GetWindowThreadProcessId(wt.HWND(info.hwnd), ctypes.byref(pid))
            if psutil.Process(pid.value).name().lower() in ("pathofexile_kg.exe", "pathofexile.exe", "pathofexilesteam.exe"):
                return int(info.hwnd), int(pid.value)
    except Exception:
        pass
    return None


def command(role):
    prefix = [sys.executable]
    if not getattr(sys, "frozen", False):
        prefix.append(str(ASSETS.parent / "main.py"))
    return prefix + ["--play-" + role, "--managed"]


class WorkerHealth:
    def __init__(self):
        self.failed_since = None

    def observe(self, ok, now):
        if ok:
            self.failed_since = None
            return "ready"
        if self.failed_since is None:
            self.failed_since = now
        elapsed = now - self.failed_since
        if elapsed >= 8:
            return "stalled"
        return "pause" if elapsed >= 3 else "busy"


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
    @staticmethod
    def restore(user, current, window):
        win_id = getattr(window, "value", window)
        if user is None or not win_id:
            return False
        is_hung = getattr(user, "IsHungAppWindow", None)
        if callable(is_hung):
            try:
                hung = is_hung(window)
            except Exception:
                return False
            hung_val = getattr(hung, "value", hung)
            if isinstance(hung_val, int) and hung_val:
                return False
        try:
            foreground = user.GetForegroundWindow()
        except Exception:
            return False
        fg_id = getattr(foreground, "value", foreground)
        if fg_id and fg_id == win_id:
            return True
        is_iconic = getattr(user, "IsIconic", None)
        if callable(is_iconic):
            try:
                raw_iconic = is_iconic(window)
            except Exception:
                return False
            iconic_val = getattr(raw_iconic, "value", raw_iconic)
            if isinstance(iconic_val, int) and iconic_val:
                show_async = getattr(user, "ShowWindowAsync", None)
                if not callable(show_async):
                    return False
                try:
                    raw_show = show_async(window, 9)
                except Exception:
                    return False
                show_val = getattr(raw_show, "value", raw_show)
                if isinstance(show_val, int) and not show_val:
                    return False
        try:
            requested = user.SetForegroundWindow(window)
        except Exception:
            return False
        req_val = getattr(requested, "value", requested)
        if not req_val:
            return False
        try:
            now_fg = user.GetForegroundWindow()
        except Exception:
            return False
        now_id = getattr(now_fg, "value", now_fg)
        return bool(now_id and now_id == win_id)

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


def pending_gem_review(log):
    try:
        with log.open("rb") as stream:
            stream.seek(max(0,stream.seek(0,2)-32768))
            last=stream.read().splitlines()[-2:]
        if len(last)!=2:
            return False
        gem,end=map(json.loads,last)
        return (end.get("event")=="end" and end.get("resume") is True and not end.get("fault")
                and gem.get("event")=="gem_result" and gem.get("reason")=="bag_changed"
                and gem.get("pid") and gem.get("pid")==end.get("pid"))
    except (OSError,ValueError):
        return False


class Session(threading.Thread):
    guided_only = False
    approved_binding_hash = ""
    input_option_step = ""

    def __init__(self, events, *, resuming=False):
        super().__init__(daemon=True)
        self.resuming = resuming
        self.resume_file = ROOT / "resume_play.flag"
        self.keep_resume = False
        self.events = events
        self.cancelled = threading.Event()
        self.stop_event = threading.Event()
        self.live = _NullLive(ROOT, self.stop_event, events)
        self._stale_panel_hold = (bool(self.live.computer.manual) and read(ROOT/"boot_order.json").get("stage") not in ("buy_sent","bought","swap_sent","equipped","storage_pending"))
        self.rest = RestScheduler()
        self.farm = FallbackFarmTracker()
        self.children = []
        self.worker = None
        self.last_fault = None
        self.exit_reason=None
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
        log_event("session","module_fault",detail=self.last_fault)
        bot.write_json_safe(ROOT / "last_fault.json", self.last_fault)
        self.notice(reason + (" 모듈을 다시 시작합니다." if restart else ""))
        return restart

    def stop(self, *, closing=False, reason="stop_request"):
        if not self.cancelled.is_set() or not closing:
            self.exit_reason="app_close" if closing else reason
            self.keep_resume = closing
        self.cancelled.set()
        self.stop_event.set()
        if not closing:
            self.keep_resume = False
            self.resume_file.unlink(missing_ok=True)
        if ROOT.exists():
            bot.STOP_FLAG.touch()

    def tools(self, detect, enabled, *, move=None):
        move_flag = enabled if move is None else bool(move)
        bot.write_json_safe(bot.TOOLS_STATE_FILE, dict(auto_detect_monsters=detect,
                            auto_move=move_flag, auto_attack=enabled, move_direction="AUTO"))

    def spawn(self, args):
        return subprocess.Popen(args, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW)

    def start_worker(self, hwnd, pid):
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        self.worker = self.spawn([str(shell), "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                                  "-File", str(ASSETS / "game_worker.ps1"), "-StateDir", str(ROOT),
                                  "-GameHwnd", str(hwnd), "-GamePid", str(pid), "-OwnerPid", str(os.getpid()),
                                  *(["-GuidedOnly", "-ApprovedBindingHash", self.approved_binding_hash]
                                    if self.guided_only else []),
                                  *(["-InputOptionStep", self.input_option_step] if self.input_option_step else [])])
        for _ in range(120):
            if self.worker.poll() is not None or self.stop_event.wait(.1):
                break
            if read(bot.WORKER_FILE).get("pid") == self.worker.pid:
                info = bot.call_worker("status")
                if info.get("emergencyStopped"):
                    self.stop(reason="emergency_stop")
                    return False
                return info.get("pid") == self.worker.pid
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

    def watch_escape(self):
        import ctypes
        ctypes.windll.user32.GetAsyncKeyState.restype = ctypes.c_short
        ctypes.windll.user32.GetAsyncKeyState(0x1B)
        while not self.cancelled.wait(.01):
            if ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8001:
                self.stop(reason="escape")
                log_event("session","escape_stop")
                return

    def run(self):
        self.resume_file.parent.mkdir(parents=True,exist_ok=True)
        self.resume_file.touch()
        threading.Thread(target=self.watch_escape,daemon=True).start()
        failures=0
        try:
            while not self.cancelled.is_set():
                started=time.monotonic()
                try:
                    self._run_session()
                except Exception:
                    import traceback
                    self.exit_reason="session_exception"
                    log_event("session","session_exception",trace=traceback.format_exc(limit=12))
                self.stop_event.set()
                if self.cancelled.is_set():
                    break
                while self.live.is_alive() and not self.cancelled.is_set():
                    self.live.join(.2)
                failures=1 if time.monotonic()-started>120 else failures+1
                delay=min(30,2**min(5,failures-1))
                reason=self.exit_reason or self.live.connection_issue or "session_interrupted"
                log_event("session","recovery_wait",reason=reason,delay=delay,attempt=failures)
                self.notice(f"자동 진행 연결이 끊겨 {delay}초 뒤 복구합니다. 정지 또는 Esc로 취소할 수 있습니다.")
                if self.cancelled.wait(delay):
                    break
                level=self.live.computer.level
                self.stop_event=threading.Event()
                self.live=_NullLive(ROOT,self.stop_event,self.events)
                self.live.computer.level=level
                self.resuming=True
                self._stale_panel_hold=False
                self.worker=None
                self.exit_reason=None
                self.last_fault=None
                self.farm.last_tick=None
                self.farm._empty_since=None
        finally:
            self.cancelled.set()
            self.stop_event.set()
            if not self.keep_resume:
                self.resume_file.unlink(missing_ok=True)
            log_event("session", "end", resume=self.keep_resume, fault=bool(self.last_fault),
                      reason=self.exit_reason or self.live.connection_issue or ("module_fault" if self.last_fault else "session_closed"))

    def _run_session(self):
        initialize(ROOT)
        if not self.resuming and self._stale_panel_hold:
            self._clear_stale_panel_hold("manual_start")
        if self.resuming and not self.live.computer.manual:
            self.live.defence_review.restore(ROOT)
        if self.resuming and not self.live.computer.manual and pending_gem_review(ROOT/"session.jsonl"):
            self.live.computer.block_storage("장착 상태를 확인할 수 없어 소지품을 열어 둡니다.")
            self._stale_panel_hold=True
        log_event("session", "start", automatic=self.resuming)
        target = game_target()
        if not target and self.resuming:
            self.notice("게임 창을 기다립니다. 정지 또는 Esc를 누르면 자동 재개를 취소합니다.")
            while not target:
                if self.stop_event.wait(.1):
                    return
                if ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000:
                    self.stop(reason="escape")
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
                    self.exit_reason="repeated_module_fault"
                    break
                self.stop_event.wait(2 ** (failures-1))
        except Exception as exc:
            import traceback
            self.exit_reason="controller_exception"
            log_event("session","controller_exception",trace=traceback.format_exc(limit=12))
            self.fault("게임 연결 오류로 정지했습니다. " + type(exc).__name__,False)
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
            if self.cancelled.is_set():
                self.notice("자동 진행을 종료했습니다.")

    def _activate_game_window(self, hwnd, pid):
        if self.stop_event.is_set() or any(f.exists() for f in self.flags):
            return False
        if game_target() != (hwnd, pid):
            return False
        user = ctypes.windll.user32
        window = wt.HWND(hwnd)
        if user.IsIconic(window):
            user.ShowWindowAsync(window, 9)
        FocusRecovery.restore(user, ctypes.windll.kernel32.GetCurrentThreadId(), window)
        if bot.foreground_game_hwnd() != hwnd and not self.stop_event.is_set():
            bot.call_worker("focus_window")
        if bot.foreground_game_hwnd() != hwnd and not self.stop_event.is_set():
            try:
                from win_utils import activate_hwnd
                activate_hwnd(hwnd)
            except Exception:
                pass
        return bot.foreground_game_hwnd() == hwnd

    def _recover_checkpoint(self, hwnd, pid, overlay, agent, recap, stream):
        """Return None when this session must leave the recovery path stopped."""
        event, worker = self.stop_event, self.worker
        processes = [overlay, worker, agent]
        phase = "recover"
        aborted = False

        def current():
            if (aborted or self.stop_event is not event or event.is_set()
                    or self.cancelled.is_set() or self.worker is not worker
                    or self.children != [overlay, agent]):
                return False
            for flag in self.flags:
                if flag.exists():
                    try:
                        if flag.read_text(encoding="utf8", errors="ignore").strip() == "EMERGENCY_STOPPED":
                            self.stop(reason="emergency_stop")
                    except OSError:
                        pass
                    return False
            return (all(proc.poll() is None for proc in processes)
                    and psutil.pid_exists(pid))

        def call(name, **args):
            nonlocal aborted
            if not current():
                aborted = True
                return {"ok": False}
            reply = bot.call_worker(name, args)
            if reply.get("emergencyStopped") or reply.get("error") == "EMERGENCY_STOPPED":
                aborted = True
                if self.stop_event is event and self.worker is worker:
                    self.stop(reason="emergency_stop")
                return {"ok": False, "emergencyStopped": True}
            if not reply.get("ok"):
                return reply
            owner = read(bot.STREAM_STATUS_FILE)
            if (not owner.get("running") or owner.get("pid") != os.getpid()
                    or (name == "status" and reply.get("pid") != worker.pid)
                    or not current()):
                aborted = True
                return {"ok": False}
            bot.write_json_safe(bot.STREAM_STATUS_FILE, dict(
                stream, live=dict(stream["live"], guard=True, phase=phase)))
            return reply

        revived = _noop_recover(call, hwnd, processes, recap)
        if not current():
            return None
        if revived:
            phase = "post_revive"
            for _ in range(4):
                if event.wait(.25) or not call("status").get("ok"):
                    return None
        elif event.wait(.3):
            return None
        if not current():
            return None
        self.tools(True, False)
        return revived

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
        handled = recorded = 0
        recap=None
        awaiting_revive = False
        retry_revive = 0.
        last = {"1": 0., "2": 0.}
        armed = False
        health = WorkerHealth()
        while not self.stop_event.wait(.15):
            if self.worker.poll() is not None or not psutil.pid_exists(pid):
                self.exit_reason="worker_exit" if self.worker.poll() is not None else "game_exit"
                self.notice("게임 또는 워커가 종료됐습니다.")
                return False
            status = bot.call_worker("status", timeout=1.25)
            if status.get("emergencyStopped"):
                self.stop(reason="emergency_stop")
                log_event("session", "emergency_stop")
                return False
            if self.stop_event.is_set():
                return False
            if flag:=next((f for f in self.flags if f.exists()),None):
                self.exit_reason=flag.name
                if flag.read_text(encoding="utf8",errors="ignore").strip()=="EMERGENCY_STOPPED":
                    self.stop(reason="emergency_stop")
                log_event("session","stop_signal",flag=flag.name,agent=agent.pid)
                return False
            health_state = health.observe(status.get("ok"), time.perf_counter())
            if health_state != "ready":
                if health_state != "busy" or status.get("error") != "HTTP_ERROR":
                    self.tools(True, False)
                log_event("session", "worker_status_delay", state=health_state, error=status.get("error"))
                if health_state == "stalled":
                    return self.fault("캡처 워커 상태 응답이 8초 이상 중단됐습니다.", False)
                continue
            data = read(bot.STATUS_FILE)
            if (data.get("pid")==agent.pid and data.get("running") is False
                    and data.get("lastAction")=="agent_exception"):
                self.tools(False,False)
                return self.fault(f"플레이 모듈 오류 ({data.get('lastError')})",True)
            for role, proc in (("오버레이", overlay), ("플레이", agent)):
                if proc.poll() is not None:
                    return self.fault(f"{role} 프로세스가 종료됐습니다. (코드 {proc.returncode})", True)
            now = time.monotonic()
            hb = read(bot.OVERLAY_HEARTBEAT_FILE)
            wall = time.time()
            overlay_ok = (hb.get("pid") == overlay.pid and hb.get("running") and
                          -.1 <= wall-hb.get("ts", 0) < 1.25)
            bot_ok = (data.get("pid") == agent.pid and data.get("running") and
                      -.1 <= wall-data.get("updatedAt", 0) < 1.25)
            missing = watch.check(now, overlay_ok, bot_ok)
            if missing:
                return self.fault("·".join(missing) + " 상태가 3초 이상 갱신되지 않았습니다.", True)
            zone = str(data.get("currentZone") or "")
            in_field = bool(not _is_town_zone(zone) and data.get("mode") in ("MOVE", "EVADE", "COMBAT"))
            rest_hold, rest_evt = self.rest.update(
                now,
                mode=str(data.get("mode") or ""),
                detected_monsters=int(data.get("detectedMonsters") or 0),
                in_field=in_field,
                threat=bool(data.get("bossPattern")),
            )
            if rest_evt:
                ev_name, ev_data = rest_evt
                log_event("session", ev_name, **ev_data)
                if ev_name == "rest_start":
                    self.notice(f"{ev_data['playMinutes']}분 플레이 완료 — {ev_data['restMinutes']}분 휴식합니다.")
                elif ev_name == "rest_end":
                    self.notice(f"휴식을 마쳤습니다. 사냥을 재개합니다. (다음 휴식 약 {ev_data['nextPlayMinutes']}분 후)")
            app=self.live.computer
            self.farm.sync_travel(app, zone.strip() if bot_ok else "", now)
            target=self.live.gold_target
            balance=app.verified_gold
            change=self.farm.gold_update(zone if in_field else "",target,balance,allow_reset=False)
            if change:
                if change=="complete":
                    self.live.set_gold(0)
                log_event("session","gold_farm_"+change,zone=zone,target=target,balance=balance)
                self.notice({"start":f"골드 마련 시작 · {balance:,} / {target:,}" if balance is not None else "",
                             "complete":"목표 골드 확인 · 반복 사냥 종료, 퀘스트 재개",
                             "cancel":"골드 목표 취소"}[change])
            if self.farm.active and zone==self.farm.fallback_zone and in_field:
                key=self.live.instance_key or self.farm.instance_key
                if not key or self.farm.instance_reset_needed and now>=getattr(self,"seed_check",0):
                    self.seed_check=now+3
                    key=bot.instance_key(find_poe2_log_path()) or key
                    if key:
                        self.live.instance_key=key
                reset=self.farm.confirm_instance(zone,key,now)
                if reset:
                    log_event("session",reset[0],**reset[1])
                    self.notice("새 인스턴스를 확인했습니다. 반복 사냥을 다시 시작합니다.")
            foreground = bot.foreground_game_hwnd() == hwnd
            farm_evt = self.farm.update_progress(
                zone,
                now,
                mode=str(data.get("mode") or ""),
                detected_monsters=int(data.get("detectedMonsters") or 0),
                has_frontier=bool(data.get("hasFrontier",True) or data.get("bossPattern")),
                paused=rest_hold or self.live.computer.busy() or not (bot_ok and overlay_ok) or not foreground,
                level=self.live.computer.level,
            )
            if farm_evt:
                log_event("session", farm_evt[0], **farm_evt[1])
                if farm_evt[0]=="farm_reset_requested":
                    reason="반복 사냥 15분 경과" if self.farm.reset_reason=="time_limit" else "남은 통로와 적이 25초간 감지되지 않음"
                    self.notice(reason+" · 안전한 시점에 새 인스턴스를 요청합니다.")
                else:
                    self.notice("원래 퀘스트 지역에 복귀했습니다." if farm_evt[0]=="fallback_return_verified" else "레벨업을 확인해 원래 퀘스트 지역으로 복귀합니다.")
            rest_info = self.rest.status(now)
            farm_info = self.farm.status(zone)
            farm_info.update(goldTarget=self.live.gold_target,verifiedGold=balance,goldFarming=bool(self.farm.gold_target))
            recovering = bool(data.get("deathFrame") and (data.get("deaths", 0) > handled or awaiting_revive))
            stream = dict(
                running=True, pid=os.getpid(), supervisorMode="local",
                live=dict(state="local" if self.live.connected else "starting",
                          connectionIssue=self.live.connection_issue,
                          protected=self.live.computer.manual,reviewRequested=self.live.review_requested,
                          guard=recovering or self.live.computer.busy() or rest_hold,
                          sessions=self.live.sessions, frames=self.live.frames),
                **rest_info,
                **farm_info,
            )
            if recovering:
                stream["live"]["phase"] = "recover"
            bot.write_json_safe(bot.STREAM_STATUS_FILE, stream)
            if not foreground:
                self.tools(True, False)
            if self.live.focus_allowed() and self.live.decisions.pending is None and focus.due(now, foreground):
                if self.stop_event.is_set() or any(f.exists() for f in self.flags):
                    return False
                if game_target() == (hwnd, pid):
                    restored = self._activate_game_window(hwnd, pid)
                    log_event("session","focus_retry",restored=restored,attempt=focus.attempts)
                    foreground = bot.foreground_game_hwnd() == hwnd
                if focus.attempts == 3 and not foreground:
                    self.notice("게임 창 활성화를 기다리고 있습니다. 입력을 멈추고 10초마다 다시 시도합니다.")
            if not foreground:
                continue
            if not (overlay_ok and bot_ok and hb.get("captureExcluded")):
                self.tools(True, False)
                continue
            if data.get("deathFrame") and (data.get("deaths", 0) > handled or (awaiting_revive and now >= retry_revive)):
                if data.get("deaths", 0) > recorded:
                    recorded=data["deaths"]
                    recap=DeathRecap(ROOT/"death_stats")
                    visits=read(ROOT.parent/"user_state.json").get("visited_zones",[])
                    fb_evt = self.farm.record_death(zone or read_latest_zone_from_log(find_poe2_log_path()),wall,visited=visits)
                    if fb_evt:
                        if self.live.computer.level<=1:
                            self.live.computer.level=latest_player_level(find_poe2_log_path()) or 1
                        log_event("session", fb_evt[0], **fb_evt[1])
                        self.notice(f"{fb_evt[1]['originZone']} 반복 사망({fb_evt[1]['zoneDeaths']}회) 감지 — 직전 사냥터 '{fb_evt[1]['fallbackZone']}' 반복 파밍으로 전환합니다.")
                self.tools(False, False)
                revived = self._recover_checkpoint(hwnd, pid, overlay, agent, recap, stream)
                if revived is None:
                    return False
                if revived:
                    handled = data["deaths"]
                    awaiting_revive = True
                    retry_revive = time.monotonic() + 2
                    self.notice("사망을 확인했습니다. 체크포인트 복귀 후 새 화면을 확인합니다.")
                continue
            if recovering:
                self.tools(True, False)
                continue
            if rest_hold:
                self.tools(True, False)
                continue
            if self._stale_panel_hold and data.get("mode") in ("MOVE", "EVADE", "COMBAT"):
                self._clear_stale_panel_hold("resumed_in_field")
            if self.live.computer.busy() or data.get("mode")=="UI_OPEN_SAFE_PAUSE":
                self.tools(True, False)
                continue
            if not self.live.connected:
                continue
            zone = data.get("currentZone", "")
            if not zone:
                self.tools(True, False)
                continue
            if any(t in zone.lower() for t in ("아르두라", "아르듀라", "야영지", "은신처", "encampment", "caravan", "hideout")):
                is_hideout = any(h in zone.lower() for h in ("은신처", "hideout"))
                if not is_hideout and data.get("mode") == "MOVE" and not data.get("deathFrame"):
                    self.tools(True, False, move=True)
                else:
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
        return False
