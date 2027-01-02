from collections import Counter,deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import Future
from dataclasses import dataclass
import copy
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import zipfile

import cv2
import numpy as np

from . import vision_judge
from .vision_decision_journal import DecisionJournal
from .vision_expedition import Expedition, Vitality, DEATH_PENALTY
from .vision_approach import Approach, PANELS
from .vision_score_policy import ScorePolicy
from .vision_reward_net import VisionRewardNet, build_vec_in
from .vision_policy_evidence import TravelMemory, open_shared, private_observation, store_policy_input
from .github_sync import _validate_policy_npz, enqueue_audit_sample, upload_pending_audits
from .vision_score_scene import (
    ACTION_DIM,
    PANEL_SCREENS,
    StockIdentity,
    STATE_DIM,
    Option,
    Reader,
    Scene,
    atlas_content_visible,
    _overlay_crop,
    encode_visual_state,
    experience_edge,
    map_complete,
    normalize_zone_kind,
    pure_action_groups,
    pure_features,
    guided_options,
    verified_panel_score,
    reward_net_action_vec,
)
from .vision_survey import remaining_surface,MapCoverage,coverage_view


def _matching_body(before,after,source,current,*,stationary=False):
    x,y=source[:2]
    u,v=current[:2]
    if (before is None or before.shape!=after.shape or math.hypot(x-u,y-v)>64 or (not stationary and (x,y)==(u,v))
            or min(x,u)<20 or min(y,v)<8 or max(x,u)>=after.shape[1]-20
            or max(y,v)>=after.shape[0]-44):
        return False
    patch=before[y+12:y+36,x-11:x+12]
    current=after[v+12:v+36,u-11:u+12]
    if min(patch.std(axis=(0,1)).max(),current.std(axis=(0,1)).max())<12:
        return False
    left,top=max(0,min(x,u)-75),max(0,min(y,v)-52)
    bottom,right=max(y,v)+100,max(x,u)+76
    for frame,template,px,py in ((after,patch,u,v),(before,current,x,y)):
        scores=cv2.matchTemplate(frame[top:bottom,left:right],template,cv2.TM_CCOEFF_NORMED)
        if (not np.isfinite(scores).all() or np.count_nonzero(scores>=.8)!=1
                or scores[py+12-top,px-11-left]<.8):
            return False
    return True


def health_bar(frame):
    try:
        wide = vision_judge._bar(frame)
    except ValueError:
        wide = None
    if wide is not None:
        return wide
    return compact_health_bar(frame)


def _backup_open_checkpoint(source, destination):
    if os.name != "nt":
        raise OSError("handle-based policy migration requires Windows")
    import ctypes
    from ctypes import wintypes
    import msvcrt

    name = str(destination.absolute()).encode("utf-16-le")
    class FileRenameInfo(ctypes.Structure):
        _fields_ = (("flags", wintypes.DWORD), ("root", wintypes.HANDLE),
                    ("length", wintypes.DWORD), ("name", ctypes.c_char * (len(name) + 2)))

    info = FileRenameInfo(length=len(name))
    ctypes.memmove(ctypes.addressof(info) + FileRenameInfo.name.offset, name, len(name))
    win = ctypes.WinDLL("kernel32", use_last_error=True)
    win.ReOpenFile.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD)
    win.ReOpenFile.restype = wintypes.HANDLE
    win.SetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    win.SetFileInformationByHandle.restype = wintypes.BOOL
    win.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = win.ReOpenFile(msvcrt.get_osfhandle(source.fileno()), 0x10000, 7, 0)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not win.SetFileInformationByHandle(handle, 3, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        win.CloseHandle(handle)


def compact_health_bar(frame):
    pixels = frame[13:24, 395:565].astype(np.int16)
    blue, green, red = pixels.transpose(2, 0, 1)
    text = (pixels.min(axis=2) >= 84) & (pixels.max(axis=2) - pixels.min(axis=2) < 72)
    text |= (red >= 139) & (green >= 80) & (red > blue + 62) & (green > blue + 26)
    text[:3] = False
    filled = (red >= 55) & (red > green + 22) & (red > blue + 18)
    rim = frame[9:13, 395:565].mean(axis=(1, 2))
    if (16 <= text[:, 22:148].sum() <= 580 and (pixels.mean(axis=2) < 78).mean() > 0.62
            and (rim[2] > rim[3] + 5 or rim[0] > rim[1] + 15)):
        supported = ((filled | text).sum(axis=0) >= 5) | (filled[1] & filled[2])
        start = np.flatnonzero(supported[:5])
        if start.size:
            end = np.flatnonzero(~supported[start[0]:])
            width = int(start[0] + end[0]) if end.size else pixels.shape[1]
            if width >= 2 and filled[:, :width].sum() >= 4 * width:
                return (395, 13, 11), text[:, 22:148], width
    return None


def _hideout_waypoint(raw, offset):
    if raw is None or offset is None or math.hypot(*offset) < 16.0:
        return None, None
    overlay = _overlay_crop(raw, 375, 400)
    if overlay is None:
        return None, None
    _, hsv = overlay
    walls = cv2.inRange(hsv, (107, 14, 70), (149, 103, 225))
    cell = cv2.resize(walls[4:-4, 4:-4], (378, 324), interpolation=cv2.INTER_AREA)
    grid = (cell >= 32)
    dx, dy = offset[0] / 4.0, offset[1] / 4.0
    steps = max(4, math.ceil(math.hypot(dx, dy) / 2.0))
    blocked = False
    for i in range(1, steps):
        t = i / steps
        if not 0.12 <= t <= 0.88:
            continue
        mx = max(0, min(377, round(189 + dx * t)))
        my = max(0, min(323, round(162 + dy * t)))
        if grid[max(0, my - 1):my + 2, max(0, mx - 1):mx + 2].any():
            blocked = True
            break
    if not blocked:
        return None, None
    cost = remaining_surface(hsv, offset)
    if cost is None:
        return None, None
    return cost.waypoint(offset), cost.distance


@dataclass(frozen=True)
class Offer:
    captured: float
    state: np.ndarray
    action: Option
    vector: np.ndarray
    probability: float
    offered: int
    screen: str
    zone: str
    targets: tuple
    signals: tuple
    mana: float
    life: float
    bars: tuple = ()
    xp: float | None = None
    remaining: float | None = None
    combat_value: float | None = None
    context_weight: float = 0.0
    goal_id: int | str | None = None
    skill_name: str = ""
    boss_point: tuple | None = None
    offset: tuple | None = None
    stalled: float = 0.0
    blocked_dir: tuple | None = None
    observed_target: tuple | None = None
    landmarks: tuple = ()
    transfer_points: tuple = ()
    panel_checks: dict | None = None
    stock_reference: object = None
    tier_choice: int | None = None
    walls: object = None
    rejudged: bool = False
    travel_estimate: dict | None = None


def _fallback_encode_96(frame):
    if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return [0.0] * 96
    masked = frame.copy()
    if masked.shape[0] >= 246 and masked.shape[1] >= 436:
        masked[245:, :435] = 0
    small = cv2.resize(masked, (8, 4), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    small -= float(small.mean())
    norm = float(np.linalg.norm(small))
    if norm > 1e-6:
        small /= norm
    return np.clip(small, -1.0, 1.0).tolist()


def _observation_only(item):
    return item is not None and item.offered==1 and item.action.kind=="wait"


def _in_forbidden_ui(signals):
    return "pause_dismiss" in signals or "unknown_panel" in signals or ("chat_open" in signals and "covered" not in signals)


_SCENE_SOURCE_RE = re.compile(r"\[SCENE\]\s*Set Source\s*\[([^\]\r\n]+)\]", re.IGNORECASE)
_AREA_GEN_COMBAT_RE = re.compile(r'Generating\s+level\s+\d+\s+area\s+"([^"\r\n]+)"', re.IGNORECASE)
_TRANSIENT_SCENE_RE = re.compile(
    r"^(?:\([^)]*\)|null|none|unknown|\d+장|act\s*\d+|엔드게임|endgame|world|loading|login|title|credits|select|character(?:\s*select(?:ion)?)?|캐릭터\s*선택|로그인|로딩)$",
    re.IGNORECASE,
)
_HUB_SCENE_TOWNS = (
    "클리어펠 야영지",
    "clearfell encampment",
    "아르듀라 카라반",
    "아르듀라 대상",
    "아르두라 카라반",
    "아르두라 대상",
    "ardura caravan",
    "the ardura caravan",
    "지구라트 야영지",
    "ziggurat encampment",
    "킹스마치",
    "kingsmarch",
    "지구라트 피난처",
    "ziggurat refuge",
    "the ziggurat refuge",
)
_HUB_SCENE_CODE_RE = re.compile(r"(?:^|_)(?:town|encampment|caravan|refuge|kingsmarch|hub)(?:$|_|\d)|town$", re.IGNORECASE)


def _is_hub_scene_label(label):
    low = " ".join(str(label or "").strip().strip("\"'").rstrip(".").split()).lower()
    if not low:
        return False
    if "hideout" in low or "은신처" in low:
        return True
    return any(town in low for town in _HUB_SCENE_TOWNS) or bool(_HUB_SCENE_CODE_RE.search(low))


class ScoreRun:
    def __init__(self, root, encoder=None, session="pure", *, reviewed=None):
        self.root = Path(root)
        folder = self.root / "score_rl"
        folder.mkdir(parents=True, exist_ok=True)
        self._closed = False
        self.reader = Reader()
        from .vision_nameplates import LabelBank
        self.reader.device_appearance = LabelBank.load(self.root)
        self.reward_net, self._reward_net_sig = self._load_reward_net_with_sig()
        self._reward_net_last_check = time.monotonic()
        self._reward_net_last_sync = self._reward_net_last_check
        self._reward_net_sync_thread = None
        self._reward_net_before = None
        self._policy_predecessor = None
        self._audit_dir = self.root / "audit_queue"
        self._audit_counter = 0
        self._audit_input_save_errors = 0
        self._audit_pending = self._audit_dropped = 0
        self._audit_saved = self._audit_exact_saved = 0
        self._audit_condition = threading.Condition()
        self._audit_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="score-audit")
        self._audit_last_upload = 0.0
        self._audit_upload_thread = None
        self.auto_upload_audits = False
        self.session = session
        self.encoder = encoder
        self.policy = (self.reviewed_copy(folder,*reviewed) if reviewed is not None
                       else self._load_or_migrate_policy(folder))
        self.policy.begin_guided_replay()
        self.book = Expedition(folder)
        self.approach = Approach(self.book)
        self.log_path = folder / "decisions.jsonl"
        self.journal = DecisionJournal(self.log_path)
        self._travel_memory=(TravelMemory(folder,reviewed[1],self.journal)
                             if reviewed and getattr(self.policy.choice_head,"version",0)==3 else None)
        self.zone = ""
        self._feedback_zone = ""
        self._death_zone=""
        self._death_event_at=-math.inf
        self._revive_zone=None
        self._recent_field=None
        self._vitality=Vitality()
        self._revisiting=False
        self.pending = self.proposal = None
        self._awaiting_result = None
        self._pending_ctx = None
        self.ack_time = self.last_frame = 0.0
        self.rewards = Counter()
        self.totals = Counter()
        self.last_rewards = {}
        self.last_action = ""
        self.approved = self.rejected = 0
        self.deaths = 0
        self.dead = False
        self.enemy = 0.0
        self.xp = None
        self.shot = None
        self.next_banner = 0.0
        self.captures = {}
        self._prev_frame = None
        self._prev_cursor = None
        self._prev_action_vec = None
        self._prev_progress = (False, False, False, False)
        self._need_waystone_supply = bool(self.book.need_supply)
        self._atlas_scene_opened = False
        self._combat_entered_since_atlas = False
        self._hideout_entered_at = None
        self._hideout_resupplied = bool(self.book.supplied and not self.book.need_supply)
        self._carried_proof=None
        self._stash_stock = None
        self._stash_probe = None
        self._stock_reference = None
        self._stock_checks={}
        self._empty_bag_view = None
        self._repeat_action_key = None
        self._repeat_streak = 0
        self._stagnant_since = None
        self._stagnant_sig = None
        self._panel_context=None
        self._panel_facts=set()
        self._unproductive_panels=set()
        self._panel_idle=None
        self._walk_context=None
        self._walk_views=deque(maxlen=128)
        self._coverage=MapCoverage(folder)
        from .vision_spatial import TravelCritic
        self._travel_critic=TravelCritic.calibrated() if self._travel_memory else None
        from .vision_field_access import FieldObserver
        self.field_observer=FieldObserver()
        self._prev_zone_tick_at = 0.0
        self._last_boss_seen = -100.0
        self._next_banner_check = 0.0
        self._ocr_backoff_until = 0.0
        self._ocr_reader = None
        self._banner_thread = None
        self._banner_future_result = None

    def _bundled_seed_policy_path(self):
        candidates = [
            Path(__file__).resolve().parent.parent / "data" / "score_policy_v1.npz",
            Path(sys.executable).resolve().parent / "data" / "score_policy_v1.npz",
        ]
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.insert(0, Path(meipass) / "data" / "score_policy_v1.npz")
        for candidate in candidates:
            if not candidate.is_file():
                continue
            try:
                _validate_policy_npz(candidate)
                return candidate
            except Exception:
                continue
        return None

    def _copy_seed_if_missing(self, folder):
        target = folder / "score_policy_v1.npz"
        if target.is_file():
            return
        seed = self._bundled_seed_policy_path()
        if seed is not None:
            fd, name = tempfile.mkstemp(dir=folder, suffix=".seed.tmp")
            tmp = Path(name)
            try:
                with os.fdopen(fd, "wb") as output, open_shared(seed) as source:
                    shutil.copyfileobj(source, output)
                try:
                    if os.name == "nt":
                        os.rename(tmp, target)
                    else:
                        os.link(tmp, target)
                except FileExistsError:
                    pass
            finally:
                tmp.unlink(missing_ok=True)

    @staticmethod
    def reviewed_copy(folder,source,expected):
        from uuid import uuid4
        output=folder/"reviewed_sessions"/uuid4().hex
        if output.resolve()!=output.absolute() or source.resolve()!=source.absolute():
            raise ValueError("unexpected policy location")
        with open_shared(source) as file:
            if hashlib.file_digest(file,"sha256").hexdigest()!=expected:
                raise ValueError("verified policy changed before load")
            file.seek(0)
            return ScorePolicy(output,STATE_DIM,ACTION_DIM,group_by=pure_action_groups,checkpoint_stream=file)

    def _load_or_migrate_policy(self, folder):
        policy_path = folder / "score_policy_v1.npz"
        if not policy_path.is_file():
            self._copy_seed_if_missing(folder)
            if not policy_path.is_file():
                return ScorePolicy(folder, STATE_DIM, ACTION_DIM, group_by=pure_action_groups)
        with open_shared(policy_path) as source:
            try:
                return ScorePolicy(folder, STATE_DIM, ACTION_DIM, group_by=pure_action_groups, checkpoint_stream=source)
            except (ValueError, zipfile.BadZipFile, EOFError, KeyError):
                try:
                    ScorePolicy(folder, 384, 48, hidden_dim=64, checkpoint_stream=source)
                    legacy = True
                except (ValueError, zipfile.BadZipFile, EOFError, KeyError):
                    legacy = False
                if legacy:
                    backup = folder / "score_policy_v1.legacy_384x48.bak"
                    while backup.exists():
                        backup = folder / f"score_policy_v1.legacy_384x48.{time.time_ns()}.bak"
                else:
                    backup = folder / "score_policy_v1.legacy.npz"
                    if backup.exists():
                        backup = folder / f"score_policy_v1.corrupt.{time.time_ns()}.npz"
                if not os.path.samestat(os.fstat(source.fileno()), policy_path.stat()):
                    raise OSError("policy checkpoint changed during validation")
                _backup_open_checkpoint(source, backup)
        self._copy_seed_if_missing(folder)
        return ScorePolicy(folder, STATE_DIM, ACTION_DIM, group_by=pure_action_groups)

    def _load_reward_net_with_sig(self):
        best = VisionRewardNet.latest_path(self.root)
        if best is None:
            return VisionRewardNet.load_from_root(self.root), None
        try:
            sig = (str(best), int(best.stat().st_mtime_ns))
        except OSError:
            sig = None
        net = VisionRewardNet.load(best)
        if net is not None:
            return net, sig
        return VisionRewardNet.load_from_root(self.root), None

    def _maybe_hot_reload_reward_net(self):
        now_m = time.monotonic()
        if now_m - self._reward_net_last_check >= 3.0:
            self._reward_net_last_check = now_m
            best = VisionRewardNet.latest_path(self.root)
            if best is not None:
                try:
                    sig = (str(best), int(best.stat().st_mtime_ns))
                except OSError:
                    sig = None
                if sig is not None and sig != self._reward_net_sig:
                    fresh = VisionRewardNet.load(best)
                    if fresh is not None:
                        self.reward_net = fresh
                        self._reward_net_sig = sig
        if (not self._closed and now_m - self._reward_net_last_sync >= 240.0
                and (self._reward_net_sync_thread is None or not self._reward_net_sync_thread.is_alive())):
            self._reward_net_last_sync = now_m

            def _bg_sync():
                try:
                    from .github_sync import sync_latest_models
                    sync_latest_models(self.root, force=False, min_interval_sec=240.0, preserve_policy=True)
                except Exception:
                    pass

            t = threading.Thread(target=_bg_sync, daemon=True, name="reward-net-hot-sync")
            self._reward_net_sync_thread = t
            t.start()

    def _poll_map_complete_banner(self, frame, captured):
        if captured < self._next_banner_check or captured < self._ocr_backoff_until:
            return None
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3
                or frame.shape[0] < 226 or frame.shape[1] < 956
                or frame.size == 0 or int(frame.max()) == 0):
            self._next_banner_check = captured + 0.9
            return False
        if self._banner_future_result is not None:
            res = bool(self._banner_future_result)
            self._banner_future_result = None
            self._next_banner_check = captured + 0.9
            return res
        if self._banner_thread is not None and self._banner_thread.is_alive():
            return None
        self._next_banner_check = captured + 0.9
        crop_a = frame[40:226, 250:710].copy()
        crop_b = frame[8:185, 730:956].copy()

        def _scan():
            try:
                if self._ocr_reader is None:
                    from .poe2_quest_goal_matcher import PersistentWinRtOcr
                    self._ocr_reader = PersistentWinRtOcr("ko")
                hit = False
                for patch in (crop_a, crop_b):
                    rows = self._ocr_reader.recognize_bgr(patch, upscale=2.0)
                    if map_complete(r.get("text", "") for r in rows if isinstance(r, dict)):
                        hit = True
                        break
                self._banner_future_result = hit
            except Exception:
                self._ocr_backoff_until = captured + 30.0
                self._banner_future_result = False

        t = threading.Thread(target=_scan, daemon=True, name="banner-telemetry-ocr")
        self._banner_thread = t
        t.start()
        return None

    def _observe_zone_telemetry(self, frame, zone, kind, atlas, deaths, captured, *, supply_received=False):
        if deaths or zone!=self.book.zone or normalize_zone_kind(kind)!="hideout":
            self._carried_proof=None
        prev_tick = self._prev_zone_tick_at
        dt = min(2.8, max(0.0, captured - prev_tick)) if prev_tick > 0.0 else 0.0
        self._prev_zone_tick_at = captured
        prev_zone = self.book.zone
        prev_kind = self.book.kind
        prev_atlas = bool(
            prev_zone
            and prev_kind in ("combat", "field")
            and (prev_zone in self.book.seen or str(prev_zone).startswith("Map"))
        )
        same_zone = bool(zone and self.book.zone == zone)
        if not same_zone:
            self._last_boss_seen = -100.0
            self._banner_future_result = None
        signals = ["pure_telemetry"]
        if supply_received:
            signals.append("supplied")
        boss_grace = False
        zk = normalize_zone_kind(kind)
        is_combat_map = bool((atlas and zone) or (zk == "field" and str(zone or "").startswith("Map")))
        if atlas and zone:
            if (normalize_zone_kind(self.book.kind) == "hideout" and self.book.zone
                    and (self.book.zone == self.book.private_hub or self.book.is_endgame_town(self.book.zone))
                    and not deaths):
                signals.extend(("portal_entry", "activation_entry"))
            if zone not in self.book.cleared:
                self.book.play_seconds.setdefault(zone, 0.0)
                banner = self._poll_map_complete_banner(frame, captured)
                if banner is None:
                    signals.append("not_sampled")
                elif banner:
                    signals.append("complete")
            if isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape == (576, 960, 3) and health_bar(frame) is not None:
                self._last_boss_seen = captured
            boss_grace = (captured - self._last_boss_seen) <= 15.0
        elif zk == "hideout" and zone:
            if (not self.book.private_hub and self._revive_zone is None and not deaths
                    and kind=="hideout" and not self.book.is_endgame_town(zone)):
                self.book.private_hub = zone
            if (self.book.zone and self.book.zone != zone and self.book.zone!=self._death_zone
                    and self.book.kind in ("combat", "field") and not deaths):
                signals.append("voluntary_return")
        self.book.observe(zone, kind, atlas, deaths, tuple(signals))
        if is_combat_map:
            self._hideout_entered_at = None
            self._hideout_resupplied = False
            self._atlas_scene_opened = False
            self._combat_entered_since_atlas = True
            self._set_need_waystone_supply(False)
        elif zk == "hideout" and zone:
            entering_hideout = (
                normalize_zone_kind(prev_kind) != "hideout"
                or prev_zone != zone
                or self._hideout_entered_at is None
            )
            if entering_hideout:
                self._hideout_entered_at = float(captured)
                same_session_hideout = (
                    normalize_zone_kind(prev_kind) == "hideout" and prev_zone == zone
                ) or not prev_zone
                self._hideout_resupplied = bool(
                    same_session_hideout and self.book.supplied and not self.book.need_supply
                )
            returned_from_combat = bool(
                prev_zone
                and prev_zone != zone
                and prev_kind in ("combat", "field")
                and (prev_atlas or str(prev_zone).startswith("Map"))
            )
            if returned_from_combat:
                supplied_cleared = False
                if (deaths or self.book.run_deaths) and self.book.supplied:
                    self.book.supplied = False
                    supplied_cleared = True
                if not self.book.supplied:
                    if not self._set_need_waystone_supply(True) and supplied_cleared:
                        try:
                            self.book.save()
                        except OSError:
                            pass
            if supply_received and self.book.supplied:
                self._hideout_resupplied = True
                self._set_need_waystone_supply(False)
            elif (
                not self._hideout_resupplied
                and self._hideout_entered_at is not None
                and (float(captured) - self._hideout_entered_at) >= 45.0
            ):
                self._set_need_waystone_supply(True)
        if atlas and zone and zone not in self.book.cleared and not deaths:
            if same_zone and dt > 0.0:
                self.book.record_time(zone, dt)
            if not boss_grace and self.book.is_overtime(zone):
                self.book.mark_overtime(zone)
        self.zone = zone

    def _set_need_waystone_supply(self, needed):
        val = bool(needed)
        if val:
            self._carried_proof=None
            self._hideout_resupplied = False
        changed = (self._need_waystone_supply != val) or (self.book.need_supply != val)
        self._need_waystone_supply = val
        self.book.need_supply = val
        if changed:
            try:
                self.book.save()
            except OSError:
                pass
        return changed

    def mark_waystone_supply_needed(self, needed=True):
        self._set_need_waystone_supply(needed)

    def _observe_carried(self,scene,zone,kind,captured):
        if (not zone or zone!=self.book.private_hub or kind!="hideout" or self.book.zone!=zone
                or scene.screen!="stash" or set(scene.signals)!={"personal","bag_marked"}
                or type(scene.carried_tier) is not int or not 1<=scene.carried_tier<=16
                or scene.carried_tier!=self.book.desired_tier or self.book.slot_tier):
            return False
        self._carried_proof=(zone,scene.carried_tier,self.book.cycles)
        self._hideout_resupplied=True
        if not self._set_need_waystone_supply(False):
            return False
        self.journal.append(dict(event="supply_observation",reason="confirmed_in_bag",session=self.session,
                                 instance=zone,screen=scene.screen,device_tier=scene.carried_tier,
                                 captured=captured,t=time.time()))
        return True

    def need_waystone_supply(self):
        if normalize_zone_kind(self.book.kind) == "field":
            return False
        return bool(self._need_waystone_supply or self.book.need_supply or getattr(self.book, "shortage_from", None))

    def has_static_hub_ui(self, frame, kind, *, zone="", now=0., raw=None):
        private = kind == "hideout" and bool(zone) and zone == self.book.private_hub
        panel = self.reader.static_hub_screen(
            frame, kind, raw=raw, private_hub=private,
            supply_active=private and not self.book.supplied,
        )
        return panel is not None

    def _reconcile_supply(self,native,frame,captured,zone):
        from .vision_waystone_supply import confirmed_empty_bag
        previous,self._empty_bag_view = self._empty_bag_view,None
        carried=self._carried_proof==(zone,self.book.desired_tier,self.book.cycles)
        if ((not self.book.supplied and not carried) or self.book.slot_tier or self.book.active_tier
                or not self.book.stages.isdisjoint(("inserted","activated"))
                or not confirmed_empty_bag(native,frame,self.book.desired_tier)):
            return
        identity=zone,native.shape,self.book.desired_tier
        if not previous or previous[0]!=identity or not 0<captured-previous[1]<=3.:
            self._empty_bag_view=identity,captured
            return
        if captured-previous[1]<.3:
            self._empty_bag_view=previous
            return
        if self.book.supplied and not self.book.correct_empty_bag(zone):
            return
        self._set_need_waystone_supply(True)
        self.journal.append(dict(event="supply_observation",reason="verified_empty_inventory",
                                 session=self.session,instance=zone,captured=captured,
                                 first_seen=previous[1],free_cells=60,t=time.time()))

    def _observed_stash_withdrawal(self, native, frame, cursor, captured, zone, kind, deaths):
        from .vision_waystone_supply import _bag_stock, stash_tier_slot

        if (deaths or not zone or normalize_zone_kind(kind) != "hideout"
                or not (zone == self.book.private_hub or self.book.is_endgame_town(zone))
                or not isinstance(native, np.ndarray) or native.ndim != 3 or native.shape[0] < 1080):
            self._empty_bag_view=None
            self._clear_stash_observation()
            return False
        self._reconcile_supply(native,frame,captured,zone)
        tier = self.book.desired_tier
        slot = stash_tier_slot(native, tier)
        if not slot or type(slot[1]) is not int:
            self._clear_stash_observation()
            return False
        stock = slot[1]
        previous = self._stash_stock
        identity = (zone, tier, native.shape)
        bag, free, candidates = _bag_stock(SimpleNamespace(original=native), frame, None, tier)
        if type(free) is not int or not 0 <= free <= 60:
            self._clear_stash_observation()
            return False
        resume_probe = False
        if type(bag) is not int:
            self._stash_stock = None
            if len(candidates) != 1:
                self._clear_stash_observation()
                return False
            if previous is None and self._stash_probe and self._stash_probe[0] is not None:
                previous = self._stash_probe[0][0]
                resume_probe = True
        if previous and (previous[0] != identity or not 0 < captured - previous[1] <= 8.):
            self._clear_stash_observation()
            previous = None
        verify_gain = bool(previous and stock < previous[2] and previous[4] - free == previous[2] - stock)
        if type(bag) is not int:
            if not verify_gain:
                self._clear_stash_observation()
                return False
            bag = self._probe_bag_quantity(frame, native, cursor, candidates[0], tier, stock,
                                           previous, captured, resume_probe)
            if type(bag) is not int:
                return False
        self._clear_stash_observation()
        self._stash_stock = (identity, captured, stock, bag, free)
        return bool(verify_gain and bag - previous[3] == previous[2] - stock)

    def _clear_stash_observation(self):
        self._stash_stock = None
        if self._stash_probe:
            _, future, sampled = self._stash_probe
            self._stash_probe = None if future.done() else (None, future, sampled)

    def _probe_bag_quantity(self, frame, native, cursor, cell, tier, stock, previous, captured, resume_probe):
        from .vision_waystone_supply import _bag_stock

        h, w = native.shape[:2]
        inventory = native[round(h*.54):round(h*.83), round(w*.68):]
        key = (previous, stock, tuple(cell), hashlib.sha256(inventory.tobytes()).digest())
        if self._stash_probe:
            prior_key, future, _ = self._stash_probe
            if resume_probe and prior_key != key:
                self._clear_stash_observation()
                return None
            if not future.done():
                return None
            if prior_key == key:
                quantity = future.result()
                self._clear_stash_observation()
                return quantity
        if resume_probe or not cursor or max(abs(a-b) for a, b in zip(cursor, cell)) > 6:
            self._clear_stash_observation()
            return None
        future = Future()
        self._stash_probe = key, future, captured
        before, original = frame.copy(), native.copy()

        def read_existing_frame():
            reader = Reader()
            quantity = None
            try:
                reader.bind(before, original, captured)
                quantity, _, _ = _bag_stock(reader, before, cursor, tier)
            except (OSError, RuntimeError, ValueError, cv2.error):
                pass
            finally:
                try:
                    reader.close()
                finally:
                    future.set_result(quantity)

        threading.Thread(target=read_existing_frame, name="WaystoneBagObservation", daemon=True).start()
        return None

    def observe_log_scene(self, scene_event, *, zone_kind=None):
        if isinstance(scene_event, tuple) and len(scene_event) >= 2:
            ev_kind, raw = str(scene_event[0] or ""), str(scene_event[1] or "")
            if ev_kind == "combat_area":
                self._atlas_scene_opened = False
                self._combat_entered_since_atlas = True
                self._set_need_waystone_supply(False)
                return False
        else:
            raw = str(scene_event or "")
        gen_m = _AREA_GEN_COMBAT_RE.search(raw)
        if gen_m is not None:
            area_name = gen_m.group(1).strip()
            if not _is_hub_scene_label(area_name) and not _TRANSIENT_SCENE_RE.fullmatch(area_name.lower()):
                self._atlas_scene_opened = False
                self._combat_entered_since_atlas = True
                self._set_need_waystone_supply(False)
                return False
        m = _SCENE_SOURCE_RE.search(raw)
        label = (m.group(1) if m else raw).strip()
        low = " ".join(label.strip("\"'").rstrip(".").split()).lower()
        if not low:
            return False
        if low in ("아틀라스", "atlas"):
            cur_zk = normalize_zone_kind(zone_kind if zone_kind is not None else self.book.kind)
            if cur_zk != "field":
                self._atlas_scene_opened = True
                self._combat_entered_since_atlas = False
            return False
        if _TRANSIENT_SCENE_RE.fullmatch(low):
            return False
        if _is_hub_scene_label(label):
            if self._atlas_scene_opened and not self._combat_entered_since_atlas:
                self._atlas_scene_opened = False
                if self._carried_proof==(self.book.zone,self.book.desired_tier,self.book.cycles):
                    return False
                self._set_need_waystone_supply(True)
                return True
            self._atlas_scene_opened = False
            return False
        self._atlas_scene_opened = False
        self._combat_entered_since_atlas = True
        return False

    def _progress_sensors(self, zone, kind, atlas):
        zk = normalize_zone_kind(kind)
        if zk == "hideout":
            unfin = self.book.unfinished
            if unfin:
                dead_portal = bool(
                    unfin in self.book.cleared
                    or unfin in self.book.overtime_zones
                    or unfin in self.book.portals
                    or unfin == self.book.overtime_return
                    or self.book.is_overtime(unfin)
                )
            else:
                dead_portal = bool(
                    self.book.last_clear
                    and self.book.last_clear in self.book.cleared
                    and self.book.last_clear in self.book.returned
                )
            need_supply = bool(self._need_waystone_supply or self.book.need_supply or getattr(self.book, "shortage_from", None))
            return dead_portal, False, False, need_supply
        if atlas and zone:
            return False, bool(zone in self.book.cleared), bool(self.book.is_overtime(zone)), False
        return False, False, False, bool(self._need_waystone_supply or self.book.need_supply)

    def _update_stagnation_clock(self, frame, captured):
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            return 0.0
        sig = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (24, 12), interpolation=cv2.INTER_AREA)
        if self._stagnant_sig is None or float(np.abs(sig.astype(np.int16) - self._stagnant_sig.astype(np.int16)).mean()) >= 3.0:
            self._stagnant_sig = sig
            self._stagnant_since = captured
            return 0.0
        if self._stagnant_since is None:
            self._stagnant_since = captured
            return 0.0
        return max(0.0, float(captured - self._stagnant_since))

    def _walk_repeated(self,zone,before,after):
        context=(zone,self.book.cycles,self.book.supplied,frozenset(self._panel_facts))
        if self._walk_context!=context:
            self._walk_views.clear()
            self._walk_context=context
        def signature(frame):
            return cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(64,36),interpolation=cv2.INTER_AREA)
        self._walk_views.append(signature(before))
        last=signature(after)
        history=np.stack(self._walk_views)
        visible=np.maximum(history,last)>12
        changed=(np.abs(history.astype(np.int16)-last)>25)&visible
        return bool(np.any(changed.sum(axis=(1,2))<=.08*visible.sum(axis=(1,2))))

    def _panel_result(self,previous,scene,zone,captured,score,supplied):
        context=(zone,self.book.cycles)
        if context!=self._panel_context:
            if self._panel_context is None or self._panel_context[1]!=self.book.cycles:
                self._panel_facts.clear()
                self._unproductive_panels.clear()
            self._panel_context=context
            self._panel_idle=None
        if supplied:
            self._unproductive_panels.clear()
            self._panel_idle=None
            return score,""
        if previous.screen=="death" and scene.screen!="death":
            self._panel_idle=None
            if (scene.screen=="field" and zone and zone==previous.zone and scene.inventory_closed
                    and previous.observed_target and previous.observed_target[0]=="revive"
                    and previous.life==0. and 0.<scene.life<=1. and "life_confirmed" in scene.signals
                    and not _in_forbidden_ui(scene.signals) and 0.<captured-previous.captured<=2.8):
                return scene.life,"life_restored"
            return min(0.,score),"recovery_unconfirmed"
        if previous.screen not in PANEL_SCREENS and scene.screen not in PANEL_SCREENS and scene.screen!="death":
            self._panel_idle=None
            return score,""
        elapsed=max(0.,captured-previous.captured)
        contextual=getattr(getattr(self.policy,"choice_head",None),"version",1)>=2
        if (contextual and previous.zone==zone and previous.screen in PANEL_SCREENS and scene.screen in ("hideout","town","field")
                and scene.inventory_closed and not _in_forbidden_ui(scene.signals)):
            if self._panel_idle is not None and self._panel_idle>2.8:
                self._unproductive_panels.add((zone,previous.screen))
            return min(0.,score),"control_restored"
        observed=set(scene.signals)
        before=set(previous.signals)
        facts=set()
        if (previous.screen=="hideout" and previous.observed_target and score>0
                and PANELS.get(previous.observed_target[0])==scene.screen):
            facts.add(("entry",scene.screen))
        if previous.screen==scene.screen=="atlas" and {"atlas","selected","slot_empty"}<=observed and "selected" not in before:
            facts.add("selection")
        if (previous.screen==scene.screen=="atlas" and previous.action.kind=="transfer"
                and {"atlas","selected","occupied"}<=observed and "slot_empty" in before):
            facts.add("insertion")
        if (scene.transfer_points and previous.action.point in scene.transfer_points
                and previous.action.point not in previous.transfer_points):
            facts.add(("identified",scene.screen))
        facts={(zone,fact) for fact in facts}
        if facts-self._panel_facts:
            self._panel_facts.update(facts)
            self._unproductive_panels.discard((zone,scene.screen))
            self._panel_idle=None
            return score,"verified_change"
        if (contextual and previous.zone==zone and previous.screen not in PANEL_SCREENS and previous.observed_target
                and PANELS.get(previous.observed_target[0])==scene.screen
                and (zone,scene.screen) in self._unproductive_panels):
            self._panel_idle=0.
            return min(-elapsed,score),"repeated_visit"
        self._panel_idle=0. if self._panel_idle is None else self._panel_idle+elapsed
        stalled=self._panel_idle
        if stalled>2.8:
            start=max(2.8,stalled-elapsed)
            cost=(stalled-start)*(2.-2.8/stalled)
            return min(0.,max(-2.*elapsed,min(score,-cost))),"stalled"
        return min(0.,score),"no_new_evidence"

    def mark_dead_portal_from_log(self, zone):
        if zone and zone == self.book.unfinished and zone not in self.book.cleared:
            self.book.portals.add(zone)

    def note_renewal(self,offer,captured,at,stages):
        if offer is self.pending and offer is not None and self.ack_time<captured<=at:
            self.journal.append(dict(event="renewal",session=self.session,t=time.time(),ack=True,
                                     captured=offer.captured,observed_at=captured,completed_at=at,
                                     instance=offer.zone,action=self._name(offer.action),
                                     skill=offer.skill_name,stages_ms=dict(stages)))

    def hold_failed(self, captured, zone, reason, *, checks=None):
        self._stock_reference=None
        self._empty_bag_view=None
        self.approach.clear()
        self._clear_stash_observation()
        pending = self.pending or self._awaiting_result
        ended=reason=="channel_elapsed" and pending is not None and pending is self.pending
        if pending is not None:
            self._log(pending, "hold_end" if ended else "dropped", False, {}, reason=reason,
                      input_check=checks or None)
        if (pending is self.pending and pending is not None and pending.screen=="field"
                and pending.action.kind=="play" and pending.action.keys and zone and pending.zone==zone
                and reason in ("choice_no_longer_available","death_observed","channel_elapsed")
                and 0.<captured-self.ack_time<=2.8):
            self.pending=None
            self._awaiting_result=pending
            return
        self._awaiting_result = None
        self.pending = None
        self._reward_net_before = None

    def unverified(self, captured, zone, deaths):
        self._stock_reference=None
        self._empty_bag_view=None
        self.approach.clear()
        self._clear_stash_observation()
        pending = self.pending or self._awaiting_result
        if pending is not None:
            self._log(pending, "unverified", False, {}, reason="unverified")
        self._awaiting_result = None
        self.pending = None
        self._reward_net_before = None
        self._policy_predecessor = None

    def interrupt(self):
        self._carried_proof=None
        self._recent_field=None
        self._vitality=Vitality()
        self._revisiting=False
        self._stock_reference=None
        self._empty_bag_view=None
        self.approach.clear()
        self._clear_stash_observation()
        self.pending = self.proposal = self._pending_ctx = None
        self._awaiting_result = None
        self._reward_net_before = None
        self._policy_predecessor = None
        self._prev_frame = None
        self._prev_cursor = None
        self._prev_action_vec = None
        self._prev_progress = (False, False, False, False)
        self._repeat_action_key = None
        self._repeat_streak = 0
        self._stagnant_since = None
        self._stagnant_sig = None
        self.rewards.clear()

    def recover(self, zone, now, code):
        last = self.pending or self._awaiting_result
        if last is not None and last.zone == zone:
            self._log(last, "frame_gap", False, {}, reason=code,
                      elapsed_ms=round((now - last.captured) * 1000))
        self.interrupt()

    def close(self):
        with self._audit_condition:
            self._closed = True
        self._audit_writer.shutdown(wait=True)
        self.reader.close()
        if self._banner_thread is not None and self._banner_thread.is_alive():
            self._banner_thread.join(timeout=0.5)
        if self._ocr_reader is not None:
            try:
                self._ocr_reader.close()
            except Exception:
                pass
            self._ocr_reader = None
        self.policy.save()
        self._coverage.save()
        if self.book.play_seconds or self.book.need_supply or self.book.supplied:
            self.book.save()
        self.journal.flush(force=True)
        if self._travel_memory:
            self._travel_memory.save()

    def wait_audits(self):
        with self._audit_condition:
            self._audit_condition.wait_for(lambda: self._audit_pending == 0)

    def _queue_audit(self, before, after, vec, score, uncertainty, meta, previous, predecessor):
        with self._audit_condition:
            if self._closed or self._audit_pending >= 4:
                self._audit_dropped += 1
                return
            exact = (previous.state.copy(), previous.vector.copy(),
                     predecessor.copy() if predecessor is not None else None) if previous is not None else None
            self._audit_writer.submit(self._write_audit, before.copy(), after.copy(), np.asarray(vec).copy(),
                                      score, uncertainty, meta, exact)
            self._audit_pending += 1

    def _write_audit(self, before, after, vec, score, uncertainty, meta, exact):
        saved = exact_saved = errors = 0
        try:
            self._audit_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self._audit_dir, prefix=".writing-") as stage:
                sample = enqueue_audit_sample(Path(stage), before, after, vec, score, uncertainty, meta)
                if not isinstance(sample, Path) or sample.parent != Path(stage):
                    raise ValueError("audit sample was not staged")
                if exact is not None:
                    state, action, predecessor = exact
                    try:
                        store_policy_input(self.root, sample, state, action, before_frame=before, after_frame=after,
                                           previous_frame=predecessor, vec64=vec, session_id=meta["session_id"])
                        exact_saved = 1
                    except (OSError, ValueError, TypeError, cv2.error):
                        errors += 1
                sample.rename(self._audit_dir / sample.name)
                saved = 1
            if self.auto_upload_audits:
                self._maybe_upload_audits()
        except Exception:
            errors += 1
        finally:
            with self._audit_condition:
                self._audit_saved += saved
                self._audit_exact_saved += saved * exact_saved
                self._audit_input_save_errors += errors
                self._audit_pending -= 1
                self._audit_condition.notify_all()

    def _maybe_upload_audits(self):
        if self._audit_upload_thread is not None and self._audit_upload_thread.is_alive():
            return
        now = time.monotonic()
        count = sum(1 for p in self._audit_dir.iterdir() if not p.name.startswith(".") and p.is_dir() and not p.is_symlink())
        if count >= 20 or (count and now - self._audit_last_upload >= 360.0):
            self._audit_last_upload = now
            self._audit_upload_thread = threading.Thread(target=upload_pending_audits, args=(self._audit_dir,),
                                                         kwargs={"min_batch": 1}, daemon=True)
            self._audit_upload_thread.start()

    def observe_choices(self, frame, kind, zone, cursor, atlas, captured, native_frame=None, *, verify_movement=False,
                        header_only=False):
        self._stock_checks={}
        from . import demo_recording as demo
        from .vision_score_scene import inventory_boundary, _confirmation_shape
        from .vision_session import _score_frame_safety
        if (kind in ("unknown", "other", "") or not zone
                or not isinstance(frame, np.ndarray) or frame.shape != (576, 960, 3)):
            self._stock_reference=None
            return Scene("unknown")
        raw = native_frame if native_frame is not None else frame
        from .vision_field_access import classify_screen,focus_margin
        primary=classify_screen(frame) if kind in ("field","combat") else None
        shape=_confirmation_shape(frame)
        if shape and (shape!="band" or not atlas or not primary or primary[0]!="field"):
            self._stock_reference=None
            return Scene("unknown",signals=("confirmation",))
        self.reader.bind(frame, raw, captured)
        self.reader.desired_tier = self.book.desired_tier
        ref=self._stock_reference
        if ref is not None:
            self._stock_checks=dict(prior_hover=True,same_point=bool(cursor==ref.point),
                                    same_zone=bool(zone==self.book.private_hub),need_supply=bool(self.book.need_supply),
                                    same_chat_area=bool(ref.unchanged_panel(frame)),
                                    same_grid=bool(ref.same_passive_grid(frame)),confirmed=False)
        if ref is not None and not (kind=="hideout" and zone==self.book.private_hub and self.book.need_supply
                                    and ref.matches(raw,cursor,zone,captured,self.book.desired_tier)):
            ref=self._stock_reference=None
        original_detail=_score_frame_safety(frame)
        if self._stock_checks:
            self._stock_checks["item_context"]=ref is not None
            self._stock_checks["stage"]="reference"
        detail=_score_frame_safety(frame,inspected_panel=ref) if original_detail and ref is not None else original_detail
        observed = self.reader.read(frame, kind, detail, cursor, atlas, False,
                                    private_hub=str(zone).startswith("Hideout"),verify_movement=verify_movement,
                                    header_only=header_only,inspect_cover=ref is not None)
        if self._stock_reference is not None:
            ref=self._stock_reference
            verified=None
            self._stock_checks.update(stage="active_chat" if detail else "scene_identity",
                                      occluded=bool(observed and "covered" in observed.signals),
                                      initial_veto=bool(original_detail))
            if (not detail and observed is not None and observed.screen=="stash"
                    and observed.signals==("covered",)):
                verified=ref.readback(self.reader,observed,raw,frame,cursor,zone,captured,checks=self._stock_checks)
            if verified is not None:
                self._stock_checks["confirmed"]=True
                return verified
            self._stock_reference=None
            if original_detail:
                return Scene("unknown",signals=("chat_open",))
        if observed is None or (shape and observed.screen!="field") or (observed.screen in ("field", "town", "hideout") and not demo._panel_hud(frame)):
            return Scene("unknown")
        from dataclasses import replace
        surface=None
        if (observed.screen=="field" and observed.inventory_closed and "life_confirmed" in observed.signals
                and raw.shape[0]>576 and raw.shape[1]>960):
            surface=cv2.resize(raw,(960,576),interpolation=cv2.INTER_AREA)
        if observed.screen=="field":
            area=observed.measured_hud or (15,425,110,452)
            secondary=focus_margin(surface if surface is not None else frame,area)
            approved=bool(primary and primary[0]=="field" and primary[1]>0.
                          and secondary is not None and secondary>0.)
            observed=replace(observed,field_review=(primary,secondary),
                             signals=observed.signals if approved else observed.signals+("review_denied",))
        return replace(observed, frame=frame, surface=surface, cursor=cursor if observed.screen=="hideout" else observed.cursor,
                       inventory_left=inventory_boundary(raw.shape[1], raw.shape[0]),
                       transfer_points=self.reader.transfer_permits(observed, cursor))

    def _settle_field_death(self,zone,captured):
        recent,self._recent_field=self._recent_field,None
        if not recent:
            return
        before,stamp,row=recent
        if not zone or before.zone!=zone or not 0<captured-stamp<=2.8:
            return
        penalty=DEATH_PENALTY-max(0.,row[2])
        if not self.policy.correct_terminal(row[0],row[1],penalty):
            return
        delta=round(self.policy.replay[-1][2]-row[2],4)
        self.totals["reward_net"]+=delta
        self.last_rewards={"reward_net":delta}
        self._log(before,"correction",True,self.last_rewards,reason="confirmed_death",observed_at=captured)
        self.policy.learn_terminal()

    def _field_score(self,previous,scene,score,before,after,captured,walls=None):
        recent,self._revisiting=self._revisiting,False
        if ("life_confirmed" not in previous.signals or "life_confirmed" not in scene.signals
                or not 0.<previous.life<=1. or not 0.<scene.life<=1.):
            self._vitality=Vitality()
            return min(0.,score)
        if self._vitality.previous!=previous.life:
            self._vitality=Vitality()
            self._vitality.observe(previous.life)
        health=self._vitality.observe(scene.life)
        if health<0.:
            return min(health,score)
        if health>0.:
            return health
        if (previous.bars or scene.bars or previous.boss_point or scene.boss_point
                or "dodge" in previous.action.keys or not previous.zone):
            return score
        if (previous.xp is not None and self.xp is not None and self.xp>previous.xp+.002):
            return score
        if (0.<captured-self.ack_time<=2.8 and previous.walls is not None and walls is not None
                and previous.action.kind=="play" and any(k.startswith("move_") for k in previous.action.keys)):
            self._coverage_gain=self._coverage.measure(previous.zone,previous.walls,walls)
            if self._coverage_gain is not None and self._coverage_gain>0:
                self._travel_result="frontier_progress" if self._coverage.frontier else "new_position"
                gain=max(self._coverage_gain,self._coverage.frontier)
                self.book.note_result(previous.zone,{"explore":gain})
                return gain
            if self._coverage_gain==0.:
                if self._coverage.partial:
                    self._travel_result="partial"
                    return 0.
                self._revisiting=self._coverage.displaced
                if self._coverage.bypass:
                    self._travel_result="detour"
                    return 0.
                self._travel_result=("oscillation" if self._coverage.oscillation else
                                     "revisit" if self._revisiting else "stationary")
                self._travel_cost=min(previous.action.duration,captured-self.ack_time)
                return -self._travel_cost
            self._travel_result="unregistered"
            score=min(0.,score)
        if self._walk_repeated(previous.zone,before,after):
            self._revisiting=True
            cost=min(2.8,max(0.,captured-previous.captured)) if recent else 0.
            return min(-cost,score)
        from .vision_io_core import estimate_background_shift_vec
        _,_,shift=estimate_background_shift_vec(before,after)
        if not math.isfinite(shift) or shift<3.:
            return min(0.,score)
        return score

    def offer(self, frame, *, captured, zone="", kind="other", atlas=False, deaths=0, bound=(),
              atlas_bound=False, cursor=None, encoded=None, scene=None, native_frame=None):
        receipt = self.pending or self._awaiting_result
        deaths_n=max(0,int(deaths)) if math.isfinite(captured) and captured>self._death_event_at else 0
        stale=not math.isfinite(captured) or captured<=max(self.last_frame,self.ack_time)
        if deaths_n:
            self._death_event_at=captured
            prior_zone=self.book.zone if normalize_zone_kind(self.book.kind)=="field" else ""
            if zone!=prior_zone:
                prior_zone=""
            origin=zone if not stale and normalize_zone_kind(kind)=="field" else ""
            self._death_zone=self._revive_zone or origin or prior_zone or ""
            self._revive_zone=self._death_zone
            self.dead=True
            self.deaths+=deaths_n
        fresh_capture=math.isfinite(captured) and captured>self.last_frame
        if fresh_capture:
            if callable(scene):
                scene=scene()
            elif scene is None:
                scene=self.observe_choices(frame,kind,zone,cursor,atlas,captured,native_frame)
        saw_death=fresh_capture and scene is not None and scene.screen=="death"
        if saw_death:
            field=normalize_zone_kind(kind)=="field" or (receipt and receipt.screen=="field" and receipt.zone==zone)
            self._death_zone=self._revive_zone or (zone if field and zone else "")
            self._revive_zone=self._death_zone
        if stale:
            if saw_death:
                self.last_frame=captured
            if receipt is not None and (receipt.zone != zone or deaths_n or (saw_death and receipt.screen!="death")):
                self.interrupt()
            return None
        if self._revive_zone is not None:
            self.last_frame=captured
        self._maybe_hot_reload_reward_net()
        if deaths_n:
            self._repeat_action_key = None
            self._repeat_streak = 0
        elif kind != "death":
            self.dead = False
        recovery=bool(self._revive_zone is not None and receipt and receipt.screen=="death" and receipt.observed_target
                      and receipt.observed_target[0]=="revive" and receipt.action.kind=="click"
                      and receipt.action.label=="revive" and not deaths_n)
        released=self._awaiting_result is not None and self._awaiting_result.screen=="field"
        if self._awaiting_result is not None and not recovery and (
                not zone or self._awaiting_result.zone!=zone or (deaths_n and not released)
                or captured-self.ack_time>2.8 or (released and not deaths_n and
                    (scene is None or scene.screen!="field" or not scene.inventory_closed
                     or "life_confirmed" not in scene.signals or _in_forbidden_ui(scene.signals)))):
            self.unverified(captured,zone,deaths_n)
            self.interrupt()
        previous = self.pending or self._awaiting_result
        no_choice=_observation_only(previous)
        if deaths_n or (zone and self.zone!=zone):
            self._vitality=Vitality()
            self._revisiting=False
            if deaths_n and (previous is None or no_choice):
                self._settle_field_death(zone,captured)
            self._recent_field=None
        supply_received = self._observed_stash_withdrawal(native_frame, frame, cursor, captured, zone, kind, deaths_n)
        self._observe_zone_telemetry(frame, zone, kind or "other", bool(atlas), deaths_n, captured,
                                     supply_received=supply_received)
        cur_dead_portal, cur_map_cleared, cur_map_overtime, cur_need_supply = self._progress_sensors(
            zone, kind or "other", bool(atlas)
        )
        holding = (self.pending is not None and zone == previous.zone and not deaths_n
                   and captured - self.ack_time < previous.action.duration)
        if holding:
            if previous.screen!="death" and scene is not None and scene.screen=="death":
                self.hold_failed(captured,zone,"death_observed")
            return None
        controls = bound() if callable(bound) else bound
        if self._revive_zone is not None and not deaths_n and not (scene and scene.screen=="death" and not recovery):
            if (scene is not None and scene.screen=="hideout" and zone==self.book.private_hub
                    and "life_confirmed" not in scene.signals and self.reader.frame is frame):
                from .vision_io_core import estimate_hp_mp_ratio_bgr
                from dataclasses import replace
                last=self.reader.last_life
                hp=self.reader.life_ratio(frame,estimate_hp_mp_ratio_bgr(frame)[0])
                if self.reader.last_life is not last:
                    scene=replace(scene,life=hp,signals=scene.signals+("life_confirmed",))
            eligible=bool(zone and scene and (
                ((zone==self._revive_zone or not self._revive_zone) and kind in ("field","combat") and scene.screen=="field")
                or (zone==self.book.private_hub and kind=="hideout" and scene.screen=="hideout")))
            alive=bool(eligible and scene.inventory_closed
                       and "life_confirmed" in scene.signals and 0.<scene.life<=1.
                       and not _in_forbidden_ui(scene.signals))
            if recovery and captured-self.ack_time>8.:
                self.unverified(captured,zone,0)
                self.interrupt()
                return None
            if not alive:
                self._awaiting_result=previous
                self.pending=self.proposal=self._pending_ctx=None
                self.last_frame=captured
                return None
            self._revive_zone=None
        if not deaths_n and self._death_zone and scene and scene.screen=="field" and scene.life<=0.:
            self.interrupt()
            return None
        if not deaths_n and scene and scene.screen in ("field","hideout") and "life_confirmed" in scene.signals and scene.life>0.:
            self._death_zone=""
        waiting_for_ui = (previous and previous.observed_target and zone and previous.zone==zone and not deaths_n and
                          (previous.action.kind=="transfer" or
                           (previous.screen=="hideout" and previous.action.kind=="click" and previous.action.label in PANELS)))
        if waiting_for_ui and (scene is None or scene.screen=="unknown"
                or (scene.screen=="atlas" and previous.screen=="hideout" and not atlas_content_visible(frame))):
            if captured-self.ack_time>2.8:
                self.unverified(captured,zone,0)
            else:
                self._awaiting_result = previous
                self.pending = self.proposal = self._pending_ctx = None
                self.last_frame = captured
            return None
        if scene is None:
            self.interrupt()
            return None
        if not deaths_n and self._observe_carried(scene,zone,kind,captured):
            cur_need_supply=self.need_waystone_supply()
        changed_tier=False
        if (previous and previous.tier_choice and previous.zone==zone==self.book.private_hub
                and "bag_unmarked" in previous.signals
                and kind=="hideout" and not deaths_n and 0.<captured-self.ack_time<=2.8
                and scene.screen=="stash" and set(scene.signals)=={"personal","bag_unmarked","stock"}
                and previous.observed_target==("tab",*previous.action.point)
                and (previous.action.point,previous.tier_choice) in scene.tier_tabs
                and not self.book.slot_tier and not self.book.supplied):
            from .vision_score_scene import personal_stash_visible
            if personal_stash_visible(scene.frame):
                changed_tier=self.book.desired_tier!=previous.tier_choice
                self.book.desired_tier=self.reader.desired_tier=previous.tier_choice
        resolving_late = self._awaiting_result is not None
        self.xp=experience_edge(native_frame) if scene.screen=="field" else None
        self._awaiting_result = None
        choices = guided_options(scene, controls, atlas_bound=atlas_bound)
        self._coverage_gain=None
        self._travel_result=""
        self._travel_cost=0.
        walls=None
        observed_walls=None
        if (scene.screen=="field" and zone and atlas and not scene.bars and not scene.boss_point
                and scene.inventory_closed and "life_confirmed" in scene.signals
                and "tab_map_visible" in scene.signals and not _in_forbidden_ui(scene.signals)):
            from .vision_field_access import FieldEvidence
            evidence=scene.field_evidence
            if len(choices)>1:
                walls=observed_walls=coverage_view(native_frame)
            elif (previous is not None and previous.zone==zone and previous.walls is not None
                    and isinstance(evidence,FieldEvidence) and not evidence.geometry and evidence.support
                    and evidence.support[-1][0]==captured and evidence.matches(scene)):
                observed_walls=coverage_view(native_frame)
        panel_checks=None
        if (scene.screen in ("field","hideout","town") and scene.frame is not None
                and (scene.field_evidence is not None or len(choices)==1 and choices[0].kind=="wait")):
            from .vision_score_scene import world_scope,_confirmation_visible
            details={}
            scope,reason=(("none","confirmation") if scene.field_evidence is None and _confirmation_visible(scene.frame)
                          else world_scope(scene,details))
            if scope!="normal" or scene.field_evidence is not None:
                panel_checks={"scope":scope,"observation":reason,**details}
                if scope=="none":
                    panel_checks["input_block"]=reason
                    if (details.get("glyphs") and "life_confirmed" in scene.signals
                            and self.reader.frame is frame and self.reader.captured==captured):
                        panel_checks["life_boxes"]=self.reader.life_boxes
        if self._stock_checks or (scene.screen=="stash" and (len(choices)==1 or "stock" in scene.signals)):
            from .vision_score_scene import storage_diagnosis
            panel_checks=storage_diagnosis(frame)
            panel_checks["verified_item"]=bool(scene.verified_stock)
        if scene.field_review:
            primary,secondary=scene.field_review
            panel_checks=dict(panel_checks or {},scene_prediction=primary[0] if primary else "unknown",
                              scene_margin=round(primary[1],3) if primary else None,
                              region_margin=round(secondary,3) if secondary is not None else None)
            if "review_denied" in scene.signals:
                panel_checks.update(scope="none",input_block="review_denied")
        if self._stock_checks:
            panel_checks=dict(panel_checks or {},**self._stock_checks)
        landmarks = tuple((o.label,*o.point) for o in choices if o.kind=="click" and o.label in PANELS)
        zk = normalize_zone_kind(scene.screen)
        frame = private_observation(frame)
        state = encode_visual_state(
            frame,
            self._prev_frame,
            zone_kind=zk,
            prev_cursor=self._prev_cursor,
            prev_action_vec=self._prev_action_vec,
            dead_hideout_portal=cur_dead_portal,
            map_cleared=cur_map_cleared,
            map_overtime=cur_map_overtime,
            need_waystone_supply=cur_need_supply,
        )
        vectors = pure_features(frame, choices, prev_frame=self._prev_frame)
        if previous and (previous.screen!=scene.screen or previous.zone!=zone):
            self._stagnant_sig=None
        stalled_sec = self._update_stagnation_clock(frame, captured)
        if previous is not None:
            terminal = bool(deaths_n or (previous.zone and zone and previous.zone != zone))
            before_frame = self._reward_net_before
            if not isinstance(before_frame, np.ndarray) or before_frame.ndim != 3 or before_frame.shape != frame.shape:
                before_frame = (
                    self._prev_frame
                    if isinstance(self._prev_frame, np.ndarray) and self._prev_frame.shape == frame.shape
                    else frame
                )
            prev_dead_portal, prev_map_cleared, prev_map_overtime, prev_need_supply = self._prev_progress
            rn_act_vec = reward_net_action_vec(
                before_frame,
                previous.action,
                dead_hideout_portal=prev_dead_portal,
                map_cleared=prev_map_cleared,
                map_overtime=prev_map_overtime,
                need_waystone_supply=prev_need_supply,
            )
            prev_zk = normalize_zone_kind(previous.screen)
            has_net = self.reward_net is not None
            if has_net:
                rn_score, rn_unc, rn_vec = self.reward_net.predict(
                    before_frame, frame, previous.action.point, rn_act_vec, prev_zk
                )
            else:
                rn_score, rn_unc = 0.0, 1.0
                rn_vec = build_vec_in(rn_act_vec, prev_zk)
            conflict = verified_panel_score(previous.action, before_frame, frame, rn_score,
                                            supply_verified=supply_received and not terminal)
            if no_choice:
                conflict="no_action_available"
                self._revisiting=False
                self._panel_idle=None
            if (resolving_late and not recovery and previous.action.kind=="click" and
                    (scene.screen!=PANELS.get(previous.action.label) or _in_forbidden_ui(scene.signals))):
                conflict = "panel_not_confirmed"
            valid_score = has_net and math.isfinite(rn_score) and not conflict
            raw_prediction = float(rn_score) if has_net and math.isfinite(rn_score) else None
            delayed = []
            deferred = False
            if not valid_score or terminal or previous.zone != zone:
                self.approach.clear()
                if previous.screen=="hideout" and previous.action.label in PANELS and valid_score:
                    rn_score = min(0.,rn_score)
            elif (scene.screen==previous.screen=="hideout"
                    and previous.action.kind=="play" and previous.action.keys
                    and all(k.startswith("move_") for k in previous.action.keys)):
                from .vision_io_core import estimate_background_shift_vec
                shift = estimate_background_shift_vec(before_frame,frame)
                deferred = self.approach.move(zone,previous.landmarks,landmarks,shift,previous)
                if deferred:
                    rn_score = 0.
                else:
                    cost=captured-previous.captured if self._walk_repeated(zone,before_frame,frame) else 0.
                    rn_score=min(-cost,rn_score)
            elif (previous.screen=="hideout" and previous.action.kind=="click" and previous.action.label in PANELS):
                covered = _in_forbidden_ui(scene.signals) or (scene.screen=="atlas" and "atlas" not in scene.signals)
                rn_score,delayed = self.approach.confirm(zone,previous.observed_target,
                                                         "unknown" if covered else scene.screen,rn_score)
            else:
                self.approach.clear()
                if (previous.screen in PANELS.values() and previous.action.kind=="click"
                        and previous.action.label=="close" and scene.screen=="hideout"):
                    rn_score = min(0.,rn_score)
            panel_evidence=""
            if (conflict=="observed_outcome_conflict" and raw_prediction is not None
                    and not terminal and not supply_received and not changed_tier
                    and zone and previous.zone==zone and self._panel_context==(zone,self.book.cycles)
                    and previous.screen=="hideout" and previous.action.kind=="click"
                    and previous.observed_target and PANELS.get(previous.observed_target[0])==scene.screen
                    and (zone,scene.screen) in self._unproductive_panels
                    and not _in_forbidden_ui(scene.signals) and "non_personal_stash" not in scene.signals
                    and "inventory_only" not in scene.signals and "covered" not in scene.signals
                    and (scene.screen!="stash" or "personal" in scene.signals) and 0.<captured-self.ack_time<=2.8):
                rn_score=0.
                valid_score=True
            if valid_score and previous.screen=="field" and previous.zone==zone:
                if deaths_n:
                    rn_score=min(DEATH_PENALTY,rn_score)
                elif scene.screen=="field":
                    rn_score=self._field_score(previous,scene,rn_score,before_frame,frame,captured,observed_walls)
            if valid_score and recovery:
                rn_score,panel_evidence=scene.life,"life_restored"
            elif valid_score and not terminal and previous.zone==zone:
                rn_score,panel_evidence=self._panel_result(previous,scene,zone,captured,rn_score,supply_received)
            self.rewards.clear()
            credited = sum(value for _,value in delayed)
            self.rewards["reward_net"] = round(float(rn_score)+credited, 4) if valid_score else 0.0
            self._audit_counter += 1
            prev_zone = previous.zone
            map_play_sec = float(self.book.play_seconds.get(prev_zone, 0.0)) if prev_zone else 0.0
            map_mean_sec = self.book.mean_duration()
            map_cleared = bool(prev_zone and prev_zone in self.book.cleared)
            map_overtime = bool(prev_zone and self.book.is_overtime(prev_zone))
            in_finished_or_overtime_map = bool(previous.screen == "field" and (map_overtime or map_cleared))
            if (isinstance(frame, np.ndarray) and frame.ndim == 3
                    and conflict!="no_action_available"
                    and (conflict or self._audit_counter % 25 == 0
                         or (self._repeat_streak >= 4 and self._repeat_streak % 4 == 0)
                         or (has_net and math.isfinite(rn_unc) and rn_unc >= 0.45)
                         or stalled_sec >= 10.0
                         or (in_finished_or_overtime_map and self._audit_counter % 5 == 1))):
                pt = getattr(previous.action, "point", None)
                pt_list = [float(pt[0]), float(pt[1])] if isinstance(pt, (tuple, list)) and len(pt) >= 2 else None
                self._queue_audit(
                    before_frame,
                    frame,
                    rn_vec,
                    raw_prediction if valid_score and not conflict else 0.0,
                    float(rn_unc) if math.isfinite(rn_unc) else 1.0,
                    {
                        "session_id": self.session,
                        "selection_mode": "observed_choices",
                        "outcome_rejection": conflict,
                        "observed_target": previous.observed_target,
                        "zone": previous.zone,
                        "screen": previous.screen,
                        "action": self._name(previous.action),
                        "point": pt_list,
                        "coord_space": "960x576",
                        "stalled": stalled_sec,
                        "captured": float(previous.captured),
                        "map_play_seconds": round(map_play_sec, 2),
                        "map_mean_seconds": round(float(map_mean_sec), 2) if map_mean_sec is not None else None,
                        "map_overtime": map_overtime,
                        "map_cleared": map_cleared,
                        "dead_hideout_portal": prev_dead_portal,
                        "need_waystone_supply": prev_need_supply,
                        "repeat_streak": int(self._repeat_streak),
                    },
                    previous if before_frame is self._reward_net_before else None,
                    self._policy_predecessor,
                )
            self._reward_net_before = None
            self._policy_predecessor = None
            if valid_score and not deferred:
                for move,part in delayed:
                    self.policy.update(move.state,move.vector,part,None,None,online=True,bootstrap_blocked=True)
                self.policy.update(
                    previous.state,
                    previous.vector,
                    float(rn_score),
                    None if terminal else state,
                    None if terminal else vectors,
                    online=True,
                    **({"label":previous.action.label,
                        "unique_target":bool(previous.observed_target and previous.targets.count(previous.action.label)==1)}
                       if getattr(self.policy,"choice_head",None) is not None else {}),
                )
                if previous.screen=="field" and previous.zone==zone:
                    if deaths_n:
                        self.policy.learn_terminal()
                    elif scene.screen=="field" and self.policy.replay:
                        self._recent_field=(previous,captured,self.policy.replay[-1])
            self.totals.update(self.rewards)
            self.last_rewards = dict(self.rewards)
            self._log(
                previous,
                "result",
                True,
                self.last_rewards,
                reason=conflict,
                predicted_reward=raw_prediction,
                xp_after=self.xp,
                life_after=round(scene.life,4),
                bars_after=scene.bars,
                revisiting=self._revisiting,
                coverage_gain=self._coverage_gain,
                frontier_progress=self._coverage.frontier if self._coverage_gain is not None else None,
                travel_result=self._travel_result,
                map_displacement=self._coverage.displacement if self._coverage_gain is not None else None,
                travel_cost=round(self._travel_cost,4),
                wall_detour=self._coverage_gain==0. and self._coverage.bypass,
                deaths_delta=deaths_n,
                panel_evidence=panel_evidence,
                approach_deferred=deferred,
                delayed_observation=resolving_late,
                approach_credit=[(move.captured,round(value,6)) for move,value in delayed],
                decision_interval_ms=round((captured - previous.captured) * 1000),
            )
            if self.policy.updates % 96 == 0 or terminal:
                if (
                    "save" not in self.policy.__dict__
                    and type(self.policy).save is ScorePolicy.save
                    and callable(getattr(self.policy, "save_async", None))
                ):
                    started = self.policy.save_async()
                    if terminal and not started:
                        self.policy.save()
                else:
                    self.policy.save()
                if self.book.play_seconds:
                    self.book.save()
            self.pending = None
            self.rewards.clear()
        telemetry_only=scene.screen=="unknown" and choices==[Option("wait")]
        if changed_tier or (deaths_n and scene.screen!="death" and not telemetry_only):
            self.last_frame=captured
            return None
        self._aim_draw=(copy.deepcopy(self.policy.rng) if scene.screen=="field" and len(scene.bars)==1
                        and hasattr(self.policy,"rng") else None)
        travel=None
        if getattr(self.policy,"choice_head",None) is not None:
            if zone and self._feedback_zone!=zone:
                if self._feedback_zone:
                    self.policy.begin_area()
                if self._travel_memory:
                    history=self._travel_memory.recall(zone)
                    self._travel_memory.restore_motion(zone,self._travel_critic)
                    self.policy.observations.extend(history)
                    self.journal.append(dict(event="travel_memory",session=self.session,
                                             instance=zone,restored=len(history),t=time.time()))
                self._feedback_zone=zone
            if self._travel_critic and walls is not None:
                travel=self._travel_critic.evaluate(self._coverage,zone,walls,choices)
            index = self.policy.choose(state,vectors,labels=[item.label for item in choices],
                                       **({"travel":travel} if travel is not None else {}))
        else:
            index = self.policy.choose(state, vectors)
        action = choices[index]
        estimate=None
        if travel is not None and index in travel.indices:
            i=travel.indices.index(index)
            estimate=dict(samples=travel.samples,origin=travel.origin,delta=travel.displacements[i].round(2).tolist(),
                          value=round(float(travel.values[i]),4),alternatives=len(travel.indices),
                          best=round(float(travel.values.max()),4))
        skill = controls.get(action.keys[-1], "") if isinstance(controls, dict) and action.keys else ""
        frame_copy = frame.copy() if (isinstance(frame, np.ndarray) and frame.ndim == 3) else None
        predecessor = self._prev_frame
        if predecessor is not None and (frame_copy is None or predecessor.shape != frame_copy.shape):
            predecessor = None
        self._pending_ctx = (
            frame_copy,
            action.point if action.point else cursor,
            vectors[index].copy(),
            (cur_dead_portal, cur_map_cleared, cur_map_overtime, cur_need_supply),
            predecessor,
        )
        self.last_frame = captured
        self.proposal = Offer(
            captured,
            state,
            action,
            vectors[index],
            self.policy.chosen_probability,
            len(choices),
            scene.screen,
            zone,
            tuple(t.name for t in scene.targets),
            scene.signals,
            scene.mana,
            scene.life,
            scene.bars,
            self.xp,
            None,
            None,
            0.0,
            None,
            skill,
            None,
            None,
            stalled_sec,
            None,
            next(((target.name, *target.point) for target in scene.targets
                  if target.point == action.point and target.name == action.label), None),
            landmarks,
            transfer_points=tuple(scene.transfer_points),
            walls=walls,
            travel_estimate=estimate,
            panel_checks=panel_checks,
            stock_reference=StockIdentity.observe(scene,native_frame,action,zone,captured,self.book.desired_tier,self.reader),
            tier_choice=next((t for p,t in scene.tier_tabs if p==action.point and action.kind=="click"
                              and action.label=="tab" and scene.screen=="stash" and 1<=t<=16),None),
        )
        return self.proposal

    def rejudge(self,prior,view,controls,stamp,zone,raw):
        from dataclasses import replace
        from .vision_score_scene import aim_point
        if (prior is None or prior is not self.proposal or self.pending is not None or not self._pending_ctx
                or not zone or zone!=prior.zone or prior.screen!="field" or len(prior.bars)!=1
                or not 0.<stamp-prior.captured<=.35 or view is None or view.screen!="field"
                or len(view.bars)!=1 or not view.inventory_closed or view.frame is None or view.boss_point
                or prior.action.kind!="play" or not prior.action.keys or not prior.action.point
                or not prior.skill_name or controls.get(prior.action.keys[-1])!=prior.skill_name
                or self._aim_draw is None or _in_forbidden_ui(view.signals)):
            return None
        sampler=copy.copy(self.policy)
        sampler.rng,self._aim_draw=self._aim_draw,None
        before,_,_,flags,previous=self._pending_ctx
        choices=guided_options(view,controls)
        if prior.action in choices or len(choices)<2:
            return None
        new=private_observation(view.frame)
        if not _matching_body(before,new,prior.bars[0],view.bars[0]):
            return None
        state=encode_visual_state(new,self._prev_frame,zone_kind="field",prev_cursor=self._prev_cursor,
                                  prev_action_vec=self._prev_action_vec,dead_hideout_portal=flags[0],
                                  map_cleared=flags[1],map_overtime=flags[2],need_waystone_supply=flags[3])
        vectors=pure_features(new,choices,prev_frame=self._prev_frame)
        if not stamp<=time.monotonic()<=prior.captured+.35:
            return None
        index=sampler.choose(state,vectors,labels=[v.label for v in choices])
        if not stamp<=time.monotonic()<=prior.captured+.35:
            return None
        action=choices[index]
        if not action.point or action!=replace(prior.action,point=action.point):
            return None
        x,y,_=view.bars[0]
        if action.point!=aim_point(x,y+24,right_edge=view.inventory_left):
            return None
        self.proposal=replace(prior,captured=stamp,state=state,action=action,vector=vectors[index],rejudged=True,
                              probability=sampler.chosen_probability,offered=len(choices),
                              targets=tuple(t.name for t in view.targets),signals=view.signals,life=view.life,
                              mana=view.mana,bars=view.bars,xp=experience_edge(raw),observed_target=None)
        self._pending_ctx=(new.copy(),action.point,vectors[index].copy(),flags,previous)
        self.last_frame=stamp
        return self.proposal

    def same_selection(self,offer,scene):
        if not offer.rejudged:
            return True
        if (not scene or scene.screen!="field" or scene.frame is None or len(scene.bars)!=1
                or not scene.inventory_closed or scene.boss_point or _in_forbidden_ui(scene.signals)):
            return False
        if offer is self.proposal and self._pending_ctx:
            reference=self._pending_ctx[0]
        elif offer is self.pending:
            reference=self._reward_net_before
        else:
            return False
        return _matching_body(reference,private_observation(scene.frame),offer.bars[0],scene.bars[0],stationary=True)

    def _observe_receipt(self,proposal,approved,at):
        if approved and proposal.action.kind=="transfer":
            self._carried_proof=None
        self._stock_reference=None
        if (approved and proposal.action.kind=="hover" and proposal.action.label=="unread"
                and isinstance(proposal.stock_reference,StockIdentity) and proposal.action.point==proposal.stock_reference.point
                and proposal.stock_reference.observed==proposal.captured<at):
            from dataclasses import replace
            self._stock_reference=replace(proposal.stock_reference,completed=at)

    def ack(self, proposal, approved, at, *, reason="", stages_ms=None,checks=None):
        if proposal is not self.proposal or proposal is None:
            return
        self.proposal = None
        self._observe_receipt(proposal,approved,at)
        ctx = self._pending_ctx
        self._pending_ctx = None
        self._log(
            proposal,
            "decision",
            approved,
            {},
            stock_reference=proposal.stock_reference is not None,
            reason="" if approved else reason,
            capture_to_ack_ms=round((at - proposal.captured) * 1000),
            stages_ms=stages_ms or {},
            input_check=checks or None,
        )
        if not approved:
            self.approach.clear()
            self.rejected += 1
            return
        self.approved += 1
        if (proposal.screen=="death" and proposal.action.kind=="click" and proposal.action.label=="revive"
                and proposal.observed_target==("revive",*proposal.action.point)):
            if self._revive_zone is None:
                self._revive_zone=proposal.zone
        if not _observation_only(proposal):
            self._recent_field=None
        self.ack_time = at
        self.pending = proposal
        name = self._name(proposal.action)
        action_key = (proposal.screen, proposal.zone, name, tuple(proposal.action.point) if proposal.action.point else None)
        self._repeat_streak = self._repeat_streak + 1 if action_key == self._repeat_action_key else 1
        self._repeat_action_key = action_key
        self.last_action = name
        if ctx is not None:
            frame_copy, cur, act_vec, prev_progress, self._policy_predecessor = ctx
            self._reward_net_before = frame_copy
            self._prev_frame = frame_copy
            self._prev_cursor = cur
            self._prev_action_vec = act_vec
            self._prev_progress = prev_progress

    @staticmethod
    def _name(action):
        if action.keys:
            return "+".join(action.keys)
        return action.kind + ("/" + action.label if action.label else "")

    def _log(self, offer, event, ack, rewards, reason="", **timing):
        if self._travel_critic and event in ("correction","unverified"):
            self._travel_critic.retract((self.session,offer.captured))
        record = dict(
            t=time.time(),
            session=self.session,
            source="score_policy",
            selection_mode="observed_choices",
            event=event,
            **timing,
            captured=offer.captured,
            screen=offer.screen,
            instance=offer.zone,
            visual=hashlib.sha256(offer.state[:96].tobytes()).hexdigest()[:16],
            action=self._name(offer.action),
            skill=offer.skill_name,
            point=offer.action.point,
            duration=offer.action.duration,
            device_tier=self.book.desired_tier,
            tier_choice=offer.tier_choice,
            labels=offer.targets,
            signals=offer.signals,
            panel_checks=offer.panel_checks,
            travel_estimate=offer.travel_estimate,
            probability=round(offer.probability, 6),
            life=round(offer.life, 4),
            mana=round(offer.mana, 4),
            xp_before=offer.xp,
            bars=offer.bars,
            offered=offer.offered,
            ack=ack,
            scores=rewards,
            updates=self.policy.updates,
            reason=reason[:60] if reason.isascii() and reason.replace("_", "").isalnum() else "",
        )
        if (self._travel_memory and event=="result" and ack and not reason
                and offer.screen=="field" and not offer.action.point and not timing.get("deaths_delta")
                and timing.get("travel_result")in ("new_position","frontier_progress","revisit","oscillation","stationary","detour","partial")
                and offer.action.keys and all(k.startswith("move_") for k in offer.action.keys)):
            self._travel_memory.append(record,offer.state,offer.vector)
            if timing.get("map_displacement") is not None and not timing.get("delayed_observation"):
                self._travel_critic.record(offer.zone,offer.action,timing["map_displacement"],
                                           timing["travel_result"],rewards["reward_net"],
                                           origin=(offer.travel_estimate or {}).get("origin"),
                                           receipt=(self.session,offer.captured))
        self.journal.append(record)

    def snapshot(self):
        with self._audit_condition:
            audit = dict(audit_input_save_errors=self._audit_input_save_errors, audit_saved=self._audit_saved,
                         audit_exact_saved=self._audit_exact_saved, audit_pending=self._audit_pending,
                         audit_dropped=self._audit_dropped)
        return dict(
            source="score_policy",
            pure_ai=False,
            selection_mode="observed_choices",
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            updates=self.policy.updates,
            log_pending=self.journal.pending,
            **audit,
            map_play_seconds=self.book.play_seconds.get(self.book.unfinished, 0.0),
            map_mean_seconds=self.book.mean_duration(),
            device_tier=self.book.desired_tier,
            log_lock_events=self.journal.lock_events,
            approved=self.approved,
            rejected=self.rejected,
            action=self.last_action,
            deaths=self.deaths,
            last_rewards=self.last_rewards,
            totals=dict(self.totals),
            instance=self.zone,
            maps=len(self.book.seen),
            cleared=len(self.book.cleared),
            returned=len(self.book.returned),
            cycles=self.book.cycles,
        )
