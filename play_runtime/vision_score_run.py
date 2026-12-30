from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import zipfile

import cv2
import numpy as np

from . import vision_judge
from .vision_decision_journal import DecisionJournal
from .vision_expedition import Expedition
from .vision_score_policy import ScorePolicy
from .vision_reward_net import VisionRewardNet, build_vec_in
from .github_sync import _validate_policy_npz, enqueue_audit_sample, upload_pending_audits
from .vision_score_scene import (
    ACTION_DIM,
    STATE_DIM,
    Option,
    _overlay_crop,
    encode_visual_state,
    map_complete,
    normalize_zone_kind,
    pure_action_groups,
    pure_features,
    pure_options,
    reward_net_action_vec,
)
from .vision_survey import remaining_surface


def health_bar(frame):
    try:
        wide = vision_judge._bar(frame)
    except ValueError:
        wide = None
    if wide is not None:
        return wide
    return compact_health_bar(frame)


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


def _in_forbidden_ui(signals):
    return "pause_dismiss" in signals or "unknown_panel" in signals or ("chat_open" in signals and "covered" not in signals)


class ScoreRun:
    def __init__(self, root, encoder=None, session="pure"):
        self.root = Path(root)
        folder = self.root / "score_rl"
        folder.mkdir(parents=True, exist_ok=True)
        self._closed = False
        self.reward_net, self._reward_net_sig = self._load_reward_net_with_sig()
        self._reward_net_last_check = time.monotonic()
        self._reward_net_last_sync = self._reward_net_last_check
        self._reward_net_sync_thread = None
        self._reward_net_before = None
        self._audit_dir = self.root / "audit_queue"
        self._audit_counter = 0
        self._audit_last_upload = 0.0
        self._audit_upload_thread = None
        self.auto_upload_audits = False
        self.session = session
        self.encoder = encoder
        self.policy = self._load_or_migrate_policy(folder)
        self.book = Expedition(folder)
        self.log_path = folder / "decisions.jsonl"
        self.journal = DecisionJournal(self.log_path)
        self.zone = ""
        self.pending = self.proposal = None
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
        self._need_waystone_supply = False
        self._repeat_action_key = None
        self._repeat_streak = 0
        self._stagnant_since = None
        self._stagnant_sig = None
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
            tmp = folder / "score_policy_v1.seed.tmp"
            shutil.copy2(seed, tmp)
            os.replace(tmp, target)

    def _load_or_migrate_policy(self, folder):
        policy_path = folder / "score_policy_v1.npz"
        if not policy_path.is_file():
            self._copy_seed_if_missing(folder)
        try:
            return ScorePolicy(folder, STATE_DIM, ACTION_DIM, group_by=pure_action_groups)
        except (ValueError, zipfile.BadZipFile, EOFError, OSError, KeyError):
            if policy_path.is_file():
                legacy_backup = folder / "score_policy_v1.legacy.npz"
                if not legacy_backup.exists():
                    os.replace(policy_path, legacy_backup)
                else:
                    corrupt_backup = folder / f"score_policy_v1.corrupt.{int(time.time())}.npz"
                    os.replace(policy_path, corrupt_backup)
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

    def _observe_zone_telemetry(self, frame, zone, kind, atlas, deaths, captured):
        prev_tick = self._prev_zone_tick_at
        dt = min(2.8, max(0.0, captured - prev_tick)) if prev_tick > 0.0 else 0.0
        self._prev_zone_tick_at = captured
        same_zone = bool(zone and self.book.zone == zone)
        if not same_zone:
            self._last_boss_seen = -100.0
            self._banner_future_result = None
        signals = ["pure_telemetry"]
        boss_grace = False
        if atlas and zone:
            self._need_waystone_supply = False
            if (self.book.kind == "hideout" and self.book.zone
                    and self.book.zone == self.book.private_hub and not deaths):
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
        elif kind == "hideout" and zone:
            if not self.book.private_hub:
                self.book.private_hub = zone
            if (self.book.zone and self.book.zone != zone
                    and self.book.kind in ("combat", "field") and not deaths):
                signals.append("voluntary_return")
        self.book.observe(zone, kind, atlas, deaths, tuple(signals))
        if atlas and zone and zone not in self.book.cleared and not deaths:
            if same_zone and dt > 0.0:
                self.book.record_time(zone, dt)
            if not boss_grace and self.book.is_overtime(zone):
                self.book.mark_overtime(zone)
        self.zone = zone

    def mark_waystone_supply_needed(self, needed=True):
        self._need_waystone_supply = bool(needed)

    def _progress_sensors(self, zone, kind, atlas):
        raw_kind = str(kind or "").strip().lower()
        zk = normalize_zone_kind(kind)
        if zk == "hideout":
            if raw_kind in ("town", "town_move"):
                dead_portal = False
            else:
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
            need_supply = bool(self._need_waystone_supply or getattr(self.book, "shortage_from", None))
            return dead_portal, False, False, need_supply
        if atlas and zone:
            return False, bool(zone in self.book.cleared), bool(self.book.is_overtime(zone)), False
        return False, False, False, bool(self._need_waystone_supply)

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

    def mark_dead_portal_from_log(self, zone):
        if zone and zone == self.book.unfinished and zone not in self.book.cleared:
            self.book.portals.add(zone)

    def hold_failed(self, captured, zone, reason):
        if self.pending is not None:
            self._log(self.pending, "dropped", False, {}, reason=reason)
        self.pending = None
        self._reward_net_before = None

    def unverified(self, captured, zone, deaths):
        if self.pending is not None:
            self._log(self.pending, "unverified", False, {}, reason="unverified")
        self.pending = None
        self._reward_net_before = None

    def interrupt(self):
        self.pending = self.proposal = self._pending_ctx = None
        self._reward_net_before = None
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
        last = self.pending
        if last is not None and last.zone == zone:
            self._log(last, "frame_gap", False, {}, reason=code,
                      elapsed_ms=round((now - last.captured) * 1000))
        self.interrupt()

    def close(self):
        self._closed = True
        if self._banner_thread is not None and self._banner_thread.is_alive():
            self._banner_thread.join(timeout=0.5)
        if self._ocr_reader is not None:
            try:
                self._ocr_reader.close()
            except Exception:
                pass
            self._ocr_reader = None
        self.policy.save()
        if self.book.play_seconds:
            self.book.save()
        self.journal.flush(force=True)

    def offer(self, frame, *, captured, zone="", kind="other", atlas=False, deaths=0, bound=(),
              atlas_bound=False, cursor=None, encoded=None, scene=None):
        if captured <= self.last_frame or (self.pending and captured <= self.ack_time):
            return None
        self._maybe_hot_reload_reward_net()
        deaths_n = max(0, int(deaths))
        if deaths_n:
            self.deaths += deaths_n
            self.dead = True
            self._repeat_action_key = None
            self._repeat_streak = 0
        elif kind != "death":
            self.dead = False
        previous = self.pending
        self._observe_zone_telemetry(frame, zone, kind or "other", bool(atlas), deaths_n, captured)
        cur_dead_portal, cur_map_cleared, cur_map_overtime, cur_need_supply = self._progress_sensors(
            zone, kind or "other", bool(atlas)
        )
        holding = (previous is not None and zone == previous.zone and not deaths_n
                   and captured - self.ack_time < previous.action.duration)
        if holding:
            return None
        controls = bound() if callable(bound) else bound
        zk = normalize_zone_kind(kind)
        choices = pure_options(controls, atlas_bound=bool(atlas_bound), zone_kind=zk)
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
            valid_score = has_net and math.isfinite(rn_score)
            self.rewards.clear()
            self.rewards["reward_net"] = round(float(rn_score), 4) if valid_score else 0.0
            self._audit_counter += 1
            prev_zone = previous.zone
            map_play_sec = float(self.book.play_seconds.get(prev_zone, 0.0)) if prev_zone else 0.0
            map_mean_sec = self.book.mean_duration()
            map_cleared = bool(prev_zone and prev_zone in self.book.cleared)
            map_overtime = bool(prev_zone and self.book.is_overtime(prev_zone))
            in_finished_or_overtime_map = bool(previous.screen == "field" and (map_overtime or map_cleared))
            if (isinstance(frame, np.ndarray) and frame.ndim == 3
                    and (self._audit_counter % 25 == 0
                         or (self._repeat_streak >= 4 and self._repeat_streak % 4 == 0)
                         or (has_net and math.isfinite(rn_unc) and rn_unc >= 0.45)
                         or stalled_sec >= 10.0
                         or (in_finished_or_overtime_map and self._audit_counter % 5 == 1))):
                pt = getattr(previous.action, "point", None)
                pt_list = [float(pt[0]), float(pt[1])] if isinstance(pt, (tuple, list)) and len(pt) >= 2 else None
                enqueue_audit_sample(
                    self._audit_dir,
                    before_frame,
                    frame,
                    rn_vec,
                    float(rn_score) if valid_score else 0.0,
                    float(rn_unc) if math.isfinite(rn_unc) else 1.0,
                    {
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
                )
                now_mono = time.monotonic()
                if self.auto_upload_audits:
                    pending_count = sum(
                        1 for p in self._audit_dir.iterdir()
                        if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")
                    ) if self._audit_dir.is_dir() else 0
                    elapsed_audit = now_mono - self._audit_last_upload
                    busy = self._audit_upload_thread is not None and self._audit_upload_thread.is_alive()
                    if not busy and (pending_count >= 20 or (pending_count >= 1 and elapsed_audit >= 360.0)):
                        self._audit_last_upload = now_mono
                        t = threading.Thread(
                            target=upload_pending_audits,
                            args=(self._audit_dir,),
                            kwargs={"min_batch": 1},
                            daemon=True,
                        )
                        self._audit_upload_thread = t
                        t.start()
            self._reward_net_before = None
            if valid_score:
                self.policy.update(
                    previous.state,
                    previous.vector,
                    float(rn_score),
                    None if terminal else state,
                    None if terminal else vectors,
                )
            self.totals.update(self.rewards)
            self.last_rewards = dict(self.rewards)
            self._log(
                previous,
                "result",
                True,
                self.last_rewards,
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
        index = self.policy.choose(state, vectors)
        action = choices[index]
        skill = controls.get(action.keys[-1], "") if isinstance(controls, dict) and action.keys else ""
        frame_copy = frame.copy() if (isinstance(frame, np.ndarray) and frame.ndim == 3) else None
        self._pending_ctx = (
            frame_copy,
            action.point if action.point else cursor,
            vectors[index].copy(),
            (cur_dead_portal, cur_map_cleared, cur_map_overtime, cur_need_supply),
        )
        self.last_frame = captured
        self.proposal = Offer(
            captured,
            state,
            action,
            vectors[index],
            self.policy.chosen_probability,
            len(choices),
            zk,
            zone,
            (),
            (),
            1.0,
            1.0,
            (),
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
        )
        return self.proposal

    def ack(self, proposal, approved, at, *, reason="", stages_ms=None):
        if proposal is not self.proposal or proposal is None:
            return
        self.proposal = None
        ctx = self._pending_ctx
        self._pending_ctx = None
        self._log(
            proposal,
            "decision",
            approved,
            {},
            reason="" if approved else reason,
            capture_to_ack_ms=round((at - proposal.captured) * 1000),
            stages_ms=stages_ms or {},
        )
        if not approved:
            self.rejected += 1
            return
        self.approved += 1
        self.ack_time = at
        self.pending = proposal
        name = self._name(proposal.action)
        action_key = (proposal.screen, proposal.zone, name, tuple(proposal.action.point) if proposal.action.point else None)
        self._repeat_streak = self._repeat_streak + 1 if action_key == self._repeat_action_key else 1
        self._repeat_action_key = action_key
        self.last_action = name
        if ctx is not None:
            frame_copy, cur, act_vec, prev_progress = ctx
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
        record = dict(
            t=time.time(),
            session=self.session,
            source="score_policy",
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
            labels=offer.targets,
            signals=offer.signals,
            probability=round(offer.probability, 6),
            life=round(offer.life, 4),
            mana=round(offer.mana, 4),
            offered=offer.offered,
            ack=ack,
            scores=rewards,
            updates=self.policy.updates,
            reason=reason[:60] if reason.isascii() and reason.replace("_", "").isalnum() else "",
        )
        self.journal.append(record)

    def snapshot(self):
        return dict(
            source="score_policy",
            pure_ai=True,
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            updates=self.policy.updates,
            log_pending=self.journal.pending,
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
