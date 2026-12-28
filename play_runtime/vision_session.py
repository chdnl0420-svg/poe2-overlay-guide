"""One explicit screen-policy session. Never start the legacy play loop."""
from collections import deque
from copy import deepcopy
import configparser
import ctypes
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import queue
import re
import stat
import subprocess
import sys
import threading
import time
from typing import Callable, Optional

from . import demo_recording as demo
from .vision_ppo_quest import QuestEvidence

try:
    from .vision_ppo_session import PracticePPO
except ImportError:
    PracticePPO = None

try:
    from .vision_route_runtime import RouteRuntime
except ImportError:
    RouteRuntime = None

try:
    from .vision_route_map import VisionRouteMapTracker
except ImportError:
    VisionRouteMapTracker = None

try:
    from .vision_route_reward import VisionRouteRewardScorer
except ImportError:
    VisionRouteRewardScorer = None

try:
    from . import play_goal as _play_goal_mod
except ImportError:
    _play_goal_mod = None

try:
    from .vision_trade_upgrade import (
        InGameTradeSearchController as _InGameTradeSearchController,
        NpcMarketListingController as _NpcMarketListingController,
        TradeUpgradeRewardScorer as _TradeUpgradeRewardScorer,
    )
except ImportError:
    _InGameTradeSearchController = None
    _NpcMarketListingController = None
    _TradeUpgradeRewardScorer = None

try:
    from .vision_atlas_mapping import (
        AtlasMappingController as _AtlasMappingController,
        AtlasState as _AtlasState,
        build_atlas_observation_from_frame as _build_atlas_obs,
        is_atlas_mapping_goal as _is_atlas_mapping_goal,
        load_atlas_ui_anchors as _load_atlas_ui_anchors,
        scan_inventory_slots_summary as _scan_inventory_slots_summary,
        validate_click_point_safety as _validate_atlas_click_safety,
    )
except ImportError:
    _AtlasMappingController = None
    _AtlasState = None
    _build_atlas_obs = None
    _is_atlas_mapping_goal = None
    _load_atlas_ui_anchors = None
    _scan_inventory_slots_summary = None
    _validate_atlas_click_safety = None

try:
    from .vision_passive_tree import (
        PassiveBuildResearcher as _PassiveBuildResearcher,
        summarize_passive_research_progress as _summarize_passive_research,
    )
except ImportError:
    _PassiveBuildResearcher = None
    _summarize_passive_research = None

try:
    from .vision_endgame_crafting import (
        summarize_endgame_crafting_progress as _summarize_endgame_crafting,
    )
except ImportError:
    _summarize_endgame_crafting = None
try:
    from .poe2_build_calculator import (
        CombatBalanceTracker as _CombatBalanceTracker,
        calculate_build_metrics_tool as _calculate_build_metrics_tool,
    )
except ImportError:
    _CombatBalanceTracker = None
    _calculate_build_metrics_tool = None
try:
    from .vision_combat_rl import (
        CombatRLRuntime as _CombatRLRuntime,
        CombatStateFeatures as _CombatStateFeatures,
        VisualMotionPersistenceTracker as _VisualMotionPersistenceTracker,
        estimate_xp_bar_fill_bgr as _estimate_xp_bar_fill_bgr,
        extract_visual_combat_signal as _extract_visual_combat_signal,
    )
except ImportError:
    _CombatRLRuntime = None
    _CombatStateFeatures = None
    _VisualMotionPersistenceTracker = None
    _estimate_xp_bar_fill_bgr = None
    _extract_visual_combat_signal = None
try:
    from .vision_move_rl import (
        VisionMovePolicyRL as _VisionMovePolicyRL,
        measure_frame_motion_mag as _measure_frame_motion_mag,
    )
except ImportError:
    _VisionMovePolicyRL = None
    _measure_frame_motion_mag = None
try:
    from .vision_loot_rl import (
        VisionLootPolicyRL as _VisionLootPolicyRL,
    )
except ImportError:
    _VisionLootPolicyRL = None
try:
    from .vision_portal_rl import (
        VisionPortalPolicyRL as _VisionPortalPolicyRL,
        detect_map_completed_banner_bgr as _detect_map_completed_banner_bgr,
    )
except ImportError:
    _VisionPortalPolicyRL = None
    _detect_map_completed_banner_bgr = None
try:
    from .vision_hideout_rl import (
        VisionHideoutPolicyRL as _VisionHideoutPolicyRL,
    )
except ImportError:
    _VisionHideoutPolicyRL = None
try:
    from .vision_aux_evidence import AuxEvidence as _AuxEvidence
except ImportError:
    _AuxEvidence = None
try:
    from .vision_exit_rl import (
        VisionExitPolicyRL as _VisionExitPolicyRL,
    )
except ImportError:
    _VisionExitPolicyRL = None
try:
    from .vision_meta_rl import (
        MetaRLRuntime as _MetaRLRuntime,
        MetaStateFeatures as _MetaStateFeatures,
    )
except ImportError:
    _MetaRLRuntime = None
    _MetaStateFeatures = None
try:
    from .vision_atlas_rl import (
        AtlasRLRuntime as _AtlasRLRuntime,
        AtlasStateFeatures as _AtlasStateFeatures,
    )
except ImportError:
    _AtlasRLRuntime = None
    _AtlasStateFeatures = None
try:
    from .vision_trade_rl import (
        TradeRLRuntime as _TradeRLRuntime,
        TradeStateFeatures as _TradeStateFeatures,
    )
except ImportError:
    _TradeRLRuntime = None
    _TradeStateFeatures = None
try:
    from .vision_build_rl import (
        BuildRLRuntime as _BuildRLRuntime,
        BuildStateFeatures as _BuildStateFeatures,
    )
except ImportError:
    _BuildRLRuntime = None
    _BuildStateFeatures = None
try:
    from .vision_hideout_executor import HideoutExecutor as _HideoutExecutor
except ImportError:
    _HideoutExecutor = None
try:
    from .vision_currency_counter import (
        CurrencyCounter as _CurrencyCounter,
        parse_currency_exalt_from_log_line as _parse_currency_log_line,
    )
except ImportError:
    _CurrencyCounter = None
    _parse_currency_log_line = None
try:
    from .vision_market_price_learner import MarketPriceLearner as _MarketPriceLearner
except ImportError:
    _MarketPriceLearner = None
try:
    from .vision_performance_events import (
        VisionPerformanceEventCollector as _VisionPerformanceEventCollector,
        make_evidence_id as _make_perf_evidence_id,
    )
except ImportError:
    _VisionPerformanceEventCollector = None
    _make_perf_evidence_id = None
try:
    from .vision_performance_walk import WalkExam as _WalkExam
except ImportError:
    _WalkExam = None


def _is_atlas_hub_controller_active(atlas_controller) -> bool:
    """Return True when AtlasMappingController is actively driving hideout/town map-device flow."""
    if atlas_controller is None or _AtlasState is None:
        return False
    return atlas_controller.state not in (_AtlasState.IDLE, _AtlasState.STOPPED)


def _should_yield_to_atlas_hub(zone_kind, atlas_controller) -> bool:
    """Return True when hideout/town general PPO/walk inputs must yield to AtlasMappingController."""
    return zone_kind in ("hideout", "town") and _is_atlas_hub_controller_active(atlas_controller)


def _is_valid_aux_slot(value) -> bool:
    if not isinstance(value, tuple) or len(value) != 2:
        return False
    sx, sy = value
    if type(sx) is bool or type(sy) is bool:
        return False
    if not isinstance(sx, (int, float)) or not isinstance(sy, (int, float)):
        return False
    fx = float(sx)
    fy = float(sy)
    return math.isfinite(fx) and math.isfinite(fy) and 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0


def _validate_aux_evidence_kwargs(kind: str, raw) -> dict:
    if not isinstance(raw, dict):
        return {}
    if raw.get("unsafe") is True or raw.get("ambiguous") is True:
        return {}
    out = {}
    if kind == "loot":
        if "camera_stable" in raw and type(raw["camera_stable"]) is bool:
            out["camera_stable"] = raw["camera_stable"]
        if "inventory_delta" in raw and type(raw["inventory_delta"]) is int and raw["inventory_delta"] >= 0:
            out["inventory_delta"] = raw["inventory_delta"]
    elif kind == "hideout":
        if "deposited_slot" in raw and _is_valid_aux_slot(raw["deposited_slot"]):
            sx, sy = raw["deposited_slot"]
            out["deposited_slot"] = (float(sx), float(sy))
        if "new_portal_confirmed" in raw and type(raw["new_portal_confirmed"]) is bool:
            out["new_portal_confirmed"] = raw["new_portal_confirmed"]
    elif kind == "portal":
        if "new_portal_confirmed" in raw and type(raw["new_portal_confirmed"]) is bool:
            out["new_portal_confirmed"] = raw["new_portal_confirmed"]
    return out


def _aux_evidence_observe_kwargs(evidence, kind: str, frame_bgr, *, now_mono, zone_kind, safe: bool = True) -> dict:
    if not safe or evidence is None or frame_bgr is None:
        return {}
    obs_fn = getattr(evidence, "observe", None)
    if not callable(obs_fn):
        return {}
    try:
        raw = obs_fn(frame_bgr, now_mono=float(now_mono), zone_kind=str(zone_kind or ""))
    except Exception:
        return {}
    return _validate_aux_evidence_kwargs(kind, raw)


def _aux_evidence_acknowledge(evidence, action, frame_bgr, *, now_mono, slot=None) -> bool:
    if evidence is None or frame_bgr is None:
        return False
    ack_fn = getattr(evidence, "acknowledge", None)
    if not callable(ack_fn):
        return False
    try:
        ack_fn(action, frame_bgr, now_mono=float(now_mono), slot=slot)
        return True
    except Exception:
        return False


def _reset_aux_evidence_instances(instances) -> None:
    if not instances:
        return
    for ev in instances:
        if ev is None:
            continue
        reset_fn = getattr(ev, "reset", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                pass


def _should_allow_atlas_panel_unsafe_screen(exc, *, zone_kind, atlas_controller) -> bool:
    """Allow '메뉴 또는 패널' unsafe_screen while Atlas controller is active in hideout/town; block chat/death."""
    if str(exc) != "unsafe_screen":
        return False
    detail = str(getattr(exc, "detail", "") or "")
    if detail in ("채팅 입력창", "사망 화면"):
        return False
    return zone_kind in ("town", "hideout") and _is_atlas_hub_controller_active(atlas_controller)


def _call_demo_guard(demo_mod, atlas_controller) -> None:
    if _is_atlas_hub_controller_active(atlas_controller):
        try:
            demo_mod._guard(defer_ctrl=True)
            return
        except TypeError:
            pass
    demo_mod._guard()


def _should_allow_atlas_static_frozen_screen(live_snap, atlas_controller) -> bool:
    """Allow static frozen_world reset while Atlas hub controller is actively driving static Atlas UI."""
    if live_snap is None:
        return False
    state_val = getattr(live_snap.state, "value", str(live_snap.state))
    return bool(
        state_val == "frozen_screen"
        and live_snap.reason_code == "frozen_world"
        and live_snap.safe_for_window_calls
        and _is_atlas_hub_controller_active(atlas_controller)
    )


def _should_allow_score_hub_static_frozen_screen(
    live_snap,
    *,
    score_run,
    zone_kind: str,
    frame,
    zone: str = "",
    now: float = 0.0,
    raw=None,
) -> bool:
    if live_snap is None or score_run is None or zone_kind not in ("hideout", "town"):
        return False
    if frame is None or getattr(frame, "shape", None) != (576, 960, 3):
        return False
    state_val = getattr(live_snap.state, "value", str(live_snap.state))
    if not (
        state_val == "frozen_screen"
        and live_snap.reason_code == "frozen_world"
        and live_snap.safe_for_window_calls
    ):
        return False
    checker = getattr(score_run, "has_static_hub_ui", None)
    if not callable(checker):
        return False
    return bool(checker(frame, zone_kind, zone=zone, now=now, raw=raw))


def _write_atlas_worker_heartbeats(
    bot,
    sample,
    cancel,
    *,
    stop_label,
    mode_label,
    now=None,
):
    """Keep both reflex_bot_status.json (updatedAt) and continuous_stream_status.json (ts) fresh for game_worker.ps1 CanMove()."""
    now_hb = float(time.time() if now is None else now)
    _write_json_retry(
        bot,
        bot.STATUS_FILE,
        dict(sample, updatedAt=now_hb),
        cancel,
        code="status_write_failed",
        message="상태 파일 갱신에 실패해 복구합니다.",
        category="worker",
        stop_label=stop_label,
        mode_label=mode_label,
    )
    _write_json_retry(
        bot,
        bot.STREAM_STATUS_FILE,
        dict(sample, ts=now_hb),
        cancel,
        code="stream_status_write_failed",
        message="스트림 상태 파일 갱신에 실패해 복구합니다.",
        category="worker",
        stop_label=stop_label,
        mode_label=mode_label,
    )
    return now_hb


def _safe_getattr(obj, name: str):
    if obj is None:
        return None
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def _safe_runtime_snapshot(runtime):
    if runtime is None:
        return {}
    snap_fn = _safe_getattr(runtime, "snapshot")
    if not callable(snap_fn):
        return {}
    try:
        snap = snap_fn()
    except Exception:
        return {}
    return snap if isinstance(snap, dict) else {}


def _coerce_nonneg_int(value) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        num = float(value)
    except Exception:
        return None
    if not math.isfinite(num):
        return None
    return max(0, int(num))


def _coerce_finite_float(value) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        num = float(value)
    except Exception:
        return None
    if not math.isfinite(num):
        return None
    return num


def _read_snapshot_int(runtime, key: str) -> int:
    snap = _safe_runtime_snapshot(runtime)
    val = _coerce_nonneg_int(snap.get(key))
    if val is not None:
        return val
    attr_val = _coerce_nonneg_int(_safe_getattr(runtime, key))
    return 0 if attr_val is None else attr_val


def _read_snapshot_float(runtime, key: str, default: float = 0.0) -> float:
    snap = _safe_runtime_snapshot(runtime)
    if key in snap:
        val = _coerce_finite_float(snap.get(key))
        if val is not None:
            return val
    attr_val = _coerce_finite_float(_safe_getattr(runtime, key))
    return default if attr_val is None else attr_val


def _read_attr_or_snapshot_int(runtime, attr: str, key: Optional[str] = None) -> int:
    if runtime is None:
        return 0
    snap_key = attr if key is None else key
    attr_val = _coerce_nonneg_int(_safe_getattr(runtime, attr))
    snap_val = _coerce_nonneg_int(_safe_runtime_snapshot(runtime).get(snap_key))
    if attr_val is not None and snap_val is not None:
        return max(attr_val, snap_val)
    if attr_val is not None:
        return attr_val
    if snap_val is not None:
        return snap_val
    return 0


def _seed_session_policy_baselines(
    *,
    atlas_controller=None,
    route_runtime=None,
    combat_rl=None,
    atlas_rl=None,
    trade_rl=None,
    build_rl=None,
    vision_loot_rl=None,
    vision_hideout_rl=None,
    vision_exit_rl=None,
    zone_tracker=None,
) -> dict:
    atlas_score = _read_snapshot_float(atlas_controller, "total_score", 0.0)
    deaths = _read_attr_or_snapshot_int(zone_tracker, "death_count")
    parsed_exalt = _coerce_finite_float(_safe_getattr(zone_tracker, "currency_exalt_gained"))
    log_exalt = max(0.0, parsed_exalt) if parsed_exalt is not None else 0.0
    route_learns = _read_snapshot_int(route_runtime, "learns")
    combat_learns = _read_snapshot_int(combat_rl, "learns")
    atlas_rl_learns = _read_snapshot_int(atlas_rl, "learns")
    trade_rl_learns = _read_snapshot_int(trade_rl, "learns")
    build_rl_learns = _read_snapshot_int(build_rl, "learns")
    pickups = _read_attr_or_snapshot_int(vision_loot_rl, "pickups")
    reentries = _read_attr_or_snapshot_int(vision_hideout_rl, "reentries")
    transitions = _read_attr_or_snapshot_int(vision_exit_rl, "transitions")
    attacks = _read_snapshot_int(combat_rl, "attacks")
    clear_spd = (
        min(1.0, max(0.25, 0.45 + 0.05 * min(10, attacks) - 0.15 * deaths))
        if (attacks > 0 or deaths > 0)
        else 0.5
    )
    return {
        "meta_prev_atlas_score": atlas_score,
        "meta_prev_deaths": deaths,
        "meta_prev_route_learns": route_learns,
        "meta_prev_combat_learns": combat_learns,
        "meta_prev_atlas_rl_learns": atlas_rl_learns,
        "meta_prev_trade_rl_learns": trade_rl_learns,
        "meta_prev_build_rl_learns": build_rl_learns,
        "atlas_rl_prev_deaths": deaths,
        "atlas_rl_prev_score": atlas_score,
        "atlas_rl_prev_pickups": pickups,
        "atlas_rl_prev_reentries": reentries,
        "atlas_rl_prev_transitions": transitions,
        "atlas_rl_prev_attacks": attacks,
        "trade_build_prev_clear_spd": clear_spd,
        "trade_build_prev_pickups": pickups,
        "trade_build_prev_deaths": deaths,
        "combat_prev_deaths": deaths,
        "currency_prev_log_exalt": log_exalt,
    }


_META_CREDIT_SUCCESS_EVIDENCE = {
    "combat_rl": frozenset({"kill", "evade"}),
    "atlas_loop_rl": frozenset({"quest", "map_clear"}),
    "trade_craft_rl": frozenset({"settled", "crafted"}),
    "build_research_rl": frozenset({"upgrade"}),
}
_META_CREDIT_FAILURE_EVIDENCE = frozenset({"death", "timeout", "stuck", "loss", "regression"})


def _read_verified_terminal_events(perf_events):
    if perf_events is None or not bool(getattr(perf_events, "enabled", False)):
        return 0, []
    lock = getattr(perf_events, "_lock", None)
    if lock is not None:
        with lock:
            seq = int(getattr(perf_events, "_verified_terminal_seq", 0) or 0)
            queue = list(getattr(perf_events, "_verified_terminal_queue", ()) or ())
            return seq, queue
    seq = int(getattr(perf_events, "_verified_terminal_seq", 0) or 0)
    queue = list(getattr(perf_events, "_verified_terminal_queue", ()) or ())
    return seq, queue


def _record_meta_selection(perf_events, decision, credit_state: dict) -> dict:
    seq, _ = _read_verified_terminal_events(perf_events)
    active = bool(getattr(decision, "active", False))
    selected = getattr(decision, "selected_axis", None)
    if not active or type(selected) is not str or selected not in _META_CREDIT_SUCCESS_EVIDENCE:
        selected = None
    credit_state["selected_axis"] = selected
    credit_state["cursor_seq"] = seq
    credit_state["collector_id"] = id(perf_events) if perf_events is not None else None
    credit_state["session_id"] = getattr(perf_events, "session_id", None) if perf_events is not None else None
    credit_state.setdefault("credited_event_ids", set())
    return credit_state


def _credit_meta_rl_from_verified_events(meta_rl, perf_events, credit_state: dict):
    if meta_rl is None or perf_events is None or not isinstance(credit_state, dict):
        return None
    selected_axis = credit_state.get("selected_axis")
    if type(selected_axis) is not str or selected_axis not in _META_CREDIT_SUCCESS_EVIDENCE:
        return None
    if credit_state.get("collector_id") != id(perf_events):
        return None
    expected_session_id = credit_state.get("session_id")
    cursor_seq = credit_state.get("cursor_seq")
    if type(cursor_seq) is not int or cursor_seq < 0:
        return None
    credited_ids = credit_state.setdefault("credited_event_ids", set())
    _, queue = _read_verified_terminal_events(perf_events)
    if not queue:
        return None
    allowed_success = _META_CREDIT_SUCCESS_EVIDENCE[selected_axis]
    matched_row = None
    matched_death_row = None
    for item in queue:
        if not isinstance(item, tuple) or len(item) != 2:
            continue
        seq, row = item
        if type(seq) is not int or seq <= cursor_seq or not isinstance(row, dict):
            continue
        if row.get("version") != 1:
            continue
        if expected_session_id is not None and row.get("session_id") != expected_session_id:
            continue
        if row.get("axis") != selected_axis:
            continue
        tid = row.get("trial_id")
        ev_id = row.get("evidence_id")
        if type(tid) is not str or not tid.strip() or type(ev_id) is not str:
            continue
        ev_id_clean = ev_id.strip()
        if not ev_id_clean or ev_id_clean in credited_ids:
            continue
        outcome = row.get("outcome")
        evidence = row.get("evidence")
        if outcome == "success":
            if evidence not in allowed_success:
                continue
        elif outcome == "failure":
            if evidence not in _META_CREDIT_FAILURE_EVIDENCE:
                continue
        else:
            continue
        matched_row = row
        if outcome == "failure" and evidence == "death":
            matched_death_row = row
    chosen = matched_death_row if matched_death_row is not None else matched_row
    if chosen is None:
        return None
    ev_id_clean = chosen["evidence_id"].strip()
    if chosen["outcome"] == "success":
        progress_reward = 1.0
        deaths_delta = 0
    elif chosen["evidence"] == "death":
        progress_reward = 0.0
        deaths_delta = 1
    else:
        progress_reward = -0.5
        deaths_delta = 0
    credit_state["selected_axis"] = None
    credited_ids.add(ev_id_clean)
    return meta_rl.observe_outcome(
        progress_reward=progress_reward,
        deaths_delta=deaths_delta,
        credited_axis=selected_axis,
        event_id=ev_id_clean,
    )


def _dispatch_atlas_click(call, lost, x, y, *, button="left", duration=55, ctrl=False):
    """Move cursor smoothly to (x, y) via mouse_curve, then dispatch strict-contract aimed click (optional Ctrl)."""
    sx, sy = int(round(x)), int(round(y))
    btn = button if button in ("left", "right") else "left"
    _dispatch(call, lost, "mouse_curve", {"x": sx, "y": sy, "duration": int(duration)})
    params = {
        "button": btn,
        "x": sx,
        "y": sy,
        "aimed": True,
        "holdMs": 40,
    }
    if ctrl:
        params["ctrl"] = True
    return _dispatch(call, lost, "click", params)


def _binding_has_action(bindings, action_name):
    if not isinstance(bindings, dict):
        return False
    return action_name in bindings or action_name in bindings.values()


def _route_walk_prediction(prediction, move_keys) -> dict:
    base = dict(prediction) if isinstance(prediction, dict) else {}
    cur = base.get("cursor")
    valid_cur = (
        isinstance(cur, (list, tuple))
        and len(cur) == 2
        and all(type(v) in (int, float) and math.isfinite(float(v)) and 0.05 <= float(v) <= 0.95 for v in cur)
    )
    conf_raw = base.get("confidence")
    conf = float(conf_raw) if type(conf_raw) in (int, float) and math.isfinite(float(conf_raw)) else 0.0
    return {
        "keys": list(move_keys),
        "cursor": [float(cur[0]), float(cur[1])] if valid_cur else [0.50, 0.35],
        "confidence": max(0.90, conf),
    }

_lock = threading.Lock()
_current_diag = threading.local()
_MOUSE_KEYS = (1, 2, 4, 5, 6)
_MODIFIER_KEYS = (16, 17, 18, 91, 92, *range(160, 166))
_DIAG_FILENAME = "vision_session_status.json"
_HISTORY_DIRNAME = "vision_session_history"
_HISTORY_SCHEMA_VERSION = 1
_HISTORY_MAX_FILES = 50
_HISTORY_MAX_TOTAL_BYTES = 1024 * 1024
_HISTORY_MAX_RECORD_BYTES = 32 * 1024
_HISTORY_LEGACY_MAX_READ_BYTES = 256 * 1024
_HISTORY_VERSION_MAX_READ_BYTES = 8 * 1024
_HISTORY_MAX_ACTION_EVENTS = 64
_HISTORY_MAX_ACTION_TYPES = 16
_HISTORY_MAX_RECOVERY_EVENTS = 24
_HISTORY_MAX_DROP_REASONS = 16
_HISTORY_MAX_QUEUE_ITEMS = 128
_HISTORY_FLUSH_INTERVAL_SEC = 1.0
_HISTORY_INPUT_QUIET_SEC = 0.25
_HISTORY_MAX_DIRTY_SEC = 5.0
_HISTORY_IDLE_EXIT_SEC = 0.5
_SESSION_SEQ = itertools.count(1)
_SESSION_ID_RE = re.compile(r"^session_\d{8}T\d{6}Z_\d{6}_[0-9a-f]{6}$")
_OWNED_HISTORY_FILE_RE = re.compile(
    r"^(?:session_\d{8}T\d{6}Z_\d{6}_[0-9a-f]{6}|legacy_[0-9a-f]{16})\.json$"
)
_ISO_TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})$"
)
_VERSION_RE = re.compile(r"^\d+(?:\.\d+){1,3}(?:[-+][0-9A-Za-z._-]{1,16})?$")
_HEX_DIGEST_RE = re.compile(r"^[0-9a-f]{8,64}$")
_TOKEN_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_DISPATCH_ACTIONS = frozenset({"mouse_curve", "press_key", "walk_pulse", "click", "vision_hold", "vision_release"})
_CANONICAL_DIRECTIONS = frozenset({
    "",
    "up",
    "down",
    "left",
    "right",
    "up+left",
    "up+right",
    "down+left",
    "down+right",
})
_APPROVED_CHANNEL_KEYS = frozenset(
    ch for ch in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ" if ch not in "WASDXIC"
)
_VISION_HOLD_LEASE_MS = 350
_HEX_LOWER_CHARS = frozenset("0123456789abcdef")
_ALLOWED_MODES = frozenset({"practice", "regular", "preview"})
_ALLOWED_STATES = frozenset(
    {"starting", "running", "waiting", "recovering", "stopped", "failed", "interrupted"}
)
_ALLOWED_STAGES = frozenset(
    {"preflight", "bindings", "flags", "model", "focus", "worker", "overlay", "running"}
)
_ALLOWED_STAGE_STATUSES = frozenset(
    {"started", "ok", "waiting", "recovering", "failed", "cancelled"}
)
_ALLOWED_CANCEL_VALUES = frozenset({"", "escape", "manual_stop", "app_close", "unknown"})
_BLOCKED_SECRET_SUBSTRINGS = (
    "aiza",
    "bearer",
    "token",
    "data_image",
    "data:image",
    "base64",
    "password",
    "passwd",
    "secret",
    "cookie",
    "api_key",
    "apikey",
    "wasd_action_keys",
    "authorization",
    "sk-",
    "sk_",
    "ghp_",
    "github_pat",
)
_LEGACY_STATUS_MARKERS = (
    "mode",
    "state",
    "stage",
    "started_at",
    "ended_at",
    "updated_at",
    "inputs",
    "reason_code",
)
_FAILURE_CATEGORIES = ("focus", "bindings", "worker", "overlay", "guard")
_ALLOWED_FAILURE_CATEGORIES = frozenset(_FAILURE_CATEGORIES)
_END_META = {
    "no_game": ("focus", "POE2를 실행하고 캐릭터로 접속한 뒤 다시 시작하세요."),
    "game_unavailable": ("focus", "게임 창이 일시적으로 준비 중이어서 복귀를 기다립니다."),
    "window_replaced": ("focus", "게임 창이 변경되어 새 창으로 다시 연결합니다."),
    "focus_failed": ("focus", "게임 창 활성화를 기다립니다."),
    "focus_lost": ("focus", "게임 창 포커스가 해제되어 대기합니다."),
    "target_changed": ("focus", "게임이 종료되거나 창이 변경되어 중지했습니다."),
    "bindings": ("bindings", "게임의 WASD 이동 방식과 키 설정을 확인한 뒤 다시 시도하세요."),
    "menu_or_edit": ("guard", "메뉴, 채팅 또는 보호 키 입력이 감지되어 대기합니다."),
    "unsafe_screen": ("guard", "로딩, 메뉴 또는 보호 화면이 닫히기를 기다립니다."),
    "stop_flag": ("guard", "중지 플래그가 감지되어 중지했습니다."),
    "geometry": ("focus", "게임 창 크기를 다시 확인합니다."),
    "frame_timeout": ("guard", "게임 화면 수신이 지연되어 복구합니다."),
}
_KNOWN_CANCEL_REASONS = frozenset({"escape", "manual_stop", "app_close"})
_ACTION_KEY_RE = re.compile(r"^(?:move_(?:up|down|left|right)|mouse_(?:left|right|middle|x1|x2)|dodge|skill_(?:[1-9]|1[0-2]))$")
_MAX_PER_KEY_STATS = 8
_STICKY_STOP_CODES = frozenset({
    "cancelled",
    "manual_stop",
    "app_close",
    "escape",
    "emergency_stop",
    "nonempty_stop_flag",
    "stop_flag_changed",
    "external_running",
    "conflict_flag",
    "session_escape",
})
_FATAL_CODES = frozenset({
    "invalid_mode",
    "missing_model",
    "model_not_ready",
    "practice_not_ready",
    "model_already_ready",
    "model_changed",
    "model_corrupt",
    "model_init_failed",
    "bindings_missing",
    "bindings_wasd",
    "bindings_parse",
    "bindings_format",
    "bindings_conflict",
    "bindings_changed",
    "no_game",
    "target_changed",
})
_PER_ACTION_VETO_CODES = frozenset({
    "aim_mask_shape",
    "aim_out_of_bounds",
    "aim_forbidden_zone",
    "aim_waypoint_zone",
    "aim_ground_label",
    "aim_waypoint_dest",
    "unverified_attack_slot",
    "prediction_stale",
    "action_stale",
    "aim_changed",
    "cursor_mismatch",
    "right_exec_veto",
})
_RESTART_SESSION_CODES = frozenset({
    "game_unavailable",
    "window_replaced",
    "worker_start_failed",
    "worker_status_error",
    "worker_status_invalid",
    "worker_seq_invalid",
    "worker_stopped",
    "worker_stopped_flag",
    "worker_dead",
    "worker_dispatch",
    "worker_busy",
    "worker_native_fatal",
    "overlay_dead",
    "overlay_timeout",
    "overlay_unhealthy",
    "session_stopped",
})
_WAIT_CODES = frozenset({
    "game_unavailable",
    "window_replaced",
    "focus_lost",
    "focus_failed",
    "focus_timeout",
    "focus_waiting_unrelated",
    "mouse_held",
    "hands_off",
    "modifier_held",
    "user_input",
    "menu_or_edit",
    "unsafe_screen",
    "panel_veto",
    "game_hung",
    "frozen_screen",
    "liveness_recovering",
})
_ALLOWED_LIVENESS_STATES = frozenset({
    "healthy",
    "healthy_idle",
    "recovering",
    "frozen_screen",
    "game_hung",
    "no_frame",
})
_CLIENT_LOG_CANDIDATES = (
    r"C:\Kakaogames\Path of Exile2\logs\KakaoClient.txt",
    r"C:\Kakaogames\Path of Exile2\logs\LatestClient.txt",
    r"C:\Daum Games\Path of Exile 2\logs\KakaoClient.txt",
    r"C:\DaumGames\Path of Exile 2\logs\KakaoClient.txt",
    r"C:\Program Files (x86)\Grinding Gear Games\Path of Exile 2\logs\Client.txt",
    r"C:\Program Files (x86)\Steam\steamapps\common\Path of Exile 2\logs\Client.txt",
)
_MAX_DIAG_KEYS = 12
_MAX_GATE_REASONS = 16
_STATUS_MAX_RECENT_ACTIONS = 8
_STATIC_FRAME_DIFF_THRESHOLD = 2.0
_LEFT_PROGRESS_PIXEL_DIFF = 12
_LEFT_PROGRESS_MEAN_DIFF = 4.0
_LEFT_PROGRESS_CHANGED_RATIO = 0.12
_LEFT_PROGRESS_SUSTAINED_FRAMES = 2
_LEFT_PROGRESS_ACTION_COUNT = 2
_STATUS_REPEAT_INTERVAL_SEC = 1.0
_STATUS_IDLE_CHANGE_INTERVAL_SEC = 0.6
_ZONE_LOG_INITIAL_TAIL_BYTES = 524_288
_ZONE_LOG_EXPANDED_TAIL_BYTES = 4_194_304
_ZONE_LOG_MAX_READ_BYTES = 131_072
_ZONE_LOG_MAX_CARRY_BYTES = 8192
_ZONE_LOG_HEAD_BYTES = 256
_ZONE_LOG_POLL_INTERVAL_SEC = 0.5
_ZONE_LOG_REDISCOVER_INTERVAL_SEC = 5.0
_ZONE_CREATE_TIME_TOLERANCE_SEC = 5.0
_ZONE_MAX_FUTURE_SKEW_SEC = 300.0
_NO_CLICK_RELEASE_FRAMES = 2
_MAX_STATIC_LEFT_CLICKS = 1
_MAX_STATIC_RIGHT_CLICKS = 4
_SHORT_NO_FRAME_MAX_STREAK = 3
_SHORT_NO_FRAME_MAX_SEC = 1.2
_SHORT_NO_FRAME_RETRY_DELAY = 0.03
_MOVE_KEYS = frozenset({"move_up", "move_down", "move_left", "move_right"})
_POE2_TOWN_ZONES = (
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
_ZONE_NON_AREA_RE = re.compile(
    r"^(?:\([^)]*\)|null|none|unknown|\d+장|act\s*\d+|엔드게임|endgame|아틀라스|atlas|world|loading|login|title|credits|select|character(?:\s*select(?:ion)?)?|캐릭터\s*선택|로그인|로딩)$",
    re.IGNORECASE,
)
_ZONE_HUB_CODE_RE = re.compile(
    r"(?:^|_)(?:town|encampment|caravan|refuge|kingsmarch|hub)(?:$|_|\d)|town$",
    re.IGNORECASE,
)
_ZONE_LOG_HEADER_RE = re.compile(
    r"^(?P<ts>\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2})\s+"
    r"(?:\S+\s+){0,3}"
    r"\[(?P<level>CRIT|ERROR|WARN|INFO|DEBUG)\s+(?:KakaoClient|Client)\s+(?P<pid>\d+)\]\s+"
    r"(?P<body>[^\r\n]{1,512})$"
)
_ZONE_AREA_GEN_RE = re.compile(
    r'^Generating\s+level\s+\d+\s+area\s+"([^"\r\n]{1,96})"\s+with\s+seed\s+(\d{1,20})\b',
    re.IGNORECASE,
)
_ZONE_SCENE_RE = re.compile(r"^\[SCENE\]\s+Set Source\s+\[([^\]\r\n]{1,96})\]\s*$", re.IGNORECASE)
_ZONE_LOADING_RE = re.compile(r"^\[LOADING SCREEN\]\s+\(([^)\r\n]{1,96})\)\s+Duration\s*=", re.IGNORECASE)
_ZONE_ENTER_KO_RE = re.compile(
    r"^:\s*([^:@#%$<>\r\n]{1,96}?)(?:에|으로)\s*(?:진입했습니다|들어왔습니다|입장했습니다)\.?\s*$"
)
_ZONE_ENTER_EN_RE = re.compile(
    r"^:\s*You have entered\s+([^:@#%$<>\r\n]{1,96}?)\.?\s*$",
    re.IGNORECASE,
)
_ZONE_DEATH_KO_RE = re.compile(r"^:\s*.+?\s*님이\s*사망했습니다\.?\s*$")
_ZONE_DEATH_EN_RE = re.compile(r"^:\s*.+?\s+has\s+been\s+slain\.?\s*$", re.IGNORECASE)


def _is_verified_player_death(body):
    if not isinstance(body, str):
        return False
    text = body.strip()
    return bool(_ZONE_DEATH_KO_RE.match(text) or _ZONE_DEATH_EN_RE.match(text))


_REVIVE_ALLOWED_DETAILS = frozenset({"사망 화면", "생명력 확인 실패", "HUD 미감지", ""})


def _allow_auto_revive_click(
    *,
    practice: bool,
    detail: str,
    zone_kind: str = "",
    hp_ratio: Optional[float] = None,
) -> bool:
    """Allow automatic revive click only on genuine death screens in combat/field zones (never in hub or while alive)."""
    _ = practice
    if zone_kind in ("hideout", "town"):
        return False
    if hp_ratio is not None and float(hp_ratio) > 0.05:
        return False
    return str(detail or "") in _REVIVE_ALLOWED_DETAILS


def _action_stale_limit_sec(*, mouse_curve_dispatched: bool) -> float:
    """Allow follow-up attack dispatch after an in-step mouse_curve without false action_stale drops."""
    return 0.85 if mouse_curve_dispatched else 0.40


def _should_reset_capture_source(
    code: str,
    consecutive_recoveries: int,
    *,
    needs_restart: bool,
) -> bool:
    """Only reset WGC capture source on genuine capture/geometry failures; never tear down healthy stream on unsafe_screen."""
    if needs_restart:
        return True
    if code == "unsafe_screen":
        return False
    if code == "capture_no_frame":
        return int(consecutive_recoveries) >= 3
    return code in (
        "capture_native_fatal",
        "capture_failed",
        "capture_hwnd_mismatch",
        "capture_crop_fallback",
        "capture_invalid_stamp",
        "frame_timeout",
    )


_COMBAT_ATTACK_KEYS = frozenset({"mouse_right"} | {f"skill_{i}" for i in range(1, 9)})


def _select_primary_combat_attack_key(bindings) -> Optional[str]:
    if not isinstance(bindings, dict):
        return None
    names = set(bindings.values())
    if "mouse_right" in names:
        return "mouse_right"
    for idx in range(1, 9):
        k = f"skill_{idx}"
        if k in names:
            return k
    return None


def _clamp_safe_combat_aim(u: float, v: float, frame, bot) -> tuple[float, float]:
    """Clamp monster aim into safe playable area and step inward if overlapping forbidden zone."""
    cu = max(0.12, min(0.88, float(u)))
    cv = max(0.14, min(0.76, float(v)))
    if not hasattr(frame, "shape") or len(frame.shape) < 2:
        return round(cu, 4), round(cv, 4)
    h, w = int(frame.shape[0]), int(frame.shape[1])
    build_zones = getattr(bot, "build_interaction_zones_bgr", None)
    if not callable(build_zones):
        return round(cu, 4), round(cv, 4)
    try:
        zones = build_zones(frame)
        fmask = getattr(zones, "forbidden", None)
        if fmask is None or getattr(fmask, "shape", None) != (h, w):
            return round(cu, 4), round(cv, 4)
        for alpha in (1.0, 0.75, 0.50, 0.25):
            tu = 0.50 + (cu - 0.50) * alpha
            tv = 0.45 + (cv - 0.45) * alpha
            px = max(13, min(w - 14, int(round(tu * w))))
            py = max(13, min(h - 14, int(round(tv * h))))
            patch = fmask[py - 12 : py + 13, px - 12 : px + 13]
            if patch.shape == (25, 25) and not patch.any():
                return round(px / float(w), 4), round(py / float(h), 4)
    except Exception:
        pass
    return round(cu, 4), round(cv, 4)


def _kite_move_keys_from_aim(u: float, v: float, bindings) -> list[str]:
    """Choose move key(s) stepping away from monster position (u, v) relative to center (0.5, 0.45)."""
    if not isinstance(bindings, dict):
        return []
    bound = set(bindings.values())
    moves: list[str] = []
    dx = float(u) - 0.50
    dy = float(v) - 0.45
    if abs(dx) >= 0.04:
        k = "move_left" if dx > 0 else "move_right"
        if k in bound:
            moves.append(k)
    if abs(dy) >= 0.04:
        k = "move_up" if dy > 0 else "move_down"
        if k in bound:
            moves.append(k)
    return moves


def _reposition_move_keys_from_aim(u: float, v: float, bindings) -> list[str]:
    """Choose perpendicular strafe key(s) to clear line of sight toward monster (u, v)."""
    if not isinstance(bindings, dict):
        return []
    bound = set(bindings.values())
    dx = float(u) - 0.50
    dy = float(v) - 0.45
    cand = ("move_up", "move_down") if abs(dx) >= abs(dy) else ("move_left", "move_right")
    for k in cand:
        if k in bound:
            return [k]
    return []


def _inject_field_combat_priority(
    prediction,
    *,
    zone_kind: str,
    frame,
    bot,
    bindings,
    prev_hp_ratio: Optional[float],
    last_hit_mono: float,
    last_flask_mono: float,
    last_dodge_mono: float,
    now_mono: float,
    combat_rl=None,
    last_attack_mono: float = -999.0,
    deaths_delta: int = 0,
):
    """Ensure combat (PPO combat RL attack/kite/dodge/flask) takes priority over route walking in fields, never in hub/UI."""
    if zone_kind not in ("field", "combat") or not isinstance(prediction, dict):
        if combat_rl is not None:
            combat_rl.clear_pending()
        return prediction, prev_hp_ratio, last_hit_mono, last_dodge_mono, False, ""
    if not hasattr(frame, "shape") or len(frame.shape) < 2 or frame.shape[0] < 120 or frame.shape[1] < 160:
        return prediction, prev_hp_ratio, last_hit_mono, last_dodge_mono, False, ""

    hp_ratio = prev_hp_ratio
    mp_ratio = 1.0
    hp_drop = 0.0
    want_life_flask = False
    hit_mono = last_hit_mono
    dodge_mono = last_dodge_mono

    est_hp_fn = getattr(bot, "estimate_hp_mp_ratio_bgr", None)
    if callable(est_hp_fn):
        try:
            cur_hp, cur_mp = est_hp_fn(frame)
            cur_hp = float(cur_hp)
            cur_mp = float(cur_mp)
            if 0.0 <= cur_mp <= 1.0:
                mp_ratio = cur_mp
            if 0.0 <= cur_hp <= 1.0:
                if prev_hp_ratio is not None:
                    hp_drop = max(0.0, float(prev_hp_ratio) - cur_hp)
                if hp_drop >= 0.08:
                    hit_mono = now_mono
                if 0.05 <= cur_hp <= 0.62 and (now_mono - last_flask_mono) >= 1.8:
                    want_life_flask = True
                elif hp_drop >= 0.12 and cur_hp >= 0.05 and (now_mono - last_flask_mono) >= 1.8:
                    want_life_flask = True
                hp_ratio = cur_hp
        except Exception:
            pass

    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    mobs = []
    detect_mobs_fn = getattr(bot, "detect_monsters_bgr", None)
    if callable(detect_mobs_fn):
        try:
            raw_mobs = detect_mobs_fn(frame)
            if isinstance(raw_mobs, (list, tuple)):
                mobs = list(raw_mobs)
        except Exception:
            mobs = []

    enemy_count = len(mobs)
    enemy_dist_norm = 1.0
    target_uv = None
    if mobs:
        cx, cy = float(mobs[0][0]), float(mobs[0][1])
        dist_px = float(mobs[0][2]) if len(mobs[0]) >= 3 else math.hypot(cx - fw * 0.5, cy - fh * 0.5)
        enemy_dist_norm = max(0.0, min(1.0, dist_px / max(1.0, math.hypot(fw * 0.5, fh * 0.5))))
        target_uv = _clamp_safe_combat_aim(cx / float(fw), cy / float(fh), frame, bot)

    # Observe outcome of previous combat RL decision (including death penalty)
    state_feat = None
    if combat_rl is not None and _CombatStateFeatures is not None:
        state_feat = _CombatStateFeatures(
            enemy_count=enemy_count,
            enemy_dist_norm=enemy_dist_norm,
            hp_ratio=float(hp_ratio if hp_ratio is not None else 1.0),
            hp_drop=hp_drop,
            mp_ratio=mp_ratio,
            since_attack_sec=max(0.0, now_mono - float(last_attack_mono)) if last_attack_mono > 0 else 5.0,
        )
        try:
            combat_rl.observe_outcome(state_feat, deaths_delta=int(deaths_delta))
        except Exception:
            pass

    keys = list(prediction.get("keys") or []) if isinstance(prediction.get("keys"), list) else []
    has_attack = any(k in _COMBAT_ATTACK_KEYS for k in keys)
    if has_attack:
        return prediction, hp_ratio, hit_mono, dodge_mono, want_life_flask, ""

    attack_key = _select_primary_combat_attack_key(bindings)
    if attack_key is None:
        return prediction, hp_ratio, hit_mono, dodge_mono, want_life_flask, ""

    gate_reason = ""
    if target_uv is not None:
        gate_reason = "combat_monster_attack"
    elif (now_mono - hit_mono) <= 1.5:
        target_uv = _clamp_safe_combat_aim(0.50, 0.42, frame, bot)
        gate_reason = "combat_hit_counterattack"

    if target_uv is None:
        return prediction, hp_ratio, hit_mono, dodge_mono, want_life_flask, ""

    can_dodge = (
        isinstance(bindings, dict)
        and "dodge" in bindings.values()
        and (now_mono - last_dodge_mono) >= 1.2
    )
    can_flask = (now_mono - last_flask_mono) >= 1.8

    rl_action = None
    if combat_rl is not None and state_feat is not None:
        try:
            post_dodge_counter = bool(last_dodge_mono > 0 and 0.25 <= (now_mono - last_dodge_mono) <= 0.95)
            dec = combat_rl.decide(
                state_feat,
                zone_kind=zone_kind,
                panel_open=False,
                esc_pressed=False,
                foreground_ok=True,
                can_dodge=can_dodge,
                can_flask=can_flask,
                post_dodge_counter=post_dodge_counter,
            )
            if dec.active and dec.action:
                rl_action = dec.action
        except Exception:
            rl_action = None

    new_keys = [k for k in keys if k in _MOVE_KEYS]
    if rl_action == "kite_attack":
        kite_moves = _kite_move_keys_from_aim(target_uv[0], target_uv[1], bindings)
        new_keys = (kite_moves if kite_moves else new_keys) + [attack_key]
        gate_reason = "combat_rl_kite_attack"
    elif rl_action == "dodge_evade" and can_dodge:
        kite_moves = _kite_move_keys_from_aim(target_uv[0], target_uv[1], bindings)
        new_keys = (kite_moves if kite_moves else new_keys) + ["dodge"]
        dodge_mono = now_mono
        gate_reason = "combat_rl_dodge_evade"
    elif rl_action == "flask_and_attack":
        want_life_flask = True
        new_keys.append(attack_key)
        gate_reason = "combat_rl_flask_attack"
    elif rl_action == "reposition":
        rep_moves = _reposition_move_keys_from_aim(target_uv[0], target_uv[1], bindings)
        new_keys = (rep_moves if rep_moves else new_keys) + [attack_key]
        gate_reason = "combat_rl_reposition"
    else:
        new_keys.append(attack_key)
        if rl_action == "attack_burst":
            gate_reason = "combat_rl_attack_burst"

    if (
        "dodge" not in new_keys
        and hp_ratio is not None
        and 0.05 <= hp_ratio <= 0.45
        and can_dodge
    ):
        new_keys.append("dodge")
        dodge_mono = now_mono

    orig_conf = prediction.get("confidence")
    conf = max(float(orig_conf), 0.90) if isinstance(orig_conf, (int, float)) and math.isfinite(orig_conf) else 0.90
    injected = dict(prediction)
    injected["keys"] = new_keys
    injected["cursor"] = [target_uv[0], target_uv[1]]
    injected["confidence"] = conf
    return injected, hp_ratio, hit_mono, dodge_mono, want_life_flask, gate_reason


def _frame_visual_sig(frame):
    if not hasattr(frame, "shape") or frame.shape != (576, 960, 3):
        return None
    try:
        right = frame[40:440:16, 440:920:16].reshape(-1, 3).copy()
        top_left = frame[40:240:16, 80:440:16].reshape(-1, 3).copy()
        return (right, top_left)
    except Exception:
        return None


def _frame_sig_metrics(sig_a, sig_b):
    if sig_a is None or sig_b is None:
        return None, None
    try:
        import numpy as np
        d0 = np.abs(sig_a[0].astype(np.int16) - sig_b[0].astype(np.int16))
        d1 = np.abs(sig_a[1].astype(np.int16) - sig_b[1].astype(np.int16))
        count = int(d0.size + d1.size)
        if not count:
            return 0.0, 0.0
        mean_diff = float(d0.sum() + d1.sum()) / count
        p0 = d0.max(axis=-1)
        p1 = d1.max(axis=-1)
        total_px = int(p0.size + p1.size)
        changed_px = int((p0 >= _LEFT_PROGRESS_PIXEL_DIFF).sum() + (p1 >= _LEFT_PROGRESS_PIXEL_DIFF).sum())
        changed_ratio = float(changed_px) / total_px if total_px else 0.0
        return mean_diff, changed_ratio
    except Exception:
        return None, None


def _frame_sig_diff(sig_a, sig_b):
    mean_diff, _ = _frame_sig_metrics(sig_a, sig_b)
    return mean_diff


def _classify_zone(raw_zone):
    if not isinstance(raw_zone, str):
        return "unknown", ""
    cleaned = " ".join(raw_zone.strip().strip("\"'").rstrip(".").split())
    if not cleaned or len(cleaned) > 96:
        return "unknown", ""
    if any(ch in cleaned for ch in ("\r", "\n", "\t", "\\", "/")):
        return "unknown", ""
    low = cleaned.lower()
    if _ZONE_NON_AREA_RE.fullmatch(low):
        return "unknown", ""
    if "hideout" in low or "은신처" in low:
        return "hideout", low
    if any(town in low for town in _POE2_TOWN_ZONES) or _ZONE_HUB_CODE_RE.search(low):
        return "town", low
    return "combat", low


def _hub_wait_text(mode_label, zone_kind):
    if zone_kind == "hideout":
        return f"{mode_label} · 은신처: 목적지 없음, 이동 대기"
    if zone_kind == "town":
        return f"{mode_label} · 마을: 목적지 없음, 이동 대기"
    return ""


def _summarize_direction_ko(keys):
    key_set = set(keys)
    up = "move_up" in key_set
    down = "move_down" in key_set
    left = "move_left" in key_set
    right = "move_right" in key_set
    if up and left:
        return "왼쪽 위"
    if up and right:
        return "오른쪽 위"
    if down and left:
        return "왼쪽 아래"
    if down and right:
        return "오른쪽 아래"
    if up:
        return "위쪽"
    if down:
        return "아래쪽"
    if left:
        return "왼쪽"
    if right:
        return "오른쪽"
    return ""


def _summarize_action_ko(keys):
    if not isinstance(keys, (list, tuple)) or not keys:
        return "화면 감시 중: 행동 대기"
    key_set = {k for k in keys if isinstance(k, str)}
    has_move = any(k in _MOVE_KEYS for k in key_set)
    has_dodge = "dodge" in key_set
    has_right = "mouse_right" in key_set
    has_left = "mouse_left" in key_set
    has_skill = any(k.startswith("skill_") for k in key_set)
    if has_dodge:
        return "회피 이동" if has_move else "회피 구르기"
    if has_right:
        return "이동 공격" if has_move else "원거리 공격"
    if has_skill:
        return "이동 스킬 사용" if has_move else "스킬 사용"
    if has_move:
        direction = _summarize_direction_ko(key_set)
        return f"{direction} 이동" if direction else "이동 중"
    if has_left:
        return "지점 이동 클릭"
    return "화면 감시 중: 행동 대기"


class _StatusEmitter:
    def __init__(self, callback):
        self._callback = callback
        self._last_msg = ""
        self._last_kind = ""
        self._last_mono = None

    def emit(self, msg, *, kind="idle", force=False):
        if not isinstance(msg, str) or not msg:
            return False
        now = time.monotonic()
        if not force:
            if msg == self._last_msg:
                if self._last_mono is not None and (now - self._last_mono) < _STATUS_REPEAT_INTERVAL_SEC:
                    return False
            elif kind == "idle" and self._last_kind in ("idle", "hub_idle"):
                if self._last_mono is not None and (now - self._last_mono) < _STATUS_IDLE_CHANGE_INTERVAL_SEC:
                    return False
        self._callback(msg)
        self._last_msg = msg
        self._last_kind = kind
        self._last_mono = now
        return True


def _parse_zone_log_epoch(ts_text):
    try:
        return datetime.strptime(ts_text, "%Y/%m/%d %H:%M:%S").timestamp()
    except (ValueError, OSError, OverflowError):
        return None


def _extract_verified_area_transition(body):
    if not body or body[0] in ("#", "$", "@", "%", "&", "<"):
        return None
    val = None
    for rx in (_ZONE_AREA_GEN_RE, _ZONE_SCENE_RE, _ZONE_LOADING_RE):
        m = rx.match(body)
        if m is not None:
            val = m.group(1)
            break
    if val is None and body.startswith(":"):
        if "님이 " in body or "has joined the area" in body.lower():
            return None
        for rx in (_ZONE_ENTER_KO_RE, _ZONE_ENTER_EN_RE):
            m = rx.match(body)
            if m is not None:
                val = m.group(1)
                break
    if val is None:
        return None
    norm = " ".join(val.strip().strip("\"'").rstrip(".").split()).lower()
    if not norm or _ZONE_NON_AREA_RE.fullmatch(norm):
        return None
    return val


class _ZoneTracker:
    def __init__(self, *, root=None, controller=None, log_path=None):
        self._root = Path(root) if root is not None else None
        self._controller = controller
        self._explicit_log_path = Path(log_path) if log_path is not None else None
        self._resolved_log_path = self._explicit_log_path
        self._last_resolve_mono = None
        self._last_poll_mono = None
        self._target_pid = None
        self._process_create_time = None
        self._initialized = False
        self._offset = 0
        self._carry = b""
        self._file_id = None
        self._head_digest = b""
        self._log_zone_kind = "unknown"
        self._log_zone_key = ""
        self._log_zone_name = ""
        self._instance_key = ""
        self.instance_started_at = None
        self.last_atlas = None
        self._last_kind = "unknown"
        self._last_key = ""
        self._last_zone_name = ""
        self._death_count = 0
        self._currency_exalt_gained = 0.0

    @property
    def death_count(self):
        return self._death_count

    @property
    def currency_exalt_gained(self):
        return self._currency_exalt_gained

    @property
    def zone_kind(self):
        return self._last_kind

    @property
    def zone_name(self):
        return self._last_zone_name

    @property
    def log_zone_kind(self):
        return self._log_zone_kind

    @property
    def log_zone_name(self):
        return self._log_zone_name

    @property
    def instance_key(self):
        return self._instance_key

    @property
    def is_atlas_map(self):
        area = self._instance_key.partition(":")[0]
        return self._log_zone_kind == "combat" and area.startswith("Map") and area != "MapDevice"

    @property
    def resolved_log_path(self):
        return self._resolved_log_path

    def bind_target(self, pid, process_create_time=None):
        if pid == self._target_pid and process_create_time == self._process_create_time:
            return
        self._target_pid = pid
        self._process_create_time = process_create_time
        self._initialized = False
        self._offset = 0
        self._carry = b""
        self._file_id = None
        self._head_digest = b""
        self._last_poll_mono = None
        self._log_zone_kind = "unknown"
        self._log_zone_key = ""
        self._log_zone_name = ""
        self._instance_key = ""
        self.instance_started_at = None
        self.last_atlas = None

    def _read_controller_zone(self):
        ctrl = self._controller
        if ctrl is None:
            return "unknown", "", ""
        raw = None
        for attr in ("get_current_zone", "current_zone", "current_zone_name"):
            val = getattr(ctrl, attr, None)
            if callable(val):
                try:
                    raw = val()
                except Exception:
                    raw = None
            elif isinstance(val, str):
                raw = val
            if isinstance(raw, str) and raw.strip():
                kind, norm_key = _classify_zone(raw)
                return kind, norm_key, raw.strip()
        return "unknown", "", ""

    def _read_fresh_user_state_zone(self):
        candidates = []
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            candidates.append(Path(appdata) / "Poe2Guide" / "user_state.json")
        ctrl_root = getattr(self._controller, "ROOT", None) if self._controller is not None else None
        if ctrl_root is not None:
            candidates.append(Path(ctrl_root).parent / "user_state.json")
        if self._root is not None:
            candidates.append(self._root.parent / "user_state.json")
        seen = set()
        for path in candidates:
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                continue
            if st.st_size <= 0 or st.st_size > 262_144:
                continue
            if (
                self._process_create_time is not None
                and st.st_mtime < (self._process_create_time - _ZONE_CREATE_TIME_TOLERANCE_SEC)
            ):
                continue
            data = _read_bounded_json_dict(path, 262_144)
            if not isinstance(data, dict):
                continue
            state_pid = data.get("current_zone_pid")
            if state_pid is not None and self._target_pid is not None and state_pid != self._target_pid:
                continue
            raw = data.get("current_zone") or data.get("currentZone")
            if isinstance(raw, str) and raw.strip():
                kind, norm_key = _classify_zone(raw)
                return kind, norm_key, raw.strip()
        return "unknown", "", ""

    def _resolve_log_path(self, mono_now):
        if self._explicit_log_path is not None:
            return self._explicit_log_path
        if (
            self._last_resolve_mono is not None
            and (mono_now - self._last_resolve_mono) < _ZONE_LOG_REDISCOVER_INTERVAL_SEC
        ):
            return self._resolved_log_path
        self._last_resolve_mono = mono_now
        self._resolved_log_path = _resolve_client_log_path(root=self._root, controller=self._controller)
        return self._resolved_log_path

    def _consume_log_chunk(self, chunk, *, track_deaths=True):
        if not chunk:
            return
        combined = self._carry + chunk
        parts = combined.split(b"\n")
        trailing = parts.pop()
        if len(trailing) > _ZONE_LOG_MAX_CARRY_BYTES:
            trailing = trailing[-_ZONE_LOG_MAX_CARRY_BYTES:]
        self._carry = trailing
        wall_now = float(time.time())
        for raw_line in parts:
            if not raw_line or b"]" not in raw_line:
                continue
            text = raw_line.decode("utf-8", errors="ignore").strip()
            match = _ZONE_LOG_HEADER_RE.match(text)
            if match is None:
                continue
            line_pid = int(match.group("pid"))
            if self._target_pid is not None and line_pid != self._target_pid:
                continue
            event_epoch = _parse_zone_log_epoch(match.group("ts"))
            if event_epoch is None:
                continue
            if (
                self._process_create_time is not None
                and event_epoch < (self._process_create_time - _ZONE_CREATE_TIME_TOLERANCE_SEC)
            ):
                continue
            if event_epoch > (wall_now + _ZONE_MAX_FUTURE_SKEW_SEC):
                continue
            body = match.group("body")
            if track_deaths and _is_verified_player_death(body):
                self._death_count += 1
                continue
            if track_deaths and _parse_currency_log_line is not None:
                _cgain = _parse_currency_log_line(body)
                if _cgain > 0.0:
                    self._currency_exalt_gained = round(self._currency_exalt_gained + _cgain, 4)
            extracted = _extract_verified_area_transition(body)
            if extracted is None:
                continue
            kind, norm_key = _classify_zone(extracted)
            generated = _ZONE_AREA_GEN_RE.match(body)
            if generated:
                self._instance_key = f"{generated[1]}:{generated[2]}"
                self.instance_started_at = event_epoch
            elif self._instance_key:
                source = self._instance_key.partition(":")[0].lower()
                if norm_key == self._log_zone_key:
                    kind = self._log_zone_kind
                elif self._log_zone_key == source and kind in ("combat", self._log_zone_kind):
                    kind = self._log_zone_kind
                else:
                    self._instance_key = ""
            self._log_zone_kind = kind
            self._log_zone_key = norm_key
            self._log_zone_name = extracted.strip()
            if self.is_atlas_map and not generated and self._log_zone_name != self._instance_key.partition(":")[0]:
                self.last_atlas = self._instance_key,self._log_zone_name

    def _poll_log(self, mono_now):
        if self._target_pid is None or self._target_pid <= 0:
            return
        path = self._resolve_log_path(mono_now)
        if path is None:
            return
        try:
            st = os.lstat(path)
        except OSError:
            return
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return
        file_id = (int(st.st_dev), int(st.st_ino))
        file_size = int(st.st_size)
        try:
            with path.open("rb") as fh:
                fh.seek(0)
                head_digest = hashlib.blake2b(fh.read(_ZONE_LOG_HEAD_BYTES), digest_size=16).digest()
                if not self._initialized:
                    self._initialized = True
                    self._file_id = file_id
                    self._head_digest = head_digest
                    self._carry = b""
                    start = max(0, file_size - _ZONE_LOG_INITIAL_TAIL_BYTES)
                    fh.seek(start)
                    chunk = fh.read(_ZONE_LOG_INITIAL_TAIL_BYTES)
                    self._offset = start + len(chunk)
                    if start > 0:
                        nl = chunk.find(b"\n")
                        chunk = chunk[nl + 1 :] if nl != -1 else b""
                    self._consume_log_chunk(chunk, track_deaths=False)
                    if not self._instance_key and file_size > _ZONE_LOG_INITIAL_TAIL_BYTES:
                        self._carry = b""
                        exp_start = max(0, file_size - _ZONE_LOG_EXPANDED_TAIL_BYTES)
                        fh.seek(exp_start)
                        exp_chunk = fh.read(_ZONE_LOG_EXPANDED_TAIL_BYTES)
                        self._offset = exp_start + len(exp_chunk)
                        if exp_start > 0:
                            nl = exp_chunk.find(b"\n")
                            exp_chunk = exp_chunk[nl + 1 :] if nl != -1 else b""
                        self._consume_log_chunk(exp_chunk, track_deaths=False)
                else:
                    rolled = (
                        file_id != self._file_id
                        or file_size < self._offset
                        or (
                            file_size >= _ZONE_LOG_HEAD_BYTES
                            and self._head_digest
                            and head_digest != self._head_digest
                        )
                    )
                    if rolled:
                        self._instance_key = ""
                        self._file_id = file_id
                        self._head_digest = head_digest
                        self._carry = b""
                        start = max(0, file_size - _ZONE_LOG_INITIAL_TAIL_BYTES)
                        fh.seek(start)
                        chunk = fh.read(_ZONE_LOG_INITIAL_TAIL_BYTES)
                        self._offset = start + len(chunk)
                        if start > 0:
                            nl = chunk.find(b"\n")
                            chunk = chunk[nl + 1 :] if nl != -1 else b""
                        self._consume_log_chunk(chunk, track_deaths=False)
                    elif file_size > self._offset:
                        pending = file_size - self._offset
                        if pending > _ZONE_LOG_MAX_READ_BYTES:
                            start = file_size - _ZONE_LOG_MAX_READ_BYTES
                            self._carry = b""
                            fh.seek(start)
                            chunk = fh.read(_ZONE_LOG_MAX_READ_BYTES)
                            self._offset = start + len(chunk)
                            nl = chunk.find(b"\n")
                            chunk = chunk[nl + 1 :] if nl != -1 else b""
                        else:
                            fh.seek(self._offset)
                            chunk = fh.read(pending)
                            self._offset += len(chunk)
                        self._consume_log_chunk(chunk)
                    self._head_digest = head_digest
        except OSError:
            return

    def poll(self, *, force=False):
        mono_now = time.monotonic()
        if (
            not force
            and self._last_poll_mono is not None
            and (mono_now - self._last_poll_mono) < _ZONE_LOG_POLL_INTERVAL_SEC
        ):
            return self._last_kind, False
        self._last_poll_mono = mono_now
        self._poll_log(mono_now)
        if self._instance_key:
            kind, key, zname = self._log_zone_kind, self._log_zone_key, self._log_zone_name
        else:
            kind, key, zname = self._read_controller_zone()
        if kind == "unknown":
            kind, key, zname = self._log_zone_kind, self._log_zone_key, self._log_zone_name
        if kind == "unknown":
            kind, key, zname = self._read_fresh_user_state_zone()
        changed = False
        if kind != "unknown" and (kind != self._last_kind or (key and key != self._last_key)):
            changed = bool(self._last_key or self._last_kind != "unknown")
        self._last_kind = kind
        self._last_key = key
        if zname:
            self._last_zone_name = zname
        elif kind == "unknown":
            self._last_zone_name = ""
        return kind, changed


_HUB_EXPLORE_DIRECTIONS = (
    ("move_down",),
    ("move_down", "move_right"),
    ("move_right",),
    ("move_down", "move_left"),
    ("move_left",),
    ("move_up", "move_left"),
    ("move_up",),
    ("move_up", "move_right"),
)


def _hub_explore_walk_prediction(step_idx: int) -> dict:
    combo = _HUB_EXPLORE_DIRECTIONS[int(step_idx) % len(_HUB_EXPLORE_DIRECTIONS)]
    return {"keys": list(combo), "cursor": [0.50, 0.35], "confidence": 0.90}


def _count_move_oscillations(recent_moves) -> int:
    flips = 0
    prev = None
    for cur in recent_moves:
        if prev is not None and cur and prev:
            if (
                ("move_left" in prev and "move_right" in cur)
                or ("move_right" in prev and "move_left" in cur)
                or ("move_up" in prev and "move_down" in cur)
                or ("move_down" in prev and "move_up" in cur)
            ):
                flips += 1
        prev = cur
    return flips


DEFAULT_PURE_VISION_AI = True


def _should_hub_explore_walk(
    *,
    zone_kind: str,
    has_active_town_goal: bool,
    hub_empty_streak: int,
    static_streak: int,
    hub_explore_active: bool = False,
    scan_frames: int = 0,
    oscillations: int = 0,
    pure_vision_ai: bool = DEFAULT_PURE_VISION_AI,
) -> bool:
    if pure_vision_ai:
        return False
    if not (zone_kind in ("hideout", "town") and has_active_town_goal):
        return False
    if hub_explore_active:
        return True
    return bool(
        hub_empty_streak >= 6
        or static_streak >= 10
        or oscillations >= 4
        or scan_frames >= 10
    )


def _allow_local_combat_override(*, pure_vision_ai: bool = DEFAULT_PURE_VISION_AI) -> bool:
    """In pure vision AI mode, neural model (candidate.pt + PracticePPO) decides combat directly without OpenCV monster override."""
    return not bool(pure_vision_ai)


def _should_field_explore_walk(
    *,
    zone_kind: str,
    field_empty_streak: int,
    static_streak: int = 0,
    pure_vision_ai: bool = False,
) -> bool:
    if pure_vision_ai:
        return False
    return bool(zone_kind not in ("hideout", "town") and (field_empty_streak >= 10 or static_streak >= 14))


def _advance_hub_explore_dir(
    idx: int,
    rot_at: float,
    now_mono: float,
    *,
    interval: float = 2.8,
    static_streak: int = 0,
    min_wall_turn_sec: float = 0.7,
) -> tuple[int, float]:
    if rot_at <= 0.0:
        return idx % len(_HUB_EXPLORE_DIRECTIONS), now_mono
    elapsed = now_mono - rot_at
    if elapsed >= interval or (elapsed >= min_wall_turn_sec and static_streak >= 5):
        return (idx + 1) % len(_HUB_EXPLORE_DIRECTIONS), now_mono
    return idx % len(_HUB_EXPLORE_DIRECTIONS), rot_at


def _build_zone_tracker(*, root=None, controller=None, log_path=None):
    return _ZoneTracker(root=root, controller=controller, log_path=log_path)


_TOWN_PASSTHROUGH_IDLE_REASONS = frozenset({
    "zone_log_missing",
    "zone_log_stale",
    "zone_log_unreadable",
    "zone_log_future",
    "not_in_town",
    "invalid_frame",
    "invalid_frame_meta",
    "frame_stale",
    "frame_future",
    "local_waypoint_scanning",
})
_TOWN_UI_BLOCK_REASONS = frozenset({
    "prohibited_ui_open",
    "prohibited_ui_overlap",
    "checkpoint_forbidden",
    "ui_check_failed",
    "waypoint_map_not_open",
})
_TOWN_HEX_CHARS = frozenset("0123456789abcdef")


def _is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(ch in _TOWN_HEX_CHARS for ch in value)


def _build_town_gate(*, root=None, controller=None, log_path=None):
    try:
        from . import vision_town_control as _vtc
        gate_cls = getattr(_vtc, "TownDecisionGate", None)
        if not callable(gate_cls):
            return None
        cfg_cls = getattr(_vtc, "TownControlConfig", None)
        cfg = (
            cfg_cls(max_frame_age_sec=2.0, max_reval_age_sec=2.0)
            if callable(cfg_cls)
            else None
        )
        return gate_cls(
            root=root,
            log_path=log_path,
            config=cfg,
            allow_local_waypoint_fallback=True,
        )
    except Exception:
        return None


def _capture_wall_times(capture_start_mono):
    now_mono = time.monotonic()
    now_wall = time.time()
    age = now_mono - float(capture_start_mono)
    return now_wall - age, now_wall


def _town_state_name(value):
    if value is None:
        return ""
    raw = getattr(value, "value", value)
    return str(raw).strip().lower()


def _town_decision_valid_for_dispatch(decision, *, gate, expected_frame_id):
    if decision is None or getattr(decision, "allow", None) is not True:
        return False
    if getattr(gate, "last_decision", None) is not decision:
        return False
    kind = getattr(decision, "kind", None)
    if kind not in ("town_move", "waypoint_open", "waypoint_select"):
        return False
    decision_id = getattr(decision, "decision_id", None)
    if not isinstance(decision_id, str) or not decision_id:
        return False
    if not _is_hex64(getattr(decision, "model_sha256", None)):
        return False
    if not _is_hex64(getattr(decision, "exam_id", None)):
        return False
    if getattr(decision, "frame_id", None) != expected_frame_id:
        return False
    conf = getattr(decision, "confidence", None)
    if type(conf) not in (int, float) or not math.isfinite(conf) or not (0.70 <= float(conf) <= 1.0):
        return False
    actions = getattr(decision, "actions", None)
    if kind == "town_move":
        if not isinstance(actions, tuple) or not actions:
            return False
        aset = set(actions)
        if len(aset) != len(actions) or not (aset <= _MOVE_KEYS):
            return False
        if {"move_up", "move_down"} <= aset or {"move_left", "move_right"} <= aset:
            return False
        return getattr(decision, "cursor", None) is None
    if actions != ("mouse_left",):
        return False
    cursor = getattr(decision, "cursor", None)
    if not isinstance(cursor, (tuple, list)) or len(cursor) != 2:
        return False
    if any(type(n) not in (int, float) or not math.isfinite(float(n)) or not (0.0 <= float(n) <= 1.0) for n in cursor):
        return False
    target_px = getattr(decision, "target_px", None)
    verified_px = getattr(decision, "verified_px", None)
    if (
        not isinstance(target_px, (tuple, list))
        or len(target_px) != 2
        or any(type(n) is not int for n in target_px)
        or not isinstance(verified_px, (tuple, list))
        or len(verified_px) != 2
        or any(type(n) is not int for n in verified_px)
    ):
        return False
    return True


def _town_revalidation_matches(decision, reval, *, gate, expected_frame_id):
    if reval is None or getattr(reval, "allow", None) is not True:
        return False
    if getattr(gate, "last_decision", None) is not reval:
        return False
    if getattr(reval, "decision_id", None) != getattr(decision, "decision_id", None):
        return False
    if getattr(reval, "kind", None) != getattr(decision, "kind", None):
        return False
    if getattr(reval, "actions", None) != getattr(decision, "actions", None):
        return False
    if getattr(reval, "current_zone", None) != getattr(decision, "current_zone", None):
        return False
    if getattr(reval, "target_zone", None) != getattr(decision, "target_zone", None):
        return False
    if (
        getattr(reval, "model_sha256", None) != getattr(decision, "model_sha256", None)
        or not _is_hex64(getattr(reval, "model_sha256", None))
    ):
        return False
    if (
        getattr(reval, "exam_id", None) != getattr(decision, "exam_id", None)
        or not _is_hex64(getattr(reval, "exam_id", None))
    ):
        return False
    if getattr(reval, "frame_id", None) != expected_frame_id:
        return False
    if getattr(decision, "kind", None) in ("waypoint_open", "waypoint_select"):
        if getattr(reval, "cursor", None) != getattr(decision, "cursor", None):
            return False
        if getattr(reval, "target_px", None) != getattr(decision, "target_px", None):
            return False
        vpx = getattr(reval, "verified_px", None)
        if not isinstance(vpx, (tuple, list)) or len(vpx) != 2 or any(type(n) is not int for n in vpx):
            return False
    return True


def _town_exact_waypoint_panel_verified(decision):
    if decision is None:
        return False
    if _town_state_name(getattr(decision, "state", "")) != "waypoint_select":
        return False
    if str(getattr(decision, "reason", "") or "") in _TOWN_UI_BLOCK_REASONS:
        return False
    return _is_hex64(getattr(decision, "model_sha256", None)) and _is_hex64(getattr(decision, "exam_id", None))


def _town_status_ko(mode_label, decision, zone_kind, *, dispatched_labels=None):
    kind = str(getattr(decision, "kind", "") or "")
    state = _town_state_name(getattr(decision, "state", ""))
    reason = str(getattr(decision, "reason", "") or "")
    target_zone = str(getattr(decision, "target_zone", "") or "").strip()
    current_zone = str(getattr(decision, "current_zone", "") or "").strip()
    if dispatched_labels:
        if kind == "town_move":
            return f"{mode_label} · 마을 이동: {_summarize_action_ko(dispatched_labels)}"
        if kind == "waypoint_open":
            return f"{mode_label} · 마을 거점 열기"
        if kind == "waypoint_select":
            return f"{mode_label} · {target_zone} 거점 선택" if target_zone else f"{mode_label} · 목적지 거점 선택"
    if state == "transition_confirmed" or reason == "area_transition_confirmed":
        return f"{mode_label} · {target_zone} 진입 확인, 필드 전환" if target_zone else f"{mode_label} · 목적지 진입 확인"
    if state == "hold_unexpected_zone" or reason == "unexpected_zone":
        return f"{mode_label} · 예상 외 구역 진입({current_zone}), 이동 대기" if current_zone else f"{mode_label} · 예상 외 구역 감지, 이동 대기"
    if state == "awaiting_transition" or reason == "awaiting_area_transition":
        return f"{mode_label} · {target_zone} 구역 전환 로그 대기" if target_zone else f"{mode_label} · 구역 전환 로그 대기"
    if state == "awaiting_waypoint_map" or reason == "awaiting_waypoint_map":
        return f"{mode_label} · 마을 순간이동 창 대기"
    if reason == "click_lockout":
        return f"{mode_label} · 마을 이동 입력 간격 대기"
    if reason == "awaiting_second_frame" or getattr(decision, "primed", False) is True:
        return f"{mode_label} · 마을 동작 재확인 대기"
    if reason in ("goal_missing", "already_at_target"):
        return _hub_wait_text(mode_label, zone_kind if zone_kind in ("hideout", "town") else "town")
    if reason in (
        "goal_stale",
        "goal_future",
        "goal_ambiguous",
        "goal_invalid",
        "goal_zone_mismatch",
        "goal_unknown_target",
        "goal_read_failed",
        "goal_module_unavailable",
    ):
        return f"{mode_label} · 마을 목표 미확정, 이동 대기"
    if reason in (
        "artifact_dir_missing",
        "artifact_dir_invalid",
        "eval_missing",
        "eval_corrupt",
        "eval_unverified",
        "model_hash_missing",
        "model_missing",
        "model_path_outside_artifact",
        "model_unreadable",
        "model_hash_mismatch",
        "infer_module_unavailable",
        "infer_failed",
        "infer_model_mismatch",
    ):
        return f"{mode_label} · 마을 모델 미준비, 이동 대기"
    if reason in (
        "prohibited_ui_open",
        "prohibited_ui_overlap",
        "checkpoint_forbidden",
        "ui_check_failed",
        "waypoint_map_not_open",
        "waypoint_map_open",
    ):
        return f"{mode_label} · 보호 화면 감지, 이동 대기"
    if reason in (
        "waypoint_not_confirmed",
        "waypoint_location_mismatch",
        "waypoint_check_failed",
        "waypoint_target_ocr_unverified",
        "waypoint_target_ocr_failed",
        "waypoint_target_ocr_ambiguous",
        "cursor_out_of_bounds",
    ):
        return f"{mode_label} · 거점 확인 대기"
    if state == "hold_timeout" or reason in (
        "town_move_timeout",
        "town_move_limit_exceeded",
        "waypoint_open_timeout",
        "waypoint_select_timeout",
        "transition_timeout",
    ):
        return f"{mode_label} · 마을 이동 시간 초과, 대기"
    if state == "stopped" or reason == "user_stopped":
        return f"{mode_label} · 마을 이동 중지"
    return f"{mode_label} · 마을 이동 판단 대기"


def _is_short_no_frame(shot):
    return (
        isinstance(shot, dict)
        and shot.get("ok") is not True
        and not shot.get("emergencyStopped")
        and not shot.get("nativeFatal")
        and str(shot.get("error") or "") == "NO_FRESH_FRAME"
    )


def _is_regular_file(path):
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode)


def _resolve_client_log_path(root=None, controller=None):
    state_files = []
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        state_files.append(Path(appdata) / "Poe2Guide" / "user_state.json")
    ctrl_root = getattr(controller, "ROOT", None) if controller is not None else None
    if ctrl_root is not None:
        state_files.append(Path(ctrl_root).parent / "user_state.json")
    if root is not None:
        state_files.append(Path(root).parent / "user_state.json")
    seen = set()
    for st_file in state_files:
        key = str(st_file)
        if key in seen:
            continue
        seen.add(key)
        data = _read_bounded_json_dict(st_file, 262_144)
        if isinstance(data, dict):
            raw_lp = data.get("log_path")
            if isinstance(raw_lp, str) and raw_lp.strip():
                candidate = Path(raw_lp.strip())
                if _is_regular_file(candidate):
                    return candidate
    try:
        from . import poe2_quest_goal_matcher as matcher
        found = matcher.find_poe2_log_path()
        if found is not None:
            candidate = Path(found)
            if _is_regular_file(candidate):
                return candidate
    except Exception:
        pass
    for raw_cand in _CLIENT_LOG_CANDIDATES:
        candidate = Path(raw_cand)
        if _is_regular_file(candidate):
            return candidate
    return None


def _default_liveness_probe():
    from .vision_liveness import DefaultWin32Probe
    return DefaultWin32Probe(create_time_fn=_process_create_time)


def _build_liveness(*, root=None, controller=None, config=None, log_path=None, win32_probe=None):
    from .vision_liveness import VisionLiveness
    resolved = Path(log_path) if log_path is not None else _resolve_client_log_path(root=root, controller=controller)
    probe = win32_probe if win32_probe is not None else _default_liveness_probe()
    return VisionLiveness(
        config=config,
        log_path=resolved,
        log_path_resolver=(lambda: _resolve_client_log_path(root=root, controller=controller)) if log_path is None else None,
        mono_clock=lambda: time.monotonic(),
        wall_clock=lambda: time.time(),
        win32_probe=probe,
        process_create_time_fn=_process_create_time,
    )


class _Stop(Exception):
    def __init__(
        self,
        message="안전 조건을 확인할 수 없어 중지했습니다.",
        *,
        code="guard_unspecified",
        category="guard",
        detail="",
        cancel_reason="",
    ):
        super().__init__(message)
        self.code = code
        self.category = category
        self.detail = detail
        if cancel_reason:
            self.cancel_reason = cancel_reason
        elif code in _KNOWN_CANCEL_REASONS:
            self.cancel_reason = code
        elif code == "cancelled":
            self.cancel_reason = "unknown"
        else:
            self.cancel_reason = ""


def _cancel_reason_tag(cancel):
    raw = getattr(cancel, "_vision_cancel_reason", None)
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if cleaned in _KNOWN_CANCEL_REASONS:
            return cleaned
    if demo._down(27):
        return "escape"
    return "unknown"


def _cancel_meta(cancel, stop_label, mode_label):
    tag = _cancel_reason_tag(cancel)
    if tag == "escape":
        return "escape", "escape", "guard", "Esc 키로 중지했습니다."
    if tag == "manual_stop":
        return "manual_stop", "manual_stop", "", f"사용자가 {mode_label}를 중지했습니다."
    if tag == "app_close":
        return "app_close", "app_close", "", f"앱 종료로 {mode_label}를 중지했습니다."
    return "cancelled", "unknown", "", stop_label


def _cancel_stop(cancel, stop_label, mode_label):
    code, cancel_reason, category, message = _cancel_meta(cancel, stop_label, mode_label)
    return _Stop(message, code=code, category=category, cancel_reason=cancel_reason)


def _process_create_time(pid):
    import psutil
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return None


def _require(
    ok,
    message="안전 조건을 확인할 수 없어 중지했습니다.",
    *,
    code="guard_unspecified",
    category="guard",
    detail="",
):
    if not ok:
        raise _Stop(message, code=code, category=category, detail=detail)


def _now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _new_session_id():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    seq = next(_SESSION_SEQ) % 1_000_000
    rand = os.urandom(3).hex()
    return f"session_{stamp}_{seq:06d}_{rand}"


def _version_file_path():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "version.json"
    return Path(__file__).resolve().parents[1] / "version.json"


def _contains_blocked_content(raw):
    if not isinstance(raw, str):
        return True
    if not raw.isascii():
        return True
    if any(ch in raw for ch in ("\\", "/", ":", "=", "\r", "\n", "\t")):
        return True
    low = raw.lower()
    return any(blocked in low for blocked in _BLOCKED_SECRET_SUBSTRINGS)


def _read_installed_version(path=None):
    target = Path(path) if path is not None else _version_file_path()
    try:
        st = os.lstat(target)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > _HISTORY_VERSION_MAX_READ_BYTES:
            return ""
        raw = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError):
        return ""
    if not isinstance(raw, dict):
        return ""
    ver = raw.get("version")
    if not isinstance(ver, str):
        return ""
    cleaned = ver.strip()
    if not _VERSION_RE.fullmatch(cleaned) or _contains_blocked_content(cleaned):
        return ""
    return cleaned


def _sanitize_history_token(value, *, max_len=32, default="", redact_blocked=True):
    if not isinstance(value, str):
        return default
    stripped = value.strip()
    if not stripped:
        return default
    if _contains_blocked_content(stripped) or any(ch.isspace() for ch in stripped):
        return "redacted" if redact_blocked else default
    cleaned = re.sub(r"[^a-z0-9_]+", "_", stripped.lower()).strip("_")[:max_len]
    if not cleaned:
        return default
    if any(blocked in cleaned for blocked in _BLOCKED_SECRET_SUBSTRINGS) or not _TOKEN_RE.fullmatch(cleaned):
        return "redacted" if redact_blocked else default
    return cleaned


def _sanitize_drop_reason(reason):
    if not isinstance(reason, str):
        return "unknown"
    stripped = reason.strip()
    if not stripped:
        return "unknown"
    if _contains_blocked_content(stripped) or any(ch.isspace() for ch in stripped):
        return "redacted"
    cleaned = re.sub(r"[^a-z0-9_]+", "_", stripped.lower()).strip("_")[:32]
    if not cleaned:
        return "unknown"
    if any(blocked in cleaned for blocked in _BLOCKED_SECRET_SUBSTRINGS) or not _TOKEN_RE.fullmatch(cleaned):
        return "redacted"
    return cleaned


def _sanitize_iso(value):
    if not isinstance(value, str):
        return ""
    cleaned = value.strip()
    return cleaned if _ISO_TS_RE.fullmatch(cleaned) else ""


def _sanitize_nonneg_int(value, *, cap=10_000_000):
    if type(value) is int and value >= 0:
        return min(value, cap)
    return 0


def _sanitize_nonneg_float(value, *, cap=3_600_000.0):
    if type(value) in (int, float):
        val = float(value)
        if math.isfinite(val) and val >= 0.0:
            return round(min(val, cap), 3)
    return 0.0


def _sanitize_unit_float(value):
    if type(value) in (int, float):
        val = float(value)
        if math.isfinite(val) and 0.0 <= val <= 1.0:
            return round(val, 4)
    return 0.0


def _sanitize_model_id(value):
    if not isinstance(value, str):
        return ""
    cleaned = value.strip().lower()
    if not _HEX_DIGEST_RE.fullmatch(cleaned):
        return ""
    return cleaned[:16]


def _is_allowed_action_event(name):
    return isinstance(name, str) and (name in _DISPATCH_ACTIONS or bool(_ACTION_KEY_RE.fullmatch(name)))


def _sanitize_stages_list(raw_stages):
    result = []
    if not isinstance(raw_stages, list):
        return result
    for item in raw_stages[-12:]:
        if not isinstance(item, dict):
            continue
        stage = item.get("stage")
        status = item.get("status")
        if stage not in _ALLOWED_STAGES or status not in _ALLOWED_STAGE_STATUSES:
            continue
        result.append(
            {
                "stage": stage,
                "status": status,
                "at": _sanitize_iso(item.get("at")),
            }
        )
    return result


def _sanitize_confidence_map(raw_stats):
    per_key = {}
    if isinstance(raw_stats, dict) and isinstance(raw_stats.get("per_key"), dict):
        for key, entry in raw_stats["per_key"].items():
            if len(per_key) >= _MAX_PER_KEY_STATS:
                break
            if not isinstance(key, str) or not _ACTION_KEY_RE.fullmatch(key):
                continue
            if not isinstance(entry, dict):
                continue
            per_key[key] = {
                "n": _sanitize_nonneg_int(entry.get("n")),
                "mean": _sanitize_unit_float(entry.get("mean")),
                "max": _sanitize_unit_float(entry.get("max")),
            }
    if not isinstance(raw_stats, dict):
        raw_stats = {}
    empty = _sanitize_nonneg_int(raw_stats.get("empty"))
    non_empty = _sanitize_nonneg_int(raw_stats.get("non_empty"))
    total = empty + non_empty
    empty_rate = (
        _sanitize_unit_float(raw_stats.get("empty_rate"))
        if "empty_rate" in raw_stats
        else (round(empty / total, 4) if total else 0.0)
    )
    return {
        "empty": empty,
        "non_empty": non_empty,
        "empty_rate": empty_rate,
        "mean_conf": _sanitize_unit_float(raw_stats.get("mean_conf")),
        "min_conf": _sanitize_unit_float(raw_stats.get("min_conf")),
        "max_conf": _sanitize_unit_float(raw_stats.get("max_conf")),
        "empty_max_conf": _sanitize_unit_float(raw_stats.get("empty_max_conf")),
        "per_key": per_key,
    }


def _sanitize_drops_map(raw_drops):
    drops = {}
    if not isinstance(raw_drops, dict):
        return drops
    for raw_key, raw_count in raw_drops.items():
        count = _sanitize_nonneg_int(raw_count)
        if count <= 0:
            continue
        key = _sanitize_drop_reason(raw_key)
        if key not in drops and len(drops) >= _HISTORY_MAX_DROP_REASONS - 1:
            key = "other"
        drops[key] = drops.get(key, 0) + count
    return drops


def _sanitize_code_counts(raw_map, *, max_keys=_MAX_DIAG_KEYS):
    counts = {}
    if not isinstance(raw_map, dict):
        return counts
    for raw_key, raw_count in raw_map.items():
        count = _sanitize_nonneg_int(raw_count)
        if count <= 0:
            continue
        key = _sanitize_history_token(raw_key, default="", redact_blocked=False)
        if not key:
            continue
        if key not in counts and len(counts) >= max_keys:
            continue
        counts[key] = counts.get(key, 0) + count
    return counts


def _sanitize_action_counts(raw_actions):
    counts = {}
    if not isinstance(raw_actions, dict):
        return counts
    for raw_key, raw_count in raw_actions.items():
        count = _sanitize_nonneg_int(raw_count)
        if count <= 0 or not _is_allowed_action_event(raw_key):
            continue
        if raw_key not in counts and len(counts) >= _HISTORY_MAX_ACTION_TYPES:
            continue
        counts[raw_key] = counts.get(raw_key, 0) + count
    return counts


def _duration_ms_from_iso(started_at, ended_at, updated_at):
    end_raw = ended_at or updated_at
    if not started_at or not end_raw:
        return 0
    try:
        start_dt = datetime.fromisoformat(started_at)
        end_dt = datetime.fromisoformat(end_raw)
        return max(0, int(round((end_dt - start_dt).total_seconds() * 1000.0)))
    except ValueError:
        return 0


def _sanitize_legacy_snapshot(raw, *, interrupted=False, session_id=None, origin="legacy_snapshot"):
    mode = raw.get("mode") if raw.get("mode") in _ALLOWED_MODES else "unknown"
    raw_state = raw.get("state")
    state = "interrupted" if interrupted else (raw_state if raw_state in _ALLOWED_STATES else "unknown")
    raw_stage = raw.get("stage")
    stage = raw_stage if raw_stage in _ALLOWED_STAGES else "unknown"
    started_at = _sanitize_iso(raw.get("started_at"))
    updated_at = _sanitize_iso(raw.get("updated_at"))
    ended_at = _sanitize_iso(raw.get("ended_at"))
    reason_code = _sanitize_history_token(raw.get("reason_code"), default="", redact_blocked=True)
    last_reason_code = _sanitize_history_token(raw.get("last_reason_code"), default="", redact_blocked=True)
    if interrupted and not reason_code:
        reason_code = "abrupt_restart"
    cancel_reason = raw.get("cancel_reason") if raw.get("cancel_reason") in _ALLOWED_CANCEL_VALUES else ""
    failure_category = (
        raw.get("failure_category") if raw.get("failure_category") in _ALLOWED_FAILURE_CATEGORIES else ""
    )
    raw_failures = raw.get("failures") if isinstance(raw.get("failures"), dict) else {}
    failures = {cat: _sanitize_nonneg_int(raw_failures.get(cat)) for cat in _FAILURE_CATEGORIES}
    raw_inputs = raw.get("inputs") if isinstance(raw.get("inputs"), dict) else {}
    drops = _sanitize_drops_map(raw_inputs.get("drops"))
    vetoes = _sanitize_code_counts(raw.get("vetoes"))
    recoveries = _sanitize_code_counts(raw.get("recoveries"))
    app_ver = ""
    raw_ver = raw.get("app_version")
    if isinstance(raw_ver, str) and _VERSION_RE.fullmatch(raw_ver.strip()) and not _contains_blocked_content(raw_ver):
        app_ver = raw_ver.strip()
    record = {
        "schema_version": _HISTORY_SCHEMA_VERSION,
        "session_id": "",
        "origin": origin,
        "mode": mode,
        "app_version": app_ver,
        "model_id": _sanitize_model_id(raw.get("model_id")),
        "running": False,
        "interrupted": bool(interrupted),
        "state": state,
        "stage": stage,
        "stages": _sanitize_stages_list(raw.get("stages")),
        "started_at": started_at,
        "updated_at": updated_at,
        "ended_at": ended_at,
        "duration_ms": _duration_ms_from_iso(started_at, ended_at, updated_at),
        "reason_code": reason_code,
        "last_reason_code": last_reason_code or reason_code,
        "cancel_reason": cancel_reason,
        "failure_category": failure_category,
        "failures": failures,
        "retries": _sanitize_nonneg_int(raw.get("retries")),
        "summary": {
            "frames": _sanitize_nonneg_int(raw_inputs.get("frames")),
            "predictions": _sanitize_nonneg_int(raw_inputs.get("predictions")),
            "inputs": _sanitize_nonneg_int(raw_inputs.get("total")),
            "actions": _sanitize_action_counts(raw_inputs.get("actions")),
            "vetoes": vetoes,
            "drops_total": sum(drops.values()),
        },
        "recoveries": recoveries,
        "recovery_events": [],
        "drops": drops,
        "confidence": _sanitize_confidence_map(raw_inputs.get("prediction_stats")),
        "action_events": [],
        "action_events_dropped": 0,
        "action_timing": {},
    }
    if session_id and _SESSION_ID_RE.fullmatch(session_id):
        record["session_id"] = session_id
    else:
        canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()[:16]
        record["session_id"] = f"legacy_{digest}"
    return record


def _is_safe_history_dir(history_dir):
    try:
        st = os.lstat(history_dir)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode)


def _serialize_history_record(payload):
    text = json.dumps(payload, ensure_ascii=True, indent=2)
    if len(text.encode("utf-8")) <= _HISTORY_MAX_RECORD_BYTES:
        return text
    trimmed = dict(payload)
    trimmed["action_events"] = list(payload.get("action_events") or [])
    trimmed["recovery_events"] = list(payload.get("recovery_events") or [])
    text = json.dumps(trimmed, ensure_ascii=True, separators=(",", ":"))
    while len(text.encode("utf-8")) > _HISTORY_MAX_RECORD_BYTES and trimmed["action_events"]:
        trimmed["action_events"] = trimmed["action_events"][len(trimmed["action_events"]) // 2 + 1 :]
        text = json.dumps(trimmed, ensure_ascii=True, separators=(",", ":"))
    while len(text.encode("utf-8")) > _HISTORY_MAX_RECORD_BYTES and trimmed["recovery_events"]:
        trimmed["recovery_events"] = trimmed["recovery_events"][len(trimmed["recovery_events"]) // 2 + 1 :]
        text = json.dumps(trimmed, ensure_ascii=True, separators=(",", ":"))
    return text


def _atomic_write_json(path, payload):
    try:
        if path.is_symlink():
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        indent = None if path.name == _DIAG_FILENAME else 2
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except (OSError, UnboundLocalError):
            pass
        return False


def _atomic_write_history(history_dir, path, payload):
    tmp = None
    try:
        if not _is_safe_history_dir(history_dir):
            return False
        history_dir.mkdir(parents=True, exist_ok=True)
        if not _is_safe_history_dir(history_dir) or path.is_symlink():
            return False
        text = _serialize_history_record(payload)
        tmp = history_dir / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        return False


def _prune_history_dir(history_dir, *, keep_name="", max_files=None, max_total_bytes=None):
    cap_files = _HISTORY_MAX_FILES if max_files is None else max(1, int(max_files))
    cap_bytes = _HISTORY_MAX_TOTAL_BYTES if max_total_bytes is None else max(1, int(max_total_bytes))
    try:
        if not _is_safe_history_dir(history_dir) or not history_dir.exists():
            return
        owned = []
        with os.scandir(history_dir) as entries:
            for entry in entries:
                if not _OWNED_HISTORY_FILE_RE.fullmatch(entry.name):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    continue
                owned.append(
                    (
                        st.st_mtime_ns,
                        0 if entry.name.startswith("legacy_") else 1,
                        entry.name,
                        st.st_size,
                        Path(entry.path),
                    )
                )
        owned.sort()
        total_count = len(owned)
        total_bytes = sum(item[3] for item in owned)
        for _, _, name, size, path in owned:
            if total_count <= cap_files and total_bytes <= cap_bytes:
                break
            if name == keep_name:
                continue
            try:
                st = os.lstat(path)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    continue
                os.unlink(path)
                total_count -= 1
                total_bytes -= size
            except OSError:
                continue
    except OSError:
        return


def _read_bounded_json_dict(path, max_bytes):
    try:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return None
        if st.st_size <= 0 or st.st_size > max_bytes:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _reconcile_interrupted_record(existing, fallback):
    merged = dict(existing)
    merged["running"] = False
    merged["interrupted"] = bool(fallback["interrupted"])
    merged["state"] = fallback["state"]
    if fallback["stage"] != "unknown":
        merged["stage"] = fallback["stage"]
    if fallback["updated_at"] and (not merged.get("updated_at") or fallback["updated_at"] >= merged["updated_at"]):
        merged["updated_at"] = fallback["updated_at"]
    if fallback["ended_at"] and not merged.get("ended_at"):
        merged["ended_at"] = fallback["ended_at"]
    merged["duration_ms"] = max(
        _sanitize_nonneg_int(merged.get("duration_ms")),
        fallback["duration_ms"],
    )
    if not merged.get("reason_code"):
        merged["reason_code"] = fallback["reason_code"] or "abrupt_restart"
    if not merged.get("last_reason_code"):
        merged["last_reason_code"] = fallback["last_reason_code"] or merged["reason_code"]
    if isinstance(merged.get("summary"), dict):
        merged_summary = dict(merged["summary"])
        fb_summary = fallback["summary"]
        for field in ("frames", "predictions", "inputs", "drops_total"):
            merged_summary[field] = max(
                _sanitize_nonneg_int(merged_summary.get(field)),
                fb_summary[field],
            )
        merged["summary"] = merged_summary
    merged["retries"] = max(_sanitize_nonneg_int(merged.get("retries")), fallback["retries"])
    return merged


def _archive_prior_status(status_path, history_dir):
    try:
        if not _is_safe_history_dir(history_dir):
            return
        raw = _read_bounded_json_dict(status_path, _HISTORY_LEGACY_MAX_READ_BYTES)
        if raw is None:
            return
        prev_sid = raw.get("session_id")
        if isinstance(prev_sid, str) and _SESSION_ID_RE.fullmatch(prev_sid):
            target = history_dir / f"{prev_sid}.json"
            is_final = (
                raw.get("running") is False
                or raw.get("state") in ("stopped", "failed")
                or bool(_sanitize_iso(raw.get("ended_at")))
            )
            fallback = _sanitize_legacy_snapshot(
                raw,
                interrupted=not is_final,
                session_id=prev_sid,
                origin="session",
            )
            existing = _read_bounded_json_dict(target, _HISTORY_LEGACY_MAX_READ_BYTES)
            if existing is not None:
                if existing.get("running") is False:
                    return
                reconciled = _reconcile_interrupted_record(existing, fallback)
                if _atomic_write_history(history_dir, target, reconciled):
                    _prune_history_dir(history_dir, keep_name=target.name)
                return
            if not target.is_symlink():
                if _atomic_write_history(history_dir, target, fallback):
                    _prune_history_dir(history_dir, keep_name=target.name)
            return
        if not any(key in raw for key in _LEGACY_STATUS_MARKERS):
            return
        is_final = (
            raw.get("running") is False
            or raw.get("state") in ("stopped", "failed")
            or bool(_sanitize_iso(raw.get("ended_at")))
        )
        record = _sanitize_legacy_snapshot(raw, interrupted=not is_final)
        target = history_dir / f"{record['session_id']}.json"
        if target.exists() or target.is_symlink():
            return
        if _atomic_write_history(history_dir, target, record):
            _prune_history_dir(history_dir, keep_name=target.name)
    except Exception:
        return


class _HistoryWriter:
    def __init__(self, history_dir, history_path, write_status_fn, snapshot_fn):
        self._history_dir = history_dir
        self._history_path = history_path
        self._write_status_fn = write_status_fn
        self._snapshot_fn = snapshot_fn
        self._cond = threading.Condition()
        self._queue = deque(maxlen=_HISTORY_MAX_QUEUE_ITEMS)
        self._dirty = False
        self._urgent = False
        self._status_dirty = False
        self._closing = False
        self._closed = False
        self._final_history = None
        self._thread = None
        self._pruned_once = False
        self._last_input_real = 0.0
        self._last_flush_real = 0.0
        self._first_dirty_real = 0.0
        self._last_activity_real = time.perf_counter()

    def submit(self, kind, *, is_input=False, urgent=False, status_dirty=False):
        now_real = time.perf_counter()
        with self._cond:
            if self._closed or self._closing:
                return
            self._queue.append((kind, now_real))
            self._dirty = True
            if status_dirty:
                self._status_dirty = True
            if urgent:
                self._urgent = True
            if is_input:
                self._last_input_real = now_real
            if self._first_dirty_real == 0.0:
                self._first_dirty_real = now_real
            self._last_activity_real = now_real
            if self._thread is None:
                thread = threading.Thread(target=self._run, name="vision-session-history", daemon=True)
                self._thread = thread
                thread.start()
            self._cond.notify()

    def flush_and_close(self, final_history):
        thread = None
        write_inline = False
        with self._cond:
            if self._closed:
                return
            self._closing = True
            self._final_history = final_history
            self._dirty = False
            self._status_dirty = False
            self._queue.clear()
            thread = self._thread
            if thread is None:
                self._closed = True
                write_inline = final_history is not None
            else:
                self._cond.notify()
        if thread is not None:
            thread.join(timeout=2.0)
            with self._cond:
                self._closed = True
                if not thread.is_alive():
                    self._thread = None
        elif write_inline:
            try:
                if _atomic_write_history(self._history_dir, self._history_path, final_history):
                    _prune_history_dir(self._history_dir, keep_name=self._history_path.name)
            except OSError:
                pass

    def _flush_wait_seconds_locked(self, now_real):
        stale_elapsed = (now_real - self._first_dirty_real) if self._first_dirty_real else 0.0
        quiet_rem = 0.0
        if self._last_input_real > 0.0 and stale_elapsed < _HISTORY_MAX_DIRTY_SEC:
            quiet_rem = max(0.0, _HISTORY_INPUT_QUIET_SEC - (now_real - self._last_input_real))
        rate_rem = 0.0
        if not self._urgent and self._last_flush_real > 0.0:
            rate_rem = max(0.0, _HISTORY_FLUSH_INTERVAL_SEC - (now_real - self._last_flush_real))
        return max(quiet_rem, rate_rem)

    def _run(self):
        while True:
            snapshot_history = None
            snapshot_status = None
            want_status = False
            should_prune = False
            closing_now = False
            with self._cond:
                while True:
                    if self._closing:
                        closing_now = True
                        self._queue.clear()
                        self._dirty = False
                        self._status_dirty = False
                        snapshot_history = self._final_history
                        self._final_history = None
                        should_prune = snapshot_history is not None
                        break
                    if self._dirty:
                        now_real = time.perf_counter()
                        wait_sec = self._flush_wait_seconds_locked(now_real)
                        if wait_sec <= 0.0:
                            self._queue.clear()
                            self._dirty = False
                            self._urgent = False
                            want_status = self._status_dirty
                            self._status_dirty = False
                            self._first_dirty_real = 0.0
                            self._last_flush_real = now_real
                            self._last_activity_real = now_real
                            should_prune = not self._pruned_once
                            break
                        self._cond.wait(timeout=min(wait_sec, 0.1))
                        continue
                    idle_elapsed = time.perf_counter() - self._last_activity_real
                    remaining_idle = _HISTORY_IDLE_EXIT_SEC - idle_elapsed
                    if remaining_idle <= 0.0:
                        self._thread = None
                        return
                    self._cond.wait(timeout=min(remaining_idle, 0.1))
            snapshot_seq = 0
            if snapshot_history is None and not closing_now:
                try:
                    snapshot_seq, snapshot_history, status_candidate = self._snapshot_fn()
                    if want_status:
                        snapshot_status = status_candidate
                except Exception:
                    snapshot_history = None
                    snapshot_status = None
            if snapshot_status is not None:
                try:
                    self._write_status_fn(snapshot_seq, snapshot_status)
                except OSError:
                    pass
            if snapshot_history is not None:
                wrote = False
                try:
                    wrote = _atomic_write_history(self._history_dir, self._history_path, snapshot_history)
                except OSError:
                    wrote = False
                if wrote and should_prune:
                    try:
                        _prune_history_dir(self._history_dir, keep_name=self._history_path.name)
                    except OSError:
                        pass
                    with self._cond:
                        self._pruned_once = True
            if closing_now:
                with self._cond:
                    if self._final_history is not None:
                        continue
                    self._thread = None
                return


class RestLearningScheduler:
    """50~70min random play -> 5~10min random rest + background auto-learning scheduler."""

    def __init__(
        self,
        *,
        min_play_sec: int = 3000,
        max_play_sec: int = 4200,
        min_rest_sec: int = 300,
        max_rest_sec: int = 600,
        grace_sec: int = 180,
        now: Optional[float] = None,
        rng: Optional[object] = None,
        on_rest_start: Optional[object] = None,
        on_rest_end: Optional[object] = None,
    ) -> None:
        import random as _random

        self.min_play_sec = max(1, int(min_play_sec))
        self.max_play_sec = max(self.min_play_sec, int(max_play_sec))
        self.min_rest_sec = max(1, int(min_rest_sec))
        self.max_rest_sec = max(self.min_rest_sec, int(max_rest_sec))
        self.grace_sec = max(0, int(grace_sec))
        self._rng = rng if rng is not None else _random.Random()
        self._on_rest_start = on_rest_start
        self._on_rest_end = on_rest_end

        t = time.monotonic() if now is None else float(now)
        self.resting = False
        self.learning_during_rest = False
        self.rest_cycle_count = 0
        self.grace_waiting = False
        self.play_window_sec = int(self._rng.randint(self.min_play_sec, self.max_play_sec))
        self.rest_window_sec = 0
        self._next_rest_at = t + self.play_window_sec
        self._rest_end_at = 0.0

    def snapshot(self, now: Optional[float] = None) -> dict:
        t = time.monotonic() if now is None else float(now)
        if self.resting:
            rest_rem = max(0, int(round(self._rest_end_at - t)))
            next_in = 0
        else:
            rest_rem = 0
            next_in = max(0, int(round(self._next_rest_at - t)))
        return {
            "resting": bool(self.resting),
            "rest_remaining_sec": rest_rem,
            "next_rest_in_sec": next_in,
            "rest_cycle_count": int(self.rest_cycle_count),
            "learning_during_rest": bool(self.learning_during_rest),
            "play_window_sec": int(self.play_window_sec),
            "rest_window_sec": int(self.rest_window_sec),
            "grace_waiting": bool(self.grace_waiting),
        }

    def tick(self, now: Optional[float] = None, *, safe_to_rest: bool = True) -> dict:
        t = time.monotonic() if now is None else float(now)
        if self.resting:
            if t >= self._rest_end_at:
                self.resting = False
                self.learning_during_rest = False
                self.grace_waiting = False
                self.play_window_sec = int(self._rng.randint(self.min_play_sec, self.max_play_sec))
                self._next_rest_at = t + self.play_window_sec
                self._rest_end_at = 0.0
                snap = self.snapshot(t)
                if callable(self._on_rest_end):
                    try:
                        self._on_rest_end(snap)
                    except Exception:
                        pass
                return snap
            return self.snapshot(t)

        if t >= self._next_rest_at:
            overdue = t - self._next_rest_at
            if safe_to_rest or overdue >= self.grace_sec:
                self.resting = True
                self.learning_during_rest = True
                self.grace_waiting = False
                self.rest_cycle_count += 1
                self.rest_window_sec = int(self._rng.randint(self.min_rest_sec, self.max_rest_sec))
                self._rest_end_at = t + self.rest_window_sec
                snap = self.snapshot(t)
                if callable(self._on_rest_start):
                    try:
                        self._on_rest_start(snap)
                    except Exception:
                        pass
                return snap
            self.grace_waiting = True
        else:
            self.grace_waiting = False
        return self.snapshot(t)


class _SessionDiag:
    _MAX_DROP_REASONS = _HISTORY_MAX_DROP_REASONS

    def __init__(self, root: Path, *, preview: bool, practice: bool):
        self.path = Path(root) / _DIAG_FILENAME
        self._history_dir = Path(root) / _HISTORY_DIRNAME
        self.session_id = _new_session_id()
        self._history_path = self._history_dir / f"{self.session_id}.json"
        self.app_version = _read_installed_version()
        self.model_id = ""
        self.mode = "preview" if preview else ("practice" if practice else "regular")
        self.mode_label = "미리보기" if preview else ("연습 AI" if practice else "가이드 AI")
        self.pure_vision_ai = bool(DEFAULT_PURE_VISION_AI and practice and not preview)
        self.running = True
        self.state = "starting"
        self.current_stage = "preflight"
        self.current_label = "사전 점검"
        self.stages = []
        self.reason_code = ""
        self.reason = ""
        self.cancel_reason = ""
        self.detail = ""
        self.last_reason_code = ""
        self.last_reason = ""
        self.failure_category = ""
        self.failures = {name: 0 for name in _FAILURE_CATEGORIES}
        self.retries = 0
        self.vetoes = {}
        self.recoveries = {}
        self.gate_reasons = {}
        self.inputs = {"total": 0, "frames": 0, "predictions": 0, "actions": {}, "drops": {}}
        self._attack_counts = dict(down=0, keep=0, up=0, pulse=0)
        self._attack_recent = deque(maxlen=8)
        self._attack_worker = None
        self._attack_last = {}
        self._pred_empty = 0
        self._pred_non_empty = 0
        self._pred_conf_n = 0
        self._pred_conf_sum = 0.0
        self._pred_conf_min = 1.0
        self._pred_conf_max = 0.0
        self._pred_empty_max_conf = 0.0
        self._per_key_stats = {}
        self._action_events = deque(maxlen=_HISTORY_MAX_ACTION_EVENTS)
        self._action_events_dropped = 0
        self._action_timing = {}
        self._recovery_events = deque(maxlen=_HISTORY_MAX_RECOVERY_EVENTS)
        self._motion_frames = 0
        self._static_frames = 0
        self._static_streak = 0
        self._max_static_streak = 0
        self._visual_delta_n = 0
        self._visual_delta_sum = 0.0
        self._last_motion_at_ms = 0
        self._last_move_at_ms = 0
        self._last_input_at_ms = 0
        self._short_frame_gaps = 0
        self._last_frame_sig = None
        self._liveness_state = ""
        self._liveness_reason = ""
        self._liveness_allow_play = False
        self._liveness_safe_window = False
        self._liveness_deadlock_active = False
        self._liveness_states = {}
        self._liveness_recoveries_completed = 0
        self._liveness_deadlock_events = 0
        self._liveness_os_hung_hits = 0
        self._route_summary = None
        self._atlas_summary = None
        self._atlas_last_error = None
        self._atlas_last_click_result = None
        self._hud_diag = None
        self._combat_rl_summary = None
        self._vision_move_rl_summary = None
        self._vision_loot_rl_summary = None
        self._vision_portal_rl_summary = None
        self._vision_hideout_rl_summary = None
        self._vision_exit_rl_summary = None
        self._meta_rl_summary = None
        self._atlas_rl_summary = None
        self._trade_rl_summary = None
        self._build_rl_summary = None
        self._currency_metrics_summary = None
        self._hideout_executor_summary = None
        self._market_price_summary = None
        self._build_metrics_summary = None
        self._rest_schedule_summary = None
        self._trade_summary = None
        self._passive_research_summary = None
        self._endgame_crafting_summary = None
        self.started_at = _now_iso()
        self.updated_at = self.started_at
        self.ended_at = ""
        self._started_mono = time.monotonic()
        self.finalized = False
        self._last_flush = 0.0
        self._state_seq = 0
        self._written_status_seq = -1
        self._lock = threading.Lock()
        self._status_io_lock = threading.Lock()
        _archive_prior_status(self.path, self._history_dir)
        self._writer = _HistoryWriter(
            self._history_dir,
            self._history_path,
            self._write_status_if_newer,
            self._build_snapshots,
        )
        self.stage("preflight", "사전 점검")

    def _write_status_if_newer(self, seq, payload):
        with self._status_io_lock:
            if seq <= self._written_status_seq:
                return
            bounded = payload
            try:
                encoded = json.dumps(bounded, ensure_ascii=False).encode("utf-8")
                if len(encoded) >= 16384 and isinstance(bounded.get("inputs"), dict):
                    trimmed = dict(bounded)
                    trimmed_inputs = dict(bounded["inputs"])
                    recent = list(trimmed_inputs.get("recent_actions") or [])
                    while recent and len(encoded) >= 16384:
                        recent.pop(0)
                        trimmed_inputs["recent_actions"] = recent
                        trimmed["inputs"] = trimmed_inputs
                        encoded = json.dumps(trimmed, ensure_ascii=False).encode("utf-8")
                    bounded = trimmed
            except (TypeError, ValueError):
                bounded = payload
            if _atomic_write_json(self.path, bounded):
                self._written_status_seq = seq
                self._last_flush = time.monotonic()

    def _elapsed_ms_locked(self):
        return max(0, int(round((time.monotonic() - self._started_mono) * 1000.0)))

    def record_attack_response(self, worker, action, params, result):
        if (worker is None or not isinstance(result, dict) or result.get("ok") is not True
                or result.get("error") or result.get("nativeFatal") or result.get("emergencyStopped")
                or result.get("skipped") or result.get("cooldown")):
            return
        if "pid" in result and (type(result["pid"]) is not int or result["pid"] != getattr(worker, "pid", None)):
            return
        if action == "click":
            if params.get("button") != "right":
                return
            stats = None
        elif action in ("status", "vision_hold", "vision_release"):
            stats = result.get("visionAttackStats")
            if not isinstance(stats, dict) or stats.keys() != {"down", "keep", "up"}:
                return
            if any(type(n) is not int or not 0 <= n <= 2147483647 for n in stats.values()):
                return
        else:
            return
        with self._lock:
            if stats is None:
                changes = {"pulse": 1}
            else:
                last = self._attack_last if self._attack_worker is worker else {}
                changes = {k: stats[k] - last.get(k, 0) for k in ("down", "keep", "up")}
                if any(n < 0 for n in changes.values()):
                    return
                self._attack_worker = worker
                self._attack_last = dict(stats)
            if not any(changes.values()):
                return
            at_ms = self._elapsed_ms_locked()
            for kind, delta in changes.items():
                if delta:
                    self._attack_counts[kind] += delta
                    self._attack_recent.append({"at_ms": at_ms, "kind": kind})
            self._state_seq += 1

    def set_model_id(self, raw_hash):
        model_id = _sanitize_model_id(raw_hash)
        if not model_id:
            return
        with self._lock:
            self.model_id = model_id
        self._writer.submit("model", urgent=True)

    def _find_stage(self, name):
        for item in self.stages:
            if item["stage"] == name:
                return item
        return None

    def stage(self, name, label, detail=""):
        with self._lock:
            self.current_stage = name
            self.current_label = label
            if name == "running":
                self.state = "running"
            entry = self._find_stage(name)
            now = _now_iso()
            if entry is None:
                self.stages.append(
                    {"stage": name, "label": label, "status": "started", "at": now, "detail": detail}
                )
            else:
                entry.update(label=label, status="started", at=now, detail=detail)
            self.updated_at = now
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked()
        self._write_status_if_newer(seq, status_payload)
        self._writer.submit("stage", urgent=True)

    def stage_ok(self, name, detail=""):
        with self._lock:
            entry = self._find_stage(name)
            now = _now_iso()
            if entry is not None:
                entry["status"] = "ok"
                entry["at"] = now
                if detail:
                    entry["detail"] = detail
            self.updated_at = now
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked()
        self._write_status_if_newer(seq, status_payload)
        self._writer.submit("stage_ok", urgent=True)

    def record_frame(self):
        with self._lock:
            self.inputs["frames"] += 1
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("frame", status_dirty=True)

    def _update_per_key_locked(self, key, value):
        if not isinstance(key, str) or not _ACTION_KEY_RE.fullmatch(key):
            return None
        if type(value) not in (int, float):
            return None
        val = float(value)
        if not (math.isfinite(val) and 0.0 <= val <= 1.0):
            return None
        entry = self._per_key_stats.get(key)
        if entry is None:
            if len(self._per_key_stats) >= _MAX_PER_KEY_STATS:
                return val
            self._per_key_stats[key] = [1, val, val]
        else:
            entry[0] += 1
            entry[1] += val
            if val > entry[2]:
                entry[2] = val
        return val

    def record_prediction(self, prediction=None):
        with self._lock:
            self.inputs["predictions"] += 1
            if isinstance(prediction, dict):
                keys_raw = prediction.get("keys")
                has_keys_list = isinstance(keys_raw, (list, tuple))
                is_empty = (len(keys_raw) == 0) if has_keys_list else True
                if is_empty:
                    self._pred_empty += 1
                else:
                    self._pred_non_empty += 1
                conf_raw = prediction.get("confidence")
                conf = None
                if type(conf_raw) in (int, float):
                    cval = float(conf_raw)
                    if math.isfinite(cval) and 0.0 <= cval <= 1.0:
                        conf = cval
                if conf is not None:
                    if conf > self._pred_conf_max:
                        self._pred_conf_max = conf
                    if is_empty:
                        if conf > self._pred_empty_max_conf:
                            self._pred_empty_max_conf = conf
                    else:
                        self._pred_conf_n += 1
                        self._pred_conf_sum += conf
                        if conf < self._pred_conf_min:
                            self._pred_conf_min = conf
                key_map = None
                for field in ("key_confidences", "key_probs", "probs"):
                    candidate_map = prediction.get(field)
                    if isinstance(candidate_map, dict):
                        key_map = candidate_map
                        break
                if key_map is not None:
                    for key, value in key_map.items():
                        val = self._update_per_key_locked(key, value)
                        if val is not None:
                            if val > self._pred_conf_max:
                                self._pred_conf_max = val
                            if is_empty and val > self._pred_empty_max_conf:
                                self._pred_empty_max_conf = val
                elif has_keys_list and conf is not None:
                    for key in keys_raw:
                        self._update_per_key_locked(key, conf)
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("prediction", status_dirty=True)

    def _record_action_event_locked(self, event_name, kind, at_ms, dur_ms):
        if len(self._action_events) == self._action_events.maxlen:
            self._action_events_dropped += 1
        self._action_events.append(
            {
                "at_ms": at_ms,
                "event": event_name,
                "kind": kind,
                "duration_ms": dur_ms,
            }
        )
        stat_entry = self._action_timing.get(event_name)
        if stat_entry is None:
            if len(self._action_timing) < _HISTORY_MAX_ACTION_TYPES:
                self._action_timing[event_name] = [1, dur_ms, dur_ms]
        else:
            stat_entry[0] += 1
            stat_entry[1] += dur_ms
            if dur_ms > stat_entry[2]:
                stat_entry[2] = dur_ms

    def record_input(self, action, *, labels=None, duration_ms=None):
        safe_kind = action if action in _DISPATCH_ACTIONS else ""
        dur_ms = _sanitize_nonneg_float(duration_ms)
        named_events = []
        if isinstance(labels, (list, tuple)):
            for label in labels:
                if _is_allowed_action_event(label):
                    named_events.append(label)
        if not named_events and safe_kind:
            named_events.append(safe_kind)
        with self._lock:
            self.inputs["total"] += 1
            actions = self.inputs["actions"]
            actions[action] = actions.get(action, 0) + 1
            if safe_kind:
                at_ms = self._elapsed_ms_locked()
                self._last_input_at_ms = at_ms
                if safe_kind == "walk_pulse" or any(ev in _MOVE_KEYS for ev in named_events):
                    self._last_move_at_ms = at_ms
                for event_name in named_events:
                    self._record_action_event_locked(event_name, safe_kind, at_ms, dur_ms)
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("input", is_input=True, status_dirty=True)

    def record_gate(self, reason):
        cleaned = _sanitize_drop_reason(reason)
        with self._lock:
            if cleaned not in self.gate_reasons and len(self.gate_reasons) >= _MAX_GATE_REASONS - 1:
                cleaned = "other"
            self.gate_reasons[cleaned] = self.gate_reasons.get(cleaned, 0) + 1
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("gate", status_dirty=True)

    def record_frame_progress(self, frame_sig):
        if frame_sig is None:
            return
        with self._lock:
            prev = self._last_frame_sig
            self._last_frame_sig = frame_sig
            diff = _frame_sig_diff(prev, frame_sig)
            if diff is not None and math.isfinite(diff):
                self._visual_delta_n += 1
                self._visual_delta_sum += diff
                if diff > _STATIC_FRAME_DIFF_THRESHOLD:
                    self._motion_frames += 1
                    self._static_streak = 0
                    self._last_motion_at_ms = self._elapsed_ms_locked()
                else:
                    self._static_frames += 1
                    self._static_streak += 1
                    if self._static_streak > self._max_static_streak:
                        self._max_static_streak = self._static_streak
            self._state_seq += 1
        self._writer.submit("progress", status_dirty=True)

    def record_short_frame_gap(self):
        with self._lock:
            self._short_frame_gaps += 1
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("gap", status_dirty=True)

    def record_liveness(self, snap):
        if snap is None:
            return
        raw_state = str(getattr(snap, "state", "") or "")
        state = raw_state if raw_state in _ALLOWED_LIVENESS_STATES else ""
        reason = _sanitize_history_token(getattr(snap, "reason_code", ""), default="", redact_blocked=True)
        evidence = getattr(snap, "evidence", None)
        counters = getattr(snap, "counters", None)
        deadlock_active = bool(evidence.get("deadlock_log_active")) if isinstance(evidence, dict) else False
        rec_done = _sanitize_nonneg_int(counters.get("recoveries_completed")) if isinstance(counters, dict) else 0
        dl_events = _sanitize_nonneg_int(counters.get("deadlock_events")) if isinstance(counters, dict) else 0
        os_hung = _sanitize_nonneg_int(counters.get("os_hung_hits")) if isinstance(counters, dict) else 0
        changed = False
        with self._lock:
            if state:
                if state != self._liveness_state or state not in self._liveness_states:
                    self._liveness_states[state] = self._liveness_states.get(state, 0) + 1
                    changed = True
                self._liveness_state = state
            self._liveness_reason = reason
            self._liveness_allow_play = bool(getattr(snap, "allow_play", False))
            self._liveness_safe_window = bool(getattr(snap, "safe_for_window_calls", False))
            self._liveness_deadlock_active = deadlock_active
            self._liveness_recoveries_completed = max(self._liveness_recoveries_completed, rec_done)
            self._liveness_deadlock_events = max(self._liveness_deadlock_events, dl_events)
            self._liveness_os_hung_hits = max(self._liveness_os_hung_hits, os_hung)
            self.updated_at = _now_iso()
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked() if changed else None
        if status_payload is not None:
            self._write_status_if_newer(seq, status_payload)
        self._writer.submit("liveness", urgent=changed, status_dirty=True)

    def record_drop(self, reason):
        cleaned = _sanitize_drop_reason(reason)
        with self._lock:
            drops = self.inputs["drops"]
            if cleaned not in drops and len(drops) >= self._MAX_DROP_REASONS - 1:
                cleaned = "other"
            drops[cleaned] = drops.get(cleaned, 0) + 1
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("drop", status_dirty=True)

    def record_veto(self, code, reason, detail=""):
        with self._lock:
            if code in self.vetoes or len(self.vetoes) < _MAX_DIAG_KEYS:
                self.vetoes[code] = self.vetoes.get(code, 0) + 1
            self.last_reason_code = code
            self.last_reason = reason
            if detail:
                self.detail = detail
            self.updated_at = _now_iso()
            self._state_seq += 1
        self._writer.submit("veto", status_dirty=True)

    def record_recovery(self, code, reason, *, category="guard", detail="", waiting=False):
        with self._lock:
            self.retries += 1
            self.state = "waiting" if waiting else "recovering"
            self.last_reason_code = code
            self.last_reason = reason
            self.detail = detail
            if code in self.recoveries or len(self.recoveries) < _MAX_DIAG_KEYS:
                self.recoveries[code] = self.recoveries.get(code, 0) + 1
            if category in self.failures:
                self.failures[category] += 1
                self.failure_category = category
            safe_code = _sanitize_history_token(code, default="unknown", redact_blocked=True)
            safe_cat = category if category in _ALLOWED_FAILURE_CATEGORIES else "guard"
            safe_stage = self.current_stage if self.current_stage in _ALLOWED_STAGES else "unknown"
            self._recovery_events.append(
                {
                    "at_ms": self._elapsed_ms_locked(),
                    "code": safe_code,
                    "category": safe_cat,
                    "stage": safe_stage,
                    "waiting": bool(waiting),
                }
            )
            now = _now_iso()
            entry = self._find_stage(self.current_stage)
            if entry is not None and entry["status"] in ("started", "waiting", "recovering"):
                entry["status"] = self.state
                entry["at"] = now
                entry["detail"] = detail or code
            self.updated_at = now
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked()
            retries = self.retries
        self._write_status_if_newer(seq, status_payload)
        self._writer.submit("recovery", urgent=True)
        return retries

    def mark_running(self):
        with self._lock:
            self.state = "running"
            entry = self._find_stage("running")
            now = _now_iso()
            if entry is not None and entry["status"] in ("waiting", "recovering"):
                entry["status"] = "started"
                entry["at"] = now
            self.updated_at = now
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked()
        self._write_status_if_newer(seq, status_payload)
        self._writer.submit("running", urgent=True)

    def fail(self, code, reason, *, category="guard", detail="", cancel_reason=""):
        history_payload = None
        status_payload = None
        seq = 0
        with self._lock:
            if self.finalized:
                return
            self.finalized = True
            self.running = False
            self.state = "failed"
            self.reason_code = code
            self.reason = reason
            if cancel_reason:
                self.cancel_reason = cancel_reason
            elif code in _KNOWN_CANCEL_REASONS:
                self.cancel_reason = code
            self.last_reason_code = code
            self.last_reason = reason
            self.detail = detail
            if category in self.failures:
                self.failures[category] += 1
                self.failure_category = category
            entry = self._find_stage(self.current_stage)
            now = _now_iso()
            if entry is not None and entry["status"] in ("started", "waiting", "recovering"):
                entry["status"] = "failed"
                entry["at"] = now
                if detail:
                    entry["detail"] = detail
            self.updated_at = now
            self.ended_at = now
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked()
            history_payload = self._build_history_payload_locked()
        self._write_status_if_newer(seq, status_payload)
        self._writer.flush_and_close(history_payload)

    def finish(self, code, reason, *, detail="", cancel_reason=""):
        history_payload = None
        status_payload = None
        seq = 0
        with self._lock:
            if self.finalized:
                return
            self.finalized = True
            self.running = False
            self.state = "stopped"
            self.reason_code = code
            self.reason = reason
            if cancel_reason:
                self.cancel_reason = cancel_reason
            elif code in _KNOWN_CANCEL_REASONS:
                self.cancel_reason = code
            elif code == "cancelled":
                self.cancel_reason = "unknown"
            if not self.last_reason_code:
                self.last_reason_code = code
                self.last_reason = reason
            if detail:
                self.detail = detail
            entry = self._find_stage(self.current_stage)
            now = _now_iso()
            if entry is not None and entry["status"] in ("started", "waiting", "recovering"):
                entry["status"] = "cancelled" if code in ("cancelled", "manual_stop", "app_close", "escape") else "ok"
                entry["at"] = now
            self.updated_at = now
            self.ended_at = now
            self._state_seq += 1
            seq = self._state_seq
            status_payload = self._build_status_payload_locked()
            history_payload = self._build_history_payload_locked()
        self._write_status_if_newer(seq, status_payload)
        self._writer.flush_and_close(history_payload)

    def close(self):
        with self._lock:
            payload = None if self.finalized else self._build_history_payload_locked()
        self._writer.flush_and_close(payload)

    def _build_snapshots(self):
        with self._lock:
            return (
                self._state_seq,
                self._build_history_payload_locked(),
                self._build_status_payload_locked(),
            )

    def _build_prediction_stats_locked(self):
        pred_total = self._pred_empty + self._pred_non_empty
        per_key_payload = {
            key: {
                "n": entry[0],
                "mean": round(entry[1] / entry[0], 4),
                "max": round(entry[2], 4),
            }
            for key, entry in self._per_key_stats.items()
        }
        return {
            "empty": self._pred_empty,
            "non_empty": self._pred_non_empty,
            "empty_rate": round(self._pred_empty / pred_total, 4) if pred_total else 0.0,
            "mean_conf": round(self._pred_conf_sum / self._pred_conf_n, 4) if self._pred_conf_n else 0.0,
            "max_conf": round(self._pred_conf_max, 4),
            "empty_max_conf": round(self._pred_empty_max_conf, 4),
            "per_key": per_key_payload,
        }

    def _build_progress_locked(self):
        return {
            "motion_frames": self._motion_frames,
            "static_frames": self._static_frames,
            "static_streak": self._static_streak,
            "max_static_streak": self._max_static_streak,
            "last_motion_at_ms": self._last_motion_at_ms,
            "last_move_at_ms": self._last_move_at_ms,
            "last_input_at_ms": self._last_input_at_ms,
            "mean_visual_delta": round(self._visual_delta_sum / self._visual_delta_n, 3) if self._visual_delta_n else 0.0,
            "short_frame_gaps": self._short_frame_gaps,
        }

    def _build_liveness_status_locked(self):
        return {
            "state": self._liveness_state,
            "reason_code": self._liveness_reason,
            "allow_play": self._liveness_allow_play,
            "safe_for_window_calls": self._liveness_safe_window,
            "deadlock_log_active": self._liveness_deadlock_active,
            "states": dict(self._liveness_states),
            "recoveries_completed": self._liveness_recoveries_completed,
            "deadlock_events": self._liveness_deadlock_events,
        }

    def _build_liveness_history_locked(self):
        return {
            "state": self._liveness_state,
            "reason_code": self._liveness_reason,
            "states": {
                k: _sanitize_nonneg_int(v)
                for k, v in self._liveness_states.items()
                if k in _ALLOWED_LIVENESS_STATES
            },
            "recoveries_completed": _sanitize_nonneg_int(self._liveness_recoveries_completed),
            "deadlock_events": _sanitize_nonneg_int(self._liveness_deadlock_events),
            "os_hung_hits": _sanitize_nonneg_int(self._liveness_os_hung_hits),
        }

    def record_route(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._route_summary = dict(summary)
            self._state_seq += 1

    def record_atlas(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._atlas_summary = dict(summary)

    def record_hud_diag(self, info):
        if not isinstance(info, dict):
            return
        with self._lock:
            self._hud_diag = dict(info)

    def record_combat_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._combat_rl_summary = dict(summary)

    def record_vision_move_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._vision_move_rl_summary = dict(summary)

    def record_vision_loot_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._vision_loot_rl_summary = dict(summary)

    def record_vision_portal_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._vision_portal_rl_summary = dict(summary)

    def record_vision_hideout_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._vision_hideout_rl_summary = dict(summary)

    def record_vision_exit_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._vision_exit_rl_summary = dict(summary)

    def record_meta_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._meta_rl_summary = dict(summary)

    def record_atlas_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._atlas_rl_summary = dict(summary)

    def record_trade_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._trade_rl_summary = dict(summary)

    def record_build_rl(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._build_rl_summary = dict(summary)

    def record_currency_metrics(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._currency_metrics_summary = dict(summary)

    def record_hideout_executor(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._hideout_executor_summary = dict(summary)

    def record_market_price(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._market_price_summary = dict(summary)
            self._state_seq += 1

    def record_build_metrics(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._build_metrics_summary = dict(summary)
            self._state_seq += 1

    def record_rest_schedule(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._rest_schedule_summary = dict(summary)
            self._state_seq += 1

    def record_atlas_error(self, error_text):
        text = str(error_text or "").strip()[:200]
        if not text:
            return
        with self._lock:
            self._atlas_last_error = text
            self._state_seq += 1

    def record_atlas_click_result(self, *, action, x, y, ok, reason="ok"):
        with self._lock:
            self._atlas_last_click_result = {
                "action": str(action),
                "x": int(x),
                "y": int(y),
                "ok": bool(ok),
                "reason": str(reason or "ok")[:80],
            }
            self._state_seq += 1

    def record_trade(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._trade_summary = dict(summary)
            self._state_seq += 1

    def record_passive_research(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._passive_research_summary = dict(summary)
            self._state_seq += 1

    def record_endgame_crafting(self, summary):
        if not isinstance(summary, dict):
            return
        with self._lock:
            self._endgame_crafting_summary = dict(summary)
            self._state_seq += 1

    def _build_status_payload_locked(self):
        prediction_stats = self._build_prediction_stats_locked()
        recent_actions = [
            {"at_ms": ev["at_ms"], "event": ev["event"], "kind": ev["kind"]}
            for ev in list(self._action_events)[-_STATUS_MAX_RECENT_ACTIONS:]
        ]
        payload = {
            "session_id": self.session_id,
            "mode": self.mode,
            "mode_label": self.mode_label,
            "pure_vision_ai": self.pure_vision_ai,
            "running": self.running,
            "state": self.state,
            "stage": self.current_stage,
            "stage_label": self.current_label,
            "stages": self.stages[-12:],
            "reason_code": self.reason_code,
            "reason": self.reason,
            "cancel_reason": self.cancel_reason,
            "last_reason_code": self.last_reason_code,
            "last_reason": self.last_reason,
            "detail": self.detail,
            "failure_category": self.failure_category,
            "failures": dict(self.failures),
            "retries": self.retries,
            "vetoes": dict(self.vetoes),
            "recoveries": dict(self.recoveries),
            "liveness": self._build_liveness_status_locked(),
            "inputs": {
                "total": self.inputs["total"],
                "frames": self.inputs["frames"],
                "predictions": self.inputs["predictions"],
                "actions": dict(self.inputs["actions"]),
                "drops": dict(self.inputs["drops"]),
                "gate_reasons": dict(self.gate_reasons),
                "attack_events": dict(self._attack_counts, recent=list(self._attack_recent)),
                "recent_actions": recent_actions,
                "progress": self._build_progress_locked(),
                "prediction_stats": prediction_stats,
            },
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "ended_at": self.ended_at,
        }
        walk = getattr(self, "_walk_wire", None)
        if walk is not None:
            payload["walk_exam"] = dict(walk.exam.stats)
        if getattr(self, "score_snapshot", None) is not None:
            payload["score_policy"] = dict(self.score_snapshot)
        if self._route_summary is not None:
            payload["route"] = dict(self._route_summary)
        if self._atlas_summary is not None:
            atlas_payload = dict(self._atlas_summary)
            if self._atlas_last_error is not None:
                atlas_payload["atlas_last_error"] = self._atlas_last_error
            if self._atlas_last_click_result is not None:
                atlas_payload["last_click_result"] = dict(self._atlas_last_click_result)
            payload["atlas_mapping"] = atlas_payload
        if self._trade_summary is not None:
            payload["trade_upgrade"] = dict(self._trade_summary)
        if self._passive_research_summary is not None:
            payload["passive_research"] = dict(self._passive_research_summary)
        if self._endgame_crafting_summary is not None:
            payload["endgame_crafting"] = dict(self._endgame_crafting_summary)
        if self._hud_diag is not None:
            payload["hud_diag"] = dict(self._hud_diag)
        if self._combat_rl_summary is not None:
            payload["combat_rl"] = dict(self._combat_rl_summary)
        if self._vision_move_rl_summary is not None:
            payload["vision_move_rl"] = dict(self._vision_move_rl_summary)
        if self._vision_loot_rl_summary is not None:
            payload["vision_loot_rl"] = dict(self._vision_loot_rl_summary)
        if self._vision_portal_rl_summary is not None:
            payload["vision_portal_rl"] = dict(self._vision_portal_rl_summary)
        if self._vision_hideout_rl_summary is not None:
            payload["vision_hideout_rl"] = dict(self._vision_hideout_rl_summary)
        if self._vision_exit_rl_summary is not None:
            payload["vision_exit_rl"] = dict(self._vision_exit_rl_summary)
        if self._meta_rl_summary is not None:
            payload["meta_rl"] = dict(self._meta_rl_summary)
        if self._atlas_rl_summary is not None:
            payload["atlas_rl"] = dict(self._atlas_rl_summary)
        if self._trade_rl_summary is not None:
            payload["trade_rl"] = dict(self._trade_rl_summary)
        if self._build_rl_summary is not None:
            payload["build_rl"] = dict(self._build_rl_summary)
        if self._currency_metrics_summary is not None:
            payload["currency_metrics"] = dict(self._currency_metrics_summary)
        if self._hideout_executor_summary is not None:
            payload["hideout_executor"] = dict(self._hideout_executor_summary)
        if self._market_price_summary is not None:
            payload["market_price_memory"] = dict(self._market_price_summary)
        if self._build_metrics_summary is not None:
            payload["build_metrics"] = dict(self._build_metrics_summary)
        if self._rest_schedule_summary is not None:
            payload["rest_schedule"] = dict(self._rest_schedule_summary)
        return payload

    def _build_history_payload_locked(self):
        pred_stats = self._build_prediction_stats_locked()
        confidence = {
            "empty": pred_stats["empty"],
            "non_empty": pred_stats["non_empty"],
            "empty_rate": pred_stats["empty_rate"],
            "mean_conf": pred_stats["mean_conf"],
            "min_conf": round(self._pred_conf_min, 4) if self._pred_conf_n else 0.0,
            "max_conf": pred_stats["max_conf"],
            "empty_max_conf": pred_stats["empty_max_conf"],
            "per_key": pred_stats["per_key"],
        }
        drops = _sanitize_drops_map(self.inputs["drops"])
        action_timing = {
            name: {
                "n": entry[0],
                "mean_ms": round(entry[1] / entry[0], 3),
                "max_ms": round(entry[2], 3),
            }
            for name, entry in self._action_timing.items()
            if _is_allowed_action_event(name)
        }
        return {
            "schema_version": _HISTORY_SCHEMA_VERSION,
            "session_id": self.session_id,
            "origin": "session",
            "mode": self.mode if self.mode in _ALLOWED_MODES else "unknown",
            "app_version": self.app_version,
            "model_id": self.model_id,
            "running": bool(self.running),
            "interrupted": False,
            "state": self.state if self.state in _ALLOWED_STATES else "unknown",
            "stage": self.current_stage if self.current_stage in _ALLOWED_STAGES else "unknown",
            "stages": _sanitize_stages_list(self.stages),
            "started_at": _sanitize_iso(self.started_at),
            "updated_at": _sanitize_iso(self.updated_at),
            "ended_at": _sanitize_iso(self.ended_at),
            "duration_ms": self._elapsed_ms_locked(),
            "reason_code": _sanitize_history_token(self.reason_code, default="", redact_blocked=True),
            "last_reason_code": _sanitize_history_token(self.last_reason_code, default="", redact_blocked=True),
            "cancel_reason": self.cancel_reason if self.cancel_reason in _ALLOWED_CANCEL_VALUES else "",
            "failure_category": (
                self.failure_category if self.failure_category in _ALLOWED_FAILURE_CATEGORIES else ""
            ),
            "failures": {cat: _sanitize_nonneg_int(self.failures.get(cat)) for cat in _FAILURE_CATEGORIES},
            "retries": _sanitize_nonneg_int(self.retries),
            "summary": {
                "frames": _sanitize_nonneg_int(self.inputs["frames"]),
                "predictions": _sanitize_nonneg_int(self.inputs["predictions"]),
                "inputs": _sanitize_nonneg_int(self.inputs["total"]),
                "actions": _sanitize_action_counts(self.inputs["actions"]),
                "vetoes": _sanitize_code_counts(self.vetoes),
                "drops_total": sum(drops.values()),
                "gate_reasons": _sanitize_drops_map(self.gate_reasons),
                "progress": self._build_progress_locked(),
                "liveness": self._build_liveness_history_locked(),
            },
            "recoveries": _sanitize_code_counts(self.recoveries),
            "recovery_events": list(self._recovery_events),
            "drops": drops,
            "confidence": confidence,
            "action_events": list(self._action_events),
            "action_events_dropped": self._action_events_dropped,
            "action_timing": action_timing,
        }


def _bridge():
    from . import vision_bridge
    return vision_bridge


def _capture_ok(shot, hwnd, after, *, max_age=.16):
    if not isinstance(shot, dict):
        raise _Stop("게임 화면 캡처 응답이 올바르지 않습니다.", code="capture_failed", category="guard")
    if shot.get("emergencyStopped"):
        raise _Stop("긴급 중지가 감지되어 중지했습니다.", code="emergency_stop", category="guard")
    if shot.get("nativeFatal"):
        raise _Stop(
            "화면 캡처 드라이버 오류가 발생했습니다.",
            code="capture_native_fatal",
            category="guard",
            detail=str(shot.get("error") or ""),
        )
    if shot.get("ok") is not True:
        err = str(shot.get("error") or "")
        code = "capture_no_frame" if err == "NO_FRESH_FRAME" else "capture_failed"
        raise _Stop(
            "게임 화면 수신이 지연되었습니다.",
            code=code,
            category="guard",
            detail=err,
        )
    if shot.get("gameHwnd") != hwnd:
        raise _Stop("캡처 대상 창이 일치하지 않습니다.", code="capture_hwnd_mismatch", category="focus")
    if shot.get("cropFallback") is not False:
        raise _Stop("게임 화면 영역 캡처에 실패했습니다.", code="capture_crop_fallback", category="guard")
    start = shot.get("captureStart")
    if type(start) not in (int, float):
        raise _Stop("캡처 시각 정보를 확인할 수 없습니다.", code="capture_invalid_stamp", category="guard")
    if after is not None and start <= after:
        raise _Stop("새 게임 프레임을 기다립니다.", code="capture_not_newer", category="guard")
    age = time.monotonic() - start
    if not (0 <= age <= max_age):
        raise _Stop("게임 화면 프레임이 지연되었습니다.", code="capture_stale", category="guard")


def _predict(predictor, frame):
    pixels = frame.copy()
    pixels[245:, :435] = 0
    return predictor.predict(pixels)


def _healthy(read, path, pid, stamp="ts", max_age=1.25):
    data = read(path)
    now = time.time()
    limit = float(max_age)
    if not (data.get("pid") == pid and data.get("running") is True
            and -0.1 <= now - data.get(stamp, 0) < limit):
        return False
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return False
    return -0.1 <= now - mtime < limit


def _maybe_refresh_healthy_hud_diag(
    diag,
    bot,
    frame,
    *,
    zone_kind="",
    now_mono=None,
    last_refresh_mono=-999.0,
    interval_sec=1.5,
):
    """Overwrite stale unsafe_screen hud_diag once healthy ingame HUD frames resume."""
    now = time.monotonic() if now_mono is None else float(now_mono)
    prev = getattr(diag, "_hud_diag", None)
    was_unhealthy = isinstance(prev, dict) and (prev.get("hud") is False or bool(prev.get("detail")))
    if not was_unhealthy and (now - float(last_refresh_mono)) < float(interval_sec):
        return float(last_refresh_mono)
    try:
        diag_fn = getattr(bot, "diagnose_ingame_hud_bgr", None)
        info = diag_fn(frame) if callable(diag_fn) else {}
        if not isinstance(info, dict):
            info = {}
        info["hud"] = True
        info["detail"] = ""
        info["zone_kind"] = str(zone_kind or "")
        est_fn = getattr(bot, "estimate_hp_mp_ratio_bgr", None)
        if callable(est_fn):
            hp_d, mp_d = est_fn(frame)
            info["hp"] = round(float(hp_d), 3)
            info["mp"] = round(float(mp_d), 3)
        diag.record_hud_diag(info)
        return now
    except Exception:
        return float(last_refresh_mono)


def _file_snapshot(paths):
    items = []
    for path in paths:
        try:
            if not path.is_file():
                items.append(None)
                continue
            stat = path.stat()
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1048576), b""):
                    digest.update(chunk)
            items.append((stat.st_ino, stat.st_mtime_ns, stat.st_size, digest.hexdigest()))
        except OSError:
            return None
    return tuple(items)


def _config_path(skill_bar):
    config = skill_bar.CONFIG
    if config.is_file() or os.name != "nt":
        return config
    try:
        documents = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, documents) == 0:
            alt = Path(documents.value).joinpath(*config.parts[-3:])
            if alt.is_file():
                return alt
    except Exception:
        pass
    return config


def _interrupted_movement(log,zone,bindings,game_created):
    if not zone or not game_created:
        return set()
    try:
        with log.open("rb") as src:
            src.seek(max(0,log.stat().st_size-32768))
            lines=src.read().splitlines()
        decision,gap=map(json.loads,lines[-2:])
        if (decision["event"]!="decision" or decision["ack"] is not True
                or gap["event"]!="frame_gap" or gap.get("reason")!="focus_lost"
                or gap["source"]!="score_policy" or gap["screen"]!="field" or gap["instance"]!=zone
                or not game_created<=decision["t"] or not 0<=gap["t"]-decision["t"]<=3.
                or any(gap[k]!=decision[k] for k in ("captured","session","instance","screen","source","action"))):
            return set()
        roles=decision["action"].split("+")
        return {k for k,v in bindings.items() if k in (65,68,83,87) and v.startswith("move_") and v in roles}
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return set()


def _require_idle_keyboard():
    key=next((vk for vk in range(8,255) if demo._down(vk)),None)
    if key is not None:
        group=("modifier" if key in _MODIFIER_KEYS else
               "movement" if key in (65,68,83,87,37,38,39,40) else
               "function" if 112<=key<=135 else "other")
        raise _Stop("사용자 키 입력이 해제되기를 기다립니다.",code="hands_off",
                    category="guard",detail="keyboard_"+group)


def _movement_cleanup(run,zone,bindings,created):
    try:
        _require_idle_keyboard()
        return ()
    except _Stop as exc:
        if exc.detail!="keyboard_movement" or run is None or _desktop_idle_seconds()<3.:
            raise
        owned=_interrupted_movement(run.log_path,zone,bindings,created)
        held={k for k in range(8,255) if demo._down(k)}
        if not held or not held.issubset(owned):
            raise
        return tuple(sorted(held))


def _guide_foreground():
    user=ctypes.windll.user32
    pid=ctypes.wintypes.DWORD()
    hwnd=user.GetForegroundWindow()
    return bool(hwnd and user.GetWindowThreadProcessId(ctypes.wintypes.HWND(hwnd),ctypes.byref(pid))
                and pid.value==os.getpid())


def _can_return_focus():
    return _desktop_idle_seconds()>=3. and _guide_foreground()


def _desktop_idle_seconds():
    class LastInput(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("ticks", ctypes.c_uint32)]
    value = LastInput()
    value.size = ctypes.sizeof(value)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(value)):
        return 0.
    return ((ctypes.windll.kernel32.GetTickCount() - value.ticks) & 0xffffffff) / 1000.


class FocusRetry:
    def __init__(self):
        self.next_try = 0.
        self.attempts = 0

    def recover(self, now, idle, cancel, attempt, check_foreground, *, immediate=False):
        if cancel.is_set():
            return False
        if not check_foreground():
            if not immediate and (idle < 3. or now < self.next_try):
                return False
            self.attempts += 1
            self.next_try = now + min(15., 2. * self.attempts)
            attempt()
            if cancel.is_set() or not check_foreground():
                return False
        self.next_try = 0.
        self.attempts = 0
        return True


def _activate_game(controller, target, *, cancel=None, retry=False):
    hwnd, pid, created = target
    if created is None or controller.game_target() != (hwnd, pid):
        raise demo._End("target_changed")
    demo._verify(target)
    demo._guard()
    _hands_off()
    if not (retry and _can_return_focus()):
        _require_idle_keyboard()
    if cancel is not None and cancel.is_set():
        return False
    try:
        if controller.FocusRecovery.restore(
            ctypes.windll.user32,
            ctypes.windll.kernel32.GetCurrentThreadId(),
            ctypes.wintypes.HWND(hwnd),
        ):
            return True
        if not retry or _desktop_idle_seconds() < 3. or (cancel is not None and cancel.is_set()):
            return False
        import pythoncom
        from win32com.client import Dispatch
        pythoncom.CoInitialize()
        try:
            app = Dispatch("WScript.Shell")
            if controller.game_target() != (hwnd, pid) or (cancel is not None and cancel.is_set()):
                return False
            demo._verify(target)
            demo._guard()
            _hands_off()
            _require_idle_keyboard()
            if _desktop_idle_seconds() >= 3.:
                app.AppActivate(int(pid))
            return demo._target(target) == target
        finally:
            pythoncom.CoUninitialize()
    except (demo._End, _Stop):
        raise
    except Exception:
        return False


def _mouse_down():
    return any(demo._down(k) for k in _MOUSE_KEYS)


def _modifier_down():
    return any(demo._down(k) for k in _MODIFIER_KEYS)


def _flag_text(path):
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip().upper()
    except OSError:
        return ""


def _write_json_retry(
    bot,
    path,
    data,
    cancel,
    *,
    code,
    message,
    category="worker",
    stop_label="가이드 AI를 중지했습니다.",
    mode_label="가이드 AI",
):
    for delay in (0.0, 0.005, 0.01, 0.02):
        if delay:
            if cancel.is_set():
                raise _cancel_stop(cancel, stop_label, mode_label)
            if demo._down(27):
                raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
            cancel.wait(delay)
        if bot.write_json_safe(path, data):
            return
    raise _Stop(message, code=code, category=category, detail=Path(path).name)


def _is_cooldown_result(result):
    if not isinstance(result, dict):
        return False
    if result.get("emergencyStopped") or result.get("nativeFatal"):
        return False
    if result.get("cooldown") is True:
        return True
    skipped = str(result.get("skipped") or "").strip().lower()
    err = str(result.get("error") or "").strip().lower()
    return skipped == "cooldown" or err == "cooldown"


def _is_valid_idle_prediction(prediction):
    if not isinstance(prediction, dict):
        return False
    keys = prediction.get("keys")
    if not isinstance(keys, list) or len(keys) != 0:
        return False
    conf = prediction.get("confidence")
    if type(conf) not in (int, float) or not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
        return False
    cursor = prediction.get("cursor")
    if not isinstance(cursor, (list, tuple)) or len(cursor) != 2:
        return False
    u, v = cursor
    if type(u) not in (int, float) or type(v) not in (int, float):
        return False
    if not (math.isfinite(u) and math.isfinite(v)):
        return False
    return 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0


def _actions_in_cooldown(actions, now):
    ready = getattr(actions, "_ready", None)
    if not isinstance(ready, dict):
        return False
    for until in ready.values():
        if type(until) in (int, float) and math.isfinite(until) and now < until:
            return True
    return False


def _feedback_opportunity_ready(feedback):
    if feedback is None:
        return False
    if not callable(getattr(feedback, "offer_opportunity", None)):
        return False
    if getattr(feedback, "enabled", True) is False:
        return False
    if getattr(feedback, "legacy", False) is True:
        return False
    done = getattr(feedback, "done", None)
    if done is not None and callable(getattr(done, "is_set", None)) and done.is_set() is True:
        return False
    used = getattr(feedback, "_opp_used", None)
    budget = getattr(feedback, "opportunity_budget", None)
    if type(used) is int and type(budget) is int and used >= budget:
        return False
    return True


def _tracker_float(tracker, attr, default, *, low, high):
    val = getattr(tracker, attr, None)
    if type(val) in (int, float) and math.isfinite(val):
        return min(high, max(low, float(val)))
    return default


def _tracker_has_evidence(tracker):
    for attr in ("_evade_start", "_attack_start", "_move_start"):
        val = getattr(tracker, attr, None)
        if type(val) in (int, float) and math.isfinite(val):
            return True
    return False


def _build_opportunity_tracker(panel_veto):
    try:
        from . import vision_opportunity as _vision_opportunity
    except Exception:
        return None
    tracker_cls = getattr(_vision_opportunity, "OpportunityTracker", None)
    if not callable(tracker_cls):
        return None
    try:
        return tracker_cls(panel_veto=panel_veto)
    except TypeError:
        try:
            return tracker_cls()
        except Exception:
            return None
    except Exception:
        return None


def _backoff_delay(streak, *, cap=2.0):
    return min(cap, 0.2 * (2 ** min(5, max(0, streak - 1))))


def _end_message_and_category(exc):
    code = str(exc)
    if code in _END_META:
        category, message = _END_META[code]
        return code, category, message
    return code or "screen_error", "guard", demo._MESSAGES.get(code, "게임 화면 확인 실패")


def run(
    root: Path,
    cancel: threading.Event,
    status: Callable[[str], None],
    *,
    preview: bool,
    practice: bool = False,
    expected_files=None,
) -> str:
    if not _lock.acquire(False):
        return "가이드 AI가 이미 실행 중입니다."
    diag = None
    try:
        root_path = Path(root)
        valid_mode = type(preview) is bool and type(practice) is bool
        diag = _SessionDiag(
            root_path,
            preview=preview if type(preview) is bool else False,
            practice=practice if type(practice) is bool else False,
        )
        stop_label = "연습 AI를 중지했습니다." if practice is True else "가이드 AI를 중지했습니다."
        mode_label = "미리보기" if preview is True else ("연습 AI" if practice is True else "가이드 AI")
        if cancel.is_set():
            code, cancel_reason, category, msg = _cancel_meta(cancel, stop_label, mode_label)
            if category:
                diag.fail(code, msg, category=category, cancel_reason=cancel_reason)
            else:
                diag.finish(code, msg, cancel_reason=cancel_reason)
            return msg
        if not valid_mode:
            msg = "잘못된 실행 모드입니다."
            diag.fail("invalid_mode", msg, category="guard")
            return msg
        if preview and practice:
            msg = "미리보기와 연습 플레이는 동시에 실행할 수 없습니다."
            diag.fail("invalid_mode", msg, category="guard")
            return msg
        folder = root_path.parent / "vision-policy"
        if not (folder / "candidate.pt").is_file():
            msg = "학습된 후보 모델이 없습니다."
            diag.fail("missing_model", msg, category="guard")
            return msg
        bridge = _bridge()
        files = (folder / "candidate.pt", folder / "metrics.json")
        baseline = demo._flags(files)
        snapshot = _file_snapshot(files)
        if snapshot is None:
            msg = "모델 파일을 읽을 수 없어 시작할 수 없습니다."
            diag.fail("model_corrupt", msg, category="guard")
            return msg
        if isinstance(snapshot, tuple) and snapshot and isinstance(snapshot[0], tuple) and len(snapshot[0]) >= 4:
            diag.set_model_id(snapshot[0][3])
        if expected_files is not None and snapshot != expected_files:
            msg = "모델 파일이 변경되어 시작할 수 없습니다."
            diag.fail("model_changed", msg, category="guard")
            return msg
        if not preview:
            if practice:
                if bridge.model_ready(folder) is True:
                    msg = "검증을 통과한 모델은 일반 AI 플레이로 실행하세요."
                    diag.fail("model_already_ready", msg, category="guard")
                    return msg
                if bridge.practice_ready(folder) is not True:
                    msg = "연습 플레이할 유효한 후보 모델이 필요합니다."
                    diag.fail("practice_not_ready", msg, category="guard")
                    return msg
            elif bridge.model_ready(folder) is not True:
                msg = "검증을 통과해 승인된 모델이 필요합니다."
                diag.fail("model_not_ready", msg, category="guard")
                return msg
        if demo._flags(files) != baseline or _file_snapshot(files) != snapshot:
            msg = "모델 파일이 변경되어 시작할 수 없습니다."
            diag.fail("model_changed", msg, category="guard")
            return msg
        diag.stage_ok("preflight")
        _current_diag.value = diag
        try:
            with ExitStack() as stack:
                _play(
                    stack,
                    root_path,
                    cancel,
                    status,
                    preview,
                    bridge,
                    files,
                    baseline,
                    practice=practice,
                    expected_snapshot=snapshot,
                    verify_readiness=True,
                )
        finally:
            _current_diag.value = None
        if not diag.finalized:
            if cancel.is_set():
                code, cancel_reason, category, msg = _cancel_meta(cancel, stop_label, mode_label)
                if category:
                    diag.fail(code, msg, category=category, cancel_reason=cancel_reason)
                else:
                    diag.finish(code, msg, cancel_reason=cancel_reason)
                return msg
            diag.finish("stopped", stop_label)
        return diag.reason or stop_label
    except _Stop as exc:
        msg = str(exc)
        if diag is not None and not diag.finalized:
            if exc.category:
                diag.fail(
                    exc.code,
                    msg,
                    category=exc.category,
                    detail=exc.detail,
                    cancel_reason=exc.cancel_reason,
                )
            else:
                diag.finish(exc.code, msg, detail=exc.detail, cancel_reason=exc.cancel_reason)
        return msg
    except demo._End as exc:
        code, category, detail_msg = _end_message_and_category(exc)
        prefix = "연습 AI 중지  " if practice is True else "가이드 AI 중지  "
        msg = prefix + detail_msg
        if diag is not None and not diag.finalized:
            diag.fail(code, msg, category=category, detail=getattr(exc, "detail", ""))
        return msg
    except Exception as exc:
        prefix = "연습 AI 중지  " if practice is True else "가이드 AI 중지  "
        msg = f"{prefix}{type(exc).__name__}"
        if diag is not None and not diag.finalized:
            diag.fail("exception", msg, category="guard", detail=type(exc).__name__)
        return msg
    finally:
        if diag is not None:
            diag.close()
        _lock.release()


def _finish_health(bot, read):
    for path in (bot.STREAM_STATUS_FILE, bot.STATUS_FILE):
        data = read(path)
        if data.get("pid") == os.getpid() and data.get("mode") == "vision":
            bot.write_json_safe(path, dict(data, running=False))


def _shutdown(session, bot, read):
    try:
        session.stop(reason="vision_end")
    finally:
        try:
            session.close_children()
        finally:
            proc = session.worker
            if proc and proc.poll() is None:
                if read(bot.WORKER_FILE).get("pid") == proc.pid:
                    bot.call_worker("shutdown")
                try:
                    proc.wait(2)
                except subprocess.TimeoutExpired:
                    proc.terminate()


def _play_bindings(text):
    from . import skill_bar
    mode, moves = skill_bar.movement_bindings(text)
    _require(
        mode == "wasd" and moves == dict(up="W", left="A", down="S", right="D"),
        "WASD 이동 키 설정이 확인되지 않아 중지했습니다.",
        code="bindings_wasd",
        category="bindings",
    )
    parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
    try:
        parser.read_string(text)
        active = parser["WASD_ACTION_KEYS"]
    except (configparser.Error, KeyError):
        raise _Stop("WASD 키 설정 항목을 읽지 못해 중지했습니다.", code="bindings_parse", category="bindings")
    bindings = {ord(key): "move_"+direction for direction, key in moves.items()}
    slots = {}
    owners = {}
    for name, raw in active.items():
        match = re.fullmatch(r"([0-9]+)(?:[ 	]+([0-9]+))?", raw)
        _require(match is not None, "키 설정 형식이 올바르지 않아 중지했습니다.", code="bindings_format", category="bindings")
        code = int(match[1])
        if int(match[2] or 0):
            continue
        owners.setdefault(code, []).append(name)
        skill = re.fullmatch(r"use_bound_skill([1-8])", name)
        if name == "use_bound_skill1" and code == 1:
            bindings[1] = "mouse_left"
        elif skill and (code == 2 or (code == 5 and skill[1] == "2") or 48 <= code <= 57 or 65 <= code <= 90):
            slot = int(skill[1])
            action = "mouse_right" if code == 2 else f"skill_{slot}"
            slots[action] = slot
            bindings[code] = action
        elif name == "use_dodge_roll" and (code == 32 or 65 <= code <= 90):
            bindings[code] = "dodge"
    for code in bindings:
        shared_space = (code == 32 and set(owners[code]) == {"use_dodge_roll", "close_panels"}
                        and active["use_dodge_roll"] == active["close_panels"] == "32")
        _require(
            len(owners[code]) == 1 or shared_space,
            "중복 할당된 키 충돌이 감지되어 중지했습니다.",
            code="bindings_conflict",
            category="bindings",
        )
    return bindings, slots


def _is_mock_object(obj):
    if type(obj).__module__ != "unittest.mock":
        return False
    from unittest.mock import NonCallableMock
    return isinstance(obj, NonCallableMock)


def _is_hex32(value):
    return type(value) is str and len(value) == 32 and all(ch in _HEX_LOWER_CHARS for ch in value)


def _valid_vision_hold_attack(attack):
    if type(attack) is not str:
        return False
    if attack in ("", "right"):
        return True
    return attack.startswith("channel:") and len(attack) == 9 and attack[8] in _APPROVED_CHANNEL_KEYS


class _WalkWire:
    def __init__(self, exam):
        self.exam = exam
        self.last_seq = {}
        self.source = None
        self.frame = None

    def interrupt(self):
        self.frame = None
        try:
            self.exam.interrupt()
        except Exception:
            pass

    def begin(self, frame, zone_key, zone_kind, after, base, source=None):
        if self.source != source:
            self.interrupt()
            self.source = source
        self.frame = frame
        self.zone = dict(zone_key=zone_key, zone_kind=zone_kind)
        self.after = after
        self.base = base
        self.keys = list(base.get("keys") or [])
        self.calls = []
        try:
            self.exam.observe(frame, **self.zone, now=after)
        except Exception:
            self.interrupt()

    def record(self, action, params, result, now):
        if self.frame is not None:
            self.calls.append((action, params, result, now))

    def finish(self, actions, pred, candidate, approved, *, validated=None):
        if self.frame is None:
            return
        try:
            if not approved:
                self.interrupt()
                return
            if getattr(actions, "last_hold_was_keep", False) and not self.calls:
                if isinstance(self.zone, dict) and hasattr(self.exam, "touch_keep"):
                    self.exam.touch_keep((self.zone.get("zone_key", ""), self.zone.get("zone_kind", "")), self.after)
                return
            if len(self.calls) != 1:
                self.interrupt()
                return
            action, params, result, now = self.calls[0]
            keys = pred["keys"]
            if candidate is None:
                matched = pred is self.base and keys == self.keys
            else:
                matched = (pred is candidate["pred"] and keys == candidate["keys"]
                           and params.get("direction") == candidate["dir"])
            owner = actions.owner
            seq = params.get("seq")
            if not (
                matched and all(k in _MOVE_KEYS for k in self.keys)
                and action == "vision_hold" and _valid_vision_hold_params(params)
                and params["direction"] and params["attack"] == ""
                and params["owner"] == owner and seq > self.last_seq.get(owner, 0)
                and sorted(keys) == sorted(_vision_hold_labels(params, {}))
                and isinstance(result, dict) and result.get("ok") is True
                and result.get("owner", owner) == owner
                and type(result.get("seq")) is int and result["seq"] == seq
                and result.get("direction") == params["direction"] and result.get("attack") == ""
                and not _is_cooldown_result(result)
                and not any(result.get(k) for k in ("error", "skipped", "vetoed", "dropped", "redirected", "stale", "cooldown", "interrupted"))
                and 0 <= now - self.after < _action_stale_limit_sec(mouse_curve_dispatched=False)
            ):
                self.interrupt()
                return
            frame = self.frame
            if validated is not None:
                frame, captured = validated
                if not self.after < captured <= now:
                    self.interrupt()
                    return
                self.exam.observe(frame, **self.zone, now=captured)
            self.last_seq[owner] = seq
            self.exam.ack(frame, direction=params["direction"], **self.zone, seq=seq, now=now)
        except Exception:
            self.interrupt()
        finally:
            self.frame = None


def _valid_vision_hold_params(params):
    if not isinstance(params, dict):
        return False
    if set(params) != {"direction", "attack", "leaseMs", "seq", "owner"}:
        return False
    direction = params["direction"]
    attack = params["attack"]
    lease_ms = params["leaseMs"]
    seq = params["seq"]
    owner = params["owner"]
    return (
        type(direction) is str
        and direction in _CANONICAL_DIRECTIONS
        and _valid_vision_hold_attack(attack)
        and type(lease_ms) is int
        and (lease_ms == _VISION_HOLD_LEASE_MS
             or (attack.startswith("channel:") and 0 < lease_ms < _VISION_HOLD_LEASE_MS))
        and type(seq) is int
        and seq > 0
        and _is_hex32(owner)
    )


def _valid_vision_release_params(params):
    if not isinstance(params, dict):
        return False
    if set(params) != {"owner", "seq"}:
        return False
    return (
        _is_hex32(params["owner"])
        and type(params["seq"]) is int
        and params["seq"] > 0
    )


def _vision_hold_labels(params, bindings):
    if not isinstance(params, dict):
        return []
    labels = []
    direction = params.get("direction")
    if type(direction) is str and direction:
        for part in direction.split("+"):
            if part in ("up", "down", "left", "right"):
                labels.append("move_" + part)
    attack = params.get("attack")
    if attack == "right":
        labels.append("mouse_right")
    elif type(attack) is str and attack.startswith("channel:") and len(attack) == 9:
        key_label = bindings.get(ord(attack[8])) if isinstance(bindings, dict) else None
        if type(key_label) is str and _ACTION_KEY_RE.fullmatch(key_label):
            labels.append(key_label)
    return labels


def _sustained_step_fn(actions):
    if actions is None:
        return None
    if _is_mock_object(actions):
        fn = actions.__dict__.get("step_sustained")
        return fn if callable(fn) else None
    fn = getattr(actions, "step_sustained", None)
    return fn if callable(fn) else None


def _actions_holding(actions):
    if actions is None or _sustained_step_fn(actions) is None:
        return False
    return getattr(actions, "holding", False) is True


def _actions_held_keys(actions):
    if actions is None or _sustained_step_fn(actions) is None:
        return frozenset()
    raw = getattr(actions, "held_keys", None)
    if isinstance(raw, (set, frozenset, list, tuple)):
        return frozenset(k for k in raw if type(k) is str)
    return frozenset()


def _actions_held_attack(actions):
    if actions is None or _sustained_step_fn(actions) is None:
        return ""
    raw = getattr(actions, "held_attack", "")
    return raw if type(raw) is str else ""


def _actions_holding_right(actions):
    if not _actions_holding(actions):
        return False
    if "mouse_right" in _actions_held_keys(actions):
        return True
    return _actions_held_attack(actions) in ("right", "mouse_right")


def _hands_off(*, allow_right=False):
    mouse_keys = tuple(k for k in _MOUSE_KEYS if not (allow_right and k == 2))
    _require(
        not any(demo._down(k) for k in (*mouse_keys, *_MODIFIER_KEYS)),
        "사용자 키보드 또는 마우스 입력이 감지되어 대기합니다.",
        code="hands_off",
        category="guard",
    )


def _cursor_position():
    from ctypes.wintypes import POINT
    point = POINT()
    _require(
        ctypes.windll.user32.GetCursorPos(ctypes.byref(point)),
        "커서 위치를 확인할 수 없습니다.",
        code="cursor_pos_failed",
        category="guard",
    )
    return point.x, point.y


def _dispatch(call, lost, action, params, *, allow_own_right=False, allow_m4=False, hold_deadline=None,
              reservation=None):
    unsent = True
    try:
        _require(
            not lost.is_set(),
            "세션 보호 상태가 변경되어 입력을 중단했습니다.",
            code="dispatch_lost",
            category="guard",
        )
        _require(
            action in _DISPATCH_ACTIONS,
            "허용되지 않은 입력 동작이 차단되었습니다.",
            code="dispatch_invalid_action",
            category="guard",
        )
        _hands_off(allow_right=allow_own_right)
        if action == "click":
            _require(
                set(params) in (
                    {"button", "x", "y", "aimed", "holdMs"},
                    {"button", "x", "y", "aimed", "holdMs", "ctrl"},
                )
                and ((params["button"] in ("left", "right") and params["holdMs"] == 40)
                     or (allow_m4 and params["button"] == "x1" and params["holdMs"] == 45 and "ctrl" not in params))
                and params["aimed"] is True
                and ("ctrl" not in params or params["ctrl"] is True)
                and type(params["x"]) is type(params["y"]) is int,
                "클릭 매개변수 검증에 실패했습니다.",
                code="dispatch_invalid_click",
                category="guard",
            )
            _require(
                _cursor_position() == (params["x"], params["y"]),
                "커서 위치가 조준 좌표와 달라 클릭을 취소했습니다.",
                code="cursor_mismatch",
                category="guard",
            )
        elif action == "vision_hold":
            _require(
                _valid_vision_hold_params(params),
                "홀드 매개변수 검증에 실패했습니다.",
                code="dispatch_invalid_hold",
                category="guard",
            )
        elif action == "vision_release":
            _require(
                _valid_vision_release_params(params),
                "해제 매개변수 검증에 실패했습니다.",
                code="dispatch_invalid_release",
                category="guard",
            )
        _require(
            not lost.is_set(),
            "세션 보호 상태가 변경되어 입력을 중단했습니다.",
            code="dispatch_lost",
            category="guard",
        )
        if action=="vision_hold" and hold_deadline is not None and params["attack"].startswith("channel:"):
            remaining = min(params["leaseMs"],int((hold_deadline-time.monotonic())*1000))
            if remaining < 1:
                return {"ok":False,"vetoed":"channel_elapsed"}
            params = dict(params,leaseMs=remaining)
        unsent = False
        result = call(action, params)
        if not isinstance(result, dict):
            raise _Stop("입력 워커 응답 형식이 올바르지 않습니다.", code="worker_dispatch", category="worker")
        if result.get("emergencyStopped") or result.get("error") == "EMERGENCY_STOPPED":
            raise _Stop("긴급 중지가 감지되어 중지했습니다.", code="emergency_stop", category="guard")
        if result.get("nativeFatal"):
            raise _Stop("입력 워커 내부 오류가 발생했습니다.", code="worker_native_fatal", category="worker")
        if reservation is not None and action == "click":
            unsent = (not any(result.get(k) for k in ("clicks","interrupted","redirected","sent"))
                      and bool(result.get("vetoed") or result.get("skipped") or _is_cooldown_result(result)
                               or result.get("error") in ("GAME_NOT_FOREGROUND","OUTSIDE_GAME","STOPPED","NO_WINDOW")))
        if _is_cooldown_result(result):
            return result
        err = str(result.get("error") or "")
        if err == "GAME_NOT_FOREGROUND":
            raise _Stop("게임 창 포커스가 해제되어 대기합니다.", code="focus_lost", category="focus")
        if err == "AIM_CHANGED":
            raise _Stop("조준 위치가 변경되어 클릭을 취소했습니다.", code="aim_changed", category="guard")
        if err == "STOPPED":
            raise _Stop("워커 중지 신호가 감지되었습니다.", code="worker_stopped_flag", category="worker")
        _require(
            result.get("ok") is True and not err,
            "입력 워커 호출에 실패했습니다.",
            code="worker_dispatch",
            category="worker",
            detail=err,
        )
        if action == "vision_hold":
            _require(
                result.get("direction") == params["direction"]
                and result.get("attack") == params["attack"]
                and type(result.get("seq")) is int
                and result.get("seq") == params["seq"],
                "입력 워커 홀드 응답 검증에 실패했습니다.",
                code="worker_dispatch",
                category="worker",
            )
        return result
    except Exception:
        lost.set()
        raise
    finally:
        if unsent and reservation is not None and action == "click":
            reservation.cancel_unsent()


def _preserve_combat_combo_keys(chosen_keys, combo_keys, *, combo_active=False):
    """Preserve simultaneous [WASD move + mouse_right attack] combo on combat_rl kite_attack/reposition turns."""
    if not combo_active:
        return list(chosen_keys) if isinstance(chosen_keys, (list, tuple)) else chosen_keys
    if not isinstance(combo_keys, (list, tuple)):
        return list(chosen_keys) if isinstance(chosen_keys, (list, tuple)) else chosen_keys
    has_move = any(k in _MOVE_KEYS for k in combo_keys)
    has_right = "mouse_right" in combo_keys
    if has_move and has_right:
        return list(combo_keys)
    return list(chosen_keys) if isinstance(chosen_keys, (list, tuple)) else chosen_keys


def _should_trigger_atlas_hunt_return(atlas_controller) -> bool:
    """Allow automatic map-completion return portal only when entered via Atlas map device, not campaign direct_field_start."""
    if atlas_controller is None:
        return False
    last_reason = str(getattr(atlas_controller, "_last_reason", "") or "")
    if last_reason == "direct_field_start":
        return False
    try:
        snap = atlas_controller.snapshot()
        if isinstance(snap, dict) and str(snap.get("last_reason") or "") == "direct_field_start":
            return False
    except Exception:
        pass
    return True


def _should_attempt_ground_loot_pickup(
    *,
    pre_kind: str,
    combat_active: bool,
    now_mono: float,
    last_pickup_mono: float,
    cooldown_sec: float = 1.5,
    pure_vision_ai: bool = False,
) -> bool:
    """Attempt safe ground loot pickup in field/combat whenever not actively fighting and cooldown elapsed."""
    if pure_vision_ai:
        return False
    if pre_kind not in ("field", "combat"):
        return False
    if combat_active:
        return False
    return (float(now_mono) - float(last_pickup_mono)) >= float(cooldown_sec)


def _clear_aim(bot, frame, point, *, allow_ground_label=False):
    zones = bot.build_interaction_zones_bgr(frame)
    x, y = point
    for name, mask in (("aim_forbidden_zone", zones.forbidden), ("aim_waypoint_zone", zones.waypoint_mask)):
        _require(
            mask.shape == frame.shape[:2],
            "상호작용 차단 마스크 크기가 일치하지 않습니다.",
            code="aim_mask_shape",
            category="guard",
        )
        patch = mask[y-12:y+13, x-12:x+13]
        _require(
            patch.shape == (25, 25),
            "조준 좌표가 안전 영역 경계에 있어 보류했습니다.",
            code="aim_out_of_bounds",
            category="guard",
        )
        _require(
            not patch.any(),
            "상호작용 보호 구역 조준이 차단되었습니다.",
            code=name,
            category="guard",
        )
    attack_mask = getattr(zones, "attack_mask", None)
    if x >= 595 and attack_mask is not None and getattr(attack_mask, "shape", None) == frame.shape[:2]:
        patch = attack_mask[y-12:y+13, x-12:x+13]
        _require(
            patch.shape == (25, 25) and not patch.any(),
            "상호작용 보호 구역 조준이 차단되었습니다.",
            code="aim_forbidden_zone",
            category="guard",
        )
    if not allow_ground_label:
        _require(
            bot.ground_label_at(frame, point) is False,
            "바닥 아이템 이름표 조준이 차단되었습니다.",
            code="aim_ground_label",
            category="guard",
        )
    _require(
        bot.waypoint_destination(frame, point) is False,
        "웨이포인트 목적지 조준이 차단되었습니다.",
        code="aim_waypoint_dest",
        category="guard",
    )


def _confirmed(previous, point):
    return previous is not None and sum((a-b)**2 for a, b in zip(previous, point)) <= 32**2


class _ClickGate:
    def __init__(self, *, require_confirm: bool = False):
        self.require_confirm = bool(require_confirm)
        self.left_held = False
        self.no_click_streak = 0
        self.last_click = None
        self._left_anchor_sig = None
        self._left_locked = False
        self._left_progress_streak = 0
        self._left_action_progress = 0
        self._left_opportunity_confirmed = False
        self._last_left_rollback = None
        self.reset_pair()

    @property
    def has_confirmed_opportunity(self):
        return self._left_opportunity_confirmed

    def reset_pair(self):
        self.previous = None
        self.no_click_streak = 0

    def reset_no_click_streak(self):
        self.no_click_streak = 0

    def on_zone_change(self):
        self._left_anchor_sig = None
        self._left_locked = False
        self._left_progress_streak = 0
        self._left_action_progress = 0
        self._left_opportunity_confirmed = False
        self._last_left_rollback = None
        self.last_click = None

    def note_confirmed_opportunity(self):
        self._left_opportunity_confirmed = True
        if self._left_locked:
            self._left_locked = False
            self._left_anchor_sig = None
            self._left_progress_streak = 0
            self._left_action_progress = 0

    def observe_frame(self, frame_sig):
        if not self._left_locked or self._left_anchor_sig is None or frame_sig is None:
            return False
        mean_diff, changed_ratio = _frame_sig_metrics(self._left_anchor_sig, frame_sig)
        if (
            mean_diff is not None
            and changed_ratio is not None
            and mean_diff >= _LEFT_PROGRESS_MEAN_DIFF
            and changed_ratio >= _LEFT_PROGRESS_CHANGED_RATIO
        ):
            self._left_progress_streak += 1
            if self._left_progress_streak >= _LEFT_PROGRESS_SUSTAINED_FRAMES:
                self._left_locked = False
                self._left_anchor_sig = None
                self._left_progress_streak = 0
                self._left_action_progress = 0
                return True
        else:
            self._left_progress_streak = 0
        return False

    def observe_dispatched_action(self, labels):
        if not isinstance(labels, (list, tuple)) or not labels:
            return False
        if not any(isinstance(label, str) and label != "mouse_left" for label in labels):
            return False
        if not self._left_locked:
            return False
        self._left_action_progress += 1
        if self._left_action_progress >= _LEFT_PROGRESS_ACTION_COUNT:
            self._left_locked = False
            self._left_anchor_sig = None
            self._left_progress_streak = 0
            self._left_action_progress = 0
            return True
        return False

    def rollback_undispatched_left(self):
        snap = self._last_left_rollback
        self._last_left_rollback = None
        if snap is None:
            return
        prev_held, prev_last_click, prev_anchor, prev_locked, prev_opp = snap
        if not prev_locked:
            self.left_held = prev_held
            self.last_click = prev_last_click
            self._left_anchor_sig = prev_anchor
            self._left_locked = False
            self._left_progress_streak = 0
            self._left_action_progress = 0
            self._left_opportunity_confirmed = prev_opp

    def clear_left_rollback(self):
        self._last_left_rollback = None

    def observe_no_click(self, *, fresh=True, release_frames=_NO_CLICK_RELEASE_FRAMES):
        self.previous = None
        if not fresh:
            self.no_click_streak = 0
            return False
        self.no_click_streak += 1
        if self.left_held and self.no_click_streak >= release_frames:
            self.left_held = False
            self.no_click_streak = 0
            return True
        return False

    def evaluate(self, button, aim, *, frame_sig=None, record_click=True, keep_held_right=False):
        self._last_left_rollback = None
        previous = self.previous
        self.previous = (button, aim) if button else None
        if button != "mouse_left":
            self.left_held = False
            self.no_click_streak = 0
        else:
            self.no_click_streak = 0
        if not button:
            return True, ""
        if keep_held_right and button == "mouse_right":
            if frame_sig is not None and record_click:
                self.last_click = (button, aim, frame_sig, 1)
            return True, ""
        if not self.require_confirm:
            if frame_sig is not None and record_click:
                self.last_click = (button, aim, frame_sig, 1)
            return True, ""
        if not previous or previous[0] != button:
            return False, "click_unconfirmed_first"
        if not _confirmed(previous[1], aim):
            return False, "click_unconfirmed_aim_shift"
        if self.left_held:
            return False, "click_left_held"
        if button == "mouse_left":
            if frame_sig is not None and self._left_locked:
                return False, "click_static_repeat"
            if record_click:
                self._last_left_rollback = (
                    self.left_held,
                    self.last_click,
                    self._left_anchor_sig,
                    self._left_locked,
                    self._left_opportunity_confirmed,
                )
                self.left_held = True
                if frame_sig is not None:
                    self._left_anchor_sig = frame_sig
                    self._left_locked = True
                    self._left_progress_streak = 0
                    self._left_action_progress = 0
                    self._left_opportunity_confirmed = False
                    self.last_click = (button, aim, frame_sig, 1)
            return True, ""
        if frame_sig is not None and self.last_click is not None:
            last_btn, last_aim, last_sig, static_count = self.last_click
            diff = _frame_sig_diff(last_sig, frame_sig)
            if (
                last_btn == button
                and _confirmed(last_aim, aim)
                and diff is not None
                and diff <= _STATIC_FRAME_DIFF_THRESHOLD
            ):
                if static_count >= _MAX_STATIC_RIGHT_CLICKS:
                    return False, "click_static_repeat"
                if record_click:
                    self.last_click = (button, aim, last_sig, static_count + 1)
            elif record_click:
                self.last_click = (button, aim, frame_sig, 1)
        elif frame_sig is not None and record_click:
            self.last_click = (button, aim, frame_sig, 1)
        return True, ""

    def accept(self, button, aim):
        ok, _ = self.evaluate(button, aim)
        return ok


def _skill_role_for_name(name, meta):
    if not isinstance(name, str) or not name:
        return "unknown"
    entry = meta.get(name) if isinstance(meta, dict) else None
    if isinstance(entry, (tuple, list)) and len(entry) >= 2 and isinstance(entry[1], str) and entry[1]:
        return entry[1]
    if name == "Escape_Shot":
        return "retreat"
    return "unknown"


def _resolve_role_by_key(frame, keys, slots):
    from . import skill_bar
    if not isinstance(keys, (list, tuple)) or not isinstance(slots, dict):
        return {}
    roles = {}
    meta = None
    for action in keys:
        if not isinstance(action, str) or action not in slots or action in roles:
            continue
        slot = slots[action]
        if type(slot) is not int or not (1 <= slot <= 8):
            continue
        name = skill_bar.identify(frame, slot)
        if not isinstance(name, str) or not name:
            roles[action] = "unknown"
            continue
        if meta is None:
            cat = skill_bar.catalog()
            meta = cat[1] if isinstance(cat, tuple) and len(cat) >= 2 and isinstance(cat[1], dict) else {}
        roles[action] = _skill_role_for_name(name, meta)
    return roles


def _score_skill(frame, action, slot, bindings):
    from . import skill_bar
    if action == "skill_4" and slot == 4 and bindings.get(81) == action and skill_bar.weapon_q(frame):
        return "weapon_q", "buff"
    name = skill_bar.identify(frame,slot)
    if action == "skill_2" and bindings.get(5) == action:
        return (name,"buff") if name == "Ice-Tipped_Arrows" else (None,"unknown")
    role = _skill_role_for_name(name,skill_bar.catalog()[1])
    if role == "buff" and name != "Barrage":
        return None,"unknown"
    return name,role


def _score_skill_frame(frame,raw):
    if raw is None or raw.shape[:2]==(576,960):
        return frame
    import cv2
    return cv2.resize(raw,(960,576),interpolation=cv2.INTER_AREA)


def _score_controls(frame,bindings,slots):
    controls = {k:"" for k in bindings.values() if k not in slots}
    if bindings.get(1) == "mouse_left":
        from . import skill_bar
        if skill_bar.identify(frame,1) == "Freezing_Mark":
            controls["mouse_left"] = "Freezing_Mark"
    for action,slot in slots.items():
        name,role = _score_skill(frame,action,slot,bindings)
        if name and role in ("primary","channel","area","retreat","buff"):
            controls[action] = name
    return controls


def _verify_attacks(frame, keys, slots, *, expected="", bindings=None):
    from . import skill_bar
    verified = {}
    for action in keys:
        if expected == "Freezing_Mark":
            _require(action=="mouse_left" and bindings and bindings.get(1)==action and
                     skill_bar.identify(frame,1)=="Freezing_Mark",
                     "징표 슬롯을 확인할 수 없습니다.",code="unverified_attack_slot",category="guard")
            verified[action] = "mark"
            continue
        if action in slots:
            if expected and bindings is not None:
                name,role = _score_skill(frame,action,slots[action],bindings)
                _require(name==expected and role in ("primary","area","channel","retreat","buff"),
                         "선택한 스킬이 바뀌어 입력을 보류했습니다.",code="unverified_attack_slot",category="guard")
                verified[action]=role
                continue
            name = skill_bar.identify(frame, slots[action])
            if name == "Escape_Shot":
                verified[action] = "retreat"
                continue
            role = ""
            if name:
                cat = skill_bar.catalog()
                meta = cat[1] if isinstance(cat, tuple) and len(cat) >= 2 and isinstance(cat[1], dict) else {}
                entry = meta.get(name)
                if isinstance(entry, (tuple, list)) and len(entry) >= 2 and isinstance(entry[1], str):
                    role = entry[1]
            _require(
                bool(name) and role in ("primary", "area", "channel"),
                "공격 스킬 슬롯을 확인할 수 없어 입력을 보류했습니다.",
                code="unverified_attack_slot",
                category="guard",
                detail=f"{action}:{name or 'unknown'}",
            )
            verified[action] = role
    return verified


def _verify_aimed_attack(offer, rect, raw):
    from .vision_score_scene import aim_relation,overhead_bars
    left,top,width,height = rect
    x,y = offer.action.point
    wanted = left+round(x*width/960),top+round(y*height/576)
    _require(_cursor_position()==wanted,"조준이 끝나지 않아 공격을 보류합니다.",code="cursor_mismatch",category="guard")
    if getattr(offer,"boss_point",None):
        from .vision_enemy_focus import _braccus_body
        from .vision_score_run import health_bar
        import cv2
        frame = cv2.resize(raw,(960,576),interpolation=cv2.INTER_AREA) if raw is not None else None
        header = health_bar(frame)
        body = _braccus_body(frame,header[1]) if header and header[0][0]<80 else None
        _require(body is not None and abs(body-complex(*offer.boss_point))<16,
                 "보스 위치를 다시 확인합니다.",code="aim_changed",category="guard")
        return
    if offer.skill_name not in ("Ice_Shot","Snipe","Freezing_Mark","weapon_q"):
        return
    _require(bool(offer.bars),"공격 대상 위치를 다시 확인합니다.",code="aim_changed",category="guard")
    prior = [bar for bar in offer.bars if aim_relation(offer.action,(bar,))]
    current = [bar for bar in overhead_bars(raw) if len(prior) == 1 and math.dist(prior[0][:2], bar[:2]) <= 32]
    _require(len(prior)==len(current)==1,
             "조준한 적을 다시 확인합니다.",code="aim_changed",category="guard")


def _verify_sustained_hold_role(params, eff_keys, bindings, slots, verified_roles):
    if not isinstance(params, dict):
        return
    key_set = set(eff_keys) if isinstance(eff_keys, (list, tuple)) else set()
    direction = params.get("direction")
    if type(direction) is str and direction:
        for part in direction.split("+"):
            _require(
                ("move_" + part) in key_set,
                "예측되지 않은 이동 홀드 명령이 차단되었습니다.",
                code="unverified_attack_slot",
                category="guard",
            )
    attack = params.get("attack")
    if attack == "right":
        _require(
            "mouse_right" in key_set
            and "mouse_right" in slots
            and verified_roles.get("mouse_right") in ("primary", "channel"),
            "우클릭 홀드 가능 스킬이 확인되지 않아 입력을 보류했습니다.",
            code="unverified_attack_slot",
            category="guard",
        )
    elif type(attack) is str and attack.startswith("channel:") and len(attack) == 9:
        logical = bindings.get(ord(attack[8])) if isinstance(bindings, dict) else None
        _require(
            type(logical) is str
            and logical in key_set
            and logical in slots
            and verified_roles.get(logical) == "channel",
            "채널링 스킬이 확인되지 않아 홀드를 보류했습니다.",
            code="unverified_attack_slot",
            category="guard",
        )


def _build_combat_exam_observation(scene, score_run, decision):
    bars_now = tuple(scene.bars) if scene and getattr(scene, "bars", None) else ()
    bar_count = len(bars_now)
    count = max(bar_count, int(score_run.enemy > 0))
    if bars_now:
        near_bar = min(bars_now, key=lambda b: abs(b[0] - 480) + abs(b[1] - 288))
        perf_target_xy = (round(near_bar[0] / 960.0, 4), round(near_bar[1] / 576.0, 4))
    elif (
        count > 0
        and decision is not None
        and isinstance(decision.action.point, (tuple, list))
        and len(decision.action.point) >= 2
    ):
        perf_target_xy = (
            round(decision.action.point[0] / 960.0, 4),
            round(decision.action.point[1] / 576.0, 4),
        )
    else:
        perf_target_xy = None
    return count, bar_count, perf_target_xy


def _build_combat_exam_ack_metrics(scene):
    ack_bars = len(scene.bars) if scene and getattr(scene, "bars", None) else 0
    return ack_bars, bool(ack_bars > 0), max(1, ack_bars)


def _score_walk_zone_key(perf_zone_name, instance_key):
    return str(perf_zone_name or "").strip() or str(instance_key or "").strip()


def _record_session_exception(root_dir, exc, tb_text):
    exc_name = type(exc).__name__
    trimmed_tb = str(tb_text or "").strip()[-4000:]
    loc = ""
    matches = re.findall(r'File "([^"]+)", line (\d+)', trimmed_tb)
    if matches:
        fname, lineno = matches[-1]
        loc = f" @ {Path(fname).name}:{lineno}"
    msg = str(exc).strip()
    detail = f"{exc_name}: {msg}{loc}" if msg else f"{exc_name}{loc}"
    detail = detail[:300]
    if root_dir is not None:
        try:
            log_path = Path(root_dir) / "session_exception.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[{stamp}] {detail}\n{trimmed_tb}\n\n")
        except Exception:
            pass
    return detail


def _score_decision(run,frame,**context):
    import cv2
    try:
        return run.offer(frame,**context)
    except (ValueError,ArithmeticError,cv2.error) as error:
        raise _Stop("현재 화면 판단을 다시 시도합니다.",code="score_frame_invalid",
                    category="guard",detail=type(error).__name__) from error


def _score_frame_barrier(previous,now,completed):
    return max(previous,completed,now-.016)


def _score_aim_safe(bot,frame,point,right,panel_veto,*,pool=None,check=None):
    from . import vision_ranged
    from concurrent.futures import wait
    from ui_header_detector import frame_headers
    def target():
        if right:
            return vision_ranged.check_target_safe(frame,bot,point)
        _clear_aim(bot,frame,point)
        return True,""
    task=pool.submit(target) if pool else None
    try:
        with frame_headers(frame):
            if check:
                check(frame)
            if right:
                ok,reason=vision_ranged.check_screen_safe(frame,bot,panel_veto=panel_veto)
                if not ok:
                    return False,reason
        return task.result() if task else target()
    finally:
        if task and not task.done():
            wait((task,))


def _attach_hideout_atlas_check(observed, progress):
    from dataclasses import replace
    flags = ("atlas_check_available", "atlas_checked") if getattr(progress, "checked", False) else ("atlas_check_available",)
    extra = tuple(flag for flag in flags if flag not in observed.signals)
    return replace(observed, signals=observed.signals + extra) if extra else observed


def _score_map_scene(scene, frame, raw, guard, bot, now, detail, panel_veto, *, fresh=False):
    from dataclasses import replace
    from .vision_score_scene import has_tab_overlay_map
    if guard is None:
        return scene
    if (scene is None or raw is None or detail or scene.screen not in ("field","hideout")
            or (scene.screen=="hideout" and not scene.inventory_closed)
            or (panel_veto is not None and panel_veto(frame))):
        guard.reset_streak()
        return scene
    if has_tab_overlay_map(raw):
        guard.reset_streak()
        return replace(scene,signals=scene.signals+("tab_map_visible",))
    if guard.can_open(bot.count_tab_overlay_wall_pixels_bgr(frame),now,fresh=fresh):
        return replace(scene,signals=scene.signals+("tab_map_closed",))
    return scene


def _should_probe_tab_map_in_hideout(
    scene,
    raw_frame,
    *,
    private_hub: bool,
    need_supply: bool,
    overlay_open_fn=None,
) -> bool:
    if scene is None or getattr(scene, "screen", None) != "hideout":
        return False
    if raw_frame is None or overlay_open_fn is None:
        return False
    if not getattr(scene, "inventory_closed", False):
        return False
    visible = {t.name for t in getattr(scene, "targets", ())}
    if "device" in visible or "ring" in visible:
        return False
    if not private_hub and "waypoint" in visible:
        return False
    if private_hub and need_supply and "stash" in visible:
        return False
    if getattr(scene, "offset", None) is not None or getattr(scene, "supply_offset", None) is not None:
        return False
    if overlay_open_fn(raw_frame):
        return False
    return True


def _maybe_toggle_tab_overlay_map(
    *,
    pure_vision_ai: bool,
    zone_kind: str,
    screen_check_exc,
    panel_veto,
    frame,
    after: float,
    tab_map_guard,
    bot,
    diag,
    score_scene=None,
    raw_frame=None,
    private_hub: bool = False,
    need_supply: bool = False,
    overlay_open_fn=None,
) -> Optional[str]:
    if tab_map_guard is None:
        return None

    def reset_streak() -> None:
        fn = getattr(tab_map_guard, "reset_streak", None)
        if callable(fn):
            fn()

    if (
        not pure_vision_ai
        or screen_check_exc is not None
        or (panel_veto is not None and panel_veto(frame))
        or not callable(getattr(bot, "count_tab_overlay_wall_pixels_bgr", None))
    ):
        reset_streak()
        return None
    if zone_kind in ("field", "combat"):
        if score_scene is not None and getattr(score_scene, "screen", None) != "field":
            reset_streak()
            return None
    elif zone_kind == "hideout":
        if score_scene is None or raw_frame is None:
            reset_streak()
            return None
        if overlay_open_fn is None:
            try:
                from .vision_score_scene import has_tab_overlay_map as overlay_open_fn
            except Exception:
                reset_streak()
                return None
        try:
            should_probe = _should_probe_tab_map_in_hideout(
                score_scene,
                raw_frame,
                private_hub=private_hub,
                need_supply=need_supply,
                overlay_open_fn=overlay_open_fn,
            )
        except Exception:
            reset_streak()
            return None
        if not should_probe:
            reset_streak()
            return None
    else:
        reset_streak()
        return None
    try:
        wall_px = bot.count_tab_overlay_wall_pixels_bgr(frame)
        action = tab_map_guard.evaluate(wall_px, after)
        if action in ("open", "restore"):
            tab_res = bot.call_worker("press_key", {"keys": "tab", "holdMs": 45})
            if isinstance(tab_res, dict) and tab_res.get("ok"):
                diag.record_input("press_key", duration_ms=45)
                diag.record_gate(
                    "tab_overlay_map_restore"
                    if action == "restore"
                    else "tab_overlay_map_open"
                )
                return action
    except Exception:
        reset_streak()
    return None


def _score_ui(offer, shot, view, send, *, frames=None):
    from .vision_score_scene import options, tracked_point
    action = offer.action
    point = action.point
    landmark = (offer.screen=="hideout" and action.kind=="click" and action.label in ("device","stash","supply_vendor"))

    def visible(*, before_aim=False):
        nonlocal point
        scene = view()
        if scene is None or scene.screen != offer.screen:
            return False
        if landmark and (not scene.inventory_closed or sum(t.name==action.label for t in scene.targets)!=1):
            return False
        current = options(scene, ())
        if point == action.point and action in current:
            return True
        if (landmark and action.label=="supply_vendor" and point!=action.point and "supply_seek_vendor" in scene.signals
                and any(c.label==action.label and c.kind==action.kind and c.point==point for c in current)):
            return True
        if before_aim and frames is not None:
            tracked = tracked_point(action, *frames(), scene)
            if tracked and any(c.label == action.label and c.kind == action.kind and c.point == tracked
                               for c in current):
                point = tracked
                return True
        radius = {"ring": 12, "waypoint": 5, "device": 5, "stash": 3, "hideout": 4, "revive": 4, "close": 3}.get(action.label)
        if action.kind != "click" or radius is None:
            return False
        return any(item.kind == action.kind and item.label == action.label
                   and math.dist(item.point, point) <= radius for item in current)

    if action.kind not in ("click", "hover", "transfer") or not visible(before_aim=True):
        return False
    l, t, w, h = shot["client"]
    for attempt in range(2):
        aimed=point
        x = l + round(w * point[0] / 960)
        y = t + round(h * point[1] / 576)
        if (action.kind=="transfer" and action.label=="buy_t1" and offer.screen=="vendor"
                and (shot.get("cursorX"),shot.get("cursorY"))==(x,y)):
            if _cursor_position()!=(x,y):
                return False
            break
        if send("mouse_curve", dict(x=x, y=y, duration=55)).get("ok") is not True:
            return False
        if action.kind == "hover":
            return True
        if not visible(before_aim=landmark and not attempt):
            return False
        if point==aimed:
            break
    else:
        return False
    params = dict(x=x, y=y, button="left", holdMs=40, aimed=True)
    if action.kind == "transfer":
        params["ctrl"] = True
    result = send("click", params)
    return (result.get("ok") is True and not _is_cooldown_result(result)
            and not any(result.get(k) for k in ("skipped", "redirected", "vetoed", "error")))


def _play(
    stack,
    root,
    cancel,
    status,
    preview,
    bridge,
    files,
    baseline,
    *,
    practice=False,
    expected_snapshot=None,
    verify_readiness=False,
):
    import psutil
    from . import controller, skill_bar
    from . import vision_io_core as bot

    root_path = Path(root)
    folder = files[0].parent
    diag = getattr(_current_diag, "value", None)
    if diag is None:
        diag = _SessionDiag(root_path, preview=preview, practice=practice)
        stack.callback(diag.close)
        diag.stage_ok("preflight")
    if expected_snapshot is None:
        expected_snapshot = _file_snapshot(files)
    if (
        isinstance(expected_snapshot, tuple)
        and expected_snapshot
        and isinstance(expected_snapshot[0], tuple)
        and len(expected_snapshot[0]) >= 4
    ):
        diag.set_model_id(expected_snapshot[0][3])

    read = controller.read
    from .vision_liveness import LivenessState
    frame_id_gen = itertools.count(1).__next__
    liveness = _build_liveness(root=root_path, controller=controller)
    emitter = _StatusEmitter(status)
    zone_tracker = _build_zone_tracker(root=root_path, controller=controller)
    session = None
    escape_thread = None
    overlay = None
    source = None
    user_seq = None
    actions = None
    panel_veto = None
    feedback = None
    live_trainer = None
    town_gate = None
    target = None
    our_teardown_flags = False
    ppo = None
    route_tracker = None
    route_scorer = None
    route_runtime = None
    route_map_obs = None
    route_decision_active = False
    atlas_controller = None
    trade_scorer = None
    npc_listing_ctrl = None
    trade_search_ctrl = None
    route_diag_meta = {
        "init_error": None,
        "obs_error": None,
        "obs_none": 0,
        "frame_shape": None,
        "last_skip_reason": None,
    }
    ppo_active = False
    quest_tail = None
    quest_source = None
    quest_time = None
    credited_quests = set()

    def interrupt_ppo(*, reset_quest=True):
        nonlocal ppo_active, quest_tail
        if reset_quest:
            quest_tail = None
        if ppo_active:
            ppo_active = False
            try:
                ppo.invalidate()
            except Exception:
                pass

    diag._walk_wire = None

    def interrupt_walk():
        if getattr(diag, "_walk_wire", None) is not None:
            diag._walk_wire.interrupt()

    def release_worker(action, params):
        interrupt_walk()
        interrupt_ppo()
        result = bot.call_worker(action, params)
        if action == "vision_release":
            diag.record_attack_response(getattr(session, "worker", None), action, params, result)
        return result

    def release_inputs():
        interrupt_walk()
        interrupt_ppo()
        if actions is not None:
            try:
                actions.release(release_worker)
            except Exception:
                pass

    def release_held_inputs():
        interrupt_walk()
        interrupt_ppo()
        if _actions_holding(actions):
            release_inputs()

    def raise_liveness_block(snap, *, for_window_call=False):
        release_held_inputs()
        diag.record_liveness(snap)
        if snap.state == LivenessState.GAME_HUNG:
            raise _Stop(
                "게임이 응답하지 않아 대기합니다.",
                code="game_hung",
                category="guard",
                detail=snap.reason_code,
            )
        if snap.state == LivenessState.FROZEN_SCREEN:
            raise _Stop(
                "게임 화면이 멈춰 복구를 기다립니다.",
                code="frozen_screen",
                category="guard",
                detail=snap.reason_code,
            )
        if snap.reason_code in ("target_pid_mismatch", "target_pid_reused"):
            raise _Stop(
                "게임 창 대상이 변경되어 중지했습니다.",
                code="target_changed",
                category="focus",
                detail=snap.reason_code,
            )
        if snap.reason_code in ("window_invalid", "invalid_target", "target_unbound"):
            raise _Stop(
                "게임 창이 일시적으로 준비 중이어서 복귀를 기다립니다.",
                code="game_unavailable",
                category="focus",
                detail=snap.reason_code,
            )
        if for_window_call and not snap.safe_for_window_calls:
            raise _Stop(
                "게임 응답 상태를 확인할 수 없어 대기합니다.",
                code="game_hung",
                category="guard",
                detail=snap.reason_code,
            )
        if snap.state == LivenessState.NO_FRAME:
            raise _Stop(
                "게임 화면 수신이 중단되어 복구합니다.",
                code="capture_no_frame",
                category="guard",
                detail=snap.reason_code,
            )
        raise _Stop(
            "게임 화면 복구를 확인하고 있습니다.",
            code="liveness_recovering",
            category="guard",
            detail=snap.reason_code,
        )

    def preflight_window_safe(cand_hwnd, cand_pid, cand_created=None):
        snap = liveness.preflight(cand_hwnd, cand_pid, cand_created)
        diag.record_liveness(snap)
        if snap.state == LivenessState.GAME_HUNG or not snap.safe_for_window_calls:
            raise_liveness_block(snap, for_window_call=True)
        return snap

    def handle_no_frame_liveness(shot_info):
        if not _is_short_no_frame(shot_info):
            return
        pre = liveness.preflight()
        diag.record_liveness(pre)
        if pre.state == LivenessState.GAME_HUNG or not pre.safe_for_window_calls:
            raise_liveness_block(pre, for_window_call=True)
        if pre.state in (LivenessState.FROZEN_SCREEN, LivenessState.RECOVERING):
            nf = liveness.observe(None, None, None)
            diag.record_liveness(nf)

    lost = threading.Event()
    lost_info = [None]
    sticky_stop = [None]
    vision_loot_evidence = None
    vision_portal_evidence = None
    vision_hideout_evidence = None

    def reset_aux_evidence():
        _reset_aux_evidence_instances(
            (vision_loot_evidence, vision_portal_evidence, vision_hideout_evidence)
        )

    stop_label = "연습 AI를 중지했습니다." if practice else "가이드 AI를 중지했습니다."
    mode_label = "미리보기" if preview else ("연습 AI" if practice else "가이드 AI")

    def record_lost(message, code, category, detail=""):
        release_held_inputs()
        reset_aux_evidence()
        if lost_info[0] is None:
            lost_info[0] = (message, code, category, detail)
        lost.set()

    def record_sticky(message, code, category, detail=""):
        release_held_inputs()
        if sticky_stop[0] is None:
            sticky_stop[0] = (message, code, category, detail)
        if town_gate is not None:
            try:
                town_gate.stop(code or "sticky_stop")
            except Exception:
                pass
        record_lost(message, code, category, detail)

    def clear_transient_lost():
        if sticky_stop[0] is None:
            lost_info[0] = None
            lost.clear()

    def verify_sticky_and_fatal(flags, initial, conflicts, external, config, settings, expected_bindings=None):
        if cancel.is_set():
            tag = _cancel_reason_tag(cancel)
            if tag == "unknown" and sticky_stop[0] is not None:
                msg, code, cat, det = sticky_stop[0]
                raise _Stop(msg, code=code, category=cat, detail=det)
            raise _cancel_stop(cancel, stop_label, mode_label)
        if demo._down(27):
            raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
        if sticky_stop[0] is not None:
            msg, code, cat, det = sticky_stop[0]
            raise _Stop(msg, code=code, category=cat, detail=det)
        for path in flags:
            if path.exists():
                text = _flag_text(path)
                if text:
                    code = "emergency_stop" if "EMERGENCY" in text else "nonempty_stop_flag"
                    raise _Stop(
                        "외부 긴급 중지 기록이 감지되어 중지했습니다." if code == "emergency_stop"
                        else "이전 중지 기록이 남아 있어 시작할 수 없습니다.",
                        code=code,
                        category="guard",
                        detail=path.name,
                    )
        if not our_teardown_flags:
            _require(
                demo._flags(flags) == initial,
                "중지 플래그가 변경되어 중지했습니다.",
                code="stop_flag_changed",
                category="guard",
            )
        _require(
            demo._flags(files) == baseline,
            "실행 중 모델 파일이 변경되어 중지했습니다.",
            code="model_changed",
            category="guard",
        )
        _require(
            demo._flags((config,)) == settings,
            "게임 키 설정 파일이 변경되어 중지했습니다.",
            code="bindings_changed",
            category="bindings",
        )
        for path in conflicts:
            if path.exists():
                raise _Stop(
                    "충돌하는 상태 파일이 남아 있어 중지했습니다.",
                    code="conflict_flag",
                    category="guard",
                    detail=path.name,
                )
        for path in (external, bot.STATUS_FILE, bot.STREAM_STATUS_FILE):
            data = read(path)
            if data.get("running") and data.get("pid") != os.getpid():
                other_pid = data.get("pid")
                _require(
                    other_pid and not psutil.pid_exists(other_pid),
                    "다른 자동 플레이 프로세스가 실행 중이어서 중지했습니다.",
                    code="external_running",
                    category="guard",
                    detail=path.name,
                )
        if expected_bindings is not None and not preview:
            if expected_snapshot is not None and _file_snapshot(files) != expected_snapshot:
                raise _Stop("실행 중 모델 파일이 변경되어 중지했습니다.", code="model_changed", category="guard")
            if verify_readiness:
                if practice:
                    if bridge.model_ready(folder) is True:
                        raise _Stop(
                            "검증을 통과한 모델은 일반 AI 플레이로 실행하세요.",
                            code="model_already_ready",
                            category="guard",
                        )
                    if bridge.practice_ready(folder) is not True:
                        raise _Stop(
                            "연습 플레이할 유효한 후보 모델이 필요합니다.",
                            code="practice_not_ready",
                            category="guard",
                        )
                elif bridge.model_ready(folder) is not True:
                    raise _Stop(
                        "검증을 통과해 승인된 모델이 필요합니다.",
                        code="model_not_ready",
                        category="guard",
                    )
            try:
                re_text = config.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                raise _Stop(
                    "POE2 키 설정 파일을 읽을 수 없어 중지했습니다.",
                    code="bindings_missing",
                    category="bindings",
                    detail=config.name,
                )
            if _play_bindings(re_text) != expected_bindings:
                raise _Stop("게임 키 설정 파일이 변경되어 중지했습니다.", code="bindings_changed", category="bindings")
        elif preview and expected_bindings == "preview" and expected_snapshot is not None:
            if _file_snapshot(files) != expected_snapshot:
                raise _Stop("실행 중 모델 파일이 변경되어 중지했습니다.", code="model_changed", category="guard")

    try:
        diag.stage("bindings", "키 설정 확인")
        config = _config_path(skill_bar)
        settings = demo._flags((config,))
        bindings = {}
        slots = {}
        if not preview:
            try:
                config_text = config.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                raise _Stop(
                    "POE2 키 설정 파일을 읽을 수 없어 중지했습니다.",
                    code="bindings_missing",
                    category="bindings",
                    detail=config.name,
                )
            bindings, slots = _play_bindings(config_text)
        diag.stage_ok("bindings")

        diag.stage("flags", "중지 플래그 점검")
        flags = (bot.STOP_FLAG, bot.OVERLAY_STOP_FLAG, bot.STREAM_STOP_FLAG)
        initial = demo._flags(flags)
        conflicts = (
            root_path / "resume_recording.json",
            controller.ROOT / "resume_play.flag",
            controller.ROOT / "panel_hold.flag",
            bot.PAUSE_FLAG,
        )
        external = Path.home() / ".gemini/antigravity/computer-use/reflex_bot_status.json"

        def check_fatal(*, deep=False):
            verify_sticky_and_fatal(
                flags,
                initial,
                conflicts,
                external,
                config,
                settings,
                expected_bindings=("preview" if preview else (bindings, slots)) if deep else None,
            )

        def reconcile_game_target(*, allow_initial_no_game=False):
            nonlocal target
            game = controller.game_target()
            if not game:
                if allow_initial_no_game and target is None:
                    raise demo._End("no_game")
                raise _Stop(
                    "게임 창이 일시적으로 준비 중이어서 복귀를 기다립니다.",
                    code="game_unavailable",
                    category="focus",
                )
            if target is None:
                return game
            hwnd, pid, created = target
            if game == (hwnd, pid):
                return game
            new_hwnd, new_pid = game
            if new_pid == pid:
                actual_created = _process_create_time(new_pid)
                if actual_created is not None and actual_created == created:
                    target = (new_hwnd, new_pid, created)
                    liveness.bind_target(new_hwnd, new_pid, created)
                    zone_tracker.bind_target(new_pid, created)
                    raise _Stop(
                        "게임 창이 변경되어 새 창으로 다시 연결합니다.",
                        code="window_replaced",
                        category="focus",
                    )
            raise _Stop(
                "게임 창 대상이 변경되어 중지했습니다.",
                code="target_changed",
                category="focus",
            )

        def check_target_foreground(candidate_target):
            try:
                return demo._target(candidate_target) == candidate_target
            except demo._End as exc:
                if str(exc) == "target_changed":
                    reconcile_game_target(allow_initial_no_game=False)
                    raise _Stop(
                        "게임 창 대상이 변경되어 중지했습니다.",
                        code="target_changed",
                        category="focus",
                    )
                raise

        def wait_cancellable(delay):
            end = time.monotonic() + delay
            while True:
                check_fatal(deep=False)
                remaining = end - time.monotonic()
                if remaining <= 0:
                    return
                if cancel.wait(min(0.05, remaining)):
                    raise _cancel_stop(cancel, stop_label, mode_label)

        def check(*, allow_mouse_release=False):
            check_fatal(deep=False)
            if lost.is_set():
                info = lost_info[0]
                if info is not None:
                    raise _Stop(info[0], code=info[1], category=info[2], detail=info[3])
                raise _Stop("세션 보호 상태가 변경되어 대기합니다.", code="lost_state", category="guard")
            try:
                _call_demo_guard(demo, atlas_controller)
            except demo._End:
                if demo._down(27):
                    raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard")
                raise
            if not preview:
                if allow_mouse_release:
                    _require(
                        not _modifier_down(),
                        "보조 키 입력이 감지되어 대기합니다.",
                        code="modifier_held",
                        category="guard",
                    )
                else:
                    _hands_off(allow_right=_actions_holding_right(actions))
            worker_pid = read(bot.WORKER_FILE).get("pid")
            if session is None:
                _require(
                    not worker_pid or not psutil.pid_exists(worker_pid),
                    "기존 입력 워커가 실행 중이어서 대기합니다.",
                    code="worker_busy",
                    category="worker",
                )
            else:
                if getattr(session, "exit_reason", None) in ("escape", "emergency_stop"):
                    code = "escape" if session.exit_reason == "escape" else "emergency_stop"
                    raise _Stop("긴급 중지가 감지되어 중지했습니다.", code=code, category="guard")
                _require(
                    not session.cancelled.is_set() and not session.stop_event.is_set(),
                    "세션 중지 요청이 감지되어 복구합니다.",
                    code="session_stopped",
                    category="guard",
                )
                _require(
                    session.worker is not None and session.worker.poll() is None and worker_pid == session.worker.pid,
                    "입력 워커가 비정상 종료되어 복구합니다.",
                    code="worker_dead",
                    category="worker",
                )
                if overlay is not None:
                    _require(
                        overlay.poll() is None,
                        "오버레이 프로세스가 종료되어 복구합니다.",
                        code="overlay_dead",
                        category="overlay",
                    )

        if not preview:
            for path, item in zip(flags, initial):
                if item is not None and item[2] != 0:
                    text = _flag_text(path)
                    code = "emergency_stop" if "EMERGENCY" in text else "nonempty_stop_flag"
                    raise _Stop(
                        "이전 중지 기록이 남아 있어 시작할 수 없습니다.",
                        code=code,
                        category="guard",
                        detail=path.name,
                    )
        check_fatal(deep=False)
        diag.stage_ok("flags")

        finished = threading.Event()

        def watch_keys():
            while not finished.wait(.025):
                if cancel.is_set():
                    release_held_inputs()
                    tag = _cancel_reason_tag(cancel)
                    if tag == "escape":
                        record_sticky("Esc 키로 중지했습니다.", "escape", "guard")
                    elif town_gate is not None:
                        try:
                            town_gate.stop("cancel" if tag == "unknown" else tag)
                        except Exception:
                            pass
                    if session is not None and not session.cancelled.is_set():
                        session.stop(reason="cancel" if tag == "unknown" else tag)
                    return
                try:
                    if demo._down(27):
                        release_held_inputs()
                        record_sticky("Esc 키로 중지했습니다.", "escape", "guard")
                        if session is not None and not session.cancelled.is_set():
                            session.stop(reason="escape")
                        return
                    _call_demo_guard(demo, atlas_controller)
                except Exception:
                    release_held_inputs()
                    if demo._down(27):
                        record_sticky("Esc 키로 중지했습니다.", "escape", "guard")
                        if session is not None and not session.cancelled.is_set():
                            session.stop(reason="escape")
                        return
                    record_lost("메뉴, 채팅 또는 보호 키 입력이 감지되어 대기합니다.", "menu_or_edit", "guard")

        watch_thread = threading.Thread(target=watch_keys, daemon=True)
        watch_thread.start()

        def stop_watch():
            finished.set()
            watch_thread.join(timeout=1.0)

        stack.callback(stop_watch)

        if not preview:
            diag.stage("focus", "게임 창 전환 확인")
            accepted = None
            focus_detail = "이미 활성"
            try:
                found = demo._foreground_game()
                if found is None:
                    game = reconcile_game_target(allow_initial_no_game=True)
                    found = (*game, _process_create_time(game[1]))
                    if found[2] is None:
                        raise demo._End("target_changed")
                    target = found
                    preflight_window_safe(*found)
                    check()
                    accepted = _activate_game(controller, found, cancel=cancel)
                    focus_detail = "전환 요청 수락" if accepted else "전환 요청 미확인"
                else:
                    target = found
                    preflight_window_safe(*found)
            except (_Stop, demo._End) as exc:
                code = exc.code if isinstance(exc, _Stop) else _end_message_and_category(exc)[0]
                if code in _STICKY_STOP_CODES or code in _FATAL_CODES:
                    raise
                focus_detail = "전환 생략"
            check_fatal(deep=False)
            diag.stage("focus", "게임 창 전환 확인", detail=focus_detail)

        diag.stage("model", "모델 초기화")
        try:
            predictor = bridge.Predictor(folder)
            stack.callback(predictor.close)
            predictor.reset()
        except Exception as exc:
            raise _Stop(
                f"모델 초기화에 실패해 중지했습니다 ({type(exc).__name__}).",
                code="model_init_failed",
                category="guard",
                detail=type(exc).__name__,
            )
        check_fatal(deep=False)
        diag.stage_ok("model")

        if preview:
            def close_preview_source():
                nonlocal source
                if source is not None:
                    src, source = source, None
                    liveness.reset_capture_stream()
                    try:
                        src.close()
                    except Exception:
                        pass

            stack.callback(close_preview_source)
            diag.stage("focus", "미리보기 게임 창 전환 대기")
            emitter.emit("미리보기 중입니다. 게임 창으로 전환하세요.", kind="system", force=True)
            preview_recoveries = 0
            preview_had_recovery = False
            preview_focus_ok = False
            preview_was_recovering = False
            while not cancel.is_set():
                try:
                    clear_transient_lost()
                    check_fatal(deep=preview_had_recovery)
                    if target is None:
                        found = demo._foreground_game()
                        if found is None:
                            raise _Stop(
                                "미리보기 게임 창 전환을 기다립니다.",
                                code="focus_waiting_unrelated",
                                category="focus",
                            )
                        preflight_window_safe(found[0], found[1], found[2])
                        target = found
                    else:
                        reconcile_game_target(allow_initial_no_game=False)
                        preflight_window_safe(target[0], target[1], target[2])
                        if not check_target_foreground(target):
                            raise _Stop(
                                "게임 창 포커스 복귀를 기다립니다.",
                                code="focus_lost",
                                category="focus",
                            )
                    check()
                    if not preview_focus_ok:
                        diag.stage_ok("focus")
                        preview_focus_ok = True
                    hwnd, pid, created = target
                    zone_tracker.bind_target(pid, created)
                    zone_tracker.poll(force=True)

                    def preview_fg():
                        if not cancel.is_set() and not lost.is_set():
                            try:
                                if demo._target(target) == target:
                                    return hwnd
                            except demo._End:
                                pass
                        if not cancel.is_set() and not lost.is_set():
                            record_lost("게임 창 포커스가 해제되어 대기합니다.", "focus_lost", "focus")
                        lost.set()
                        return 0

                    def preview_guard():
                        check()
                        reconcile_game_target(allow_initial_no_game=False)
                        _require(preview_fg(), "게임 창 포커스가 해제되어 대기합니다.", code="focus_lost", category="focus")

                    if preview_had_recovery:
                        predictor.reset()
                        preview_had_recovery = False
                    if source is None:
                        source = demo.GameFrames(preview_fg, frame_id_gen)
                        source.start()
                    diag.stage("running", "플레이 실행")
                    diag.mark_running()
                    after = None
                    preview_no_frame_streak = 0
                    preview_no_frame_started = None
                    while not cancel.is_set():
                        preview_guard()
                        if not liveness.snapshot().safe_for_window_calls:
                            preflight_window_safe(hwnd, pid, created)
                        rect = demo._client(hwnd)
                        shot, image = source.read(timeout=.3, after=after)
                        if after is not None and _is_short_no_frame(shot):
                            preview_guard()
                            _require(rect == demo._client(hwnd), "게임 창 크기가 변경되었습니다.", code="client_rect_changed", category="focus")
                            now_gap = time.monotonic()
                            if preview_no_frame_started is None:
                                preview_no_frame_started = now_gap
                            preview_no_frame_streak += 1
                            if (
                                preview_no_frame_streak <= _SHORT_NO_FRAME_MAX_STREAK
                                and (now_gap - preview_no_frame_started) <= _SHORT_NO_FRAME_MAX_SEC
                            ):
                                diag.record_gate("capture_no_frame_gap")
                                diag.record_short_frame_gap()
                                wait_cancellable(_SHORT_NO_FRAME_RETRY_DELAY)
                                continue
                        handle_no_frame_liveness(shot)
                        _capture_ok(shot, hwnd, after)
                        preview_no_frame_streak = 0
                        preview_no_frame_started = None
                        after = shot["captureStart"]
                        frame, _ = demo._crop(shot, image, rect)
                        _require(frame.shape == (576, 960, 3) and frame.dtype == "uint8", "화면 프레임 형식이 올바르지 않습니다.", code="invalid_frame_shape", category="guard")
                        live_snap = liveness.observe(frame, shot.get("frameId"), after)
                        diag.record_liveness(live_snap)
                        if not live_snap.allow_play:
                            if live_snap.state == LivenessState.RECOVERING or (
                                live_snap.state == LivenessState.NO_FRAME
                                and live_snap.safe_for_window_calls
                                and live_snap.reason_code in ("frame_timeout", "no_frame")
                            ):
                                preview_was_recovering = True
                                emitter.emit("미리보기 복구 확인 중 (Esc로 정지)", kind="system", force=True)
                                continue
                            raise_liveness_block(live_snap)
                        if preview_was_recovering:
                            predictor.reset()
                            diag.mark_running()
                            preview_was_recovering = False
                        demo._check_screen(bot, frame)
                        preview_guard()
                        _require(rect == demo._client(hwnd), "게임 창 크기가 변경되었습니다.", code="client_rect_changed", category="focus")
                        diag.record_frame()
                    if screen_check_exc is None:
                        last_hud_diag_refresh_mono = _maybe_refresh_healthy_hud_diag(
                            diag,
                            bot,
                            frame,
                            zone_kind=str(zone_tracker.log_zone_kind or zone_tracker.zone_kind or ""),
                            last_refresh_mono=last_hud_diag_refresh_mono,
                        )
                        if currency_counter is not None and _scan_inventory_slots_summary is not None:
                            try:
                                _inv_s = _scan_inventory_slots_summary(frame)
                                if _inv_s.get("inventory_open"):
                                    currency_counter.observe_inventory_frame(frame, inventory_open=True)
                                    diag.record_currency_metrics(currency_counter.snapshot())
                            except Exception:
                                pass
                        prediction = _predict(predictor, frame)
                        diag.record_prediction(prediction)
                        preview_guard()
                        if not (0 <= time.monotonic() - after < .4 and rect == demo._client(hwnd)):
                            diag.record_veto("prediction_stale", "예측 지연으로 해당 프레임을 건너뜁니다.")
                            continue
                        preview_recoveries = 0
                        zone_kind, _ = zone_tracker.poll()
                        pred_keys = prediction.get("keys") if isinstance(prediction, dict) else None
                        pred_conf = prediction.get("confidence") if isinstance(prediction, dict) else None
                        valid_conf = type(pred_conf) in (int, float) and math.isfinite(pred_conf) and pred_conf >= 0.70
                        if zone_kind in ("hideout", "town") and (
                            not isinstance(pred_keys, list)
                            or len(pred_keys) == 0
                            or not valid_conf
                            or pred_keys == ["mouse_left"]
                        ):
                            emitter.emit(_hub_wait_text("미리보기", zone_kind), kind="hub_idle")
                        elif not isinstance(pred_keys, list) or len(pred_keys) == 0 or not valid_conf:
                            emitter.emit("미리보기 · 화면 감시 중: 행동 대기", kind="idle")
                        else:
                            emitter.emit(f"미리보기 · {_summarize_action_ko(pred_keys)} 예정", kind="action")
                except (_Stop, demo._End) as exc:
                    if isinstance(exc, _Stop):
                        code, category, msg, detail = exc.code, exc.category, str(exc), exc.detail
                    else:
                        code, category, msg = _end_message_and_category(exc)
                        detail = getattr(exc, "detail", "")
                    if code in _STICKY_STOP_CODES or code in _FATAL_CODES or sticky_stop[0] is not None:
                        if sticky_stop[0] is not None and code not in _STICKY_STOP_CODES:
                            s_msg, s_code, s_cat, s_det = sticky_stop[0]
                            raise _Stop(s_msg, code=s_code, category=s_cat, detail=s_det)
                        raise
                    if code in ("focus_lost", "focus_failed", "focus_waiting_unrelated"):
                        liveness.on_focus_change(False)
                    preview_had_recovery = True
                    preview_recoveries += 1
                    if code in (
                        "game_unavailable",
                        "window_replaced",
                        "capture_native_fatal",
                        "capture_failed",
                        "capture_no_frame",
                        "capture_hwnd_mismatch",
                        "capture_crop_fallback",
                        "capture_invalid_stamp",
                        "frame_timeout",
                    ):
                        close_preview_source()
                    if sticky_stop[0] is not None:
                        s_msg, s_code, s_cat, s_det = sticky_stop[0]
                        raise _Stop(s_msg, code=s_code, category=s_cat, detail=s_det)
                    waiting = code in _WAIT_CODES
                    retries = diag.record_recovery(code, msg, category=category, detail=detail, waiting=waiting)
                    delay = _backoff_delay(
                        preview_recoveries,
                        cap=4.0 if code in ("capture_no_frame", "game_hung", "frozen_screen") else 2.0,
                    )
                    emitter.emit(f"미리보기 대기 중 ({msg}, 재시도 {retries}회, Esc로 정지)", kind="system", force=True)
                    wait_cancellable(delay)
            if cancel.is_set():
                code, cancel_reason, category, msg = _cancel_meta(cancel, stop_label, mode_label)
                if category:
                    diag.fail(code, msg, category=category, cancel_reason=cancel_reason)
                else:
                    diag.finish(code, msg, cancel_reason=cancel_reason)
            else:
                diag.finish("stopped", stop_label)
            return

        from . import vision_actions as _vision_actions
        from . import vision_ranged
        VisionActions = _vision_actions.VisionActions
        _point = _vision_actions._point
        _plan = _vision_actions._plan
        _is_walk_only = getattr(_vision_actions, "is_walk_only", None)
        _drop_reason = getattr(_vision_actions, "drop_reason", None)
        _extract_safe_walk = getattr(_vision_actions, "extract_safe_walk_prediction", None)
        _attach_town_permit = getattr(_vision_actions, "attach_town_permit", None)
        _clear_town_permit = getattr(_vision_actions, "clear_town_permit", None)
        from .vision_feedback import Feedback, executed
        from .vision_io_core import load_veto
        from .vision_live_training import LiveTrainer

        panel_veto = load_veto()
        actions = VisionActions()
        clicks = _ClickGate()
        bounds_block_streak = 0
        bounds_recovery_last = 0.0
        hub_empty_streak = 0
        hub_explore_active = False
        hub_scan_frames = 0
        hub_recent_moves = deque(maxlen=10)
        hub_explore_idx = 0
        hub_explore_rot_at = 0.0
        field_empty_streak = 0
        field_explore_idx = 0
        field_explore_rot_at = 0.0
        last_revive_click_mono = 0.0
        pure_vision_ai = bool(DEFAULT_PURE_VISION_AI and not preview)
        score_run = None
        if pure_vision_ai:
            from .vision_score_run import ScoreRun
            score_run = ScoreRun(root_path, predictor, diag.session_id)
            stack.callback(score_run.close)
            score_run.reader.warmup()
            diag.pure_vision_ai = True
            diag.score_snapshot = score_run.snapshot()
        last_hud_diag_refresh_mono = -999.0
        last_loot_pickup_mono = -999.0
        hunt_started_mono = 0.0
        last_enemy_or_frontier_mono = 0.0
        cleanup_steps_done = False
        cleanup_stash_enqueued = False
        cleanup_inv_open_sent_mono = -999.0
        combat_prev_hp_ratio = None
        combat_last_hit_mono = -999.0
        combat_last_flask_mono = -999.0
        combat_last_dodge_mono = -999.0
        combat_last_attack_mono = -999.0
        combat_prev_deaths = 0
        combat_rl = None
        meta_rl = None
        atlas_rl = None
        trade_rl = None
        build_rl = None
        currency_counter = _CurrencyCounter() if (practice is True and not preview and _CurrencyCounter is not None) else None
        hideout_executor = _HideoutExecutor(cooldown_sec=12.0) if (practice is True and not preview and _HideoutExecutor is not None) else None
        market_price_learner = _MarketPriceLearner(root_path) if (practice is True and not preview and _MarketPriceLearner is not None) else None
        currency_prev_log_exalt = 0.0
        if currency_counter is not None:
            diag.record_currency_metrics(currency_counter.snapshot())
        if hideout_executor is not None:
            diag.record_hideout_executor(hideout_executor.snapshot())
        if market_price_learner is not None:
            diag.record_market_price(market_price_learner.snapshot())
        balance_tracker = _CombatBalanceTracker() if (practice is True and not preview and _CombatBalanceTracker is not None) else None
        if balance_tracker is not None:
            diag.record_build_metrics(balance_tracker.snapshot())
        elif _calculate_build_metrics_tool is not None and practice is True and not preview:
            diag.record_build_metrics({"tool_ready": True, "tool_name": "calculate_build_metrics"})

        def _on_rest_start(snap):
            try:
                _atomic_write_json(
                    root_path / "rest_learning_trigger.json",
                    {"active": True, "cycle": snap.get("rest_cycle_count", 1), "rest_sec": snap.get("rest_window_sec", 300), "at": _now_iso()},
                )
            except Exception:
                pass
            emitter.emit(
                f"자동 휴식 시작 ({snap.get('rest_window_sec', 300) // 60}분간 휴식하며 자동 학습 진행)",
                kind="system",
                force=True,
            )

        def _on_rest_end(snap):
            try:
                _atomic_write_json(
                    root_path / "rest_learning_trigger.json",
                    {"active": False, "cycle": snap.get("rest_cycle_count", 0), "next_play_sec": snap.get("play_window_sec", 3600), "at": _now_iso()},
                )
            except Exception:
                pass
            emitter.emit(
                f"자동 휴식 및 학습 완료 — 다음 {snap.get('play_window_sec', 3600) // 60}분 플레이 자동 재개",
                kind="system",
                force=True,
            )

        rest_scheduler = (
            RestLearningScheduler(
                min_play_sec=3000,
                max_play_sec=4200,
                min_rest_sec=300,
                max_rest_sec=600,
                on_rest_start=_on_rest_start,
                on_rest_end=_on_rest_end,
            )
            if (practice is True and not preview)
            else None
        )
        if rest_scheduler is not None:
            diag.record_rest_schedule(rest_scheduler.snapshot())
        atlas_rl_pending_steps = deque()
        atlas_rl_last_step_mono = -999.0
        atlas_rl_prev_deaths = 0
        atlas_rl_prev_score = 0.0
        atlas_rl_prev_pickups = 0
        atlas_rl_prev_reentries = 0
        atlas_rl_prev_transitions = 0
        atlas_rl_prev_attacks = 0
        trade_build_prev_clear_spd = 0.5
        trade_build_prev_pickups = 0
        trade_idle_ticks = 0
        rest_released_inputs = False
        trade_build_last_step_mono = -999.0
        trade_build_prev_deaths = 0
        meta_last_step_mono = -999.0
        meta_prev_atlas_score = 0.0
        meta_prev_deaths = 0
        meta_prev_route_learns = 0
        meta_prev_combat_learns = 0
        meta_prev_atlas_rl_learns = 0
        meta_prev_trade_rl_learns = 0
        meta_prev_build_rl_learns = 0
        _rl_model_hash = str(
            getattr(diag, "model_id", None)
            or getattr(diag, "_model_id", None)
            or getattr(predictor, "model_sha256", None)
            or getattr(predictor, "model_hash", None)
            or getattr(predictor, "sha256", None)
            or getattr(predictor, "digest", None)
            or "default"
        )
        if score_run is None and practice is True and not preview and _CombatRLRuntime is not None:
            try:
                combat_rl = _CombatRLRuntime(root_path, model_hash=_rl_model_hash)
                diag.record_combat_rl(combat_rl.snapshot())
            except Exception:
                combat_rl = None
        vision_move_rl = None
        vision_loot_rl = None
        vision_portal_rl = None
        vision_hideout_rl = None
        vision_exit_rl = None
        last_combat_engaged_mono = time.monotonic()
        move_rl_prev_frame = None
        move_rl_last_flow = (0.0, 0.0, 0.0)
        combat_rl_prev_frame = None
        combat_motion_tracker = (
            _VisualMotionPersistenceTracker(required_frames=3, max_shift=0.22)
            if _VisualMotionPersistenceTracker is not None
            else None
        )
        combat_prev_xp_fill = None
        combat_prev_hp_drop = 0.0
        combat_rl_engaged_now = False
        tab_map_guard = (
            bot.TabOverlayMapGuard(min_wall_pixels=500, required_closed_frames=5, cooldown_sec=45.0, restore_cooldown_sec=60.0)
            if hasattr(bot, "TabOverlayMapGuard")
            else None
        )
        left_only_click_streak = 0
        if score_run is None and practice is True and not preview and _VisionMovePolicyRL is not None:
            try:
                vision_move_rl = _VisionMovePolicyRL(root_path, model_hash=_rl_model_hash)
                diag.record_vision_move_rl(vision_move_rl.snapshot())
            except Exception:
                vision_move_rl = None
        if score_run is None and practice is True and not preview and _VisionLootPolicyRL is not None:
            try:
                vision_loot_rl = _VisionLootPolicyRL(root_path, model_hash=_rl_model_hash)
                diag.record_vision_loot_rl(vision_loot_rl.snapshot())
                if _AuxEvidence is not None:
                    try:
                        vision_loot_evidence = _AuxEvidence()
                    except Exception:
                        vision_loot_evidence = None
            except Exception:
                vision_loot_rl = None
                vision_loot_evidence = None
        if score_run is None and practice is True and not preview and _VisionPortalPolicyRL is not None:
            try:
                vision_portal_rl = _VisionPortalPolicyRL(root_path, model_hash=_rl_model_hash)
                diag.record_vision_portal_rl(vision_portal_rl.snapshot())
                if _AuxEvidence is not None:
                    try:
                        vision_portal_evidence = _AuxEvidence()
                    except Exception:
                        vision_portal_evidence = None
            except Exception:
                vision_portal_rl = None
                vision_portal_evidence = None
        if score_run is None and practice is True and not preview and _VisionHideoutPolicyRL is not None:
            try:
                vision_hideout_rl = _VisionHideoutPolicyRL(root_path, model_hash=_rl_model_hash)
                diag.record_vision_hideout_rl(vision_hideout_rl.snapshot())
                if _AuxEvidence is not None:
                    try:
                        vision_hideout_evidence = _AuxEvidence()
                    except Exception:
                        vision_hideout_evidence = None
            except Exception:
                vision_hideout_rl = None
                vision_hideout_evidence = None
        if score_run is None and practice is True and not preview and _VisionExitPolicyRL is not None:
            try:
                vision_exit_rl = _VisionExitPolicyRL(root_path, model_hash=_rl_model_hash)
                diag.record_vision_exit_rl(vision_exit_rl.snapshot())
            except Exception:
                vision_exit_rl = None
        if score_run is None and practice is True and not preview and _MetaRLRuntime is not None:
            try:
                meta_rl = _MetaRLRuntime(root_path, model_hash=_rl_model_hash)
                diag.record_meta_rl(meta_rl.snapshot())
            except Exception:
                meta_rl = None
        if score_run is None and practice is True and not preview and _AtlasRLRuntime is not None:
            try:
                atlas_rl = _AtlasRLRuntime(root_path, model_hash=_rl_model_hash)
                diag.record_atlas_rl(atlas_rl.snapshot())
            except Exception:
                atlas_rl = None
        if score_run is None and practice is True and not preview and _TradeRLRuntime is not None:
            try:
                trade_rl = _TradeRLRuntime(root_path, model_hash=_rl_model_hash)
                diag.record_trade_rl(trade_rl.snapshot())
            except Exception:
                trade_rl = None
        if score_run is None and practice is True and not preview and _BuildRLRuntime is not None:
            try:
                build_rl = _BuildRLRuntime(root_path, model_hash=_rl_model_hash)
                diag.record_build_rl(build_rl.snapshot())
            except Exception:
                build_rl = None
        _policy_baselines = _seed_session_policy_baselines(
            atlas_controller=atlas_controller,
            route_runtime=route_runtime,
            combat_rl=combat_rl,
            atlas_rl=atlas_rl,
            trade_rl=trade_rl,
            build_rl=build_rl,
            vision_loot_rl=vision_loot_rl,
            vision_hideout_rl=vision_hideout_rl,
            vision_exit_rl=vision_exit_rl,
            zone_tracker=zone_tracker,
        )
        meta_prev_atlas_score = _policy_baselines["meta_prev_atlas_score"]
        meta_prev_deaths = _policy_baselines["meta_prev_deaths"]
        meta_prev_route_learns = _policy_baselines["meta_prev_route_learns"]
        meta_prev_combat_learns = _policy_baselines["meta_prev_combat_learns"]
        meta_prev_atlas_rl_learns = _policy_baselines["meta_prev_atlas_rl_learns"]
        meta_prev_trade_rl_learns = _policy_baselines["meta_prev_trade_rl_learns"]
        meta_prev_build_rl_learns = _policy_baselines["meta_prev_build_rl_learns"]
        atlas_rl_prev_deaths = _policy_baselines["atlas_rl_prev_deaths"]
        atlas_rl_prev_score = _policy_baselines["atlas_rl_prev_score"]
        atlas_rl_prev_pickups = _policy_baselines["atlas_rl_prev_pickups"]
        atlas_rl_prev_reentries = _policy_baselines["atlas_rl_prev_reentries"]
        atlas_rl_prev_transitions = _policy_baselines["atlas_rl_prev_transitions"]
        atlas_rl_prev_attacks = _policy_baselines["atlas_rl_prev_attacks"]
        trade_build_prev_clear_spd = _policy_baselines["trade_build_prev_clear_spd"]
        trade_build_prev_pickups = _policy_baselines["trade_build_prev_pickups"]
        trade_build_prev_deaths = _policy_baselines["trade_build_prev_deaths"]
        combat_prev_deaths = _policy_baselines["combat_prev_deaths"]
        currency_prev_log_exalt = _policy_baselines["currency_prev_log_exalt"]
        perf_events = None
        if pure_vision_ai and _VisionPerformanceEventCollector is not None:
            try:
                _perf_pol_fp = _VisionPerformanceEventCollector.build_policy_fingerprint(
                    axis_runtimes=(combat_rl, atlas_rl, trade_rl, build_rl, meta_rl),
                    move_runtime=vision_move_rl,
                    exit_runtime=vision_exit_rl,
                )

                if score_run is not None:
                    _perf_pol_fp = hashlib.sha256(
                        b"score_policy_v1" + score_run.policy.weights.tobytes()
                        + score_run.policy.encoder.tobytes()
                    ).hexdigest()

                def _perf_condition_context():
                    return _safe_runtime_snapshot(atlas_controller)

                perf_events = _VisionPerformanceEventCollector(
                    root_path,
                    session_id=diag.session_id,
                    pure_vision_ai=pure_vision_ai,
                    active=True,
                    model_id=_rl_model_hash,
                    policy_fingerprint=_perf_pol_fp,
                    condition_context=_perf_condition_context,
                )
            except Exception:
                perf_events = None
        if perf_events is not None and _WalkExam is not None:
            try:
                diag._walk_wire = _WalkWire(_WalkExam(perf_events, ack_gap=2.8))
            except Exception:
                diag._walk_wire = None
        perf_prev_deaths = _policy_baselines["combat_prev_deaths"]
        perf_prev_zone_kind = "unknown"
        perf_prev_zone_key = ""
        perf_zone_transition_seq = 0
        perf_exit_click_acked = False
        perf_exit_trusted_evidence = None
        perf_hideout_portal_acked = False
        perf_atlas_entry_evidence = None
        perf_atlas_last_exec_action = None
        perf_map_banner_streak = 0
        combat_pending_action = None
        combat_pending_acked = False
        combat_pending_target_xy = None
        combat_pending_had_hbar = False
        combat_pending_enemy_cnt = 0
        combat_pending_start_xp = None
        feedback = Feedback(root_path, bot)
        if score_run is None:
            live_trainer = LiveTrainer(root_path, cancel)
        town_gate = _build_town_gate(root=root_path, controller=controller)
        opportunity_tracker = _build_opportunity_tracker(panel_veto)
        opp_last_obs_t = None
        opp_emitted = False
        opp_no_evidence_streak = 0
        opp_slow_interval = 0.0
        opp_last_hwnd = None
        opp_last_worker_pid = None
        worker_cooldown_until = 0.0
        if perf_events is not None:
            stack.callback(perf_events.end_session)
        if live_trainer is not None:
            stack.callback(live_trainer.finish)
        stack.callback(feedback.close)
        stack.callback(_finish_health, bot, read)

        def reset_opportunity():
            nonlocal opp_last_obs_t, opp_emitted, opp_no_evidence_streak, opp_slow_interval
            opp_last_obs_t = None
            opp_emitted = False
            opp_no_evidence_streak = 0
            opp_slow_interval = 0.0
            if opportunity_tracker is not None:
                reset_fn = getattr(opportunity_tracker, "reset", None)
                if callable(reset_fn):
                    try:
                        reset_fn()
                    except Exception:
                        pass

        def observe_idle_opportunity(obs_frame, obs_t, obs_hwnd, obs_rect, obs_guard):
            nonlocal opp_last_obs_t, opp_emitted, opp_no_evidence_streak, opp_slow_interval
            nonlocal opp_last_hwnd, opp_last_worker_pid
            if opportunity_tracker is None:
                return
            if _actions_holding(actions):
                reset_opportunity()
                return
            if not liveness.snapshot().allow_play:
                reset_opportunity()
                return
            if not _feedback_opportunity_ready(feedback):
                reset_opportunity()
                return
            obs_guard()
            if obs_rect != demo._client(obs_hwnd):
                raise _Stop("게임 창 크기가 변경되어 다시 확인합니다.", code="client_rect_changed", category="focus")
            now_mono = time.monotonic()
            if not (0.0 <= now_mono - obs_t < 0.4):
                reset_opportunity()
                return
            if _actions_in_cooldown(actions, now_mono) or now_mono < worker_cooldown_until:
                reset_opportunity()
                return
            if overlay is None or not _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid, max_age=3.0):
                reset_opportunity()
                return
            if panel_veto is not None:
                try:
                    vetoed = panel_veto(obs_frame) is not False
                except Exception:
                    vetoed = True
                if vetoed:
                    reset_opportunity()
                    return
            cur_worker_pid = session.worker.pid if (session is not None and session.worker is not None) else None
            if (opp_last_hwnd is not None and opp_last_hwnd != obs_hwnd) or (
                opp_last_worker_pid is not None and opp_last_worker_pid != cur_worker_pid
            ):
                reset_opportunity()
            opp_last_hwnd = obs_hwnd
            opp_last_worker_pid = cur_worker_pid
            if opp_emitted or getattr(opportunity_tracker, "_episode_emitted", False) is True:
                opp_emitted = True
                return
            if opp_last_obs_t is not None:
                if obs_t < opp_last_obs_t:
                    reset_opportunity()
                    return
                if obs_t == opp_last_obs_t:
                    return
                gap = obs_t - opp_last_obs_t
                max_gap = _tracker_float(opportunity_tracker, "_max_sample_gap", 3.5, low=1.5, high=30.0)
                if gap > max_gap:
                    reset_opportunity()
                else:
                    base_interval = _tracker_float(opportunity_tracker, "_min_sample_interval", 0.35, low=0.05, high=2.0)
                    backoff = base_interval * (2 ** min(2, max(0, opp_no_evidence_streak - 1)))
                    interval = max(opp_slow_interval, min(backoff, min(1.5, max_gap * 0.5)))
                    if gap < interval:
                        return
            observe_fn = getattr(opportunity_tracker, "observe", None)
            if not callable(observe_fn):
                return
            t0_real = time.perf_counter()
            try:
                emitted = observe_fn(obs_frame, obs_t, bot=bot, feedback=feedback, eligible=True)
            except Exception:
                reset_opportunity()
                return
            elapsed_real = max(0.0, time.perf_counter() - t0_real)
            opp_slow_interval = min(1.5, elapsed_real * 6.0) if elapsed_real >= 0.05 else 0.0
            opp_last_obs_t = obs_t
            if emitted is not None or getattr(opportunity_tracker, "_episode_emitted", False) is True:
                opp_emitted = True
                opp_no_evidence_streak = 0
                if emitted is not None:
                    clicks.note_confirmed_opportunity()
            elif _tracker_has_evidence(opportunity_tracker):
                opp_no_evidence_streak = 0
            else:
                opp_no_evidence_streak = min(opp_no_evidence_streak + 1, 4)

        def teardown_runtime(*, close_session=False, close_source=False, release=True):
            interrupt_walk()
            nonlocal session, escape_thread, overlay, source, user_seq, our_teardown_flags
            interrupt_ppo()
            reset_opportunity()
            if release:
                release_inputs()
            if close_source and source is not None:
                src, source = source, None
                liveness.reset_capture_stream()
                try:
                    src.close()
                except Exception:
                    pass
            if close_session and session is not None:
                if getattr(session, "exit_reason", None) in ("escape", "emergency_stop"):
                    code = "escape" if session.exit_reason == "escape" else "emergency_stop"
                    record_sticky("긴급 중지가 감지되어 중지했습니다.", code, "guard")
                sess, session, overlay = session, None, None
                esc_thread, escape_thread = escape_thread, None
                user_seq = None
                our_teardown_flags = True
                try:
                    _shutdown(sess, bot, read)
                except Exception:
                    pass
                if esc_thread is not None:
                    esc_thread.join(timeout=0.5)

        def final_cleanup():
            if town_gate is not None:
                try:
                    town_gate.stop("session_end")
                except Exception:
                    pass
            teardown_runtime(close_session=True, close_source=True, release=True)

        stack.callback(final_cleanup)

        def clean_zero_flags():
            nonlocal initial, our_teardown_flags
            current_flags = demo._flags(flags)
            for path, item in zip(flags, current_flags):
                if item is not None:
                    if item[2] != 0:
                        text = _flag_text(path)
                        code = "emergency_stop" if "EMERGENCY" in text else "nonempty_stop_flag"
                        raise _Stop(
                            "외부 긴급 중지 기록이 감지되어 중지했습니다." if code == "emergency_stop"
                            else "이전 중지 기록이 남아 있어 시작할 수 없습니다.",
                            code=code,
                            category="guard",
                            detail=path.name,
                        )
                    _require(
                        demo._flags((path,))[0] == item,
                        "중지 플래그가 변경되어 중지했습니다.",
                        code="stop_flag_changed",
                        category="guard",
                    )
                    path.unlink(missing_ok=True)
            initial = (None,) * len(flags)
            our_teardown_flags = False

        def verify_worker_and_read_seq(*, require_unchanged=True):
            info = bot.call_worker("status", timeout=.2)
            diag.record_attack_response(getattr(session, "worker", None), "status", {}, info)
            if not isinstance(info, dict):
                raise _Stop("입력 워커 상태 응답이 올바르지 않습니다.", code="worker_status_error", category="worker")
            if info.get("emergencyStopped") or info.get("error") == "EMERGENCY_STOPPED":
                raise _Stop("긴급 중지가 감지되어 중지했습니다.", code="emergency_stop", category="guard")
            _require(
                not info.get("error") and not info.get("nativeFatal"),
                "입력 워커 상태 확인에 실패했습니다.",
                code="worker_status_error",
                category="worker",
                detail=str(info.get("error") or ""),
            )
            _require(
                info.get("ok") is True and session is not None and session.worker is not None
                and info.get("pid") == session.worker.pid and info.get("emergencyStopped") is False,
                "입력 워커가 중단되어 복구합니다.",
                code="worker_stopped",
                category="worker",
            )
            seq = (info.get("userInputSeq"), info.get("userMouseTouchSeq"))
            _require(
                all(type(n) is int and n >= 0 for n in seq),
                "입력 워커 입력 순번을 확인할 수 없습니다.",
                code="worker_seq_invalid",
                category="worker",
            )
            if require_unchanged and user_seq is not None and seq != user_seq:
                raise _Stop("사용자 입력이 감지되어 대기합니다.", code="user_input", category="guard")
            return seq

        def wait_for_focus_initial():
            reconcile_game_target(allow_initial_no_game=False)
            found = target
            preflight_window_safe(*found)
            foreground_now = check_target_foreground(found)
            if not foreground_now:
                diag.stage("focus", "게임 창 전환 대기", detail=f"{focus_detail} · 전경 대기")
                if accepted is False:
                    raise _Stop("POE2 게임 창 전환을 기다립니다.", code="focus_waiting_unrelated", category="focus")
            if not foreground_now or _mouse_down():
                emitter.emit(f"{mode_label} 게임 창 전환과 마우스 해제를 기다립니다.", kind="system", force=True)
            deadline = time.monotonic() + (0. if score_run is not None else 10.)
            while True:
                check(allow_mouse_release=True)
                reconcile_game_target(allow_initial_no_game=False)
                is_fg = check_target_foreground(found)
                if is_fg and not _mouse_down():
                    preflight_window_safe(*found)
                    check()
                    return
                if time.monotonic() >= deadline:
                    if not is_fg:
                        raise _Stop(
                            "POE2 게임 창 활성화를 기다립니다.",
                            code="focus_failed",
                            category="focus",
                        )
                    raise _Stop(
                        "마우스 입력이 해제되기를 기다립니다.",
                        code="mouse_held",
                        category="guard",
                    )
                cancel.wait(.05)

        focus_retry = FocusRetry()

        def wait_for_focus_passive():
            nonlocal target
            reconcile_game_target(allow_initial_no_game=False)
            if target is not None:
                preflight_window_safe(target[0], target[1], target[2])
                def request_focus():
                    check()
                    diag.record_gate("focus_retry")
                    if _activate_game(controller, target, cancel=cancel, retry=True):
                        diag.record_gate("focus_restored")
                    else:
                        diag.record_gate("focus_request_unconfirmed")

                if not focus_retry.recover(time.monotonic(), _desktop_idle_seconds(), cancel,
                                           request_focus, lambda: check_target_foreground(target),
                                           immediate=score_run is not None):
                    raise _Stop("게임 창 포커스 복귀를 기다립니다.", code="focus_lost", category="focus")
            else:
                fg = demo._foreground_game()
                if fg is None:
                    raise _Stop("POE2 게임 창 전환을 기다립니다.", code="focus_waiting_unrelated", category="focus")
                preflight_window_safe(fg[0], fg[1], fg[2])
                target = fg
            if _mouse_down() or _modifier_down():
                raise _Stop("사용자 입력이 해제되기를 기다립니다.", code="hands_off", category="guard")
            try:
                _call_demo_guard(demo, atlas_controller)
            except demo._End:
                if demo._down(27):
                    raise _Stop("Esc 키로 중지했습니다.", code="escape", category="guard", cancel_reason="escape")
                raise _Stop("메뉴 또는 보호 키가 해제되기를 기다립니다.", code="menu_or_edit", category="guard")

        def ensure_session_and_overlay(hwnd, pid, guard_fn):
            nonlocal session, escape_thread, overlay, user_seq
            if session is not None:
                if overlay is None:
                    teardown_runtime(close_session=True, close_source=False, release=False)
                else:
                    guard_fn()
                    _require(
                        _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid, max_age=3.0),
                        "오버레이 하트비트가 끊겨 복구합니다.",
                        code="overlay_unhealthy",
                        category="overlay",
                    )
                    user_seq = verify_worker_and_read_seq(require_unchanged=False)
                    return

            clean_zero_flags()
            guard_fn()
            diag.stage("worker", "입력 워커 시작")
            session = controller.Session(queue.Queue())
            escape_thread = threading.Thread(target=session.watch_escape, daemon=True)
            escape_thread.start()
            _require(
                session.start_worker(hwnd, pid),
                "입력 워커를 시작하지 못해 복구합니다.",
                code="worker_start_failed",
                category="worker",
            )
            info = bot.call_worker("status")
            diag.record_attack_response(getattr(session, "worker", None), "status", {}, info)
            if not isinstance(info, dict):
                raise _Stop("입력 워커 상태 응답이 올바르지 않습니다.", code="worker_status_error", category="worker")
            if info.get("emergencyStopped") or info.get("error") == "EMERGENCY_STOPPED":
                raise _Stop("긴급 중지가 감지되어 중지했습니다.", code="emergency_stop", category="guard")
            _require(
                not info.get("error") and not info.get("nativeFatal"),
                "입력 워커 상태 응답에 오류가 있어 복구합니다.",
                code="worker_status_error",
                category="worker",
                detail=str(info.get("error") or ""),
            )
            _require(
                info.get("ok") is True and info.get("pid") == session.worker.pid
                and info.get("emergencyStopped") is False,
                "입력 워커 상태를 확인할 수 없어 복구합니다.",
                code="worker_status_invalid",
                category="worker",
            )
            seq = (info.get("userInputSeq"), info.get("userMouseTouchSeq"))
            _require(
                all(type(n) is int and n >= 0 for n in seq),
                "입력 워커 입력 순번을 확인할 수 없어 복구합니다.",
                code="worker_seq_invalid",
                category="worker",
            )
            user_seq = seq
            diag.stage_ok("worker")

            diag.stage("overlay", "오버레이 연결")

            class _SelfOverlayHeartbeat:
                """구 몬스터 디버그 오버레이(--play-overlay) 없이 순수 AI 자체 하트비트를 유지한다."""

                def __init__(self, _bot_mod, _cancel_ev):
                    self.pid = os.getpid()
                    self._bot = _bot_mod
                    self._stop = threading.Event()
                    self._cancel = _cancel_ev
                    self._write_once()
                    self._thread = threading.Thread(target=self._loop, daemon=True, name="vision-self-heartbeat")
                    self._thread.start()

                def _write_once(self):
                    try:
                        self._bot.write_json_safe(
                            self._bot.OVERLAY_HEARTBEAT_FILE,
                            {"running": True, "pid": self.pid, "ts": time.time(), "mode": "pure_vision_ai"},
                        )
                    except Exception:
                        pass

                def _loop(self):
                    while not self._stop.is_set() and not self._cancel.is_set():
                        self._write_once()
                        self._stop.wait(0.35)

                def poll(self):
                    return None if (not self._stop.is_set() and self._thread.is_alive()) else 0

                def terminate(self):
                    self._stop.set()

                def wait(self, timeout=None):
                    self._stop.set()
                    self._thread.join(timeout=timeout)
                    return 0

            overlay = _SelfOverlayHeartbeat(bot, cancel)
            session.children.append(overlay)
            deadline = time.monotonic() + 5
            while not _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid, max_age=3.0):
                guard_fn()
                _require(
                    time.monotonic() < deadline,
                    "오버레이 하트비트 대기 시간이 초과되어 복구합니다.",
                    code="overlay_timeout",
                    category="overlay",
                )
                cancel.wait(.05)
            diag.stage_ok("overlay")

        consecutive_recoveries = 0
        had_recovery = False
        liveness_was_recovering = False
        ranged_gate = vision_ranged.RightAttackGate()

        initial_wait = target is not None
        focus_confirmed = False
        while not cancel.is_set():
            try:
                clear_transient_lost()
                check_fatal(deep=had_recovery)
                if initial_wait:
                    initial_wait = False
                    wait_for_focus_initial()
                else:
                    wait_for_focus_passive()
                if not focus_confirmed:
                    diag.stage_ok("focus", detail=f"{focus_detail} · 전경 확인")
                    focus_confirmed = True

                hwnd, pid, created = target
                zone_tracker.bind_target(pid, created)
                zone_tracker.poll(force=True)
                cleanup = _movement_cleanup(score_run,zone_tracker.instance_key,bindings,created)
                if score_run is not None and not had_recovery:
                    score_run.restore_arrival(zone_tracker.instance_key, zone_tracker.instance_started_at)
                    score_run.restore_insertion(zone_tracker.instance_key, zone_tracker.instance_started_at)

                def foreground():
                    if not cancel.is_set() and not lost.is_set():
                        try:
                            if demo._target(target) == target:
                                return hwnd
                        except demo._End:
                            pass
                    if not cancel.is_set() and not lost.is_set():
                        record_lost("게임 창 포커스가 해제되어 대기합니다.", "focus_lost", "focus")
                    lost.set()
                    return 0

                def guard():
                    check()
                    reconcile_game_target(allow_initial_no_game=False)
                    _require(
                        foreground(),
                        "게임 창 포커스가 해제되어 대기합니다.",
                        code="focus_lost",
                        category="focus",
                    )

                def _play_score_frame():
                    nonlocal after, perf_hideout_portal_acked
                    prior = zone_tracker.last_atlas
                    score_run.reader.return_label = prior[1] if prior and prior[0]==score_run.book.unfinished else ""
                    raw_detail = str(getattr(screen_check_exc, "detail", "") or "")
                    def read_scene(pixels, meta, detail, banner=False):
                        from .vision_atlas_progress import atlas_binding
                        from dataclasses import replace
                        cursor = (
                            round((meta["cursorX"] - rect[0]) * 960 / rect[2]),
                            round((meta["cursorY"] - rect[1]) * 576 / rect[3]),
                        )
                        private = score_run.private_hub(zone_tracker.instance_key, after)
                        observed = score_run.reader.read(
                            pixels, pre_kind, detail, cursor, zone_tracker.is_atlas_map, banner,
                            private_hub=private,
                            map_pool=score_run.encode_pool if pixels is frame else None,
                        )
                        if private and pre_kind=="hideout":
                            progress = score_run.atlas_progress
                            if progress.requested:
                                return progress.panel(score_run.reader,pixels,observed,cursor,detail)
                            if (observed and observed.screen=="hideout" and observed.inventory_closed
                                    and not detail and not score_run.supply.pending
                                    and score_run.activation is None and atlas_binding(config_text)):
                                progress.panel(score_run.reader,pixels,observed,cursor,detail)
                                observed = _attach_hideout_atlas_check(observed, progress)
                        if private and pre_kind=="hideout" and (score_run.needs_supply or score_run.supply.pending
                                                               or score_run.supply.closing_shop):
                            from .vision_waystone_supply import observe_supply_scene
                            score_run.supply.portal_available = (score_run.activation is not None or
                                                                  "activated" in score_run.book.stages)
                            observed = observe_supply_scene(score_run.supply, score_run.reader, pixels, observed,
                                                            cursor, detail, private, zone_tracker.instance_key,
                                                            score_run.reader.captured)
                        return _score_map_scene(observed,pixels,score_run.raw_frame,tab_map_guard,bot,
                                                score_run.reader.captured,detail,panel_veto,fresh=pixels is not frame)

                    banner = after >= score_run.next_banner
                    if banner:
                        score_run.next_banner = after + .45
                    reading = time.monotonic()
                    encoded = None
                    if pre_kind in ("combat","field") and not raw_detail:
                        scene,encoded=score_run.read_parallel(
                            frame,after,lambda:read_scene(frame,shot,raw_detail,banner))
                    elif pre_kind == "hideout" and raw_detail in ("", "메뉴 또는 패널"):
                        scene,encoded=score_run.read_parallel(
                            frame,after,lambda:read_scene(frame,shot,raw_detail,banner),field=False)
                    else:
                        scene = read_scene(frame, shot, raw_detail, banner)
                    if scene is None:
                        release_held_inputs()
                        score_run.unverified(after, zone_tracker.instance_key, _perf_deaths_delta)
                        diag.record_gate("score_unverified_screen")
                        return
                    scene = score_run.verify_insertion(scene, zone_tracker.instance_key, after)
                    skill_frame = _score_skill_frame(frame,score_run.raw_frame) if scene.screen=="field" else frame
                    def available_controls():
                        bound = set(bindings.values())
                        if scene.screen == "field":
                            bound = _score_controls(skill_frame,bindings,slots)
                            if re.search(r"(?m)^use_flask_in_slot1=49\s*$", config_text):
                                bound["flask"] = ""
                        return bound
                    zone_id = zone_tracker.instance_key
                    had_clear = zone_id in score_run.book.cleared
                    planning = time.monotonic()
                    decision = _score_decision(score_run,
                        frame, scene=scene, captured=after, zone=zone_id, kind=pre_kind,
                        atlas=zone_tracker.is_atlas_map, deaths=_perf_deaths_delta, bound=available_controls,
                        encoded=encoded,
                    )
                    stages = dict(capture=round((reading-after)*1000),observe=round((planning-reading)*1000),
                                  policy=round((time.monotonic()-planning)*1000),worker=0)
                    if perf_events is not None:
                        new_clear = not had_clear and zone_id in score_run.book.cleared
                        perf_events.observe_map_run_state(
                            zone_key=_perf_z_name, zone_kind=pre_kind, deaths_delta=_perf_deaths_delta,
                            map_clear_verified=new_clear, clear_event_key=zone_id if new_clear else None,
                        )
                        count, bar_count, perf_target_xy = _build_combat_exam_observation(
                            scene, score_run, decision
                        )
                        perf_events.observe_combat_state(
                            zone_key=_perf_z_name, zone_kind=pre_kind, deaths_delta=_perf_deaths_delta,
                            enemy_count=count, healthbar_count=bar_count, target_xy=perf_target_xy,
                            xp_fill=score_run.xp,
                        )
                    selected = decision or score_run.pending
                    if selected is None:
                        return
                    choice = selected.action
                    sustained = bool(choice.keys and (any(k in _MOVE_KEYS for k in choice.keys) or
                                     any(k in slots and _resolve_role_by_key(skill_frame, [k], slots).get(k)
                                         in ("primary", "channel") for k in choice.keys)))
                    if decision is None and not (sustained and _actions_holding(actions)):
                        return
                    aim = choice.point or (480, 200)
                    prediction = dict(keys=list(choice.keys), confidence=selected.probability,
                                      cursor=[aim[0]/960, aim[1]/576])
                    if decision:
                        diag.record_prediction(prediction)
                    acked = False
                    start = after
                    rejection = "target_shifted"
                    last_frame = frame
                    completed_command = start
                    sent = []
                    wire = getattr(diag, "_walk_wire", None)
                    def fresh():
                        nonlocal after, last_frame, rejection
                        guard()
                        if rect != demo._client(hwnd) or time.monotonic() - start > .70:
                            rejection = "geometry_or_stale"
                            return None
                        barrier=_score_frame_barrier(after,time.monotonic(),completed_command)
                        current, pixels = source.read(timeout=.12, after=barrier)
                        if _is_short_no_frame(current):
                            rejection = "capture_no_frame"
                            return None
                        _capture_ok(current, hwnd, barrier)
                        after = current["captureStart"]
                        last_frame, _ = demo._crop(current, pixels, rect, native=True)
                        score_run.reader.bind(last_frame, demo.client_view(current, pixels, rect), current["captureStart"])
                        guard()
                        verify_worker_and_read_seq(require_unchanged=True)
                        return current

                    def view():
                        current = fresh()
                        if current is None:
                            return None
                        detail = ""
                        try:
                            demo._check_screen(bot, last_frame)
                        except demo._End as exc:
                            if str(exc) != "unsafe_screen":
                                raise
                            detail = str(getattr(exc, "detail", "") or "")
                        if choice.label == "activate":
                            if pre_kind != "hideout" or not score_run.private_hub(zone_id, after):
                                return None
                            return score_run.reader.recheck_activation(last_frame, detail, scene, frame)
                        return read_scene(last_frame, current, detail)

                    def allow():
                        nonlocal rejection
                        if fresh() is None:
                            return False
                        if not choice.point:
                            demo._check_screen(bot, last_frame)
                            return True
                        ok,why=_score_aim_safe(bot,last_frame,choice.point,
                                               vision_ranged.is_right_side_cursor(prediction,shot),panel_veto,
                                               pool=score_run.encode_pool,check=lambda f:demo._check_screen(bot,f))
                        if not ok:
                            rejection=why
                        return ok

                    def send(command, params):
                        nonlocal rejection, completed_command
                        guard()
                        if (rect != demo._client(hwnd) or time.monotonic() - after >= .40
                                or time.monotonic() - start >= .80 or zone_tracker.instance_key != zone_id):
                            rejection = "stale"
                            return {"ok": False, "vetoed": "stale"}
                        verify_worker_and_read_seq(require_unchanged=True)
                        m4 = command == "click" and params.get("button") == "x1"
                        if selected.skill_name and command != "mouse_curve":
                            current_skills = _score_skill_frame(last_frame,score_run.raw_frame)
                            roles_now = _verify_attacks(current_skills, prediction["keys"], slots,
                                                        expected=selected.skill_name, bindings=bindings)
                            if command == "vision_hold":
                                _verify_sustained_hold_role(params, prediction["keys"], bindings,slots,roles_now)
                            if selected.action.point:
                                _verify_aimed_attack(selected,rect,score_run.raw_frame)
                        elif command == "vision_hold":
                            _verify_sustained_hold_role(params, prediction["keys"], bindings,
                                                        slots, _verify_attacks(last_frame, prediction["keys"], slots))
                        if m4 and not (selected.skill_name == "Ice-Tipped_Arrows" and choice.keys == ("skill_2",)
                                       and bindings.get(5) == "skill_2" and slots.get("skill_2") == 2):
                            raise _Stop("얼음촉 화살 단축키를 재확인합니다.",code="unverified_attack_slot",category="guard")
                        begin = time.monotonic()
                        if command != "mouse_curve":
                            stages.setdefault("input",round((begin-start)*1000))
                        reservation = None
                        if command == "click" and choice.label == "buy_t1":
                            if (scene.screen != "vendor" or not params.get("ctrl") or
                                    not score_run.supply.begin_purchase(zone_id,begin,choice.point)):
                                rejection = "unverified_purchase"
                                return {"ok":False,"vetoed":rejection}
                            reservation = score_run.supply
                        if command == "click" and choice.label == "atlas_allocate":
                            if scene.screen != "atlas_tree" or not score_run.atlas_progress.accepted(choice.point):
                                rejection = "unverified_atlas_point"
                                return {"ok":False,"vetoed":rejection}
                            reservation = score_run.atlas_progress
                        result = _dispatch(bot.call_worker, lost, command, params,hold_deadline=actions.hold_deadline,
                                           allow_own_right=_actions_holding_right(actions),allow_m4=m4,
                                           reservation=reservation)
                        at = time.monotonic()
                        completed_command = at
                        stages["worker"] += round((at-begin)*1000)
                        if wire is not None:
                            wire.record(command, params, result, at)
                        diag.record_attack_response(getattr(session, "worker", None), command, params, result)
                        if _is_cooldown_result(result) or any(result.get(k) for k in (
                                "error", "skipped", "redirected", "vetoed", "dropped", "stale", "interrupted")):
                            rejection = "worker_rejected"
                            return {"ok": False, "vetoed": "worker_rejected"}
                        labels = (_vision_hold_labels(params, bindings) if command == "vision_hold" else
                                  ["skill_2"] if m4 else ["mouse_left"] if command == "click" else
                                  list(choice.keys) if command == "press_key" else [])
                        if command != "mouse_curve":
                            sent.extend(labels)
                        diag.record_input(command, labels=labels, duration_ms=(at - begin) * 1000.)
                        return result

                    try:
                        if not 0 <= time.monotonic() - start < .40:
                            release_held_inputs()
                            rejection = "prediction_stale"
                            diag.record_veto("prediction_stale", "화면 갱신 후 다시 선택합니다.")
                            return
                        if choice.kind == "panel" and choice.label == "open_tab_map":
                            release_held_inputs()
                            checked = view()
                            if checked and checked.screen == scene.screen and "tab_map_closed" in checked.signals:
                                acked = send("press_key",dict(keys="tab",holdMs=45)).get("ok") is True
                                if acked:
                                    tab_map_guard.record_toggle(bot.count_tab_overlay_wall_pixels_bgr(last_frame),after)
                                    diag.record_gate("tab_overlay_map_open")
                        elif choice.kind == "panel" and choice.label in ("open_atlas_tree","close_atlas_tree"):
                            release_held_inputs()
                            from .vision_atlas_progress import atlas_binding
                            checked = view()
                            required = "atlas_check_available" if choice.label=="open_atlas_tree" else "atlas_close_ready"
                            if (checked and checked.screen == scene.screen and required in checked.signals
                                    and atlas_binding(config_text) and score_run.private_hub(zone_id,after)):
                                acked = send("press_key",dict(keys="Ctrl+U",holdMs=45)).get("ok") is True
                        elif choice.kind != "play":
                            release_held_inputs()
                            if choice.kind == "wait":
                                acked = not _actions_holding(actions)
                            else:
                                acked = _score_ui(selected, shot, view, send, frames=lambda: (frame,last_frame))
                                if acked and choice.label == "ring" and scene.screen == "hideout":
                                    perf_hideout_portal_acked = True
                        elif choice.keys == ("flask",):
                            release_held_inputs()
                            if allow():
                                acked = send("press_key", dict(keys="1", holdMs=45)).get("ok") is True
                        else:
                            if vision_ranged.is_right_side_cursor(prediction, shot):
                                result = ranged_gate.evaluate(
                                    prediction, shot=shot, frame=frame, bindings=bindings, bot=bot,
                                    now=time.monotonic(), panel_veto=panel_veto, expected_hwnd=hwnd,
                                    sampled=choice,
                                )
                                if not result.permit or not vision_ranged.attach_permit(shot, result.permit):
                                    rejection = result.reason or "right_exec_veto"
                                    return
                            if wire is not None:
                                wire.begin(
                                    frame,
                                    _score_walk_zone_key(_perf_z_name, zone_id),
                                    pre_kind,
                                    start,
                                    prediction,
                                    source="score_policy",
                                )
                            roles = _verify_attacks(skill_frame, prediction["keys"], slots,
                                                    expected=selected.skill_name,bindings=bindings)
                            success = actions.step_sustained(
                                prediction, shot=shot, frame=frame, bindings=bindings, sampled=choice,
                                allow=allow, worker=send, role_by_key=roles, release_worker=release_worker,
                            )
                            acked = bool(success and (set(sent) == set(choice.keys) or
                                         (actions.last_hold_was_keep and not sent)))
                            if not acked and rejection == "target_shifted":
                                rejection = actions.last_drop_reason or "ack_mismatch"
                            if wire is not None:
                                wire.finish(actions, prediction, None, acked)
                            if acked and sent and decision and scene.screen == "field" and pre_kind in ("field", "combat"):
                                feedback.offer(frame, start, time.monotonic(), sent, prediction["cursor"])
                    except demo._End as exc:
                        if str(exc) != "unsafe_screen":
                            raise
                        rejection = "unsafe_screen"
                    except _Stop as exc:
                        rejection = exc.code
                        if exc.code not in _PER_ACTION_VETO_CODES:
                            raise
                        diag.record_veto(exc.code, str(exc), exc.detail)
                    finally:
                        vision_ranged.clear_permit(shot)
                        if decision is not None:
                            score_run.ack(decision, acked, time.monotonic(), reason=rejection, stages_ms=stages)
                            if acked and score_run.enemy and choice.point and score_run.shot is decision and perf_events is not None:
                                _, had_hb, ack_enemy_count = _build_combat_exam_ack_metrics(scene)
                                perf_events.note_combat_action_acked(
                                    action="attack_burst", zone_key=_perf_z_name, zone_kind=pre_kind,
                                    target_xy=tuple(prediction["cursor"]), had_target=True, had_healthbar=had_hb,
                                    enemy_count=ack_enemy_count, hp_ratio=scene.life, xp_fill=score_run.xp,
                                )
                        if not acked:
                            release_held_inputs()
                            if not decision:
                                score_run.hold_failed(after,zone_id,rejection)
                            elif rejection == "unsafe_screen":
                                score_run.unverified(after, zone_id, 0)
                            diag.record_drop(rejection)

                ensure_session_and_overlay(hwnd, pid, guard)
                if cleanup:
                    guard()
                    seq=verify_worker_and_read_seq(require_unchanged=True)
                    if (_desktop_idle_seconds()>=3. and
                            _movement_cleanup(score_run,zone_tracker.instance_key,bindings,created)==cleanup):
                        result=bot.call_worker("release_interrupted_movement",
                                               dict(keys=list(cleanup),inputSeq=seq[0],mouseSeq=seq[1]))
                        if result.get("ok"):
                            diag.record_gate("movement_released")
                        elif result.get("error"):
                            diag.record_gate("movement_release_request_error")
                        else:
                            diag.record_gate("movement_release_refused")
                    _require_idle_keyboard()
                if had_recovery:
                    predictor.reset()
                    clicks.reset_pair()
                    ranged_gate.reset()
                    reset_opportunity()
                    if isinstance(getattr(feedback, "epoch", None), int):
                        feedback.epoch += 1
                    had_recovery = False

                preflight_window_safe(hwnd, pid, created)
                if source is None:
                    source = demo.GameFrames(foreground, frame_id_gen, native=score_run is not None)
                    source.start()

                diag.stage("running", "플레이 실행")
                diag.mark_running()
                after = None
                no_frame_streak = 0
                no_frame_started = None

                while not cancel.is_set():
                    if rest_scheduler is not None:
                        _cur_zone_kind_rest = str(getattr(zone_tracker, "zone_kind", "") or "")
                        _safe_rest_now = _cur_zone_kind_rest in ("hideout", "town", "")
                        _rest_snap = rest_scheduler.tick(safe_to_rest=_safe_rest_now)
                        diag.record_rest_schedule(_rest_snap)
                        if _rest_snap.get("resting"):
                            if not rest_released_inputs:
                                if score_run is not None:
                                    score_run.interrupt()
                                    score_run.policy.save()
                                    release_held_inputs()
                                try:
                                    bot.call_worker("vision_release", {})
                                except Exception:
                                    pass
                                rest_released_inputs = True
                            # 휴식 중에는 입력/프레임 중단이 정상 상태이므로 lost_state / no_frame 오복구 루프를 차단
                            lost.clear()
                            no_frame_streak = 0
                            no_frame_started = None
                            after = None
                            wait_cancellable(1.0)
                            continue
                        rest_released_inputs = False
                    guard()
                    if not liveness.snapshot().safe_for_window_calls:
                        preflight_window_safe(hwnd, pid, created)
                    rect = demo._client(hwnd)
                    shot, image = source.read(timeout=.3, after=after)
                    if after is not None and _is_short_no_frame(shot):
                        guard()
                        _require(
                            rect == demo._client(hwnd),
                            "게임 창 크기가 변경되어 다시 확인합니다.",
                            code="client_rect_changed",
                            category="focus",
                        )
                        verify_worker_and_read_seq(require_unchanged=True)
                        now_gap = time.monotonic()
                        if no_frame_started is None:
                            no_frame_started = now_gap
                        no_frame_streak += 1
                        if (
                            no_frame_streak <= _SHORT_NO_FRAME_MAX_STREAK
                            and (now_gap - no_frame_started) <= _SHORT_NO_FRAME_MAX_SEC
                        ):
                            release_held_inputs()
                            clicks.reset_pair()
                            ranged_gate.reset()
                            diag.record_gate("capture_no_frame_gap")
                            diag.record_short_frame_gap()
                            wait_cancellable(_SHORT_NO_FRAME_RETRY_DELAY)
                            continue
                    handle_no_frame_liveness(shot)
                    _capture_ok(shot, hwnd, after)
                    no_frame_streak = 0
                    no_frame_started = None
                    after = shot["captureStart"]
                    frame, _ = demo._crop(shot, image, rect, native=score_run is not None)
                    if score_run is not None:
                        score_run.reader.bind(frame, demo.client_view(shot, image, rect), shot["captureStart"])
                    _require(
                        frame.shape == (576, 960, 3) and frame.dtype == "uint8",
                        "게임 화면 프레임 형식이 올바르지 않습니다.",
                        code="invalid_frame_shape",
                        category="guard",
                    )
                    live_snap = liveness.observe(frame, shot.get("frameId"), after)
                    diag.record_liveness(live_snap)
                    if not live_snap.allow_play:
                        in_static_wp_ui = (
                            town_gate is not None
                            and live_snap.state == LivenessState.FROZEN_SCREEN
                            and live_snap.reason_code == "frozen_world"
                            and live_snap.safe_for_window_calls
                            and (
                                _town_state_name(getattr(town_gate, "state", ""))
                                in ("awaiting_waypoint_map", "waypoint_select", "awaiting_transition")
                                or bool(
                                    callable(getattr(town_gate, "_waypoint_map_fn", None))
                                    and town_gate._waypoint_map_fn(frame)
                                )
                            )
                        )
                        in_static_atlas_ui = _should_allow_atlas_static_frozen_screen(
                            live_snap, atlas_controller
                        )
                        _hub_zone_kind = str(
                            getattr(zone_tracker, "log_zone_kind", "")
                            or getattr(zone_tracker, "zone_kind", "")
                            or ""
                        )
                        in_static_score_hub_ui = _should_allow_score_hub_static_frozen_screen(
                            live_snap,
                            score_run=score_run,
                            zone_kind=_hub_zone_kind,
                            frame=frame,
                            zone=str(getattr(zone_tracker, "instance_key", "") or ""),
                            now=float(after or 0.0),
                            raw=score_run.raw_frame if score_run is not None else None,
                        )
                        if in_static_wp_ui or in_static_atlas_ui or in_static_score_hub_ui:
                            release_held_inputs()
                            liveness.reset()
                        else:
                            release_held_inputs()
                            clicks.reset_pair()
                            ranged_gate.reset()
                            reset_opportunity()
                            if live_snap.state == LivenessState.RECOVERING or (
                                live_snap.state == LivenessState.NO_FRAME
                                and live_snap.safe_for_window_calls
                                and live_snap.reason_code in ("frame_timeout", "no_frame")
                            ):
                                liveness_was_recovering = True
                                emitter.emit(
                                    f"{mode_label} 복구 확인 중 ({live_snap.evidence.get('recovery_moving_streak', 0)}/"
                                    f"{live_snap.evidence.get('recovery_moving_required', 0)}, Esc로 정지)",
                                    kind="system",
                                    force=True,
                                )
                                continue
                            raise_liveness_block(live_snap)
                    if liveness_was_recovering:
                        predictor.reset()
                        clicks.reset_pair()
                        ranged_gate.reset()
                        reset_opportunity()
                        diag.mark_running()
                        liveness_was_recovering = False
                    screen_check_exc = None
                    try:
                        demo._check_screen(bot, frame)
                    except demo._End as exc:
                        release_held_inputs()
                        _exc_detail = getattr(exc, "detail", "")
                        _rev_hp_ratio = None
                        if str(exc) == "unsafe_screen":
                            try:
                                _diag_fn = getattr(bot, "diagnose_ingame_hud_bgr", None)
                                _hinfo = _diag_fn(frame) if callable(_diag_fn) else {}
                                if not isinstance(_hinfo, dict):
                                    _hinfo = {}
                                _hinfo["detail"] = str(_exc_detail or "")
                                _hinfo["zone_kind"] = str(zone_tracker.log_zone_kind or "")
                                _est_fn = getattr(bot, "estimate_hp_mp_ratio_bgr", None)
                                if callable(_est_fn):
                                    _hp_d, _mp_d = _est_fn(frame)
                                    _rev_hp_ratio = float(_hp_d)
                                    _hinfo["hp"] = round(_rev_hp_ratio, 3)
                                    _hinfo["mp"] = round(float(_mp_d), 3)
                                diag.record_hud_diag(_hinfo)
                            except Exception:
                                pass
                        _cur_zone_for_revive = str(zone_tracker.log_zone_kind or zone_tracker.zone_kind or "")
                        if (
                            score_run is None and str(exc) == "unsafe_screen"
                            and _allow_auto_revive_click(
                                practice=bool(practice),
                                detail=_exc_detail,
                                zone_kind=_cur_zone_for_revive,
                                hp_ratio=_rev_hp_ratio,
                            )
                        ):
                            now_rev = time.monotonic()
                            if (now_rev - last_revive_click_mono) >= 3.5:
                                try:
                                    from . import vision_io_core as _ckpt
                                    rev_pt = _ckpt.revive_point(frame)
                                except Exception:
                                    rev_pt = None
                                if rev_pt is not None:
                                    guard()
                                    verify_worker_and_read_seq(require_unchanged=True)
                                    now_hb = time.time()
                                    rev_sample = dict(
                                        pid=os.getpid(),
                                        running=True,
                                        mode="vision",
                                        frameId=shot["frameId"],
                                    )
                                    _write_json_retry(
                                        bot,
                                        bot.STATUS_FILE,
                                        dict(rev_sample, updatedAt=now_hb),
                                        cancel,
                                        code="status_write_failed",
                                        message="상태 파일 갱신에 실패해 복구합니다.",
                                        category="worker",
                                        stop_label=stop_label,
                                        mode_label=mode_label,
                                    )
                                    _write_json_retry(
                                        bot,
                                        bot.STREAM_STATUS_FILE,
                                        dict(rev_sample, ts=now_hb),
                                        cancel,
                                        code="stream_status_write_failed",
                                        message="스트림 상태 파일 갱신에 실패해 복구합니다.",
                                        category="worker",
                                        stop_label=stop_label,
                                        mode_label=mode_label,
                                    )
                                    rx, ry = rev_pt
                                    fh, fw = frame.shape[:2]
                                    sx = rect[0] + round(rx / float(fw) * rect[2])
                                    sy = rect[1] + round(ry / float(fh) * rect[3])
                                    bot.call_worker("mouse_curve", {"x": sx, "y": sy, "duration": 55})
                                    bot.call_worker("click", {"x": sx, "y": sy, "button": "left", "holdMs": 45, "aimed": True})
                                    last_revive_click_mono = now_rev
                                    diag.record_gate("revive_click")
                                    emitter.emit(f"{mode_label} · 체크포인트에서 부활 시도", kind="action", force=True)
                                    continue
                        if (score_run is not None and str(exc) == "unsafe_screen" and (
                                _exc_detail in ("메뉴 또는 패널", "사망 화면", "HUD 미감지", "생명력 확인 실패")
                                or (_exc_detail == "채팅 입력창" and zone_tracker.log_zone_kind == "hideout"
                                    and score_run.private_hub(zone_tracker.instance_key, after)))):
                            screen_check_exc = exc
                        elif _should_allow_atlas_panel_unsafe_screen(
                            exc,
                            zone_kind=zone_tracker.log_zone_kind,
                            atlas_controller=atlas_controller,
                        ):
                            screen_check_exc = exc
                        elif (
                            str(exc) == "unsafe_screen"
                            and town_gate is not None
                            and not getattr(town_gate, "is_stopped", False)
                            and getattr(exc, "detail", "") not in ("채팅 입력창", "사망 화면")
                        ):
                            cur_town_state = _town_state_name(getattr(town_gate, "state", ""))
                            if (
                                cur_town_state != "idle"
                                or zone_tracker.log_zone_kind in ("town", "hideout")
                            ):
                                screen_check_exc = exc
                            else:
                                raise
                        else:
                            raise
                    guard()
                    _require(
                        rect == demo._client(hwnd),
                        "게임 창 크기가 변경되어 다시 확인합니다.",
                        code="client_rect_changed",
                        category="focus",
                    )
                    diag.record_frame()
                    if screen_check_exc is None:
                        last_hud_diag_refresh_mono = _maybe_refresh_healthy_hud_diag(
                            diag,
                            bot,
                            frame,
                            zone_kind=str(zone_tracker.log_zone_kind or zone_tracker.zone_kind or ""),
                            last_refresh_mono=last_hud_diag_refresh_mono,
                        )
                        if currency_counter is not None and _scan_inventory_slots_summary is not None:
                            try:
                                _inv_s = _scan_inventory_slots_summary(frame)
                                if _inv_s.get("inventory_open"):
                                    currency_counter.observe_inventory_frame(frame, inventory_open=True)
                                    diag.record_currency_metrics(currency_counter.snapshot())
                            except Exception:
                                pass
                    frame_sig = _frame_visual_sig(frame)
                    diag.record_frame_progress(frame_sig)
                    if clicks.observe_frame(frame_sig):
                        diag.record_gate("left_progress_unlocked")
                    sample = dict(pid=os.getpid(), running=True, mode="vision", frameId=shot["frameId"])
                    verify_worker_and_read_seq(require_unchanged=True)
                    if screen_check_exc is None and 0 <= time.monotonic() - after <= .16:
                        feedback.offer(frame, after)
                    _write_atlas_worker_heartbeats(
                        bot,
                        sample,
                        cancel,
                        stop_label=stop_label,
                        mode_label=mode_label,
                    )
                    pre_kind = "unknown"
                    pre_changed = False
                    if score_run is not None or (practice is True and not preview and PracticePPO is not None):
                        pre_kind, pre_changed = zone_tracker.poll(force=True)
                        _perf_deaths_now = int(zone_tracker.death_count)
                        _perf_deaths_delta = max(0, _perf_deaths_now - perf_prev_deaths)
                        perf_prev_deaths = _perf_deaths_now
                        _perf_z_name = str(zone_tracker.log_zone_name or zone_tracker.zone_name or "")
                        _trusted_pre_changed = bool(pre_changed and _perf_z_name and pre_kind != "unknown")
                        if _trusted_pre_changed and tab_map_guard is not None:
                            tab_map_guard.reset_for_zone()
                        if pre_changed or _perf_deaths_delta or pre_kind not in ("field", "combat") or screen_check_exc is not None:
                            interrupt_walk()
                        if _trusted_pre_changed:
                            perf_zone_transition_seq += 1
                            if perf_exit_click_acked and _make_perf_evidence_id is not None:
                                perf_exit_trusted_evidence = {
                                    "event_id": _make_perf_evidence_id(
                                        diag.session_id,
                                        "exit_zone",
                                        perf_zone_transition_seq,
                                        perf_prev_zone_key,
                                        _perf_z_name,
                                    ),
                                    "verified": True,
                                    "kind": "zone_transition",
                                }
                            if (
                                perf_hideout_portal_acked
                                and perf_prev_zone_kind in ("hideout", "town", "hub")
                                and pre_kind in ("field", "combat")
                                and zone_tracker.is_atlas_map
                            ):
                                if _make_perf_evidence_id is not None:
                                    perf_atlas_entry_evidence = {
                                        "event_id": _make_perf_evidence_id(
                                            diag.session_id,
                                            "atlas_map_entry",
                                            perf_zone_transition_seq,
                                            _perf_z_name,
                                        ),
                                        "verified": True,
                                        "kind": "map_entered",
                                    }
                                if perf_events is not None:
                                    try:
                                        perf_events.note_map_entry_confirmed(
                                            from_zone_kind=perf_prev_zone_kind,
                                            to_zone_key=_perf_z_name,
                                            to_zone_kind=pre_kind,
                                            trusted_transition=True,
                                            committed_portal_entry=True,
                                            entry_key=f"seq_{perf_zone_transition_seq}",
                                        )
                                    except Exception:
                                        pass
                                perf_hideout_portal_acked = False
                                perf_map_banner_streak = 0
                        if perf_events is not None:
                            try:
                                perf_events.observe_zone_state(
                                    zone_key=_perf_z_name,
                                    zone_kind=pre_kind,
                                    trusted_transition=_trusted_pre_changed,
                                    deaths_delta=_perf_deaths_delta,
                                    transition_seq=perf_zone_transition_seq,
                                )
                                perf_events.maybe_schedule_evaluate()
                            except Exception:
                                pass
                        perf_prev_zone_kind = pre_kind
                        perf_prev_zone_key = _perf_z_name
                        if score_run is not None:
                            shot["client"] = rect
                            _play_score_frame()
                            diag.score_snapshot = score_run.snapshot()
                            consecutive_recoveries = 0
                            continue
                        if atlas_controller is not None and zone_tracker.death_count > 0:
                            try:
                                if atlas_controller.record_death(zone_tracker.death_count) is not None:
                                    diag.record_atlas(atlas_controller.snapshot())
                                elif atlas_controller.snapshot().get("deaths", 0) != zone_tracker.death_count:
                                    diag.record_atlas(atlas_controller.snapshot())
                            except Exception:
                                pass
                        if pre_changed:
                            interrupt_ppo()
                        _curr_delta_exalt = 0.0
                        _curr_cph_delta_norm = 0.0
                        _curr_cph_norm = 0.0
                        if currency_counter is not None:
                            try:
                                _log_ex = float(zone_tracker.currency_exalt_gained)
                                if _log_ex > currency_prev_log_exalt:
                                    currency_counter.record_direct_gain(_log_ex - currency_prev_log_exalt, source="client_log")
                                    currency_prev_log_exalt = _log_ex
                                _c_snap = currency_counter.snapshot()
                                _curr_cph_norm = min(1.0, float(_c_snap.get("currency_per_hour", 0.0)) / 100.0)
                                diag.record_currency_metrics(_c_snap)
                            except Exception:
                                pass
                        if hideout_executor is not None:
                            try:
                                _in_hub_exec = pre_kind in ("hideout", "town")
                                _h_step, _h_done, _h_axis, _h_action = hideout_executor.pop_ready_step(is_hideout=_in_hub_exec)
                                if _h_step is not None and _in_hub_exec:
                                    _h_dispatch_res = None
                                    if _h_step.kind == "press_key" and _h_step.key:
                                        _h_dispatch_res = _dispatch(bot.call_worker, lost, "press_key", {"keys": _h_step.key, "holdMs": 45})
                                        diag.record_input("press_key", duration_ms=45)
                                    elif _h_step.kind in ("click", "ctrl_click") and _h_step.point is not None and isinstance(rect, (list, tuple)) and len(rect) == 4:
                                        _hl, _ht, _hw, _hh = rect
                                        _hsx = int(round(_hl + float(_h_step.point[0]) * _hw))
                                        _hsy = int(round(_ht + float(_h_step.point[1]) * _hh))
                                        _h_dispatch_res = _dispatch_atlas_click(
                                            bot.call_worker,
                                            lost,
                                            _hsx,
                                            _hsy,
                                            button="left",
                                            duration=55,
                                            ctrl=(_h_step.kind == "ctrl_click"),
                                        )
                                        diag.record_input("mouse_curve", duration_ms=55)
                                        diag.record_input("click", duration_ms=40)
                                    _h_acked = (
                                        isinstance(_h_dispatch_res, dict)
                                        and _h_dispatch_res.get("ok") is True
                                        and not _is_cooldown_result(_h_dispatch_res)
                                        and not _h_dispatch_res.get("error")
                                    )
                                    diag.record_hideout_executor(hideout_executor.snapshot())
                                    if _h_acked and perf_events is not None:
                                        _h_zone_key = str(zone_tracker.log_zone_name or zone_tracker.zone_name or "unknown")
                                        if _h_axis == "trade_rl" and trade_rl is not None:
                                            perf_events.note_trade_craft_attempt_acked(
                                                action=_h_action,
                                                step_label=_h_step.label,
                                                acked=True,
                                                zone_key=_h_zone_key,
                                                zone_kind=pre_kind,
                                            )
                                        elif _h_axis == "build_rl" and build_rl is not None:
                                            perf_events.note_build_research_attempt_acked(
                                                action=_h_action,
                                                step_label=_h_step.label,
                                                acked=True,
                                                zone_key=_h_zone_key,
                                                zone_kind=pre_kind,
                                            )
                                    if _h_done:
                                        if _h_axis == "atlas_rl" and atlas_rl is not None:
                                            diag.record_atlas_rl(atlas_rl.snapshot())
                                        elif _h_axis == "trade_rl" and trade_rl is not None:
                                            diag.record_trade_rl(trade_rl.snapshot())
                                        elif _h_axis == "build_rl" and build_rl is not None:
                                            diag.record_build_rl(build_rl.snapshot())
                                    release_held_inputs()
                                    diag.record_gate("hideout_executor_step")
                                    continue
                            except Exception:
                                pass
                        if meta_rl is not None and _MetaStateFeatures is not None:
                            try:
                                _meta_now = time.monotonic()
                                _m_deaths_now = int(zone_tracker.death_count)
                                _m_deaths_delta = max(0, _m_deaths_now - meta_prev_deaths)
                                _m_atlas_score = (
                                    float(atlas_controller.snapshot().get("total_score", 0.0))
                                    if atlas_controller is not None else 0.0
                                )
                                _m_route_snap = route_runtime.snapshot() if route_runtime is not None else {}
                                _m_cbt_snap = combat_rl.snapshot() if combat_rl is not None else {}
                                _m_route_learns = int(_m_route_snap.get("learns", 0) or 0)
                                _m_cbt_learns = int(_m_cbt_snap.get("learns", 0) or 0)
                                _m_arl_snap = atlas_rl.snapshot() if atlas_rl is not None else {}
                                _m_arl_learns = int(_m_arl_snap.get("learns", 0) or 0)
                                _m_trl_snap = trade_rl.snapshot() if trade_rl is not None else {}
                                _m_trl_learns = int(_m_trl_snap.get("learns", 0) or 0)
                                _m_brl_snap = build_rl.snapshot() if build_rl is not None else {}
                                _m_brl_learns = int(_m_brl_snap.get("learns", 0) or 0)
                                _m_due = (
                                    (_meta_now - meta_last_step_mono) >= 3.0
                                    or pre_changed
                                    or _m_deaths_delta > 0
                                    or _m_atlas_score > meta_prev_atlas_score
                                    or _m_route_learns > meta_prev_route_learns
                                    or _m_cbt_learns > meta_prev_combat_learns
                                    or _m_arl_learns > meta_prev_atlas_rl_learns
                                    or _m_trl_learns > meta_prev_trade_rl_learns
                                    or _m_brl_learns > meta_prev_build_rl_learns
                                )
                                if _m_due:
                                    if meta_last_step_mono <= 0:
                                        _meta_credit_state = {}
                                    else:
                                        if currency_counter is not None:
                                            _curr_delta_exalt, _curr_cph_delta_norm = currency_counter.consume_reward_deltas()
                                        _credit_meta_rl_from_verified_events(
                                            meta_rl,
                                            perf_events,
                                            _meta_credit_state,
                                        )
                                    _m_hp = float(combat_prev_hp_ratio if combat_prev_hp_ratio is not None else 1.0)
                                    _m_loot_fails = int(getattr(vision_loot_rl, "consecutive_fails", 0) or 0) if vision_loot_rl is not None else 0
                                    _m_inv_free = max(0.1, round(1.0 - 0.2 * _m_loot_fails, 2))
                                    _m_atlas_reason = str((atlas_controller.snapshot() if atlas_controller is not None else {}).get("last_reason") or "")
                                    _m_state = _MetaStateFeatures(
                                        is_hideout=(pre_kind in ("hideout", "town")),
                                        is_field=(pre_kind in ("field", "combat")),
                                        enemy_count_norm=0.2 if (_m_cbt_learns > meta_prev_combat_learns) else 0.0,
                                        hp_ratio=_m_hp,
                                        recent_death_rate=min(1.0, _m_deaths_now / 3.0),
                                        has_waystone=(_m_atlas_reason != "no_waystone_candidates"),
                                        inventory_free_ratio=_m_inv_free,
                                        currency_rate_norm=_curr_cph_norm,
                                        last_axis_reward=float(meta_rl.snapshot().get("last_reward") or 0.0),
                                    )
                                    _m_dec = meta_rl.decide(
                                        _m_state,
                                        esc_pressed=False,
                                        foreground_ok=True,
                                        exclude_legacy_route=bool(pure_vision_ai),
                                    )
                                    _record_meta_selection(perf_events, _m_dec, _meta_credit_state)
                                    diag.record_meta_rl(meta_rl.snapshot())
                                    meta_last_step_mono = _meta_now
                                    meta_prev_atlas_score = _m_atlas_score
                                    meta_prev_deaths = _m_deaths_now
                                    meta_prev_route_learns = _m_route_learns
                                    meta_prev_combat_learns = _m_cbt_learns
                                    meta_prev_atlas_rl_learns = _m_arl_learns
                                    meta_prev_trade_rl_learns = _m_trl_learns
                                    meta_prev_build_rl_learns = _m_brl_learns
                            except Exception:
                                pass
                        if (trade_rl is not None or build_rl is not None):
                            try:
                                _tb_now = time.monotonic()
                                _tb_deaths = int(zone_tracker.death_count)
                                _tb_deaths_delta = max(0, _tb_deaths - trade_build_prev_deaths)
                                if (_tb_now - trade_build_last_step_mono) >= 10.0 or pre_changed or _tb_deaths_delta > 0:
                                    _in_hub = pre_kind in ("hideout", "town")
                                    _tb_pickups_now = int(getattr(vision_loot_rl, "pickups", 0) or 0) if vision_loot_rl is not None else 0
                                    _tb_delta_pickups = max(0, _tb_pickups_now - trade_build_prev_pickups)
                                    if _curr_delta_exalt <= 0.0 and _tb_delta_pickups == 0:
                                        trade_idle_ticks += 1
                                    else:
                                        trade_idle_ticks = 0
                                    if trade_rl is not None and _TradeStateFeatures is not None:
                                        _craft_ev = 0.0
                                        if market_price_learner is not None:
                                            _mp_snap = market_price_learner.snapshot()
                                            diag.record_market_price(_mp_snap)
                                            _last_lk = _mp_snap.get("last_lookup")
                                            if isinstance(_last_lk, dict) and _last_lk.get("known") and _last_lk.get("signature"):
                                                _craft_ev = market_price_learner.compute_craft_ev_margin(
                                                    str(_last_lk["signature"]),
                                                    craft_cost_exalt=max(1.0, float(_last_lk.get("estimated_exalt", 0.0)) * 0.65),
                                                )
                                        _t_state = _TradeStateFeatures(
                                            is_hideout=_in_hub,
                                            currency_count_norm=min(1.0, max(0.05, _curr_cph_norm + _tb_pickups_now * 0.05)),
                                            currency_per_hour_norm=_curr_cph_norm,
                                            stash_sellable_norm=min(1.0, 0.15 + _tb_pickups_now * 0.10) if _in_hub else 0.0,
                                            upgrade_gap_norm=0.25 if _tb_deaths > 0 else 0.15,
                                            craft_ev_margin=_craft_ev,
                                            market_active=_in_hub,
                                        )
                                        _t_dec = trade_rl.decide(
                                            _t_state,
                                            esc_pressed=False,
                                            foreground_ok=True,
                                            allow_planning_in_field=bool(pure_vision_ai),
                                        )
                                        if hideout_executor is not None and _in_hub and _t_dec.active and _t_dec.action in ("search_trade_upgrade", "list_on_angie_market"):
                                            hideout_executor.enqueue("trade_rl", _t_dec.action, is_hideout=True)
                                            diag.record_hideout_executor(hideout_executor.snapshot())
                                        diag.record_trade_rl(trade_rl.snapshot())
                                    if build_rl is not None and _BuildStateFeatures is not None:
                                        _c_snap = combat_rl.snapshot() if combat_rl is not None else {}
                                        _b_bal = balance_tracker.snapshot() if balance_tracker is not None else {}
                                        _revive_deaths = int(diag.gate_reasons.get("revive_click", 0))
                                        _eff_deaths = max(int(_tb_deaths), _revive_deaths)
                                        _eff_death_rate = min(1.0, _eff_deaths / 3.0)
                                        _c_attacks = int(_c_snap.get("attacks", 0) or 0)
                                        _c_dodges = int(_c_snap.get("dodges", 0) or 0)
                                        _c_flasks = int(_c_snap.get("flasks", 0) or 0)
                                        _clear_spd = min(1.0, max(0.25, 0.45 + 0.05 * min(10, _c_attacks) - 0.15 * _eff_deaths))
                                        _hp_est = float((diag._hud_diag or {}).get("l_dom", 0.90) or 0.90) if isinstance(getattr(diag, "_hud_diag", None), dict) else 0.90
                                        _cur_atlas_tier = int((atlas_rl.snapshot().get("target_tier", 1) if atlas_rl is not None else 1) or 1)
                                        _b_state = _BuildStateFeatures(
                                            is_hideout=_in_hub,
                                            recent_death_rate=_eff_death_rate,
                                            clear_speed_norm=_clear_spd,
                                            tier_norm=min(1.0, max(0.0, _cur_atlas_tier / 16.0)),
                                            unspent_passive_norm=0.2 if (_in_hub and _eff_deaths > 0) else 0.0,
                                            weapon_set_gap=0.2 if _in_hub else 0.0,
                                            respec_budget_norm=0.5 if _in_hub else 0.0,
                                        )
                                        _b_dec = build_rl.decide(
                                            _b_state,
                                            esc_pressed=False,
                                            foreground_ok=True,
                                            allow_planning_in_field=bool(pure_vision_ai),
                                        )
                                        _b_guidance = build_rl.update_live_guidance(
                                            deaths_count=_eff_deaths,
                                            recent_death_rate=_eff_death_rate,
                                            flask_uses=_c_flasks,
                                            attacks=_c_attacks,
                                            dodges=_c_dodges,
                                            hp_ratio=min(1.0, max(0.0, _hp_est)),
                                            clear_speed_norm=_clear_spd,
                                            dps_weight=float(_b_bal.get("dps_weight", 0.5) or 0.5),
                                            ehp_weight=float(_b_bal.get("ehp_weight", 0.5) or 0.5),
                                        )
                                        if hideout_executor is not None and _in_hub and _b_dec.active and _b_dec.action in ("invest_offense_passive", "invest_defense_passive", "tune_weapon_set_split"):
                                            hideout_executor.enqueue("build_rl", _b_dec.action, is_hideout=True)
                                            diag.record_hideout_executor(hideout_executor.snapshot())
                                        diag.record_build_rl(build_rl.snapshot())
                                        if isinstance(_b_bal, dict):
                                            _merged_metrics = dict(_b_bal)
                                            _merged_metrics.update(_b_guidance)
                                            diag.record_build_metrics(_merged_metrics)
                                        trade_build_prev_clear_spd = _clear_spd
                                    trade_build_prev_pickups = _tb_pickups_now
                                    trade_build_last_step_mono = _tb_now
                                    trade_build_prev_deaths = _tb_deaths
                            except Exception:
                                pass
                        if atlas_rl is not None and _AtlasStateFeatures is not None:
                            try:
                                _arl_now = time.monotonic()
                                _arl_deaths = int(zone_tracker.death_count)
                                _arl_deaths_delta = max(0, _arl_deaths - atlas_rl_prev_deaths)
                                _arl_snap_ctrl = atlas_controller.snapshot() if atlas_controller is not None else {}
                                _arl_score = float(_arl_snap_ctrl.get("total_score", 0.0) or 0.0)
                                _arl_last_reason = str(_arl_snap_ctrl.get("last_reason") or "")
                                _arl_tier = int(_arl_snap_ctrl.get("current_tier", 1) or 1)
                                # Execute queued hideout stash steps safely (only in hideout, NEVER Esc)
                                if pre_kind in ("hideout", "town") and atlas_rl_pending_steps and (_arl_now - atlas_rl_last_step_mono) >= 0.7:
                                    _step = atlas_rl_pending_steps.popleft()
                                    if isinstance(rect, (list, tuple)) and len(rect) == 4:
                                        _rl_l, _rl_t, _rl_w, _rl_h = rect
                                        _sx = int(round(_rl_l + float(_step.point[0]) * _rl_w))
                                        _sy = int(round(_rl_t + float(_step.point[1]) * _rl_h))
                                        _dispatch_atlas_click(
                                            bot.call_worker,
                                            lost,
                                            _sx,
                                            _sy,
                                            button="left",
                                            duration=55,
                                            ctrl=(_step.action == "ctrl_click"),
                                        )
                                        diag.record_input("mouse_curve", duration_ms=55)
                                        diag.record_input("click", duration_ms=40)
                                        atlas_rl_last_step_mono = _arl_now
                                        if not atlas_rl_pending_steps:
                                            diag.record_atlas_rl(atlas_rl.snapshot())
                                    release_held_inputs()
                                    diag.record_gate("atlas_stash_step")
                                    continue
                                if pre_kind not in ("hideout", "town") and atlas_rl_pending_steps:
                                    atlas_rl_pending_steps.clear()
                                _arl_due = (
                                    _arl_deaths_delta > 0
                                    or _arl_score > atlas_rl_prev_score
                                    or _arl_last_reason == "no_waystone_candidates"
                                    or (_arl_now - atlas_rl_last_step_mono) >= 15.0
                                )
                                if _arl_due:
                                    _arl_revive_deaths = int(diag.gate_reasons.get("revive_click", 0))
                                    _arl_eff_deaths = max(_arl_deaths, _arl_revive_deaths)
                                    _arl_pickups = int(getattr(vision_loot_rl, "pickups", 0) or 0) if vision_loot_rl is not None else 0
                                    _arl_delta_pickups = max(0, _arl_pickups - atlas_rl_prev_pickups)
                                    _arl_reentries = int(getattr(vision_hideout_rl, "reentries", 0) or 0) if vision_hideout_rl is not None else 0
                                    _arl_delta_reentries = max(0, _arl_reentries - atlas_rl_prev_reentries)
                                    _arl_transitions = int(getattr(vision_exit_rl, "transitions", 0) or 0) if vision_exit_rl is not None else 0
                                    _arl_delta_transitions = max(0, _arl_transitions - atlas_rl_prev_transitions)
                                    _arl_c_snap = combat_rl.snapshot() if combat_rl is not None else {}
                                    _arl_attacks = int(_arl_c_snap.get("attacks", 0) or 0)
                                    _arl_delta_attacks = max(0, _arl_attacks - atlas_rl_prev_attacks)
                                    _arl_clear_spd = min(1.0, max(0.25, 0.45 + 0.05 * min(10, _arl_attacks) - 0.15 * _arl_eff_deaths))
                                    _arl_cph = float((diag._currency_metrics_summary or {}).get("currency_per_hour", 0.0) or 0.0) if isinstance(getattr(diag, "_currency_metrics_summary", None), dict) else 0.0
                                    _arl_cph_norm = min(1.0, max(0.0, (_arl_cph + _arl_delta_pickups * 5.0) / 100.0))
                                    _arl_loot_fails = int(getattr(vision_loot_rl, "consecutive_fails", 0) or 0) if vision_loot_rl is not None else 0
                                    _arl_inv_free = max(0.1, round(1.0 - 0.2 * _arl_loot_fails, 2))
                                    if (
                                        perf_atlas_entry_evidence is not None
                                        and perf_atlas_last_exec_action in ("run_same_tier", "step_up_tier", "step_down_tier")
                                    ):
                                        atlas_rl.observe_outcome(
                                            map_entered_or_cleared=True,
                                            deaths_delta=_arl_deaths_delta,
                                            executed_action=perf_atlas_last_exec_action,
                                            reward_evidence=perf_atlas_entry_evidence,
                                        )
                                        perf_atlas_entry_evidence = None
                                    elif _arl_deaths_delta > 0 and perf_atlas_last_exec_action:
                                        atlas_rl.observe_outcome(
                                            deaths_delta=_arl_deaths_delta,
                                            executed_action=perf_atlas_last_exec_action,
                                        )
                                    _arl_state = _AtlasStateFeatures(
                                        tier_norm=min(1.0, max(0.0, _arl_tier / 16.0)),
                                        recent_death_rate=min(1.0, _arl_eff_deaths / 3.0),
                                        has_waystone=(_arl_last_reason != "no_waystone_candidates"),
                                        inventory_free_ratio=_arl_inv_free,
                                        clear_speed_norm=_arl_clear_spd,
                                        currency_rate_norm=_arl_cph_norm,
                                        is_hideout=(pre_kind in ("hideout", "town")),
                                    )
                                    _arl_dec = atlas_rl.decide(_arl_state, esc_pressed=False, foreground_ok=True)
                                    if _arl_dec.active and _arl_dec.action in ("run_same_tier", "step_up_tier", "step_down_tier"):
                                        perf_atlas_last_exec_action = _arl_dec.action
                                    _arl_plan = atlas_rl.update_live_strategy(
                                        current_tier=_arl_tier,
                                        deaths_count=_arl_eff_deaths,
                                        recent_death_rate=min(1.0, _arl_eff_deaths / 3.0),
                                        clear_speed_norm=_arl_clear_spd,
                                        pickups=_arl_delta_pickups,
                                        currency_per_hour=_arl_cph,
                                        rl_action=_arl_dec.action if _arl_dec.active else None,
                                    )
                                    if vision_hideout_rl is not None:
                                        vision_hideout_rl.set_next_map_plan(
                                            target_tier=int(_arl_plan["target_tier"]),
                                            selected_content=str(_arl_plan["selected_content"]),
                                        )
                                        diag.record_vision_hideout_rl(vision_hideout_rl.snapshot())
                                    if _arl_dec.active and _arl_dec.stash_steps and pre_kind in ("hideout", "town") and _arl_last_reason == "no_waystone_candidates":
                                        atlas_rl_pending_steps.extend(_arl_dec.stash_steps)
                                    diag.record_atlas_rl(atlas_rl.snapshot())
                                    atlas_rl_prev_deaths = _arl_deaths
                                    atlas_rl_prev_score = _arl_score
                                    atlas_rl_prev_pickups = _arl_pickups
                                    atlas_rl_prev_reentries = _arl_reentries
                                    atlas_rl_prev_transitions = _arl_transitions
                                    atlas_rl_prev_attacks = _arl_attacks
                                    atlas_rl_last_step_mono = _arl_now
                            except Exception:
                                pass
                        if (pre_kind in ("hideout", "town")
                                and _AtlasMappingController is not None
                                and _is_atlas_mapping_goal is not None):
                            try:
                                _atlas_goal = (
                                    _play_goal_mod.load_play_goal(root_path.parent)
                                    if _play_goal_mod is not None else ""
                                )
                                if _is_atlas_mapping_goal(_atlas_goal):
                                    if atlas_controller is None:
                                        atlas_controller = _AtlasMappingController(root_path)
                                    if _build_atlas_obs is not None:
                                        _atlas_anchors = _load_atlas_ui_anchors() if _load_atlas_ui_anchors is not None else None
                                        _inv_summary_hub = (
                                            _scan_inventory_slots_summary(frame, _atlas_anchors)
                                            if _scan_inventory_slots_summary is not None
                                            else {"inventory_open": False, "empty_count": 60, "safe_loot_points": ()}
                                        )
                                        if currency_counter is not None and _inv_summary_hub.get("inventory_open"):
                                            try:
                                                currency_counter.observe_inventory_frame(frame, inventory_open=True)
                                                diag.record_currency_metrics(currency_counter.snapshot())
                                            except Exception:
                                                pass
                                        if _AtlasState is not None and atlas_controller.state == _AtlasState.CLEANUP_ITEMS:
                                            if not _inv_summary_hub.get("inventory_open"):
                                                if (after - cleanup_inv_open_sent_mono) >= 1.5:
                                                    _dispatch(bot.call_worker, lost, "press_key", {"keys": "i", "holdMs": 45})
                                                    diag.record_input("press_key", duration_ms=45)
                                                    cleanup_inv_open_sent_mono = after
                                            elif not cleanup_stash_enqueued:
                                                _safe_pts = tuple(_inv_summary_hub.get("safe_loot_points") or ())
                                                if hideout_executor is not None and _safe_pts:
                                                    hideout_executor.enqueue(
                                                        "atlas_rl",
                                                        "stash_loot",
                                                        is_hideout=True,
                                                        safe_loot_points=_safe_pts,
                                                    )
                                                    diag.record_hideout_executor(hideout_executor.snapshot())
                                                    cleanup_stash_enqueued = True
                                                else:
                                                    cleanup_steps_done = True
                                            elif hideout_executor is None or not hideout_executor.has_pending():
                                                cleanup_steps_done = True
                                        else:
                                            cleanup_steps_done = False
                                            cleanup_stash_enqueued = False
                                        hunt_started_mono = 0.0
                                        last_enemy_or_frontier_mono = 0.0
                                        _atlas_obs = _build_atlas_obs(
                                            frame,
                                            zone_kind=pre_kind,
                                            goal_text=_atlas_goal,
                                            anchors=_atlas_anchors,
                                            foreground_ok=True,
                                            esc_pressed=False,
                                            now=after,
                                            cleanup_steps_done=cleanup_steps_done,
                                        )
                                        _atlas_dec = atlas_controller.step(_atlas_obs)
                                        if _atlas_dec.action == "open_inventory":
                                            _dispatch(
                                                bot.call_worker,
                                                lost,
                                                "press_key",
                                                {"keys": "i", "holdMs": 45},
                                            )
                                            diag.record_input("press_key", duration_ms=45)
                                        elif (
                                            _atlas_dec.action in (
                                                "click_map_device",
                                                "select_atlas_node",
                                                "insert_waystone",
                                                "reclaim_waystone",
                                                "close_node_panel",
                                                "click_activate",
                                                "click_portal",
                                            )
                                            and _atlas_dec.point is not None
                                            and _validate_atlas_click_safety is not None
                                        ):
                                            _nx, _ny = float(_atlas_dec.point[0]), float(_atlas_dec.point[1])
                                            _safe_ok, _ = _validate_atlas_click_safety(_nx, _ny, _atlas_anchors)
                                            if _safe_ok and isinstance(rect, (list, tuple)) and len(rect) == 4:
                                                _rl, _rt, _rw, _rh = rect
                                                _sx = int(round(_rl + _nx * _rw))
                                                _sy = int(round(_rt + _ny * _rh))
                                                _use_ctrl = _atlas_dec.action in ("insert_waystone", "reclaim_waystone")
                                                _click_res = _dispatch_atlas_click(
                                                    bot.call_worker,
                                                    lost,
                                                    _sx,
                                                    _sy,
                                                    button="left",
                                                    duration=55,
                                                    ctrl=_use_ctrl,
                                                )
                                                diag.record_input("mouse_curve", duration_ms=55)
                                                diag.record_input("click", duration_ms=40)
                                                diag.record_atlas_click_result(
                                                    action=str(_atlas_dec.action),
                                                    x=_sx,
                                                    y=_sy,
                                                    ok=bool(isinstance(_click_res, dict) and _click_res.get("ok", True)),
                                                    reason=str((_click_res or {}).get("error") or "ok") if isinstance(_click_res, dict) else "ok",
                                                )
                                                if _atlas_dec.action == "click_portal" and isinstance(_click_res, dict) and _click_res.get("ok", True):
                                                    perf_hideout_portal_acked = True
                                    diag.record_atlas(atlas_controller.snapshot())
                                    if _summarize_passive_research is not None:
                                        diag.record_passive_research(_summarize_passive_research(root_path))
                                    if _summarize_endgame_crafting is not None:
                                        diag.record_endgame_crafting(_summarize_endgame_crafting(root_path))
                                    if (
                                        _AtlasState is not None
                                        and atlas_controller.state == _AtlasState.CLEANUP_ITEMS
                                        and _TradeUpgradeRewardScorer is not None
                                    ):
                                        if trade_scorer is None:
                                            trade_scorer = _TradeUpgradeRewardScorer(root_path)
                                        if npc_listing_ctrl is None and _NpcMarketListingController is not None:
                                            npc_listing_ctrl = _NpcMarketListingController(root_path)
                                        if trade_search_ctrl is None and _InGameTradeSearchController is not None:
                                            trade_search_ctrl = _InGameTradeSearchController(root_path)
                                        diag.record_trade(
                                            {
                                                "state": "cleanup_ready",
                                                "npc_listing_ready": npc_listing_ctrl is not None,
                                                "search_ready": trade_search_ctrl is not None,
                                                "cleanup_plan": getattr(_atlas_dec, "cleanup_plan", None),
                                            }
                                        )
                            except Exception as _atlas_exc:
                                _err_code = getattr(_atlas_exc, "code", None) or type(_atlas_exc).__name__
                                diag.record_drop("atlas_click_exc")
                                diag.record_atlas_error(f"{_err_code}: {_atlas_exc}")
                                if atlas_controller is not None:
                                    diag.record_atlas(atlas_controller.snapshot())
                            if _should_yield_to_atlas_hub(pre_kind, atlas_controller):
                                release_held_inputs()
                                diag.record_gate("atlas_hub_exclusive")
                                continue
                        elif (pre_kind in ("field", "combat")
                                and _AtlasMappingController is not None
                                and _AtlasState is not None):
                            if atlas_controller is None:
                                try:
                                    atlas_controller = _AtlasMappingController(root_path)
                                    atlas_controller.sync_direct_field_start(now=after)
                                    if zone_tracker.death_count > 0:
                                        atlas_controller.record_death(zone_tracker.death_count)
                                    diag.record_atlas(atlas_controller.snapshot())
                                except Exception:
                                    pass
                            elif (atlas_controller.state in (
                                        _AtlasState.ENTERING_MAP,
                                        _AtlasState.HUNTING_IN_MAP,
                                        _AtlasState.RETURN_TO_HIDEOUT,
                                    )
                                    and _build_atlas_obs is not None):
                                try:
                                    if hunt_started_mono <= 0.0:
                                        hunt_started_mono = after
                                        last_enemy_or_frontier_mono = after
                                    _atlas_goal = (
                                        _play_goal_mod.load_play_goal(root_path.parent)
                                        if _play_goal_mod is not None else ""
                                    )
                                    _allow_auto_ret = _should_trigger_atlas_hunt_return(atlas_controller)
                                    _hunt_elapsed = max(0.0, after - hunt_started_mono) if _allow_auto_ret else 0.0
                                    _idle_elapsed = max(0.0, after - last_enemy_or_frontier_mono) if _allow_auto_ret else 0.0
                                    _field_obs = _build_atlas_obs(
                                        frame,
                                        zone_kind=pre_kind,
                                        goal_text=_atlas_goal,
                                        foreground_ok=True,
                                        esc_pressed=False,
                                        now=after,
                                        hunt_elapsed_sec=_hunt_elapsed,
                                        no_enemy_no_frontier_sec=_idle_elapsed,
                                    )
                                    _field_dec = atlas_controller.step(_field_obs)
                                    if _field_dec.action == "open_return_portal":
                                        _dispatch(bot.call_worker, lost, "press_key", {"keys": "t", "holdMs": 55})
                                        diag.record_input("press_key", duration_ms=55)
                                        diag.record_gate("open_return_portal")
                                    elif _field_dec.action == "click_return_portal" and _field_dec.point is not None:
                                        if isinstance(rect, (list, tuple)) and len(rect) == 4:
                                            _rl, _rt, _rw, _rh = rect
                                            _rx = int(round(_rl + float(_field_dec.point[0]) * _rw))
                                            _ry = int(round(_rt + float(_field_dec.point[1]) * _rh))
                                            _dispatch_atlas_click(bot.call_worker, lost, _rx, _ry, button="left", duration=55)
                                            diag.record_input("mouse_curve", duration_ms=55)
                                            diag.record_input("click", duration_ms=40)
                                            diag.record_gate("click_return_portal")
                                    diag.record_atlas(atlas_controller.snapshot())
                                except Exception:
                                    pass
                        if (screen_check_exc is None and live_snap.allow_play
                                and pre_kind in ("field", "combat")
                                and zone_tracker.log_zone_kind not in ("town", "hideout")
                                and (town_gate is None or _town_state_name(getattr(town_gate, "state", "")) in ("", "idle"))):
                            _require(
                                panel_veto is None or not panel_veto(frame),
                                "안전 패널 감지로 대기합니다.", code="panel_veto", category="guard",
                            )
                            pre = preflight_window_safe(hwnd, pid, created)
                            if not pre.allow_play:
                                raise_liveness_block(pre)
                            guard()
                            if 0 <= time.monotonic() - after < .40:
                                route_diag_meta["frame_shape"] = (
                                    list(frame.shape) if hasattr(frame, "shape") else None
                                )
                                if route_runtime is None:
                                    if (RouteRuntime is not None
                                            and VisionRouteMapTracker is not None
                                            and VisionRouteRewardScorer is not None
                                            and hasattr(predictor, "ppo")):
                                        try:
                                            route_tracker = VisionRouteMapTracker()
                                            route_scorer = VisionRouteRewardScorer()
                                            route_runtime = RouteRuntime(predictor, route_scorer)
                                            route_diag_meta["init_error"] = None
                                        except Exception as _rexc:
                                            route_tracker = route_scorer = route_runtime = None
                                            route_diag_meta["init_error"] = f"{type(_rexc).__name__}: {_rexc}"
                                    else:
                                        route_diag_meta["last_skip_reason"] = "route_modules_unavailable"
                                if route_tracker is not None and route_runtime is not None:
                                    try:
                                        _gtxt = (
                                            _play_goal_mod.load_play_goal(root_path.parent)
                                            if _play_goal_mod is not None else ""
                                        )
                                        route_map_obs = route_tracker.observe(
                                            frame,
                                            zone_id=str(getattr(zone_tracker, "zone_name", "") or ""),
                                            pid=int(pid),
                                            goal_text=_gtxt,
                                            timestamp_ms=float(after) * 1000.0,
                                        )
                                        route_diag_meta["obs_error"] = None
                                        if route_map_obs is None:
                                            route_diag_meta["obs_none"] += 1
                                            route_diag_meta["last_skip_reason"] = "obs_none"
                                        else:
                                            route_diag_meta["last_skip_reason"] = None
                                            if route_runtime.has_pending:
                                                route_runtime.observe_and_learn(route_map_obs)
                                        if getattr(route_map_obs, "frontier_new_cells", 0) > 0 or getattr(route_map_obs, "arrived", False):
                                            last_enemy_or_frontier_mono = after
                                    except Exception as _oexc:
                                        route_map_obs = None
                                        route_diag_meta["obs_error"] = f"{type(_oexc).__name__}: {_oexc}"
                                    diag.record_route({**route_runtime.snapshot(), **route_diag_meta})
                                else:
                                    diag.record_route(dict(route_diag_meta))
                            else:
                                route_diag_meta["last_skip_reason"] = "frame_stale_400ms"
                                diag.record_route(
                                    {**(route_runtime.snapshot() if route_runtime is not None else {}), **route_diag_meta}
                                )
                            if 0 <= time.monotonic() - after <= .16:
                                if ppo is None:
                                    ppo = PracticePPO(root_path, predictor)
                                quest_path = zone_tracker.resolved_log_path
                                quest_binding = (quest_path, pid, created)
                                quest = None
                                if (quest_tail is None or quest_binding != quest_source
                                        or not 0 < after - quest_time <= .8):
                                    quest_tail = QuestEvidence(quest_path, pid) if quest_path else None
                                    quest_source = quest_binding
                                else:
                                    quest = quest_tail.poll(after)
                                quest_time = after
                                if perf_events is not None:
                                    try:
                                        perf_events.observe_quest_state(
                                            active_quest_id=getattr(quest_tail, "_active", None) if quest_tail is not None else None,
                                            completed_quest=quest,
                                            zone_key=str(zone_tracker.log_zone_name or zone_tracker.zone_name or "unknown"),
                                        )
                                    except Exception:
                                        pass
                                ppo_active = True
                                if quest and quest["quest_id"] not in credited_quests:
                                    credited_quests.add(quest["quest_id"])
                                    ppo.observe(frame, after, quest=quest)
                                else:
                                    ppo.observe(frame, after)
                            else:
                                interrupt_ppo()
                        else:
                            interrupt_ppo()
                    if screen_check_exc is None:
                        prediction = _predict(predictor, frame)
                        diag.record_prediction(prediction)
                    else:
                        prediction = None
                    guard()
                    if rect != demo._client(hwnd):
                        raise _Stop("게임 창 크기가 변경되어 다시 확인합니다.", code="client_rect_changed", category="focus")
                    if not (0 <= time.monotonic() - after < .4):
                        release_held_inputs()
                        clicks.reset_pair()
                        reset_opportunity()
                        diag.record_veto("prediction_stale", "예측 지연으로 해당 프레임을 건너뜁니다.")
                        continue
                    consecutive_recoveries = 0
                    _walk_base = prediction
                    town_state_before = (
                        _town_state_name(getattr(town_gate, "state", ""))
                        if town_gate is not None
                        else ""
                    )
                    zone_kind, zone_changed = zone_tracker.poll(
                        force=(ppo_active or town_state_before == "awaiting_transition")
                    )
                    if zone_changed or pre_changed:
                        release_held_inputs()
                        clicks.on_zone_change()
                        hub_empty_streak = 0
                        hub_explore_active = False
                        hub_scan_frames = 0
                        hub_recent_moves.clear()
                        field_empty_streak = 0

                    if (
                        town_gate is not None
                        and town_state_before == "hold_timeout"
                        and zone_tracker.zone_kind in ("field", "combat")
                        and zone_tracker.log_zone_kind in ("field", "combat")
                    ):
                        try:
                            town_gate.reset(clear_stop=False)
                            town_state_before = ""
                        except Exception:
                            pass

                    has_active_town_goal = False
                    active_zone_name = (
                        getattr(zone_tracker, "zone_name", None)
                        or getattr(zone_tracker, "log_zone_name", None)
                        or ""
                    )
                    if town_gate is not None and (
                        zone_tracker.zone_kind in ("town", "hideout")
                        or zone_tracker.log_zone_kind in ("town", "hideout")
                        or town_state_before not in ("", "idle")
                    ):
                        town_log_path = zone_tracker.resolved_log_path or _resolve_client_log_path(
                            root=root_path, controller=controller
                        )
                        cap_wall, now_wall = _capture_wall_times(after)
                        if (
                            zone_tracker.zone_kind in ("town", "hideout")
                            or zone_tracker.log_zone_kind in ("town", "hideout")
                        ):
                            try:
                                from . import vision_town_goal as _vtg
                                active_goal = _vtg.ensure_auto_town_goal(
                                    root_path,
                                    current_zone=active_zone_name or None,
                                    log_path=town_log_path,
                                    now=now_wall,
                                )
                                has_active_town_goal = active_goal is not None
                            except Exception:
                                pass
                        town_stopped = bool(
                            cancel.is_set() or sticky_stop[0] is not None or demo._down(27)
                        )
                        try:
                            town_decision = town_gate.decide(
                                frame_bgr=frame,
                                frame_id=shot["frameId"],
                                captured_at=cap_wall,
                                now=now_wall,
                                log_path=town_log_path,
                                root=root_path,
                                stopped=town_stopped,
                                fallback_zone=active_zone_name,
                            )
                        except Exception:
                            release_held_inputs()
                            if screen_check_exc is not None:
                                raise screen_check_exc
                            clicks.reset_pair()
                            reset_opportunity()
                            diag.record_drop("town_gate_error")
                            diag.record_gate("town_gate_error")
                            emitter.emit(f"{mode_label} · 마을 이동 판단 대기", kind="idle")
                            continue

                        town_reason = str(getattr(town_decision, "reason", "") or "")
                        town_state_after = _town_state_name(getattr(town_decision, "state", ""))

                        if screen_check_exc is not None:
                            allow_screen_bypass = (
                                town_state_before == "awaiting_transition"
                                or _town_exact_waypoint_panel_verified(town_decision)
                            )
                            if not allow_screen_bypass:
                                if getattr(town_decision, "allow", False) is True:
                                    try:
                                        town_gate.acknowledge(
                                            town_decision,
                                            dispatched=False,
                                            now=time.time(),
                                            error="unsafe_screen",
                                            log_path=town_log_path,
                                        )
                                    except Exception:
                                        pass
                                raise screen_check_exc

                        passthrough_idle = (
                            screen_check_exc is None
                            and getattr(town_decision, "allow", False) is not True
                            and town_state_before in ("", "idle")
                            and town_state_after in ("", "idle")
                            and town_reason in _TOWN_PASSTHROUGH_IDLE_REASONS
                        )
                        if passthrough_idle and town_reason == "local_waypoint_scanning":
                            hub_scan_frames += 1
                        if not passthrough_idle:
                            release_held_inputs()
                            hub_explore_active = False
                            hub_scan_frames = 0
                            hub_recent_moves.clear()
                            field_empty_streak = 0
                            clicks.reset_pair()
                            ranged_gate.reset()
                            reset_opportunity()

                            if (
                                getattr(town_decision, "completed", False) is True
                                or town_state_after == "transition_confirmed"
                            ):
                                diag.record_gate("town_transition_confirmed")
                                emitter.emit(
                                    _town_status_ko(mode_label, town_decision, zone_kind),
                                    kind="action",
                                    force=True,
                                )
                                clicks.on_zone_change()
                                ranged_gate.reset()
                                predictor.reset()
                                try:
                                    town_gate.reset(clear_stop=False)
                                except Exception:
                                    pass
                                zone_tracker.poll(force=True)
                                continue

                            if getattr(town_decision, "allow", False) is not True:
                                if town_reason == "local_waypoint_ocr_waiting":
                                    hover_fn = getattr(town_gate, "next_local_waypoint_hover_px", None)
                                    hover_pt = hover_fn(frame) if callable(hover_fn) else None
                                    if hover_pt is not None:
                                        guard()
                                        _require(
                                            _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid, max_age=3.0),
                                            "오버레이 하트비트가 끊겨 복구합니다.",
                                            code="overlay_unhealthy",
                                            category="overlay",
                                        )
                                        verify_worker_and_read_seq(require_unchanged=True)
                                        now_hb = time.time()
                                        _write_json_retry(
                                            bot,
                                            bot.STATUS_FILE,
                                            dict(sample, updatedAt=now_hb),
                                            cancel,
                                            code="status_write_failed",
                                            message="상태 파일 갱신에 실패해 복구합니다.",
                                            category="worker",
                                            stop_label=stop_label,
                                            mode_label=mode_label,
                                        )
                                        _write_json_retry(
                                            bot,
                                            bot.STREAM_STATUS_FILE,
                                            dict(sample, ts=now_hb),
                                            cancel,
                                            code="stream_status_write_failed",
                                            message="스트림 상태 파일 갱신에 실패해 복구합니다.",
                                            category="worker",
                                            stop_label=stop_label,
                                            mode_label=mode_label,
                                        )
                                        hx, hy = hover_pt
                                        sx = rect[0] + round(hx / 960.0 * rect[2])
                                        sy = rect[1] + round(hy / 576.0 * rect[3])
                                        hover_res = bot.call_worker("mouse_curve", {"x": sx, "y": sy, "duration": 55})
                                        if isinstance(hover_res, dict) and hover_res.get("ok") is True:
                                            diag.record_gate("town_waypoint_hover")
                                        else:
                                            diag.record_drop("town_waypoint_hover_failed")
                                            diag.record_gate("town_waypoint_hover_failed")
                                        emitter.emit(f"{mode_label} · 순간이동 거점 확인 중", kind="idle")
                                        continue
                                if town_reason in ("goal_missing", "already_at_target"):
                                    diag.record_drop("hub_no_objective")
                                    diag.record_gate("hub_idle_wait")
                                    emitter.emit(
                                        _town_status_ko(mode_label, town_decision, zone_kind),
                                        kind="hub_idle",
                                    )
                                else:
                                    tag = f"town_{town_reason or town_state_after or 'hold'}"
                                    if not getattr(town_decision, "primed", False):
                                        diag.record_drop(tag)
                                    diag.record_gate(tag)
                                    emitter.emit(
                                        _town_status_ko(mode_label, town_decision, zone_kind),
                                        kind="idle",
                                    )
                                continue

                            if not _town_decision_valid_for_dispatch(
                                town_decision,
                                gate=town_gate,
                                expected_frame_id=shot["frameId"],
                            ):
                                try:
                                    town_gate.acknowledge(
                                        town_decision,
                                        dispatched=False,
                                        now=time.time(),
                                        error="invalid_decision",
                                        log_path=town_log_path,
                                    )
                                except Exception:
                                    pass
                                diag.record_drop("town_invalid_decision")
                                diag.record_gate("town_invalid_decision")
                                emitter.emit(f"{mode_label} · 마을 이동 판단 대기", kind="idle")
                                continue

                            guard()
                            if not (0 <= time.monotonic() - after < 1.5):
                                try:
                                    town_gate.acknowledge(
                                        town_decision,
                                        dispatched=False,
                                        now=time.time(),
                                        error="prediction_stale",
                                        log_path=town_log_path,
                                    )
                                except Exception:
                                    pass
                                diag.record_veto("prediction_stale", "예측 지연으로 마을 동작을 건너뜁니다.")
                                emitter.emit(f"{mode_label} · 마을 이동 판단 대기", kind="idle")
                                continue

                            _write_json_retry(
                                bot,
                                bot.STATUS_FILE,
                                sample,
                                cancel,
                                code="status_write_failed",
                                message="상태 파일 갱신에 실패해 복구합니다.",
                                category="worker",
                                stop_label=stop_label,
                                mode_label=mode_label,
                            )
                            _write_json_retry(
                                bot,
                                bot.STREAM_STATUS_FILE,
                                dict(sample, ts=time.time()),
                                cancel,
                                code="stream_status_write_failed",
                                message="스트림 상태 파일 갱신에 실패해 복구합니다.",
                                category="worker",
                                stop_label=stop_label,
                                mode_label=mode_label,
                            )
                            shot["client"] = rect
                            vision_ranged.clear_permit(shot)
                            if callable(_clear_town_permit):
                                _clear_town_permit(shot)

                            is_click_kind = town_decision.kind in ("waypoint_open", "waypoint_select")
                            is_waypoint_select = town_decision.kind == "waypoint_select"
                            if is_click_kind:
                                town_pt = (
                                    _attach_town_permit(shot, town_decision)
                                    if callable(_attach_town_permit)
                                    else None
                                )
                                if town_pt is None:
                                    try:
                                        town_gate.acknowledge(
                                            town_decision,
                                            dispatched=False,
                                            now=time.time(),
                                            error="invalid_town_permit",
                                            log_path=town_log_path,
                                        )
                                    except Exception:
                                        pass
                                    diag.record_drop("town_invalid_permit")
                                    diag.record_gate("town_invalid_permit")
                                    emitter.emit(f"{mode_label} · 마을 이동 판단 대기", kind="idle")
                                    continue
                                town_pred = {
                                    "keys": ["mouse_left"],
                                    "cursor": [
                                        float(town_decision.cursor[0]),
                                        float(town_decision.cursor[1]),
                                    ],
                                    "confidence": float(town_decision.confidence),
                                }
                            else:
                                town_pred = {
                                    "keys": list(town_decision.actions),
                                    "cursor": [0.5, 0.35],
                                    "confidence": float(town_decision.confidence),
                                }

                            town_latest = after
                            town_last_reval_fid = shot["frameId"]
                            town_revalidated_for_cmd = False
                            town_sent = []
                            town_cooldown_hit = False
                            town_no_frame_gap_hit = False
                            town_abort_reason = ""
                            town_acknowledged = False

                            def town_allow():
                                nonlocal town_latest, town_last_reval_fid, town_revalidated_for_cmd
                                nonlocal no_frame_streak, no_frame_started
                                nonlocal town_no_frame_gap_hit, town_abort_reason
                                try:
                                    guard()
                                    town_latest = max(town_latest, time.monotonic())
                                    current, pixels = source.read(timeout=.12, after=town_latest)
                                    if _is_short_no_frame(current):
                                        guard()
                                        _require(
                                            rect == demo._client(hwnd),
                                            "게임 창 크기가 변경되어 입력을 보류합니다.",
                                            code="client_rect_changed",
                                            category="focus",
                                        )
                                        verify_worker_and_read_seq(require_unchanged=True)
                                        now_gap = time.monotonic()
                                        if no_frame_started is None:
                                            no_frame_started = now_gap
                                        no_frame_streak += 1
                                        if (
                                            no_frame_streak <= _SHORT_NO_FRAME_MAX_STREAK
                                            and (now_gap - no_frame_started) <= _SHORT_NO_FRAME_MAX_SEC
                                        ):
                                            town_no_frame_gap_hit = True
                                            town_abort_reason = "capture_no_frame"
                                            diag.record_gate("allow_no_frame_gap")
                                            diag.record_short_frame_gap()
                                            diag.record_drop("capture_no_frame")
                                            return False
                                    handle_no_frame_liveness(current)
                                    _capture_ok(current, hwnd, town_latest)
                                    no_frame_streak = 0
                                    no_frame_started = None
                                    cur_fid = current.get("frameId")
                                    if type(cur_fid) is not int or cur_fid <= town_last_reval_fid:
                                        town_abort_reason = "revalidation_frame_not_fresh"
                                        diag.record_veto("action_stale", "새 프레임이 확인되지 않아 마을 입력을 보류했습니다.")
                                        return False
                                    town_latest = current["captureStart"]
                                    screen, _ = demo._crop(current, pixels, rect)
                                    _require(
                                        screen.shape == (576, 960, 3) and screen.dtype == "uint8",
                                        "최신 프레임 형식이 올바르지 않습니다.",
                                        code="invalid_frame_shape",
                                        category="guard",
                                    )
                                    allow_snap = liveness.observe(screen, cur_fid, town_latest)
                                    diag.record_liveness(allow_snap)
                                    if not allow_snap.allow_play:
                                        if (
                                            (
                                                allow_snap.state == LivenessState.FROZEN_SCREEN
                                                and allow_snap.reason_code == "frozen_world"
                                                and allow_snap.safe_for_window_calls
                                                and (
                                                    is_waypoint_select
                                                    or _town_state_name(getattr(town_gate, "state", ""))
                                                    in ("awaiting_waypoint_map", "waypoint_select", "awaiting_transition")
                                                )
                                            )
                                            or _should_allow_atlas_static_frozen_screen(
                                                allow_snap, atlas_controller
                                            )
                                        ):
                                            liveness.reset()
                                        else:
                                            raise_liveness_block(allow_snap)
                                    if is_waypoint_select:
                                        try:
                                            demo._check_screen(bot, screen)
                                        except demo._End as exc:
                                            if (
                                                str(exc) != "unsafe_screen"
                                                or getattr(exc, "detail", "") in ("채팅 입력창", "사망 화면")
                                            ):
                                                raise
                                    else:
                                        demo._check_screen(bot, screen)
                                        if panel_veto is not None:
                                            _require(
                                                not panel_veto(screen),
                                                "안전 패널 감지로 대기합니다.",
                                                code="panel_veto",
                                                category="guard",
                                            )
                                    reval_cap, reval_now = _capture_wall_times(town_latest)
                                    reval = town_gate.validate(
                                        town_decision,
                                        frame_bgr=screen,
                                        frame_id=cur_fid,
                                        captured_at=reval_cap,
                                        now=reval_now,
                                        log_path=town_log_path,
                                        root=root_path,
                                        stopped=bool(
                                            cancel.is_set()
                                            or sticky_stop[0] is not None
                                            or demo._down(27)
                                        ),
                                        fallback_zone=active_zone_name,
                                    )
                                    if not _town_revalidation_matches(
                                        town_decision,
                                        reval,
                                        gate=town_gate,
                                        expected_frame_id=cur_fid,
                                    ):
                                        town_abort_reason = (
                                            str(getattr(reval, "reason", "") or "validate_rejected")
                                        )
                                        diag.record_veto(
                                            f"town_{town_abort_reason}"[:32],
                                            "마을 동작 실행 직전 재검증에서 차단되었습니다.",
                                        )
                                        return False
                                    _require(
                                        _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid, max_age=3.0),
                                        "오버레이 하트비트가 끊겨 복구합니다.",
                                        code="overlay_unhealthy",
                                        category="overlay",
                                    )
                                    for path, stamp, err_code in (
                                        (bot.STATUS_FILE, "updatedAt", "status_unhealthy"),
                                        (bot.STREAM_STATUS_FILE, "ts", "stream_status_unhealthy"),
                                    ):
                                        existing_hb = read(path)
                                        if (
                                            isinstance(existing_hb, dict)
                                            and existing_hb.get("pid") == os.getpid()
                                            and existing_hb.get("running") is True
                                            and existing_hb.get("frameId") == shot["frameId"]
                                        ):
                                            refreshed_hb = dict(existing_hb)
                                            refreshed_hb[stamp] = time.time()
                                            _write_json_retry(
                                                bot,
                                                path,
                                                refreshed_hb,
                                                cancel,
                                                code=f"{err_code}_write_failed",
                                                message="세션 상태 파일 갱신에 실패해 복구합니다.",
                                                category="worker",
                                                stop_label=stop_label,
                                                mode_label=mode_label,
                                            )
                                        _require(
                                            _healthy(read, path, os.getpid(), stamp),
                                            "세션 상태 하트비트를 확인할 수 없어 복구합니다.",
                                            code=err_code,
                                            category="worker",
                                        )
                                        _require(
                                            read(path).get("frameId") == shot["frameId"],
                                            "세션 프레임 동기화가 어긋나 복구합니다.",
                                            code="status_frame_mismatch",
                                            category="worker",
                                        )
                                    guard()
                                    verify_worker_and_read_seq(require_unchanged=True)
                                    _capture_ok(current, hwnd, None, max_age=1.5)
                                    _require(
                                        rect == demo._client(hwnd),
                                        "게임 창 크기가 변경되어 입력을 보류합니다.",
                                        code="client_rect_changed",
                                        category="focus",
                                    )
                                    _require(
                                        0 <= time.monotonic() - town_latest < 1.5
                                        and 0 <= time.monotonic() - after < 3.0,
                                        "입력 직전 프레임이 지연되어 입력을 보류합니다.",
                                        code="action_stale",
                                        category="guard",
                                    )
                                    town_last_reval_fid = cur_fid
                                    town_revalidated_for_cmd = True
                                    return True
                                except _Stop as exc:
                                    if exc.code in _PER_ACTION_VETO_CODES:
                                        town_abort_reason = exc.code
                                        diag.record_veto(exc.code, str(exc), exc.detail)
                                        return False
                                    if exc.code in _STICKY_STOP_CODES:
                                        record_sticky(str(exc), exc.code, exc.category, exc.detail)
                                    else:
                                        record_lost(str(exc), exc.code, exc.category, exc.detail)
                                    raise
                                except demo._End as exc:
                                    code, category, detail_msg = _end_message_and_category(exc)
                                    record_lost(detail_msg, code, category, getattr(exc, "detail", ""))
                                    raise
                                except Exception as exc:
                                    record_lost(
                                        f"입력 검증 오류로 복구합니다 ({type(exc).__name__})",
                                        "guard_error",
                                        "guard",
                                    )
                                    raise

                            def town_worker(action, params):
                                nonlocal town_revalidated_for_cmd, town_cooldown_hit
                                nonlocal town_abort_reason, worker_cooldown_until
                                try:
                                    _require(
                                        town_revalidated_for_cmd is True,
                                        "마을 동작 실행 직전 재검증이 누락되어 차단했습니다.",
                                        code="action_stale",
                                        category="guard",
                                    )
                                    town_revalidated_for_cmd = False
                                    if is_click_kind:
                                        _require(
                                            action == "mouse_curve"
                                            or (action == "click" and params.get("button") == "left"),
                                            "허용되지 않은 마을 클릭 명령이 차단되었습니다.",
                                            code="dispatch_invalid_action",
                                            category="guard",
                                        )
                                    else:
                                        _require(
                                            action == "walk_pulse",
                                            "허용되지 않은 마을 이동 명령이 차단되었습니다.",
                                            code="dispatch_invalid_action",
                                            category="guard",
                                        )
                                    if action == "click":
                                        _require(
                                            rect == demo._client(hwnd),
                                            "게임 창 크기가 변경되어 클릭을 취소합니다.",
                                            code="client_rect_changed",
                                            category="focus",
                                        )
                                        guard()
                                    work_snap = liveness.preflight()
                                    diag.record_liveness(work_snap)
                                    if not work_snap.allow_play:
                                        raise_liveness_block(work_snap)
                                    dispatch_start = time.monotonic()
                                    result = _dispatch(bot.call_worker, lost, action, params)
                                    dispatch_ms = max(0.0, (time.monotonic() - dispatch_start) * 1000.0)
                                except _Stop as exc:
                                    if exc.code in _PER_ACTION_VETO_CODES:
                                        town_abort_reason = exc.code
                                        clear_transient_lost()
                                        diag.record_veto(exc.code, str(exc), exc.detail)
                                        return {"ok": False, "vetoed": exc.code}
                                    if exc.code in _STICKY_STOP_CODES:
                                        record_sticky(str(exc), exc.code, exc.category, exc.detail)
                                    else:
                                        record_lost(str(exc), exc.code, exc.category, exc.detail)
                                    raise
                                if _is_cooldown_result(result):
                                    town_cooldown_hit = True
                                    town_abort_reason = "cooldown"
                                    worker_cooldown_until = max(worker_cooldown_until, time.monotonic() + 0.5)
                                    diag.record_drop("cooldown")
                                    return result
                                try:
                                    labels = (
                                        ["mouse_left"]
                                        if action == "click" and params["button"] == "left"
                                        else executed(action, params, bindings)
                                    )
                                except Exception:
                                    diag.record_input(action, duration_ms=dispatch_ms)
                                    raise
                                diag.record_input(action, labels=labels, duration_ms=dispatch_ms)
                                if labels:
                                    town_sent.extend(labels)
                                return result

                            town_success = False
                            try:
                                town_success = actions.step(
                                    town_pred,
                                    shot=shot,
                                    frame=frame,
                                    bindings=bindings,
                                    allow=town_allow,
                                    worker=town_worker,
                                )
                                guard()
                            finally:
                                if callable(_clear_town_permit):
                                    _clear_town_permit(shot)
                                actual_dispatched = (
                                    ("mouse_left" in town_sent)
                                    if is_click_kind
                                    else any(lbl in _MOVE_KEYS for lbl in town_sent)
                                )
                                if not town_acknowledged:
                                    town_acknowledged = True
                                    if cancel.is_set() or sticky_stop[0] is not None or demo._down(27):
                                        try:
                                            town_gate.stop(
                                                "escape" if demo._down(27) else "user_stopped"
                                            )
                                        except Exception:
                                            pass
                                    else:
                                        ack_err = (
                                            ""
                                            if actual_dispatched
                                            else (
                                                town_abort_reason
                                                or ("cooldown" if town_cooldown_hit else "")
                                                or str(getattr(actions, "last_drop_reason", "") or "aborted")
                                            )
                                        )
                                        try:
                                            town_gate.acknowledge(
                                                town_decision,
                                                dispatched=actual_dispatched,
                                                now=time.time(),
                                                error=ack_err,
                                                log_path=town_log_path,
                                            )
                                        except Exception:
                                            pass

                            if actual_dispatched:
                                diag.record_gate(f"town_{town_decision.kind}")
                                emitter.emit(
                                    _town_status_ko(
                                        mode_label,
                                        town_decision,
                                        zone_kind,
                                        dispatched_labels=town_sent,
                                    ),
                                    kind="action",
                                )
                            else:
                                step_reason = (
                                    town_abort_reason
                                    or ("cooldown" if town_cooldown_hit else "")
                                    or str(getattr(actions, "last_drop_reason", "") or "aborted")
                                )
                                if not town_success and not town_cooldown_hit and not town_no_frame_gap_hit:
                                    diag.record_drop(f"town_{step_reason}")
                                diag.record_gate(f"town_abort_{step_reason}")
                                if town_cooldown_hit or step_reason in ("cooldown", "rate_limit"):
                                    emitter.emit(f"{mode_label} · 마을 이동 입력 간격 대기", kind="idle")
                                elif town_no_frame_gap_hit:
                                    emitter.emit(f"{mode_label} · 화면 동기화 대기", kind="idle")
                                else:
                                    emitter.emit(f"{mode_label} · 마을 동작 보류, 대기", kind="idle")
                            if not town_no_frame_gap_hit:
                                after = town_latest
                            continue

                    if screen_check_exc is not None:
                        raise screen_check_exc

                    def emit_idle_reason(reason_key):
                        if zone_kind in ("hideout", "town") and not clicks.has_confirmed_opportunity:
                            emitter.emit(_hub_wait_text(mode_label, zone_kind), kind="hub_idle")
                            return
                        if reason_key in ("click_static_repeat", "click_left_held"):
                            emitter.emit(f"{mode_label} · 제자리 유지: 진행 없음, 반복 클릭 대기", kind="idle")
                        elif reason_key in ("click_unconfirmed_first", "click_unconfirmed_aim_shift", "ranged_primed"):
                            emitter.emit(f"{mode_label} · 조준 확인 대기", kind="idle")
                        elif reason_key in ("veto", "ranged_veto", "ranged_blocked"):
                            emitter.emit(f"{mode_label} · 안전 구역 보호: 입력 보류", kind="idle")
                        elif reason_key in ("cooldown", "rate_limit"):
                            emitter.emit(f"{mode_label} · 입력 간격 대기", kind="idle")
                        elif reason_key == "no_frame_gap":
                            emitter.emit(f"{mode_label} · 화면 동기화 대기", kind="idle")
                        else:
                            emitter.emit(f"{mode_label} · 화면 감시 중: 행동 대기", kind="idle")

                    guard()
                    if not (0 <= time.monotonic() - after < .4):
                        release_held_inputs()
                        clicks.reset_pair()
                        reset_opportunity()
                        diag.record_veto("prediction_stale", "예측 지연으로 해당 프레임을 건너뜁니다.")
                        continue
                    _write_json_retry(
                        bot,
                        bot.STATUS_FILE,
                        sample,
                        cancel,
                        code="status_write_failed",
                        message="상태 파일 갱신에 실패해 복구합니다.",
                        category="worker",
                        stop_label=stop_label,
                        mode_label=mode_label,
                    )
                    shot["client"] = rect
                    _cur_deaths = int(zone_tracker.death_count)
                    _deaths_delta = max(0, _cur_deaths - combat_prev_deaths)
                    combat_prev_deaths = _cur_deaths
                    combat_step_candidate = None
                    combat_flask_acked = False
                    if (
                        _allow_local_combat_override(pure_vision_ai=pure_vision_ai)
                        and zone_kind in ("field", "combat")
                        and screen_check_exc is None
                        and (panel_veto is None or not panel_veto(frame))
                    ):
                        _now_cbt = time.monotonic()
                        (
                            prediction,
                            combat_prev_hp_ratio,
                            combat_last_hit_mono,
                            combat_last_dodge_mono,
                            _want_life_flask,
                            _combat_gate_reason,
                        ) = _inject_field_combat_priority(
                            prediction,
                            zone_kind=zone_kind,
                            frame=frame,
                            bot=bot,
                            bindings=bindings,
                            prev_hp_ratio=combat_prev_hp_ratio,
                            last_hit_mono=combat_last_hit_mono,
                            last_flask_mono=combat_last_flask_mono,
                            last_dodge_mono=combat_last_dodge_mono,
                            now_mono=_now_cbt,
                            combat_rl=combat_rl,
                            last_attack_mono=combat_last_attack_mono,
                            deaths_delta=_deaths_delta,
                        )
                        if isinstance(prediction, dict) and any(
                            k in _COMBAT_ATTACK_KEYS for k in (prediction.get("keys") or [])
                        ):
                            combat_last_attack_mono = _now_cbt
                        if combat_rl is not None:
                            diag.record_combat_rl(combat_rl.snapshot())
                        if _want_life_flask:
                            try:
                                _dispatch(bot.call_worker, lost, "press_key", {"keys": "1", "holdMs": 45})
                                combat_last_flask_mono = _now_cbt
                                diag.record_input("press_key", duration_ms=45)
                                diag.record_gate("combat_life_flask")
                            except Exception:
                                pass
                        if _combat_gate_reason:
                            diag.record_gate(_combat_gate_reason)
                            last_enemy_or_frontier_mono = after
                        if balance_tracker is not None:
                            try:
                                diag.record_build_metrics(
                                    balance_tracker.record_combat_sample(
                                        died=(_deaths_delta > 0),
                                        hp_drop=max(0.0, float(_hp_drop or 0.0)),
                                    )
                                )
                            except Exception:
                                pass
                    elif (
                        pure_vision_ai
                        and combat_rl is not None
                        and _extract_visual_combat_signal is not None
                        and zone_kind in ("field", "combat")
                        and screen_check_exc is None
                        and (panel_veto is None or not panel_veto(frame))
                    ):
                        _now_cbt = time.monotonic()
                        try:
                            _hp_now, _mp_now = bot.estimate_hp_mp_ratio_bgr(frame)
                        except Exception:
                            _hp_now, _mp_now = 1.0, 1.0
                        _orig_keys = list(prediction.get("keys") or []) if isinstance(prediction, dict) else []
                        _model_atk_intent = any(k in _COMBAT_ATTACK_KEYS or k == "dodge" for k in _orig_keys)
                        _sig = _extract_visual_combat_signal(
                            combat_rl_prev_frame,
                            frame,
                            hp_ratio=_hp_now,
                            mp_ratio=_mp_now,
                            prev_hp_ratio=combat_prev_hp_ratio,
                            since_attack_sec=(_now_cbt - combat_last_attack_mono) if combat_last_attack_mono > 0 else 5.0,
                            model_attack_intent=_model_atk_intent,
                        )
                        combat_rl_prev_frame = frame.copy()
                        combat_prev_hp_ratio = _hp_now
                        _feat = _sig["features"]
                        _hp_drop = float(_sig["hp_drop"])
                        _cur_xp_fill = (
                            _estimate_xp_bar_fill_bgr(frame)
                            if _estimate_xp_bar_fill_bgr is not None
                            else None
                        )
                        _xp_gained = bool(
                            combat_prev_xp_fill is not None
                            and _cur_xp_fill is not None
                            and (_cur_xp_fill - combat_prev_xp_fill) >= 0.004
                        )
                        if _cur_xp_fill is not None:
                            combat_prev_xp_fill = _cur_xp_fill
                        _persistent_motion = (
                            combat_motion_tracker.update(
                                bool(_sig.get("strong_localized_motion")),
                                float(_sig["aim_x"]),
                                float(_sig["aim_y"]),
                            )
                            if combat_motion_tracker is not None
                            else bool(_sig.get("strong_localized_motion"))
                        )
                        _engaged_now = bool(
                            _hp_drop >= 0.015
                            or _model_atk_intent
                            or _persistent_motion
                        )
                        combat_rl_engaged_now = _engaged_now
                        if (
                            not _engaged_now
                            and _deaths_delta <= 0
                            and 0.05 <= _hp_now < 0.55
                            and (_now_cbt - combat_last_flask_mono) >= 2.5
                        ):
                            try:
                                _dispatch(bot.call_worker, lost, "press_key", {"keys": "1", "holdMs": 45})
                                combat_last_flask_mono = _now_cbt
                                diag.record_input("press_key", duration_ms=45)
                                diag.record_gate("pure_visual_noncombat_life_flask")
                            except Exception:
                                pass
                        if _hp_drop >= 0.015:
                            combat_last_hit_mono = _now_cbt
                        _cur_z_key = str(zone_tracker.log_zone_name or zone_tracker.zone_name or "unknown")
                        _hbar_cnt = int(_sig.get("healthbar_count", 0) or 0)
                        _sig_xy = (float(_sig["aim_x"]), float(_sig["aim_y"])) if (_hbar_cnt > 0 or _feat.enemy_count > 0) else None
                        if perf_events is not None:
                            try:
                                perf_events.observe_combat_state(
                                    zone_key=_cur_z_key,
                                    zone_kind=zone_kind,
                                    enemy_count=int(_feat.enemy_count),
                                    healthbar_count=_hbar_cnt,
                                    target_xy=_sig_xy,
                                    xp_fill=_cur_xp_fill,
                                    deaths_delta=_deaths_delta,
                                )
                            except Exception:
                                pass
                        _combat_kill_ev = None
                        if (
                            combat_pending_acked
                            and combat_pending_action in ("attack_burst", "kite_attack", "flask_and_attack")
                            and _deaths_delta <= 0
                            and combat_pending_start_xp is not None
                            and _cur_xp_fill is not None
                            and 0.004 <= (_cur_xp_fill - combat_pending_start_xp) <= 0.25
                        ):
                            _same_dead = (
                                (_hbar_cnt == 0)
                                if combat_pending_had_hbar
                                else (int(_feat.enemy_count) < combat_pending_enemy_cnt)
                            )
                            if _same_dead and _make_perf_evidence_id is not None:
                                _combat_kill_ev = {
                                    "event_id": _make_perf_evidence_id(
                                        diag.session_id,
                                        "combat_kill",
                                        combat_pending_action,
                                        round(float(_cur_xp_fill), 5),
                                        int(diag.inputs["frames"]),
                                    ),
                                    "verified": True,
                                    "kind": "enemy_kill",
                                }
                        if _combat_kill_ev is not None:
                            if combat_rl.observe_outcome(
                                _feat,
                                deaths_delta=0,
                                verified_combat=True,
                                xp_gained=True,
                                executed_action=combat_pending_action,
                                reward_evidence=_combat_kill_ev,
                            ) is not None:
                                diag.record_combat_rl(combat_rl.snapshot())
                        elif _deaths_delta > 0 or _hp_drop >= 0.08:
                            if combat_rl.observe_outcome(
                                _feat,
                                deaths_delta=_deaths_delta,
                                verified_combat=False,
                                xp_gained=False,
                            ) is not None:
                                diag.record_combat_rl(combat_rl.snapshot())
                        else:
                            combat_rl.clear_pending()
                        combat_pending_acked = False
                        combat_pending_action = None
                        combat_prev_hp_drop = _hp_drop
                        if balance_tracker is not None and (_deaths_delta > 0 or _hp_drop >= 0.015):
                            try:
                                diag.record_build_metrics(
                                    balance_tracker.record_combat_sample(
                                        died=(_deaths_delta > 0),
                                        hp_drop=max(0.0, _hp_drop),
                                    )
                                )
                            except Exception:
                                pass
                        if _engaged_now and _deaths_delta <= 0:
                            _post_dodge = bool(
                                combat_last_dodge_mono > 0
                                and 0.25 <= (_now_cbt - combat_last_dodge_mono) <= 0.95
                            )
                            _cdec = combat_rl.decide(
                                _feat,
                                zone_kind=zone_kind,
                                post_dodge_counter=_post_dodge,
                            )
                            diag.record_combat_rl(combat_rl.snapshot())
                            if _cdec.active and _cdec.action:
                                _cur_keys = list(prediction.get("keys") or []) if isinstance(prediction, dict) else []
                                _cur_moves = [k for k in _cur_keys if k in _MOVE_KEYS]
                                _orig_conf = float((prediction or {}).get("confidence", 0.0) or 0.0) if isinstance(prediction, dict) else 0.0
                                _cbt_conf = max(0.90, _orig_conf)
                                _cbt_cursor = [float(_sig["aim_x"]), float(_sig["aim_y"])]
                                combat_step_candidate = (
                                    _cdec.action,
                                    (float(_cbt_cursor[0]), float(_cbt_cursor[1])),
                                    _hbar_cnt,
                                    int(_feat.enemy_count),
                                    float(_hp_now),
                                    _cur_xp_fill,
                                )
                                _want_flask = False
                                if _cdec.action == "flask_and_attack":
                                    if (_now_cbt - combat_last_flask_mono) >= 1.6 and _hp_now < 0.75:
                                        _want_flask = True
                                    _new_keys = _cur_moves + ["mouse_right"] if _cur_moves else ["mouse_right"]
                                    prediction = dict(prediction or {}, keys=_new_keys, cursor=_cbt_cursor, confidence=_cbt_conf)
                                    combat_last_attack_mono = _now_cbt
                                    diag.record_prediction(prediction)
                                    diag.record_gate("pure_visual_combat_flask_attack")
                                elif _cdec.action == "kite_attack":
                                    _new_keys = (_cur_moves if _cur_moves else ["move_up"]) + ["mouse_right"]
                                    prediction = dict(prediction or {}, keys=_new_keys, cursor=_cbt_cursor, confidence=_cbt_conf)
                                    combat_last_attack_mono = _now_cbt
                                    diag.record_prediction(prediction)
                                    diag.record_gate("pure_visual_combat_kite_attack")
                                elif _cdec.action == "attack_burst":
                                    prediction = dict(prediction or {}, keys=["mouse_right"], cursor=_cbt_cursor, confidence=_cbt_conf)
                                    combat_last_attack_mono = _now_cbt
                                    diag.record_prediction(prediction)
                                    diag.record_gate("pure_visual_combat_attack_burst")
                                elif _cdec.action == "dodge_evade":
                                    prediction = dict(prediction or {}, keys=["dodge"], cursor=_cbt_cursor, confidence=_cbt_conf)
                                    combat_last_dodge_mono = _now_cbt
                                    diag.record_prediction(prediction)
                                    diag.record_gate("pure_visual_combat_dodge")
                                if _want_flask:
                                    try:
                                        _f_res = _dispatch(bot.call_worker, lost, "press_key", {"keys": "1", "holdMs": 45})
                                        if isinstance(_f_res, dict) and _f_res.get("ok") is True:
                                            combat_flask_acked = True
                                        combat_last_flask_mono = _now_cbt
                                        diag.record_input("press_key", duration_ms=45)
                                        diag.record_gate("pure_visual_life_flask")
                                    except Exception:
                                        pass
                        if (
                            perf_events is not None
                            and _detect_map_completed_banner_bgr is not None
                            and _deaths_delta <= 0
                        ):
                            try:
                                if _detect_map_completed_banner_bgr(frame):
                                    perf_map_banner_streak += 1
                                    if perf_map_banner_streak >= 2:
                                        perf_events.observe_map_run_state(
                                            zone_key=_cur_z_key,
                                            zone_kind=zone_kind,
                                            map_clear_verified=True,
                                            clear_event_key=f"{_cur_z_key}_{perf_zone_transition_seq}",
                                        )
                                else:
                                    perf_map_banner_streak = 0
                            except Exception:
                                pass
                    elif combat_rl is not None:
                        if _deaths_delta > 0 and _CombatStateFeatures is not None:
                            try:
                                combat_rl.observe_outcome(
                                    _CombatStateFeatures(0, 1.0, 0.0, 1.0, 0.0, 5.0),
                                    deaths_delta=_deaths_delta,
                                )
                                diag.record_combat_rl(combat_rl.snapshot())
                                if balance_tracker is not None:
                                    diag.record_build_metrics(
                                        balance_tracker.record_combat_sample(died=True, hp_drop=1.0)
                                    )
                            except Exception:
                                pass
                        else:
                            combat_rl.clear_pending()
                    vision_ranged.clear_permit(shot)
                    ranged = ranged_gate.evaluate(
                        prediction,
                        shot=shot,
                        frame=frame,
                        bindings=bindings,
                        bot=bot,
                        now=time.monotonic(),
                        panel_veto=panel_veto,
                        expected_hwnd=hwnd,
                    )
                    if ranged.primed:
                        release_held_inputs()
                        clicks.reset_pair()
                        clicks.accept("mouse_right", ranged.aim)
                        reset_opportunity()
                        diag.record_drop("click_gate")
                        diag.record_gate("ranged_primed")
                        emit_idle_reason("ranged_primed")
                        continue
                    if ranged.veto:
                        release_held_inputs()
                        clicks.reset_pair()
                        reset_opportunity()
                        reset_aux_evidence()
                        diag.record_veto(ranged.reason, "오른쪽 조준 보호 구역이 차단되었습니다.")
                        diag.record_gate("ranged_veto")
                        emit_idle_reason("ranged_veto")
                        continue
                    if ranged.reason and ranged.reason.startswith(("right_", "focus_", "panel_veto")):
                        release_held_inputs()
                        clicks.reset_pair()
                        reset_opportunity()
                        reset_aux_evidence()
                        diag.record_drop(ranged.reason)
                        diag.record_gate("ranged_blocked")
                        emit_idle_reason("ranged_blocked")
                        continue
                    if ranged.permit is not None:
                        vision_ranged.attach_permit(shot, ranged.permit)
                    try:
                        target_pixel = _point(prediction, shot, frame)
                        keys = prediction["keys"]
                        raw_drop = _drop_reason(prediction, shot, frame, bindings) if callable(_drop_reason) else ""
                        drop = raw_drop if isinstance(raw_drop, str) else ""
                        has_left = isinstance(keys, list) and "mouse_left" in keys
                        has_right = isinstance(keys, list) and "mouse_right" in keys
                        has_click = has_left or has_right
                        has_move = isinstance(keys, list) and any(k in _MOVE_KEYS for k in keys)

                        def separate_walk(reason_code):
                            if not (has_click and has_move and callable(_extract_safe_walk)):
                                return None
                            walk_pred = _extract_safe_walk(prediction, shot, frame, bindings)
                            if walk_pred is None:
                                return None
                            vision_ranged.clear_permit(shot)
                            walk_pt = _point(walk_pred, shot, frame)
                            walk_pl = _plan(walk_pred["keys"], bindings, walk_pt) if walk_pt else None
                            if not walk_pt or not walk_pl:
                                return None
                            if isinstance(walk_pl, (list, tuple)) and any(
                                not (isinstance(item, (list, tuple)) and item and item[0] == "walk_pulse")
                                for item in walk_pl
                            ):
                                return None
                            diag.record_gate(reason_code)
                            diag.record_gate("wasd_separated")
                            return walk_pred, walk_pt, walk_pl

                        if isinstance(keys, list) and len(keys) == 0 and zone_kind in ("hideout", "town") and has_active_town_goal:
                            hub_empty_streak += 1
                        else:
                            hub_empty_streak = 0

                        if (
                            zone_kind not in ("hideout", "town")
                            and isinstance(keys, list)
                            and len(keys) == 0
                            and drop in ("", "empty_keys")
                        ):
                            field_empty_streak += 1
                        else:
                            field_empty_streak = 0

                        if not (zone_kind in ("hideout", "town") and has_active_town_goal):
                            hub_explore_active = False
                            hub_scan_frames = 0
                            hub_recent_moves.clear()
                        elif isinstance(keys, list):
                            cur_moves = tuple(sorted(k for k in keys if k in _MOVE_KEYS))
                            if cur_moves:
                                hub_recent_moves.append(cur_moves)

                        if zone_kind in ("field", "combat"):
                            _maybe_toggle_tab_overlay_map(
                                pure_vision_ai=pure_vision_ai,
                                zone_kind=zone_kind,
                                screen_check_exc=screen_check_exc,
                                panel_veto=panel_veto,
                                frame=frame,
                                after=after,
                                tab_map_guard=tab_map_guard,
                                bot=bot,
                                diag=diag,
                            )
                        cur_static = int(getattr(diag, "_static_streak", 0) or 0)
                        if vision_portal_rl is not None:
                            try:
                                _pobs_fn = globals().get("_aux_evidence_observe_kwargs")
                                _pobs_now = time.monotonic()
                                _pobs_kwargs = (
                                    _pobs_fn(
                                        locals().get("vision_portal_evidence"),
                                        "portal",
                                        frame,
                                        now_mono=_pobs_now,
                                        zone_kind=zone_kind,
                                        safe=screen_check_exc is None and not lost.is_set() and 0.0 <= _pobs_now - after < 0.40,
                                    )
                                    if callable(_pobs_fn)
                                    else {}
                                )
                                if vision_portal_rl.observe_outcome(zone_kind=zone_kind, **_pobs_kwargs) is not None:
                                    diag.record_vision_portal_rl(vision_portal_rl.snapshot())
                            except Exception:
                                pass
                        if vision_hideout_rl is not None:
                            try:
                                _hobs_fn = globals().get("_aux_evidence_observe_kwargs")
                                _hobs_now = time.monotonic()
                                _hobs_kwargs = (
                                    _hobs_fn(
                                        locals().get("vision_hideout_evidence"),
                                        "hideout",
                                        frame,
                                        now_mono=_hobs_now,
                                        zone_kind=zone_kind,
                                        safe=screen_check_exc is None and not lost.is_set() and 0.0 <= _hobs_now - after < 0.40,
                                    )
                                    if callable(_hobs_fn)
                                    else {}
                                )
                                if vision_hideout_rl.observe_outcome(zone_kind=zone_kind, **_hobs_kwargs) is not None:
                                    diag.record_vision_hideout_rl(vision_hideout_rl.snapshot())
                            except Exception:
                                pass
                        _aux_ev_instances = (
                            locals().get("vision_loot_evidence"),
                            locals().get("vision_portal_evidence"),
                            locals().get("vision_hideout_evidence"),
                        )
                        if screen_check_exc is not None or lost.is_set():
                            _aux_reset_fn = globals().get("_reset_aux_evidence_instances")
                            if callable(_aux_reset_fn):
                                _aux_reset_fn(_aux_ev_instances)
                        if (
                            pure_vision_ai
                            and vision_hideout_rl is not None
                            and screen_check_exc is None
                            and zone_kind in ("hideout", "town", "hub")
                            and not lost.is_set()
                            and time.monotonic() >= worker_cooldown_until
                            and 0 <= time.monotonic() - after < .40
                        ):
                            try:
                                _hdec = vision_hideout_rl.decide(frame, zone_kind=zone_kind)
                                if _hdec is not None:
                                    diag.record_vision_hideout_rl(vision_hideout_rl.snapshot())
                                    if _hdec.action_type == "close_stash":
                                        if not lost.is_set() and 0 <= time.monotonic() - after < .40:
                                            _h_res = bot.call_worker("press_key", {"keys": "esc", "holdMs": 45})
                                            if _is_cooldown_result(_h_res):
                                                worker_cooldown_until = max(worker_cooldown_until, time.monotonic() + 0.5)
                                            elif isinstance(_h_res, dict) and _h_res.get("vetoed") not in (None, "", False):
                                                _aux_reset_fn = globals().get("_reset_aux_evidence_instances")
                                                if callable(_aux_reset_fn):
                                                    _aux_reset_fn(_aux_ev_instances)
                                            elif (
                                                isinstance(_h_res, dict)
                                                and _h_res.get("ok") is True
                                                and not _h_res.get("error")
                                                and _h_res.get("skipped") in (None, "", False)
                                                and _h_res.get("vetoed") in (None, "", False)
                                            ):
                                                diag.record_input("press_key", duration_ms=45)
                                                diag.record_gate("vision_hideout_rl_close_stash")
                                    elif (
                                        _hdec.action_type in ("ctrl_click_stash", "insert_waystone", "click_activate", "enter_portal")
                                        and _hdec.target_cx is not None
                                        and _hdec.target_cy is not None
                                        and isinstance(rect, (list, tuple))
                                        and len(rect) == 4
                                    ):
                                        _hl, _ht, _hw, _hh = rect
                                        _hcx = float(_hdec.target_cx)
                                        _hcy = float(_hdec.target_cy)
                                        if (
                                            _hw > 0
                                            and _hh > 0
                                            and math.isfinite(_hcx)
                                            and math.isfinite(_hcy)
                                            and 0.0 <= _hcx <= 1.0
                                            and 0.0 <= _hcy <= 1.0
                                            and not lost.is_set()
                                            and 0 <= time.monotonic() - after < .40
                                        ):
                                            _hx = int(round(_hl + _hcx * _hw))
                                            _hy = int(round(_ht + _hcy * _hh))
                                            _use_ctrl = _hdec.action_type in ("ctrl_click_stash", "insert_waystone")
                                            _h_res = _dispatch_atlas_click(
                                                bot.call_worker,
                                                lost,
                                                _hx,
                                                _hy,
                                                button="left",
                                                duration=55,
                                                ctrl=_use_ctrl,
                                            )
                                            if _is_cooldown_result(_h_res):
                                                worker_cooldown_until = max(worker_cooldown_until, time.monotonic() + 0.5)
                                            elif isinstance(_h_res, dict) and _h_res.get("vetoed") not in (None, "", False):
                                                _aux_reset_fn = globals().get("_reset_aux_evidence_instances")
                                                if callable(_aux_reset_fn):
                                                    _aux_reset_fn(_aux_ev_instances)
                                            elif (
                                                isinstance(_h_res, dict)
                                                and _h_res.get("ok") is True
                                                and not _h_res.get("error")
                                                and _h_res.get("skipped") in (None, "", False)
                                                and _h_res.get("vetoed") in (None, "", False)
                                                and ("x" not in _h_res or (type(_h_res.get("x")) is int and _h_res.get("x") == _hx))
                                                and ("y" not in _h_res or (type(_h_res.get("y")) is int and _h_res.get("y") == _hy))
                                                and ("button" not in _h_res or _h_res.get("button") == "left")
                                                and ("ctrl" not in _h_res or bool(_h_res.get("ctrl")) is _use_ctrl)
                                            ):
                                                diag.record_input("ctrl_click" if _use_ctrl else "click", duration_ms=55)
                                                diag.record_gate(f"vision_hideout_rl_{_hdec.action_type}")
                                                if _hdec.action_type in ("ctrl_click_stash", "click_activate", "enter_portal"):
                                                    _hack_now = time.monotonic()
                                                    if hasattr(vision_hideout_rl, "acknowledge") and vision_hideout_rl.acknowledge(
                                                        _hdec.action_type, now_mono=_hack_now
                                                    ):
                                                        diag.record_vision_hideout_rl(vision_hideout_rl.snapshot())
                                                        _aux_ack_fn = globals().get("_aux_evidence_acknowledge")
                                                        if callable(_aux_ack_fn):
                                                            _aux_ack_fn(
                                                                locals().get("vision_hideout_evidence"),
                                                                _hdec.action_type,
                                                                frame,
                                                                now_mono=_hack_now,
                                                                slot=(_hcx, _hcy) if _hdec.action_type == "ctrl_click_stash" else None,
                                                            )
                                                    if _hdec.action_type == "enter_portal":
                                                        perf_hideout_portal_acked = True
                            except Exception:
                                if lost.is_set():
                                    _aux_reset_fn = globals().get("_reset_aux_evidence_instances")
                                    if callable(_aux_reset_fn):
                                        _aux_reset_fn(_aux_ev_instances)
                        _atlas_map_done = bool(
                            (
                                atlas_controller is not None
                                and _AtlasState is not None
                                and getattr(atlas_controller, "state", None)
                                in (
                                    getattr(_AtlasState, "RETURN_TO_HIDEOUT", None),
                                    getattr(_AtlasState, "CLEANUP_ITEMS", None),
                                )
                            )
                            or (vision_portal_rl is not None and bool(getattr(vision_portal_rl, "return_requested", False)))
                        )
                        if getattr(diag, "_walk_wire", None) is not None:
                            _walk_zone = str(zone_tracker.log_zone_name or zone_tracker.zone_name or "")
                            if (
                                screen_check_exc is None and not pre_changed and not zone_changed
                                and zone_kind in ("field", "combat") and zone_kind == pre_kind
                                and _walk_zone == _perf_z_name and _walk_zone not in ("", "unknown")
                                and not (_deaths_delta or _perf_deaths_delta or _atlas_map_done)
                                and not combat_rl_engaged_now and combat_last_flask_mono < after
                                and prediction is _walk_base and isinstance(prediction, dict)
                                and ranged.permit is None and drop in ("", "empty_keys")
                                and isinstance(keys, list) and all(k in _MOVE_KEYS for k in keys)
                                and 0 <= time.monotonic() - after < .4
                            ):
                                diag._walk_wire.begin(
                                    frame, _walk_zone, zone_kind, after, prediction,
                                    (target, getattr(getattr(session, "worker", None), "pid", None)),
                                )
                            else:
                                interrupt_walk()
                        if vision_move_rl is not None:
                            _move_ack_state = getattr(vision_move_rl, "_session_move_ack", None)
                            _move_zone_key = str(zone_tracker.log_zone_name or zone_tracker.zone_name or "unknown")
                            _move_reloaded = bool(
                                screen_check_exc is not None
                                and getattr(screen_check_exc, "code", "") == "loading_screen"
                            )
                            _move_z_changed = bool(
                                pre_changed
                                or zone_changed
                                or (
                                    isinstance(_move_ack_state, dict)
                                    and (
                                        _move_ack_state.get("zone_key") != _move_zone_key
                                        or _move_ack_state.get("transition_seq") != perf_zone_transition_seq
                                    )
                                )
                            )
                            _move_interrupted = bool(
                                screen_check_exc is not None
                                or _move_z_changed
                                or zone_kind not in ("field", "combat")
                                or combat_rl_engaged_now
                                or _atlas_map_done
                            )
                            _pending_now = getattr(vision_move_rl, "_pending", None)
                            _acked_dec = _move_ack_state.get("decision") if isinstance(_move_ack_state, dict) else None
                            _has_valid_pending_ack = bool(
                                _pending_now is not None
                                and _acked_dec is not None
                                and _pending_now is _acked_dec
                                and not _move_interrupted
                                and move_rl_prev_frame is not None
                            )
                            if _pending_now is not None and not _has_valid_pending_ack:
                                try:
                                    if hasattr(vision_move_rl, "clear_pending"):
                                        vision_move_rl.clear_pending()
                                    else:
                                        vision_move_rl._pending = None
                                except Exception:
                                    pass
                                setattr(vision_move_rl, "_session_move_ack", None)
                            _move_observed = False
                            if _measure_frame_motion_mag is not None and screen_check_exc is None:
                                try:
                                    if move_rl_prev_frame is not None:
                                        _mdx, _mdy, _mmag = _measure_frame_motion_mag(move_rl_prev_frame, frame)
                                        move_rl_last_flow = (_mdx, _mdy, _mmag)
                                        if _has_valid_pending_ack:
                                            _move_obs_res = vision_move_rl.observe_outcome(
                                                _mmag,
                                                static_streak=cur_static,
                                                frame_bgr=frame,
                                                combat_engaged=bool(combat_rl_engaged_now),
                                                map_completed=_atlas_map_done,
                                            )
                                            setattr(vision_move_rl, "_session_move_ack", None)
                                            if _move_obs_res is not None:
                                                _move_observed = True
                                                diag.record_vision_move_rl(vision_move_rl.snapshot())
                                    move_rl_prev_frame = frame.copy()
                                except Exception:
                                    setattr(vision_move_rl, "_session_move_ack", None)
                            if getattr(diag, "_walk_wire", None) is None and perf_events is not None and hasattr(perf_events, "observe_move_outcome"):
                                try:
                                    perf_events.observe_move_outcome(
                                        zone_key=_move_zone_key,
                                        zone_kind=zone_kind,
                                        outcome_observed=_move_observed,
                                        reward_reason=(
                                            getattr(vision_move_rl, "last_reward_reason", "")
                                            if _move_observed
                                            else ""
                                        ),
                                        novelty_discoveries=int(
                                            getattr(vision_move_rl, "novelty_discoveries", 0) or 0
                                        ),
                                        combat_engaged=bool(combat_rl_engaged_now),
                                        map_completed=bool(_atlas_map_done),
                                        interrupted=_move_interrupted,
                                        reloaded=_move_reloaded,
                                        zone_changed=_move_z_changed,
                                        deaths_delta=int(locals().get("_perf_deaths_delta", 0) or 0),
                                    )
                                except Exception:
                                    pass
                        if vision_loot_rl is not None and screen_check_exc is None and zone_kind in ("field", "combat"):
                            try:
                                _lobs_fn = globals().get("_aux_evidence_observe_kwargs")
                                _lobs_now = time.monotonic()
                                _lobs_kwargs = (
                                    _lobs_fn(
                                        locals().get("vision_loot_evidence"),
                                        "loot",
                                        frame,
                                        now_mono=_lobs_now,
                                        zone_kind=zone_kind,
                                        safe=not lost.is_set() and 0.0 <= _lobs_now - after < 0.40,
                                    )
                                    if callable(_lobs_fn)
                                    else {}
                                )
                                if vision_loot_rl.observe_outcome(frame, **_lobs_kwargs) is not None:
                                    diag.record_vision_loot_rl(vision_loot_rl.snapshot())
                            except Exception:
                                pass
                        _aux_click_ack = None
                        _portal_rl_handled = False
                        if (
                            pure_vision_ai
                            and vision_portal_rl is not None
                            and not combat_rl_engaged_now
                            and screen_check_exc is None
                            and zone_kind in ("field", "combat")
                            and not lost.is_set()
                            and time.monotonic() >= worker_cooldown_until
                            and 0 <= time.monotonic() - after < .40
                            and ranged.permit is None
                        ):
                            try:
                                _inv_full_sig = bool(
                                    vision_loot_rl is not None
                                    and int(getattr(vision_loot_rl, "consecutive_fails", 0)) >= 4
                                )
                                _pdec = vision_portal_rl.decide(
                                    frame,
                                    zone_kind=zone_kind,
                                    combat_engaged=bool(combat_rl_engaged_now),
                                    map_completed=_atlas_map_done,
                                    inventory_full=_inv_full_sig,
                                )
                                if _pdec is not None:
                                    diag.record_vision_portal_rl(vision_portal_rl.snapshot())
                                    if _pdec.action_type == "open_portal":
                                        if not lost.is_set() and 0 <= time.monotonic() - after < .40:
                                            _pkey = str(_pdec.portal_key or "t")
                                            if getattr(diag, "_walk_wire", None) is not None:
                                                diag._walk_wire.interrupt()
                                            _p_res = bot.call_worker("press_key", {"keys": _pkey, "holdMs": 55})
                                            if _is_cooldown_result(_p_res):
                                                worker_cooldown_until = max(worker_cooldown_until, time.monotonic() + 0.5)
                                            elif isinstance(_p_res, dict) and _p_res.get("vetoed") not in (None, "", False):
                                                _aux_reset_fn = globals().get("_reset_aux_evidence_instances")
                                                if callable(_aux_reset_fn):
                                                    _aux_reset_fn(_aux_ev_instances)
                                            elif (
                                                isinstance(_p_res, dict)
                                                and _p_res.get("ok") is True
                                                and not _p_res.get("error")
                                                and _p_res.get("skipped") in (None, "", False)
                                                and _p_res.get("vetoed") in (None, "", False)
                                                and (
                                                    "keys" not in _p_res
                                                    or str(_p_res.get("keys") or "").strip().lower() == _pkey.strip().lower()
                                                )
                                            ):
                                                diag.record_input("press_key", duration_ms=55)
                                                diag.record_gate("vision_portal_rl_open")
                                                _pack_now = time.monotonic()
                                                if hasattr(vision_portal_rl, "acknowledge") and vision_portal_rl.acknowledge(
                                                    "open_portal", now_mono=_pack_now
                                                ):
                                                    diag.record_vision_portal_rl(vision_portal_rl.snapshot())
                                                    _aux_ack_fn = globals().get("_aux_evidence_acknowledge")
                                                    if callable(_aux_ack_fn):
                                                        _aux_ack_fn(
                                                            locals().get("vision_portal_evidence"),
                                                            "open_portal",
                                                            frame,
                                                            now_mono=_pack_now,
                                                        )
                                                _portal_rl_handled = True
                                    elif (
                                        _pdec.action_type == "click_portal"
                                        and _pdec.target_cx is not None
                                        and _pdec.target_cy is not None
                                        and _binding_has_action(bindings, "mouse_left")
                                    ):
                                        _portal_pred = {
                                            "keys": ["mouse_left"],
                                            "cursor": [float(_pdec.target_cx), float(_pdec.target_cy)],
                                            "confidence": 0.9,
                                        }
                                        _portal_pt = _point(_portal_pred, shot, frame)
                                        _portal_pl = _plan(["mouse_left"], bindings, _portal_pt) if _portal_pt else None
                                        if _portal_pt and _portal_pl:
                                            prediction = _portal_pred
                                            keys = ["mouse_left"]
                                            target_pixel = _portal_pt
                                            drop = ""
                                            has_left = True
                                            has_right = False
                                            has_click = True
                                            has_move = False
                                            left_only_click_streak = 0
                                            _portal_rl_handled = True
                                            _aux_click_ack = (
                                                vision_portal_rl,
                                                "click_portal",
                                                _portal_pred,
                                                int(_portal_pt["x"]),
                                                int(_portal_pt["y"]),
                                                diag.record_vision_portal_rl,
                                                locals().get("vision_portal_evidence"),
                                            )
                                            clicks.reset_pair()
                                            reset_opportunity()
                                            diag.record_gate("vision_portal_rl_click")
                                            diag.record_prediction(prediction)
                            except Exception:
                                if lost.is_set():
                                    _aux_reset_fn = globals().get("_reset_aux_evidence_instances")
                                    if callable(_aux_reset_fn):
                                        _aux_reset_fn(_aux_ev_instances)
                        _loot_rl_handled = False
                        if (
                            not _portal_rl_handled
                            and pure_vision_ai
                            and vision_loot_rl is not None
                            and not combat_rl_engaged_now
                            and screen_check_exc is None
                            and zone_kind in ("field", "combat")
                            and not lost.is_set()
                            and time.monotonic() >= worker_cooldown_until
                            and 0 <= time.monotonic() - after < .40
                            and ranged.permit is None
                            and _binding_has_action(bindings, "mouse_left")
                        ):
                            try:
                                _ldec = vision_loot_rl.decide(frame, combat_engaged=bool(combat_rl_engaged_now))
                                if _ldec is not None:
                                    diag.record_vision_loot_rl(vision_loot_rl.snapshot())
                                    if _ldec.action_name == "pickup":
                                        _loot_pred = {
                                            "keys": ["mouse_left"],
                                            "cursor": [float(_ldec.target_cx), float(_ldec.target_cy)],
                                            "confidence": float(_ldec.label.confidence),
                                        }
                                        _loot_pt = _point(_loot_pred, shot, frame)
                                        _loot_pl = _plan(["mouse_left"], bindings, _loot_pt) if _loot_pt else None
                                        if _loot_pt and _loot_pl:
                                            prediction = _loot_pred
                                            keys = ["mouse_left"]
                                            target_pixel = _loot_pt
                                            drop = ""
                                            has_left = True
                                            has_right = False
                                            has_click = True
                                            has_move = False
                                            left_only_click_streak = 0
                                            _loot_rl_handled = True
                                            _aux_click_ack = (
                                                vision_loot_rl,
                                                "pickup",
                                                _loot_pred,
                                                int(_loot_pt["x"]),
                                                int(_loot_pt["y"]),
                                                diag.record_vision_loot_rl,
                                                locals().get("vision_loot_evidence"),
                                            )
                                            clicks.reset_pair()
                                            reset_opportunity()
                                            diag.record_gate("vision_loot_rl_pickup")
                                            diag.record_prediction(prediction)
                            except Exception:
                                pass
                        if combat_rl_engaged_now:
                            last_combat_engaged_mono = time.monotonic()
                        if vision_exit_rl is not None and zone_kind in ("field", "combat"):
                            try:
                                _ex_rew, _ex_reset = vision_exit_rl.observe_outcome(
                                    frame if screen_check_exc is None else None,
                                    loading_screen_seen=(screen_check_exc is not None and getattr(screen_check_exc, "code", "") == "loading_screen"),
                                    executed_action="click_exit" if perf_exit_click_acked else None,
                                    reward_evidence=perf_exit_trusted_evidence,
                                )
                                if _ex_rew is not None or _ex_reset:
                                    perf_exit_click_acked = False
                                    perf_exit_trusted_evidence = None
                                if _ex_rew is not None:
                                    diag.record_vision_exit_rl(vision_exit_rl.snapshot())
                                if _ex_reset and vision_move_rl is not None and hasattr(vision_move_rl, "reset_exploration_memory"):
                                    vision_move_rl.reset_exploration_memory()
                                    if hasattr(vision_move_rl, "clear_pending"):
                                        vision_move_rl.clear_pending()
                                    setattr(vision_move_rl, "_session_move_ack", None)
                                    if getattr(diag, "_walk_wire", None) is None and perf_events is not None and hasattr(perf_events, "observe_move_outcome"):
                                        try:
                                            perf_events.observe_move_outcome(
                                                zone_key=str(zone_tracker.log_zone_name or zone_tracker.zone_name or "unknown"),
                                                zone_kind=zone_kind,
                                                outcome_observed=False,
                                                reward_reason="",
                                                novelty_discoveries=int(getattr(vision_move_rl, "novelty_discoveries", 0) or 0),
                                                interrupted=True,
                                                reloaded=True,
                                                zone_changed=True,
                                            )
                                        except Exception:
                                            pass
                                    last_combat_engaged_mono = time.monotonic()
                                    diag.record_vision_move_rl(vision_move_rl.snapshot())
                            except Exception:
                                pass
                        _exit_rl_handled = False
                        if (
                            not _portal_rl_handled
                            and not _loot_rl_handled
                            and pure_vision_ai
                            and vision_exit_rl is not None
                            and not combat_rl_engaged_now
                            and screen_check_exc is None
                            and zone_kind in ("field", "combat")
                            and 0 <= time.monotonic() - after < .40
                            and ranged.permit is None
                            and _binding_has_action(bindings, "mouse_left")
                        ):
                            try:
                                _idle_c_sec = max(0.0, time.monotonic() - last_combat_engaged_mono)
                                _revisit_cnt = int(getattr(vision_move_rl, "revisit_penalties", 0) or 0) if vision_move_rl is not None else 0
                                _edec = vision_exit_rl.decide(
                                    frame,
                                    zone_kind=zone_kind,
                                    combat_engaged=bool(combat_rl_engaged_now),
                                    idle_combat_sec=_idle_c_sec,
                                    revisit_penalties=_revisit_cnt,
                                )
                                if _edec is not None:
                                    diag.record_vision_exit_rl(vision_exit_rl.snapshot())
                                    if _edec.action_name == "click_exit":
                                        _exit_pred = {
                                            "keys": ["mouse_left"],
                                            "cursor": [float(_edec.target_cx), float(_edec.target_cy)],
                                            "confidence": float(_edec.label.confidence),
                                        }
                                        _exit_pt = _point(_exit_pred, shot, frame)
                                        _exit_pl = _plan(["mouse_left"], bindings, _exit_pt) if _exit_pt else None
                                        if _exit_pt and _exit_pl:
                                            prediction = _exit_pred
                                            keys = ["mouse_left"]
                                            target_pixel = _exit_pt
                                            drop = ""
                                            has_left = True
                                            has_right = False
                                            has_click = True
                                            has_move = False
                                            left_only_click_streak = 0
                                            _exit_rl_handled = True
                                            clicks.reset_pair()
                                            reset_opportunity()
                                            diag.record_gate("vision_exit_rl_click")
                                            diag.record_prediction(prediction)
                            except Exception:
                                pass
                        _shift_mag_now = math.hypot(move_rl_last_flow[0], move_rl_last_flow[1])
                        if (
                            pure_vision_ai
                            and zone_kind in ("field", "combat")
                            and isinstance(keys, list)
                            and ("mouse_left" in keys)
                            and not any(k in _MOVE_KEYS for k in keys)
                            and _shift_mag_now < 2.0
                        ):
                            left_only_click_streak += 1
                        else:
                            left_only_click_streak = 0
                        hub_oscillations = _count_move_oscillations(hub_recent_moves)
                        _move_rl_candidate = None
                        setattr(diag, "_move_rl_step_cand", None)
                        if (
                            not _is_atlas_hub_controller_active(atlas_controller)
                            and _should_hub_explore_walk(
                                zone_kind=zone_kind,
                                has_active_town_goal=has_active_town_goal,
                                hub_empty_streak=hub_empty_streak,
                                static_streak=cur_static,
                                hub_explore_active=hub_explore_active,
                                scan_frames=hub_scan_frames,
                                oscillations=hub_oscillations,
                                pure_vision_ai=pure_vision_ai,
                            )
                        ):
                            hub_explore_active = True
                            now_exp = time.monotonic()
                            hub_explore_idx, hub_explore_rot_at = _advance_hub_explore_dir(
                                hub_explore_idx,
                                hub_explore_rot_at,
                                now_exp,
                                interval=2.8,
                                static_streak=cur_static,
                                min_wall_turn_sec=0.7,
                            )
                            exp_pred = _hub_explore_walk_prediction(hub_explore_idx)
                            exp_pt = _point(exp_pred, shot, frame)
                            exp_pl = _plan(exp_pred["keys"], bindings, exp_pt) if exp_pt else None
                            if exp_pt and exp_pl:
                                prediction = exp_pred
                                keys = exp_pred["keys"]
                                target_pixel = exp_pt
                                drop = ""
                                has_left = False
                                has_right = False
                                has_click = False
                                has_move = True
                                clicks.reset_pair()
                                reset_opportunity()
                                diag.record_drop("hub_explore_walk_recovery")
                                diag.record_gate("hub_waypoint_exploring")
                        elif (
                            not _portal_rl_handled
                            and not _loot_rl_handled
                            and not _exit_rl_handled
                            and pure_vision_ai
                            and vision_move_rl is not None
                            and zone_kind in ("field", "combat")
                            and 0 <= time.monotonic() - after < .40
                            and ranged.permit is None
                            and (
                                (isinstance(keys, list) and len(keys) == 0 and drop in ("", "empty_keys"))
                                or (cur_static >= 3 and (not keys or all(k in _MOVE_KEYS for k in keys)))
                                or (left_only_click_streak >= 3)
                            )
                        ):
                            _allowed_move = {k for k in _MOVE_KEYS if _binding_has_action(bindings, k)}
                            if _allowed_move:
                                _mdec = vision_move_rl.decide(
                                    frame,
                                    flow_dx=move_rl_last_flow[0],
                                    flow_dy=move_rl_last_flow[1],
                                    static_streak=max(cur_static, left_only_click_streak),
                                    allowed_keys=_allowed_move,
                                )
                                setattr(vision_move_rl, "_session_move_ack", None)
                                _rl_pred = _route_walk_prediction(prediction, _mdec.keys)
                                _rl_pt = _point(_rl_pred, shot, frame)
                                _rl_pl = _plan(_mdec.keys, bindings, _rl_pt) if _rl_pt else None
                                _m_dir = "+".join(k[5:] for k in _mdec.keys if k.startswith("move_"))
                                if _rl_pt and _rl_pl and _m_dir and all(k in _MOVE_KEYS for k in _mdec.keys):
                                    prediction = _rl_pred
                                    keys = list(_mdec.keys)
                                    target_pixel = _rl_pt
                                    drop = ""
                                    has_left = False
                                    has_right = False
                                    has_click = False
                                    has_move = True
                                    _move_rl_candidate = {
                                        "dec": _mdec,
                                        "pred": _rl_pred,
                                        "keys": list(_mdec.keys),
                                        "dir": _m_dir,
                                        "disc": int(getattr(vision_move_rl, "novelty_discoveries", 0) or 0),
                                        "hold_acked": False,
                                        "nonmove_hit": False,
                                        "ack_seq": None,
                                    }
                                    setattr(diag, "_move_rl_step_cand", _move_rl_candidate)
                                    if left_only_click_streak >= 3:
                                        diag.record_gate("vision_move_rl_left_click_stall_escape")
                                        left_only_click_streak = 0
                                    clicks.reset_pair()
                                    reset_opportunity()
                                    diag.record_prediction(prediction)
                                    diag.record_vision_move_rl(vision_move_rl.snapshot())
                                else:
                                    if hasattr(vision_move_rl, "clear_pending"):
                                        vision_move_rl.clear_pending()
                                    setattr(vision_move_rl, "_session_move_ack", None)
                        elif (
                            not pure_vision_ai
                            and zone_kind in ("field", "combat")
                            and route_runtime is not None
                            and 0 <= time.monotonic() - after < .40
                            and route_map_obs is not None
                            and getattr(route_map_obs, "aligned", False)
                            and not getattr(route_map_obs, "arrived", False)
                            and getattr(route_map_obs, "directions", ())
                            and isinstance(keys, list)
                            and len(keys) == 0
                            and drop in ("", "empty_keys")
                            and ranged.permit is None
                        ):
                            _first_dir = str(route_map_obs.directions[0])
                            _seed_keys = [k.strip() for k in _first_dir.split("+") if k.strip()]
                            if _seed_keys and all(k in _MOVE_KEYS and _binding_has_action(bindings, k) for k in _seed_keys):
                                _seed_pred = _route_walk_prediction(prediction, _seed_keys)
                                _seed_pt = _point(_seed_pred, shot, frame)
                                _seed_pl = _plan(_seed_keys, bindings, _seed_pt) if _seed_pt else None
                                if _seed_pt and _seed_pl:
                                    prediction = _seed_pred
                                    keys = list(_seed_keys)
                                    target_pixel = _seed_pt
                                    drop = ""
                                    has_left = False
                                    has_right = False
                                    has_click = False
                                    has_move = True
                                    clicks.reset_pair()
                                    reset_opportunity()
                        elif _should_field_explore_walk(
                            zone_kind=zone_kind,
                            field_empty_streak=field_empty_streak,
                            static_streak=cur_static,
                            pure_vision_ai=pure_vision_ai,
                        ):
                            now_exp = time.monotonic()
                            field_explore_idx, field_explore_rot_at = _advance_hub_explore_dir(
                                field_explore_idx,
                                field_explore_rot_at,
                                now_exp,
                                interval=3.5,
                                static_streak=cur_static,
                                min_wall_turn_sec=0.8,
                            )
                            exp_pred = _hub_explore_walk_prediction(field_explore_idx)
                            exp_pt = _point(exp_pred, shot, frame)
                            exp_pl = _plan(exp_pred["keys"], bindings, exp_pt) if exp_pt else None
                            if exp_pt and exp_pl:
                                prediction = exp_pred
                                keys = exp_pred["keys"]
                                target_pixel = exp_pt
                                drop = ""
                                has_left = False
                                has_right = False
                                has_click = False
                                has_move = True
                                clicks.reset_pair()
                                reset_opportunity()
                                diag.record_drop("field_empty_walk_recovery")
                                diag.record_gate("field_exploring")

                        if isinstance(keys, list) and len(keys) == 0:
                            release_held_inputs()
                            if _is_valid_idle_prediction(prediction):
                                if clicks.observe_no_click(fresh=True):
                                    diag.record_gate("left_latch_released")
                            else:
                                clicks.reset_pair()
                            diag.record_drop(drop or "empty_keys")
                            if (
                                _is_valid_idle_prediction(prediction)
                                and ranged.permit is None
                                and ranged.reason in ("", "empty_keys")
                                and drop in ("", "empty_keys")
                            ):
                                observe_idle_opportunity(frame, after, hwnd, rect, guard)
                            else:
                                reset_opportunity()
                            emit_idle_reason("empty")
                            continue

                        sustained_step = _sustained_step_fn(actions)
                        use_sustained = bool(sustained_step is not None and zone_kind not in ("hideout", "town"))
                        if not use_sustained:
                            release_held_inputs()
                        pre_role_by_key = None
                        plan = _plan(keys, bindings, target_pixel) if target_pixel else None
                        eff_prediction = prediction
                        eff_target_pixel = target_pixel
                        eff_plan = plan
                        if not target_pixel or not plan or drop:
                            effective = None
                            if has_left and has_move and drop in ("unsafe_keys", "cursor_bounds", "cursor_masked", ""):
                                clicks.reset_pair()
                                effective = separate_walk("unsafe_mixed_left")
                                if effective is not None:
                                    diag.record_drop("unsafe_mixed_left")
                            elif (
                                has_right
                                and has_move
                                and not has_left
                                and drop in ("cursor_bounds", "cursor_masked")
                                and ranged.permit is None
                            ):
                                clicks.reset_pair()
                                effective = separate_walk("click_cursor_blocked")
                                if effective is not None:
                                    diag.record_drop(drop)
                            elif (
                                has_left
                                and not has_move
                                and drop in ("cursor_bounds", "cursor_masked")
                                and (zone_kind not in ("hideout", "town") or has_active_town_goal)
                            ):
                                bounds_block_streak += 1
                                now_rec = time.monotonic()
                                if bounds_block_streak >= 12 and now_rec - bounds_recovery_last >= 0.8:
                                    rec_fn = getattr(_vision_actions, "extract_bounds_recovery_walk", None)
                                    rec_pred = rec_fn(prediction, shot, frame, bindings) if callable(rec_fn) else None
                                    if rec_pred is not None:
                                        rec_point = _point(rec_pred, shot, frame)
                                        rec_plan = _plan(rec_pred["keys"], bindings, rec_point) if rec_point else None
                                        if rec_point and rec_plan:
                                            clicks.reset_pair()
                                            effective = (rec_pred, rec_point, rec_plan)
                                            bounds_block_streak = 0
                                            bounds_recovery_last = now_rec
                                            diag.record_drop("cursor_bounds_walk_recovery")
                            else:
                                bounds_block_streak = 0
                            if effective is None:
                                release_held_inputs()
                                conf_val = prediction.get("confidence") if isinstance(prediction, dict) else None
                                if (
                                    not has_left
                                    and isinstance(keys, list)
                                    and type(conf_val) in (int, float)
                                    and math.isfinite(conf_val)
                                    and conf_val >= 0.70
                                ):
                                    if clicks.observe_no_click(fresh=True):
                                        diag.record_gate("left_latch_released")
                                else:
                                    clicks.reset_pair()
                                diag.record_drop(drop or ("invalid_point" if not target_pixel else "invalid_plan"))
                                reset_opportunity()
                                emit_idle_reason(drop or "idle")
                                continue
                            reset_opportunity()
                            eff_prediction, eff_target_pixel, eff_plan = effective
                        else:
                            bounds_block_streak = 0
                            if (
                                zone_kind in ("hideout", "town")
                                and has_left
                                and not has_move
                                and not clicks.has_confirmed_opportunity
                            ):
                                if has_active_town_goal:
                                    rec_fn = getattr(_vision_actions, "extract_bounds_recovery_walk", None)
                                    rec_pred = rec_fn(prediction, shot, frame, bindings) if callable(rec_fn) else None
                                    rec_point = None
                                    rec_plan = None
                                    if rec_pred is not None:
                                        rec_point = _point(rec_pred, shot, frame)
                                        if rec_point:
                                            rec_plan = _plan(rec_pred["keys"], bindings, rec_point)
                                    if rec_pred is not None and rec_point and rec_plan:
                                        clicks.reset_pair()
                                        reset_opportunity()
                                        eff_prediction = rec_pred
                                        eff_target_pixel = rec_point
                                        eff_plan = rec_plan
                                        keys = rec_pred["keys"]
                                        has_left = False
                                        has_move = True
                                    else:
                                        release_held_inputs()
                                        clicks.reset_pair()
                                        reset_opportunity()
                                        diag.record_drop("hub_goal_walk_wait")
                                        emitter.emit(_hub_wait_text(mode_label, zone_kind), kind="hub_idle")
                                        continue
                                else:
                                    release_held_inputs()
                                    clicks.reset_pair()
                                    reset_opportunity()
                                    diag.record_drop("hub_no_objective")
                                    diag.record_gate("hub_idle_wait")
                                    emitter.emit(_hub_wait_text(mode_label, zone_kind), kind="hub_idle")
                                    continue
                            reset_opportunity()
                            left, top, width, height = rect
                            aim = (
                                round((target_pixel["x"] - left) * 960 / width),
                                round((target_pixel["y"] - top) * 576 / height),
                            )
                            button = next((k for k in keys if k in ("mouse_left", "mouse_right")), None)
                            keeping_held_right = False
                            if use_sustained and button == "mouse_right" and _actions_holding_right(actions):
                                pre_role_by_key = _resolve_role_by_key(frame, keys, slots)
                                keeping_held_right = pre_role_by_key.get("mouse_right") in ("primary", "channel")
                            now_check = time.monotonic()
                            is_cd = (
                                button is not None
                                and callable(getattr(actions, "is_click_on_cooldown", None))
                                and actions.is_click_on_cooldown(now_check)
                            )
                            has_other_ready = (
                                callable(getattr(actions, "has_ready_non_move", None))
                                and actions.has_ready_non_move(keys, now_check)
                            )
                            skip_click_for_cd = bool(
                                button is not None
                                and has_move
                                and is_cd
                                and not has_other_ready
                                and not keeping_held_right
                            )
                            click_ok, click_reason = clicks.evaluate(
                                button,
                                aim,
                                frame_sig=frame_sig,
                                record_click=not skip_click_for_cd,
                                keep_held_right=keeping_held_right,
                            )
                            if not click_ok:
                                diag.record_drop("click_gate")
                                effective = separate_walk(click_reason)
                                if effective is None:
                                    release_held_inputs()
                                    diag.record_gate(click_reason)
                                    emit_idle_reason(click_reason)
                                    continue
                                eff_prediction, eff_target_pixel, eff_plan = effective
                            elif skip_click_for_cd:
                                effective = separate_walk("click_cooldown")
                                if effective is not None:
                                    diag.record_drop("cooldown")
                                    eff_prediction, eff_target_pixel, eff_plan = effective

                        left, top, width, height = rect
                        aim = (
                            round((eff_target_pixel["x"] - left) * 960 / width),
                            round((eff_target_pixel["y"] - top) * 576 / height),
                        )
                        eff_keys = eff_prediction["keys"]
                        role_by_key = {}
                        if use_sustained:
                            if pre_role_by_key is not None and eff_keys == keys:
                                role_by_key = pre_role_by_key
                            else:
                                role_by_key = _resolve_role_by_key(frame, eff_keys, slots)
                        decision = None
                        safe_move = (
                            ppo_active and use_sustained and eff_prediction is prediction
                            and zone_kind in ("field", "combat") and not drop
                            and ranged.permit is None and has_move
                            and 0 <= time.monotonic() - after <= .25
                        )
                        if (safe_move and has_right and role_by_key.get("mouse_right") == "primary"
                                and all(k in _MOVE_KEYS or k == "mouse_right" for k in eff_keys)):
                            decision = ppo
                            chosen = decision.choose(frame, after, deepcopy(prediction), dict(role_by_key))
                            subset = chosen.get("keys") if isinstance(chosen, dict) else None
                            moves = [k for k in eff_keys if k in _MOVE_KEYS]
                            if (subset not in (eff_keys, moves, ["mouse_right"])
                                    or chosen != dict(prediction, keys=subset)
                                    or not ppo_active or not 0 <= time.monotonic() - after <= .25):
                                release_held_inputs()
                                continue
                            _combat_combo_active = bool(
                                locals().get("_combat_gate_reason") in ("combat_rl_kite_attack", "combat_rl_reposition")
                            )
                            subset = _preserve_combat_combo_keys(subset, eff_keys, combo_active=_combat_combo_active)
                            if subset != eff_keys:
                                eff_keys = list(subset)
                                eff_prediction = dict(prediction, keys=eff_keys)
                                eff_target_pixel = _point(eff_prediction, shot, frame)
                                eff_plan = _plan(eff_keys, bindings, eff_target_pixel) if eff_target_pixel else None
                                role_by_key = _resolve_role_by_key(frame, eff_keys, slots)
                                if (not eff_plan or eff_target_pixel != target_pixel
                                        or ("mouse_right" in eff_keys and role_by_key.get("mouse_right") != "primary")):
                                    release_held_inputs()
                                    continue
                        else:
                            interrupt_ppo(reset_quest=not (safe_move and all(k in _MOVE_KEYS for k in eff_keys)))
                        route_decision_active = False
                        if route_runtime is not None and not pure_vision_ai:
                            route_safe_idle_or_move = (
                                use_sustained
                                and zone_kind in ("field", "combat") and not drop
                                and ranged.permit is None
                                and 0 <= time.monotonic() - after < .40
                                and (not eff_keys or all(k in _MOVE_KEYS for k in eff_keys))
                            )
                            if (route_safe_idle_or_move
                                    and route_map_obs is not None
                                    and getattr(route_map_obs, "aligned", False)
                                    and not getattr(route_map_obs, "arrived", False)
                                    and getattr(route_map_obs, "directions", ())):
                                try:
                                    route_dec = route_runtime.decide(
                                        route_map_obs,
                                        combat_active=False,
                                        evade_active=False,
                                        panel_open=False,
                                        esc_pressed=False,
                                        foreground_ok=True,
                                    )
                                    diag.record_route(route_runtime.snapshot())
                                    if route_dec.active and route_dec.direction:
                                        dir_keys = [
                                            k.strip() for k in str(route_dec.direction).split("+") if k.strip()
                                        ]
                                        if dir_keys and all(k in _MOVE_KEYS and _binding_has_action(bindings, k) for k in dir_keys):
                                            cand_pred = _route_walk_prediction(prediction, dir_keys)
                                            cand_pt = _point(cand_pred, shot, frame)
                                            cand_plan = _plan(dir_keys, bindings, cand_pt) if cand_pt else None
                                            if cand_plan:
                                                eff_keys = list(dir_keys)
                                                eff_prediction = cand_pred
                                                eff_target_pixel = cand_pt
                                                eff_plan = cand_plan
                                                route_decision_active = True
                                except Exception:
                                    route_runtime.clear_pending()
                            else:
                                route_runtime.clear_pending()
                        walk_only = callable(_is_walk_only) and (_is_walk_only(eff_keys) is True)
                        plan_walk_only = (
                            not isinstance(eff_plan, (list, tuple))
                            or all(isinstance(item, (list, tuple)) and item and item[0] == "walk_pulse" for item in eff_plan)
                        )
                        skip_aim = walk_only and plan_walk_only

                        latest = after
                        sent = []
                        followups = []
                        before = None
                        last_screen = None
                        completed = None
                        aim_checked = False
                        mouse_curve_dispatched = False
                        veto_hit = False
                        cooldown_hit = False
                        no_frame_gap_hit = False
                        verified_roles = {}

                        def allow():
                            nonlocal latest, last_screen, aim_checked, veto_hit
                            nonlocal no_frame_streak, no_frame_started, no_frame_gap_hit, verified_roles
                            try:
                                guard()
                                latest = max(latest, time.monotonic())
                                current, pixels = source.read(timeout=.12, after=latest)
                                if _is_short_no_frame(current):
                                    guard()
                                    _require(
                                        rect == demo._client(hwnd),
                                        "게임 창 크기가 변경되어 입력을 보류합니다.",
                                        code="client_rect_changed",
                                        category="focus",
                                    )
                                    verify_worker_and_read_seq(require_unchanged=True)
                                    now_gap = time.monotonic()
                                    if no_frame_started is None:
                                        no_frame_started = now_gap
                                    no_frame_streak += 1
                                    if (
                                        no_frame_streak <= _SHORT_NO_FRAME_MAX_STREAK
                                        and (now_gap - no_frame_started) <= _SHORT_NO_FRAME_MAX_SEC
                                    ):
                                        release_held_inputs()
                                        no_frame_gap_hit = True
                                        clicks.reset_pair()
                                        ranged_gate.reset()
                                        diag.record_gate("allow_no_frame_gap")
                                        diag.record_short_frame_gap()
                                        diag.record_drop("capture_no_frame")
                                        return False
                                handle_no_frame_liveness(current)
                                _capture_ok(current, hwnd, latest)
                                no_frame_streak = 0
                                no_frame_started = None
                                latest = current["captureStart"]
                                screen, _ = demo._crop(current, pixels, rect)
                                _require(
                                    screen.shape == (576, 960, 3) and screen.dtype == "uint8",
                                    "최신 프레임 형식이 올바르지 않습니다.",
                                    code="invalid_frame_shape",
                                    category="guard",
                                )
                                allow_snap = liveness.observe(screen, current.get("frameId"), latest)
                                diag.record_liveness(allow_snap)
                                if not allow_snap.allow_play:
                                    raise_liveness_block(allow_snap)
                                demo._check_screen(bot, screen)
                                if panel_veto is not None:
                                    _require(
                                        not panel_veto(screen),
                                        "안전 패널 감지로 대기합니다.",
                                        code="panel_veto",
                                        category="guard",
                                    )
                                if skip_aim:
                                    aim_checked = False
                                else:
                                    _clear_aim(bot, screen, aim)
                                    if ranged.permit is not None:
                                        exec_ok, exec_reason = vision_ranged.verify_before_execution(
                                            screen, bot, aim, panel_veto=panel_veto
                                        )
                                        _require(
                                            exec_ok,
                                            "오른쪽 공격 직전 안전 검증에 실패했습니다.",
                                            code=exec_reason if exec_reason in _PER_ACTION_VETO_CODES else "right_exec_veto",
                                            category="guard",
                                            detail=exec_reason,
                                        )
                                    aim_checked = True
                                verified_roles = _verify_attacks(screen, eff_keys, slots)
                                if use_sustained:
                                    for rkey, expected_role in role_by_key.items():
                                        if (rkey == "mouse_right" and expected_role in ("primary", "channel")) or expected_role == "channel":
                                            _require(
                                                verified_roles.get(rkey) == expected_role,
                                                "지속 공격 스킬 슬롯이 변경되어 입력을 보류했습니다.",
                                                code="unverified_attack_slot",
                                                category="guard",
                                                detail=f"{rkey}:{verified_roles.get(rkey) or 'unknown'}",
                                            )
                                _require(
                                    _healthy(read, bot.OVERLAY_HEARTBEAT_FILE, overlay.pid, max_age=3.0),
                                    "오버레이 하트비트가 끊겨 복구합니다.",
                                    code="overlay_unhealthy",
                                    category="overlay",
                                )
                                for path, stamp, err_code in (
                                    (bot.STATUS_FILE, "updatedAt", "status_unhealthy"),
                                    (bot.STREAM_STATUS_FILE, "ts", "stream_status_unhealthy"),
                                ):
                                    _require(
                                        _healthy(read, path, os.getpid(), stamp),
                                        "세션 상태 하트비트를 확인할 수 없어 복구합니다.",
                                        code=err_code,
                                        category="worker",
                                    )
                                    _require(
                                        read(path).get("frameId") == shot["frameId"],
                                        "세션 프레임 동기화가 어긋나 복구합니다.",
                                        code="status_frame_mismatch",
                                        category="worker",
                                    )
                                guard()
                                verify_worker_and_read_seq(require_unchanged=True)
                                _capture_ok(current, hwnd, None)
                                _require(
                                    rect == demo._client(hwnd),
                                    "게임 창 크기가 변경되어 입력을 보류합니다.",
                                    code="client_rect_changed",
                                    category="focus",
                                )
                                _stale_limit = _action_stale_limit_sec(mouse_curve_dispatched=mouse_curve_dispatched)
                                _require(
                                    0 <= time.monotonic() - after < _stale_limit,
                                    "입력 직전 프레임이 지연되어 입력을 보류합니다.",
                                    code="action_stale",
                                    category="guard",
                                )
                                last_screen = (screen, latest)
                                return True
                            except _Stop as exc:
                                release_held_inputs()
                                if exc.code in _PER_ACTION_VETO_CODES:
                                    veto_hit = True
                                    reset_aux_evidence()
                                    diag.record_veto(exc.code, str(exc), exc.detail)
                                    return False
                                if exc.code in _STICKY_STOP_CODES:
                                    record_sticky(str(exc), exc.code, exc.category, exc.detail)
                                else:
                                    record_lost(str(exc), exc.code, exc.category, exc.detail)
                                raise
                            except demo._End as exc:
                                release_held_inputs()
                                code, category, detail_msg = _end_message_and_category(exc)
                                record_lost(detail_msg, code, category, getattr(exc, "detail", ""))
                                raise
                            except Exception as exc:
                                release_held_inputs()
                                record_lost(f"입력 검증 오류로 복구합니다 ({type(exc).__name__})", "guard_error", "guard")
                                raise

                        def worker(action, params):
                            nonlocal before, completed, veto_hit, cooldown_hit, worker_cooldown_until, mouse_curve_dispatched, _aux_click_ack
                            try:
                                needs_aim = (
                                    action not in ("walk_pulse", "vision_release")
                                    and not (
                                        action == "vision_hold"
                                        and isinstance(params, dict)
                                        and params.get("attack") == ""
                                    )
                                )
                                if not aim_checked and needs_aim:
                                    _require(
                                        last_screen is not None,
                                        "조준 확인을 위한 최신 프레임이 없어 입력을 보류합니다.",
                                        code="action_stale",
                                        category="guard",
                                    )
                                    _clear_aim(bot, last_screen[0], aim)
                                if action == "vision_hold":
                                    _verify_sustained_hold_role(params, eff_keys, bindings, slots, verified_roles)
                                    if decision is not None:
                                        _require(
                                            ppo_active and sorted(_vision_hold_labels(params, bindings)) == sorted(eff_keys),
                                            "선택한 홀드와 달라 입력을 보류했습니다.",
                                            code="unverified_attack_slot", category="guard",
                                        )
                                elif action == "vision_release":
                                    interrupt_ppo()
                                if action == "click" or (
                                    action == "vision_hold"
                                    and isinstance(params, dict)
                                    and bool(params.get("attack"))
                                ):
                                    _require(
                                        rect == demo._client(hwnd),
                                        "게임 창 크기가 변경되어 클릭을 취소합니다.",
                                        code="client_rect_changed",
                                        category="focus",
                                    )
                                    guard()
                                work_snap = liveness.preflight()
                                diag.record_liveness(work_snap)
                                if not work_snap.allow_play:
                                    raise_liveness_block(work_snap)
                                practice_hold = decision is not None and ppo_active and action == "vision_hold"
                                if practice_hold:
                                    if last_screen is None or not after < last_screen[1] <= time.monotonic():
                                        interrupt_ppo()
                                    else:
                                        pre_dispatch = getattr(decision, "pre_dispatch", None)
                                        if pre_dispatch is not None:
                                            try:
                                                pre_dispatch(*last_screen)
                                            except Exception:
                                                interrupt_ppo()
                                dispatch_start = time.monotonic()
                                if practice_hold:
                                    _stale_limit = _action_stale_limit_sec(mouse_curve_dispatched=mouse_curve_dispatched)
                                    _require(
                                        0 <= dispatch_start - after < _stale_limit,
                                        "입력 직전 프레임이 지연되어 입력을 보류합니다.",
                                        code="action_stale", category="guard",
                                    )
                                result = _dispatch(
                                    bot.call_worker,
                                    lost,
                                    action,
                                    params,
                                    allow_own_right=_actions_holding_right(actions),
                                )
                                if action == "mouse_curve" and isinstance(result, dict) and result.get("ok") is True:
                                    mouse_curve_dispatched = True
                                dispatch_end = time.monotonic()
                                if getattr(diag, "_walk_wire", None) is not None:
                                    diag._walk_wire.record(action, params, result, dispatch_end)
                                dispatch_ms = max(0.0, (dispatch_end - dispatch_start) * 1000.0)
                                if (decision is not None and ppo_active and action == "vision_hold"
                                        and result.get("ok") is True and not _is_cooldown_result(result)):
                                    decision.ack(dict(params), dict(result), dispatch_end)
                                if route_decision_active and route_runtime is not None and action == "vision_hold":
                                    route_runtime.confirm_action_ack(
                                        bool(result.get("ok") is True and not _is_cooldown_result(result))
                                    )
                                    diag.record_route(route_runtime.snapshot())
                                elif action == "vision_release" and route_runtime is not None:
                                    route_runtime.confirm_action_ack(False)
                            except _Stop as exc:
                                _aux_click_ack = None
                                _aux_reset_fn = globals().get("_reset_aux_evidence_instances")
                                if callable(_aux_reset_fn):
                                    _aux_reset_fn(_aux_ev_instances)
                                if route_runtime is not None:
                                    route_runtime.confirm_action_ack(False)
                                release_held_inputs()
                                if exc.code in _PER_ACTION_VETO_CODES:
                                    veto_hit = True
                                    clear_transient_lost()
                                    diag.record_veto(exc.code, str(exc), exc.detail)
                                    return {"ok": False, "vetoed": exc.code}
                                if exc.code in _STICKY_STOP_CODES:
                                    record_sticky(str(exc), exc.code, exc.category, exc.detail)
                                else:
                                    record_lost(str(exc), exc.code, exc.category, exc.detail)
                                raise
                            if _is_cooldown_result(result):
                                release_held_inputs()
                                cooldown_hit = True
                                worker_cooldown_until = max(worker_cooldown_until, time.monotonic() + 0.5)
                                diag.record_drop("cooldown")
                                return result
                            if isinstance(result, dict) and result.get("vetoed") not in (None, "", False):
                                _aux_click_ack = None
                                _aux_reset_fn = globals().get("_reset_aux_evidence_instances")
                                if callable(_aux_reset_fn):
                                    _aux_reset_fn(_aux_ev_instances)
                            if action == "click" and _aux_click_ack is not None:
                                _ack_policy, _ack_action, _ack_pred, _ack_x, _ack_y, _ack_record = _aux_click_ack[:6]
                                _ack_evidence = _aux_click_ack[6] if len(_aux_click_ack) > 6 else None
                                _aux_click_ack = None
                                _aux_stale_limit = _action_stale_limit_sec(mouse_curve_dispatched=mouse_curve_dispatched)
                                if (
                                    isinstance(params, dict)
                                    and params.get("button") == "left"
                                    and type(params.get("x")) is int
                                    and type(params.get("y")) is int
                                    and params.get("x") == _ack_x
                                    and params.get("y") == _ack_y
                                    and eff_prediction is _ack_pred
                                    and isinstance(eff_target_pixel, dict)
                                    and eff_target_pixel.get("x") == _ack_x
                                    and eff_target_pixel.get("y") == _ack_y
                                    and isinstance(result, dict)
                                    and result.get("ok") is True
                                    and not result.get("error")
                                    and not _is_cooldown_result(result)
                                    and result.get("skipped") in (None, "", False)
                                    and result.get("vetoed") in (None, "", False)
                                    and ("x" not in result or (type(result.get("x")) is int and result.get("x") == _ack_x))
                                    and ("y" not in result or (type(result.get("y")) is int and result.get("y") == _ack_y))
                                    and ("button" not in result or result.get("button") == "left")
                                    and 0 <= dispatch_start - after < _aux_stale_limit
                                ):
                                    try:
                                        _ack_now = time.monotonic()
                                        if hasattr(_ack_policy, "acknowledge") and _ack_policy.acknowledge(
                                            _ack_action, now_mono=_ack_now
                                        ):
                                            _ack_record(_ack_policy.snapshot())
                                            _ack_frame = (
                                                last_screen[0]
                                                if (isinstance(last_screen, tuple) and len(last_screen) >= 1 and last_screen[0] is not None)
                                                else frame
                                            )
                                            _aux_ack_fn = globals().get("_aux_evidence_acknowledge")
                                            if callable(_aux_ack_fn):
                                                _aux_ack_fn(
                                                    _ack_evidence,
                                                    _ack_action,
                                                    _ack_frame,
                                                    now_mono=_ack_now,
                                                )
                                    except Exception:
                                        pass
                            _mc = getattr(diag, "_move_rl_step_cand", None)
                            if isinstance(_mc, dict):
                                if action == "vision_hold":
                                    _mc_stale_limit = _action_stale_limit_sec(mouse_curve_dispatched=False)
                                    _mc_p_seq = params.get("seq") if isinstance(params, dict) else None
                                    if (
                                        pure_vision_ai
                                        and not combat_rl_engaged_now
                                        and not mouse_curve_dispatched
                                        and not _mc.get("nonmove_hit")
                                        and eff_prediction is _mc.get("pred")
                                        and list(eff_keys) == _mc.get("keys")
                                        and isinstance(params, dict)
                                        and params.get("attack") in ("", None)
                                        and params.get("direction") == _mc.get("dir")
                                        and sorted(_vision_hold_labels(params, bindings)) == sorted(_mc.get("keys") or ())
                                        and isinstance(result, dict)
                                        and result.get("ok") is True
                                        and not result.get("error")
                                        and not _is_cooldown_result(result)
                                        and result.get("skipped") in (None, "", False)
                                        and result.get("vetoed") in (None, "", False)
                                        and result.get("direction") == _mc.get("dir")
                                        and result.get("attack") in ("", None)
                                        and (
                                            _mc_p_seq is None
                                            or (type(result.get("seq")) is int and result.get("seq") == _mc_p_seq)
                                        )
                                        and 0 <= dispatch_start - after < _mc_stale_limit
                                    ):
                                        _mc["hold_acked"] = True
                                        _mc["ack_seq"] = _mc_p_seq
                                    else:
                                        _mc["hold_acked"] = False
                                        _mc["nonmove_hit"] = True
                                else:
                                    _mc["hold_acked"] = False
                                    _mc["nonmove_hit"] = True
                            diag.record_attack_response(getattr(session, "worker", None), action, params, result)
                            try:
                                if action == "click" and params["button"] == "left":
                                    labels = ["mouse_left"]
                                elif action == "vision_release":
                                    labels = []
                                elif action == "vision_hold":
                                    keep = (
                                        getattr(actions, "last_hold_was_keep", False) is True
                                        or result.get("keep") is True
                                        or result.get("changed") is False
                                        or result.get("unchanged") is True
                                    )
                                    previous_held = _actions_held_keys(actions)
                                    labels = [] if keep else [
                                        label for label in _vision_hold_labels(result, bindings)
                                        if label not in previous_held
                                    ]
                                else:
                                    labels = executed(action, params, bindings)
                            except Exception:
                                diag.record_input(action, duration_ms=dispatch_ms)
                                raise
                            diag.record_input(action, labels=labels, duration_ms=dispatch_ms)
                            if labels:
                                completed = time.monotonic()
                                if before is None:
                                    before = last_screen
                                else:
                                    followups.append(last_screen)
                                for lbl in labels:
                                    if lbl not in sent:
                                        sent.append(lbl)
                            return result

                        if use_sustained:
                            success = False
                            try:
                                success = sustained_step(
                                    eff_prediction,
                                    shot=shot,
                                    frame=frame,
                                    bindings=bindings,
                                    allow=allow,
                                    worker=worker,
                                    role_by_key=role_by_key,
                                    release_worker=release_worker,
                                )
                            finally:
                                if decision is not None:
                                    decision.end_step(success is True and ppo_active)
                                    if success is not True:
                                        interrupt_ppo()
                            if not success:
                                release_held_inputs()
                        else:
                            success = actions.step(
                                eff_prediction,
                                shot=shot,
                                frame=frame,
                                bindings=bindings,
                                allow=allow,
                                worker=worker,
                            )
                        guard()
                        if getattr(diag, "_walk_wire", None) is not None:
                            diag._walk_wire.finish(
                                actions, eff_prediction, _move_rl_candidate,
                                use_sustained and success is True and not drop
                                and not (veto_hit or cooldown_hit or no_frame_gap_hit),
                                validated=last_screen,
                            )
                        if veto_hit and ranged.permit is not None:
                            ranged_gate.reset()
                            clicks.reset_pair()
                        step_reason = ""
                        if not success and not cooldown_hit and not veto_hit and not no_frame_gap_hit:
                            step_reason = getattr(actions, "last_drop_reason", "")
                            diag.record_drop(step_reason if isinstance(step_reason, str) and step_reason else "cooldown")
                        setattr(diag, "_move_rl_step_cand", None)
                        if _move_rl_candidate is not None:
                            _move_rl_committed = bool(
                                use_sustained
                                and _move_rl_candidate.get("hold_acked")
                                and not _move_rl_candidate.get("nonmove_hit")
                                and success is True
                                and not veto_hit
                                and not cooldown_hit
                                and not no_frame_gap_hit
                                and not combat_rl_engaged_now
                                and (not sent or all(lbl in _MOVE_KEYS for lbl in sent))
                            )
                            if _move_rl_committed:
                                _mc_zone_key = str(zone_tracker.log_zone_name or zone_tracker.zone_name or "unknown")
                                setattr(
                                    vision_move_rl,
                                    "_session_move_ack",
                                    {
                                        "decision": _move_rl_candidate["dec"],
                                        "direction": _move_rl_candidate["dir"],
                                        "zone_key": _mc_zone_key,
                                        "transition_seq": perf_zone_transition_seq,
                                        "seq": _move_rl_candidate.get("ack_seq"),
                                    },
                                )
                                if getattr(diag, "_walk_wire", None) is None and perf_events is not None and hasattr(perf_events, "note_move_action_acked"):
                                    try:
                                        perf_events.note_move_action_acked(
                                            direction=_move_rl_candidate["dir"],
                                            zone_key=_mc_zone_key,
                                            zone_kind=zone_kind,
                                            novelty_discoveries=_move_rl_candidate["disc"],
                                            worker_action="vision_hold",
                                            attack="",
                                            acked=True,
                                            fresh=True,
                                            vetoed=False,
                                            dropped=False,
                                            redirected=False,
                                            combat_engaged=False,
                                            interrupted=False,
                                            reloaded=False,
                                        )
                                    except Exception:
                                        pass
                            else:
                                if hasattr(vision_move_rl, "clear_pending"):
                                    vision_move_rl.clear_pending()
                                setattr(vision_move_rl, "_session_move_ack", None)
                        if sent:
                            clicks.clear_left_rollback()
                            if clicks.observe_dispatched_action(sent):
                                diag.record_gate("left_action_unlocked")
                            if combat_step_candidate is not None:
                                _c_act, _c_xy, _c_hbar, _c_cnt, _c_hp, _c_xp = combat_step_candidate
                                _c_matched = (
                                    ("dodge" in sent)
                                    if _c_act == "dodge_evade"
                                    else ("mouse_right" in sent or (_c_act == "flask_and_attack" and combat_flask_acked))
                                )
                                if _c_matched:
                                    combat_pending_acked = True
                                    combat_pending_action = _c_act
                                    combat_pending_target_xy = _c_xy
                                    combat_pending_had_hbar = bool(_c_hbar > 0)
                                    combat_pending_enemy_cnt = int(_c_cnt)
                                    combat_pending_start_xp = _c_xp
                                    if perf_events is not None:
                                        try:
                                            perf_events.note_combat_action_acked(
                                                action=_c_act,
                                                zone_key=str(zone_tracker.log_zone_name or zone_tracker.zone_name or "unknown"),
                                                zone_kind=zone_kind,
                                                target_xy=_c_xy,
                                                had_target=bool(_c_cnt > 0 or _c_hbar > 0),
                                                had_healthbar=bool(_c_hbar > 0),
                                                enemy_count=max(int(_c_cnt), int(_c_hbar)),
                                                hp_ratio=float(_c_hp),
                                                xp_fill=_c_xp,
                                            )
                                        except Exception:
                                            pass
                            if _exit_rl_handled and "mouse_left" in sent:
                                perf_exit_click_acked = True
                                perf_exit_trusted_evidence = None
                                if perf_events is not None:
                                    try:
                                        perf_events.note_exit_attempt_acked(
                                            from_zone_key=str(zone_tracker.log_zone_name or zone_tracker.zone_name or "unknown"),
                                            from_zone_kind=zone_kind,
                                        )
                                    except Exception:
                                        pass
                            emitter.emit(f"{mode_label} · {_summarize_action_ko(sent)}", kind="action")
                        elif use_sustained and success and _actions_holding(actions):
                            clicks.rollback_undispatched_left()
                            held_list = sorted(_actions_held_keys(actions))
                            if held_list:
                                emitter.emit(f"{mode_label} · {_summarize_action_ko(held_list)}", kind="action")
                            else:
                                emit_idle_reason("idle")
                        else:
                            clicks.rollback_undispatched_left()
                            if veto_hit:
                                emit_idle_reason("veto")
                            elif cooldown_hit:
                                emit_idle_reason("cooldown")
                            elif no_frame_gap_hit:
                                emit_idle_reason("no_frame_gap")
                            else:
                                emit_idle_reason(step_reason if isinstance(step_reason, str) else "idle")
                        if success and sent and before is not None:
                            cursor = [(eff_target_pixel["x"] - left) / width, (eff_target_pixel["y"] - top) / height]
                            feedback.offer(*before, completed, sent, cursor)
                            for observation in followups:
                                feedback.offer(*observation)
                        if not no_frame_gap_hit:
                            after = latest
                    finally:
                        if route_decision_active and route_runtime is not None and locals().get("success") is not True:
                            route_runtime.confirm_action_ack(False)
                        vision_ranged.clear_permit(shot)
            except (_Stop, demo._End) as exc:
                release_held_inputs()
                ranged_gate.reset()
                clicks.reset_pair()
                reset_opportunity()
                reset_aux_evidence()
                if isinstance(exc, _Stop):
                    code, category, msg, detail = exc.code, exc.category, str(exc), exc.detail
                else:
                    code, category, msg = _end_message_and_category(exc)
                    detail = getattr(exc, "detail", "")
                if score_run is not None:
                    score_run.recover(zone_tracker.instance_key,time.monotonic(),code)
                if code=="hands_off" and detail in ("keyboard_modifier","keyboard_movement","keyboard_function","keyboard_other"):
                    diag.record_gate(detail)

                if code in _STICKY_STOP_CODES or code in _FATAL_CODES or sticky_stop[0] is not None:
                    if sticky_stop[0] is not None and code not in _STICKY_STOP_CODES:
                        s_msg, s_code, s_cat, s_det = sticky_stop[0]
                        raise _Stop(s_msg, code=s_code, category=s_cat, detail=s_det)
                    raise

                if code in ("focus_lost", "focus_failed", "focus_waiting_unrelated"):
                    liveness.on_focus_change(False)
                had_recovery = True
                consecutive_recoveries += 1
                needs_restart = code in _RESTART_SESSION_CODES
                needs_source_reset = _should_reset_capture_source(
                    code,
                    consecutive_recoveries,
                    needs_restart=needs_restart,
                )
                teardown_runtime(close_session=needs_restart, close_source=needs_source_reset, release=True)

                if sticky_stop[0] is not None:
                    s_msg, s_code, s_cat, s_det = sticky_stop[0]
                    raise _Stop(s_msg, code=s_code, category=s_cat, detail=s_det)

                waiting = code in _WAIT_CODES
                retries = diag.record_recovery(code, msg, category=category, detail=detail, waiting=waiting)
                delay = _backoff_delay(
                    consecutive_recoveries,
                    cap=4.0 if (needs_restart or code in ("capture_no_frame", "game_hung", "frozen_screen")) else 2.0,
                )
                if waiting:
                    emitter.emit(f"{mode_label} 대기 중 ({msg}, 재시도 {retries}회, Esc로 정지)", kind="system", force=True)
                else:
                    emitter.emit(
                        f"{mode_label} 복구 중 ({msg}, {delay:.1f}초 후 재시도 {retries}회, Esc로 정지)",
                        kind="system",
                        force=True,
                    )
                if score_run is not None and code in ("focus_lost","focus_failed","focus_waiting_unrelated","hands_off","mouse_held","score_frame_invalid"):
                    delay=.10
                wait_cancellable(delay)

        if cancel.is_set():
            code, cancel_reason, category, msg = _cancel_meta(cancel, stop_label, mode_label)
            if category:
                diag.fail(code, msg, category=category, cancel_reason=cancel_reason)
            else:
                diag.finish(code, msg, cancel_reason=cancel_reason)
        else:
            diag.finish("stopped", stop_label)
    except _Stop as exc:
        if exc.category:
            diag.fail(
                exc.code,
                str(exc),
                category=exc.category,
                detail=exc.detail,
                cancel_reason=exc.cancel_reason,
            )
        else:
            diag.finish(exc.code, str(exc), detail=exc.detail, cancel_reason=exc.cancel_reason)
        raise
    except demo._End as exc:
        code, category, detail_msg = _end_message_and_category(exc)
        prefix = "연습 AI 중지  " if practice else "가이드 AI 중지  "
        diag.fail(code, prefix + detail_msg, category=category, detail=getattr(exc, "detail", ""))
        raise
    except Exception as exc:
        import traceback

        prefix = "연습 AI 중지  " if practice else "가이드 AI 중지  "
        tb_text = traceback.format_exc()
        detail_text = _record_session_exception(locals().get("root_path"), exc, tb_text)
        diag.fail("exception", f"{prefix}{type(exc).__name__}", category="guard", detail=detail_text)
        raise
