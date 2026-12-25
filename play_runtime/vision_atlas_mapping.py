"""Safe Atlas Map Device full-loop automation (node -> map -> hunt -> return -> cleanup -> repeat)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import json
import os
from pathlib import Path
import sys
from threading import Lock
import time
from typing import Any, Dict, Optional, Tuple

DEFAULT_EQUIPPED_DANGER_ZONE: Tuple[float, float, float, float] = (0.678, 0.125, 0.992, 0.545)


def load_atlas_ui_anchors(anchors_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load calibrated normalized UI anchors from data/atlas_trade_ui_anchors.json safely."""
    candidates: list[Path] = []
    if anchors_path is not None:
        candidates.append(Path(anchors_path))
    if hasattr(sys, "_MEIPASS"):
        candidates.append(Path(sys._MEIPASS) / "data" / "atlas_trade_ui_anchors.json")
    candidates.append(Path(__file__).resolve().parent.parent / "data" / "atlas_trade_ui_anchors.json")
    for p in candidates:
        try:
            if p.is_file() and p.stat().st_size <= 262144:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            continue
    return {
        "atlas_ui": {
            "inventory_panel": {
                "equipped_danger_zone_norm": list(DEFAULT_EQUIPPED_DANGER_ZONE),
            }
        }
    }


def is_point_in_equipped_danger_zone(
    norm_x: float,
    norm_y: float,
    anchors: Optional[Dict[str, Any]] = None,
) -> bool:
    """Hard check: return True if normalized (x, y) falls inside equipped gear danger zone."""
    bounds = DEFAULT_EQUIPPED_DANGER_ZONE
    if isinstance(anchors, dict):
        raw = (
            anchors.get("atlas_ui", {})
            .get("inventory_panel", {})
            .get("equipped_danger_zone_norm")
        )
        if isinstance(raw, (list, tuple)) and len(raw) == 4:
            bounds = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    x0, y0, x1, y1 = bounds
    return x0 <= float(norm_x) <= x1 and y0 <= float(norm_y) <= y1


def validate_click_point_safety(
    norm_x: float,
    norm_y: float,
    anchors: Optional[Dict[str, Any]] = None,
    *,
    destroy_confirm_open: bool = False,
) -> Tuple[bool, str]:
    """Final pre-dispatch click safety gate: blocks equipped zone, out-of-bounds, and destroy dialog."""
    if destroy_confirm_open:
        return False, "destroy_confirm_open"
    if not (0.02 <= float(norm_x) <= 0.98 and 0.02 <= float(norm_y) <= 0.98):
        return False, "click_out_of_bounds"
    if is_point_in_equipped_danger_zone(norm_x, norm_y, anchors):
        return False, "equipped_danger_zone_blocked"
    return True, "ok"


def build_atlas_observation_from_frame(
    frame: Any,
    *,
    zone_kind: str,
    goal_text: str = "",
    anchors: Optional[Dict[str, Any]] = None,
    foreground_ok: bool = True,
    esc_pressed: bool = False,
    now: Optional[float] = None,
) -> "AtlasObservation":
    """Conservatively derive AtlasObservation from a BGR/BGRA frame using calibrated UI anchors."""
    anc = anchors if isinstance(anchors, dict) else load_atlas_ui_anchors()
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) != 3:
        return AtlasObservation(
            zone_kind=zone_kind,
            goal_text=goal_text,
            foreground_ok=foreground_ok,
            esc_pressed=esc_pressed,
            now=now,
        )
    bgr = frame[:, :, :3] if frame.shape[2] == 4 else frame
    if bgr.shape[2] != 3:
        return AtlasObservation(
            zone_kind=zone_kind,
            goal_text=goal_text,
            foreground_ok=foreground_ok,
            esc_pressed=esc_pressed,
            now=now,
        )
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    if h < 120 or w < 200 or float(bgr.mean()) < 2.0:
        return AtlasObservation(
            zone_kind=zone_kind,
            goal_text=goal_text,
            foreground_ok=foreground_ok,
            esc_pressed=esc_pressed,
            now=now,
        )

    atlas_ui_cfg = anc.get("atlas_ui", {}) if isinstance(anc, dict) else {}
    nodes_cfg = atlas_ui_cfg.get("reachable_blue_nodes_norm") or []
    detected_nodes: list[AtlasNodeCandidate] = []
    for idx, pt in enumerate(nodes_cfg):
        if not (isinstance(pt, (list, tuple)) and len(pt) == 2):
            continue
        nx, ny = float(pt[0]), float(pt[1])
        px, py = int(round(nx * w)), int(round(ny * h))
        patch = bgr[max(0, py - 6) : min(h, py + 7), max(0, px - 6) : min(w, px + 7)]
        if patch.size == 0:
            continue
        # Cyan/blue glowing node base: high B & G relative to R
        b_mean = float(patch[:, :, 0].mean())
        g_mean = float(patch[:, :, 1].mean())
        r_mean = float(patch[:, :, 2].mean())
        if b_mean >= 130.0 and g_mean >= 110.0 and (b_mean - r_mean) >= 35.0:
            detected_nodes.append(
                AtlasNodeCandidate(node_id=f"anchor_node_{idx}", x=nx, y=ny, reachable=True, completed=False)
            )

    atlas_ui_open = len(detected_nodes) > 0
    activate_pt: Optional[Tuple[float, float]] = None
    act_bounds = atlas_ui_cfg.get("activate_button_bounds_norm")
    act_center = atlas_ui_cfg.get("activate_button_norm")
    if (
        isinstance(act_bounds, (list, tuple))
        and len(act_bounds) == 4
        and isinstance(act_center, (list, tuple))
        and len(act_center) == 2
    ):
        ax0, ay0, ax1, ay1 = [float(v) for v in act_bounds]
        apatch = bgr[
            max(0, int(round(ay0 * h))) : min(h, int(round(ay1 * h))),
            max(0, int(round(ax0 * w))) : min(w, int(round(ax1 * w))),
        ]
        if apatch.size > 0:
            # Bright gold/amber activate button check
            r_m = float(apatch[:, :, 2].mean())
            g_m = float(apatch[:, :, 1].mean())
            b_m = float(apatch[:, :, 0].mean())
            if r_m >= 120.0 and g_m >= 90.0 and r_m > b_m + 20.0:
                activate_pt = (float(act_center[0]), float(act_center[1]))
                atlas_ui_open = True

    map_dev_pt: Optional[Tuple[float, float]] = None
    if zone_kind in ("hideout", "town") and not atlas_ui_open:
        md = (anc.get("hideout", {}) if isinstance(anc, dict) else {}).get("map_device", {})
        raw_md = md.get("world_norm_from_north_hall")
        if isinstance(raw_md, (list, tuple)) and len(raw_md) == 2:
            map_dev_pt = (float(raw_md[0]), float(raw_md[1]))

    return AtlasObservation(
        zone_kind=zone_kind,
        goal_text=goal_text,
        foreground_ok=foreground_ok,
        esc_pressed=esc_pressed,
        map_device_point=map_dev_pt,
        atlas_ui_open=atlas_ui_open,
        atlas_nodes=tuple(detected_nodes),
        activate_button_point=activate_pt,
        entered_field_zone=(zone_kind in ("field", "combat")),
        now=now,
    )

ATLAS_GOAL_KEYWORDS: Tuple[str, ...] = ("아틀라스", "지도장치", "매핑", "맵")
PROTECTED_GEAR_NAMES: Tuple[str, ...] = (
    "과부우박",
    "유황 창",
    "여우 그림자",
    "밤의 방랑자",
    "검은 심장",
)
WAYSTONE_KEYWORDS: Tuple[str, ...] = ("waystone", "웨이스트스톤", "지도")
FLASK_CHARM_KEYWORDS: Tuple[str, ...] = ("flask", "플라스크", "charm", "부적", "호신부")
UNIQUE_KEYWORDS: Tuple[str, ...] = ("unique", "고유", "유니크")
CURRENCY_KEYWORDS: Tuple[str, ...] = (
    "currency", "화폐", "커런시", "엑잘", "exalted", "디바인", "divine", "카오스", "chaos", "오브", "orb",
)
GEM_KEYWORDS: Tuple[str, ...] = ("gem", "젬", "스킬 젬", "보조 젬")

REWARD_MAP_DEVICE_OPENED = 0.15
REWARD_ATLAS_NODE_SELECTED = 0.15
REWARD_WAYSTONE_INSERTED = 0.25
REWARD_MAP_ACTIVATED = 0.30
REWARD_PORTAL_ENTERED_FIELD = 1.00
REWARD_RETURNED_TO_HIDEOUT = 0.20
REWARD_ITEMS_CLEANED_UP = 0.30
REWARD_NEW_BEST_TIER_BONUS = 0.50
PENALTY_RETRY_LOOP = -0.05
PENALTY_UNSAFE_SLOT_BLOCKED = -1.00
PENALTY_MAP_DEATH = -1.50
MAX_WAYSTONE_TIER = 16


def is_atlas_mapping_goal(goal_text: Optional[str]) -> bool:
    raw = str(goal_text or "").strip().lower()
    if not raw:
        return False
    return any(kw in raw for kw in ATLAS_GOAL_KEYWORDS)


class AtlasState(StrEnum):
    IDLE = "idle"
    FIND_MAP_DEVICE = "find_map_device"
    AWAITING_ATLAS_UI = "awaiting_atlas_ui"
    SELECT_ATLAS_NODE = "select_atlas_node"
    SELECT_WAYSTONE = "select_waystone"
    ACTIVATE_MAP = "activate_map"
    AWAITING_PORTAL = "awaiting_portal"
    ENTERING_MAP = "entering_map"
    HUNTING_IN_MAP = "hunting_in_map"
    RETURN_TO_HIDEOUT = "return_to_hideout"
    CLEANUP_ITEMS = "cleanup_items"
    STOPPED = "stopped"


class CleanupAction(StrEnum):
    PROTECT = "PROTECT"
    STASH = "STASH"
    SELL = "SELL"


@dataclass(frozen=True)
class AtlasNodeCandidate:
    node_id: str
    x: float
    y: float
    reachable: bool = True
    completed: bool = False


@dataclass(frozen=True)
class WaystoneCandidate:
    source: str  # "inventory" | "stash" | "equipped" | "unknown"
    x: float
    y: float
    item_text: str = ""
    item_type: str = ""
    in_equipped_region: bool = False
    tier: int = 0
    monster_level: int = 0


@dataclass(frozen=True)
class CleanupItem:
    item_text: str
    item_type: str = ""
    rarity: str = ""  # "normal" | "magic" | "rare" | "unique" | "currency" | "gem"
    equipped: bool = False
    in_equipped_region: bool = False
    is_upgrade_candidate: bool = False
    attempted_sell: bool = False
    x: float = 0.0
    y: float = 0.0


@dataclass(frozen=True)
class AtlasObservation:
    zone_kind: str  # "hideout" | "town" | "field" | "combat"
    goal_text: str = ""
    foreground_ok: bool = True
    esc_pressed: bool = False
    destroy_confirm_open: bool = False
    map_device_point: Optional[Tuple[float, float]] = None
    atlas_ui_open: bool = False
    atlas_nodes: Tuple[AtlasNodeCandidate, ...] = ()
    atlas_node_selected: bool = False
    waystone_inserted: bool = False
    activate_button_point: Optional[Tuple[float, float]] = None
    map_activated: bool = False
    portal_point: Optional[Tuple[float, float]] = None
    entered_field_zone: bool = False
    map_completed: bool = False
    inventory_full: bool = False
    return_portal_point: Optional[Tuple[float, float]] = None
    cleanup_items: Tuple[CleanupItem, ...] = ()
    cleanup_done: bool = False
    candidates: Tuple[WaystoneCandidate, ...] = ()
    tier: int = 0
    monster_level: int = 0
    deaths: int = 0
    now: Optional[float] = None


@dataclass(frozen=True)
class AtlasRewardEvent:
    event: str
    reward: float
    confirmed: bool
    reason: str = ""


@dataclass(frozen=True)
class AtlasDecision:
    state: AtlasState
    action: Optional[str] = None
    point: Optional[Tuple[float, float]] = None
    blocked_reason: Optional[str] = None
    reward_event: Optional[AtlasRewardEvent] = None
    cleanup_plan: Optional[Dict[str, int]] = None
    tier_bonus: float = 0.0


def check_waystone_candidate_safety(
    cand: WaystoneCandidate,
    *,
    destroy_confirm_open: bool = False,
) -> Tuple[bool, str]:
    """Hard safety guard: NEVER touch equipped gear, protected gear, destroy dialogs, or non-waystones."""
    if destroy_confirm_open:
        return False, "destroy_confirm_open"
    if cand.source == "equipped" or cand.in_equipped_region:
        return False, "equipped_slot_forbidden"
    if cand.source not in ("inventory", "stash"):
        return False, "unsupported_source"
    blob = f"{cand.item_text} {cand.item_type}".lower()
    for name in PROTECTED_GEAR_NAMES:
        if name.lower() in blob:
            return False, f"protected_gear:{name}"
    if not any(kw in blob for kw in WAYSTONE_KEYWORDS):
        return False, "not_waystone"
    return True, "ok"


def select_preferred_waystone(
    candidates: Tuple[WaystoneCandidate, ...] | list[WaystoneCandidate],
    *,
    safe_max_tier: int = MAX_WAYSTONE_TIER,
    destroy_confirm_open: bool = False,
) -> Optional[WaystoneCandidate]:
    """Select the highest-tier safe waystone within safe_max_tier (preferring inventory on ties)."""
    cap = max(1, min(MAX_WAYSTONE_TIER, int(safe_max_tier)))
    eligible: list[WaystoneCandidate] = []
    for cand in candidates:
        safe, _ = check_waystone_candidate_safety(cand, destroy_confirm_open=destroy_confirm_open)
        if not safe:
            continue
        if cand.tier > 0 and cand.tier > cap:
            continue
        eligible.append(cand)
    if not eligible:
        return None
    eligible.sort(
        key=lambda c: (int(c.tier), int(c.monster_level), 1 if c.source == "inventory" else 0),
        reverse=True,
    )
    return eligible[0]


def tier_progression_bonus(
    tier: int,
    deaths: int,
    best_cleared_tier: int,
) -> Tuple[float, bool]:
    """Compute deathless clear tier scaling bonus and +0.50 new-best-tier bonus."""
    if int(tier) <= 0 or int(deaths) > 0:
        return 0.0, False
    t = int(tier)
    base = round(min(2.0, max(0, t - 1) * 0.10), 6)
    is_new_best = t > int(best_cleared_tier)
    total = round(base + (REWARD_NEW_BEST_TIER_BONUS if is_new_best else 0.0), 6)
    return total, is_new_best


def classify_cleanup_item(item: CleanupItem) -> CleanupAction:
    """Classify inventory item into PROTECT / STASH / SELL (never drop or destroy)."""
    blob = f"{item.item_text} {item.item_type} {item.rarity}".lower()
    if item.equipped or item.in_equipped_region:
        return CleanupAction.PROTECT
    if any(name.lower() in blob for name in PROTECTED_GEAR_NAMES):
        return CleanupAction.PROTECT
    if any(kw in blob for kw in WAYSTONE_KEYWORDS):
        return CleanupAction.PROTECT
    if any(kw in blob for kw in FLASK_CHARM_KEYWORDS):
        return CleanupAction.PROTECT
    if item.is_upgrade_candidate:
        return CleanupAction.STASH
    if any(kw in blob for kw in UNIQUE_KEYWORDS):
        return CleanupAction.STASH
    if any(kw in blob for kw in CURRENCY_KEYWORDS):
        return CleanupAction.STASH
    if any(kw in blob for kw in GEM_KEYWORDS):
        return CleanupAction.STASH
    return CleanupAction.SELL


class AtlasMappingRewardScorer:
    """Objective per-cycle milestone scorer (no double-crediting within a cycle)."""

    def __init__(self) -> None:
        self._credited: set[str] = set()
        self.cycle_score: float = 0.0
        self.total_score: float = 0.0

    def start_cycle(self) -> None:
        self._credited.clear()
        self.cycle_score = 0.0

    def credit_milestone(self, name: str, reward: float) -> Optional[AtlasRewardEvent]:
        if name in self._credited:
            return None
        self._credited.add(name)
        self.cycle_score = round(self.cycle_score + reward, 6)
        self.total_score = round(self.total_score + reward, 6)
        return AtlasRewardEvent(event=name, reward=reward, confirmed=True, reason="milestone")

    def penalize(self, name: str, penalty: float, reason: str = "") -> AtlasRewardEvent:
        self.cycle_score = round(self.cycle_score + penalty, 6)
        self.total_score = round(self.total_score + penalty, 6)
        return AtlasRewardEvent(event=name, reward=penalty, confirmed=True, reason=reason or name)


class AtlasMappingController:
    """Full-loop Atlas controller: node -> waystone -> map -> hunt -> return -> cleanup -> repeat."""

    def __init__(
        self,
        root: Optional[Path | str] = None,
        *,
        stage_timeout_sec: float = 15.0,
        max_retries: int = 3,
    ) -> None:
        if root is None:
            root = Path(os.environ.get("LOCALAPPDATA", "")) / "Poe2Guide" / "training"
        self.root = Path(root)
        self.stage_timeout_sec = float(stage_timeout_sec)
        self.max_retries = max(1, int(max_retries))
        self.scorer = AtlasMappingRewardScorer()
        self._lock = Lock()
        self._state = AtlasState.IDLE
        self._stage_started_at: float = 0.0
        self._stage_retries: int = 0
        self._cycle_id: int = 0
        self._completed_cycles: int = 0
        self._safety_blocks: int = 0
        self._stashed_count: int = 0
        self._sold_count: int = 0
        self._last_event: Optional[str] = None
        self._last_reason: Optional[str] = None
        self._current_tier: int = 0
        self._current_monster_level: int = 0
        self._best_cleared_tier: int = 0
        self._safe_max_tier: int = MAX_WAYSTONE_TIER
        self._cycle_deaths: int = 0
        self._death_penalized_in_cycle: bool = False
        self._tier_bonus_awarded_in_cycle: bool = False

    def _begin_cycle_state(self) -> None:
        self._cycle_id += 1
        self.scorer.start_cycle()
        self._stashed_count = 0
        self._sold_count = 0
        self._current_tier = 0
        self._current_monster_level = 0
        self._cycle_deaths = 0
        self._death_penalized_in_cycle = False
        self._tier_bonus_awarded_in_cycle = False

    def notify_gear_upgraded(self, *, max_tier: int = MAX_WAYSTONE_TIER) -> int:
        """Unlock higher-tier waystone challenges after verified gear upgrade."""
        with self._lock:
            target = max(1, min(MAX_WAYSTONE_TIER, int(max_tier)))
            self._safe_max_tier = max(self._safe_max_tier, target)
            return self._safe_max_tier

    @property
    def state(self) -> AtlasState:
        with self._lock:
            return self._state

    def _set_state(self, new_state: AtlasState, now: float, reason: Optional[str] = None) -> None:
        self._state = new_state
        self._stage_started_at = now
        self._stage_retries = 0
        if reason is not None:
            self._last_reason = reason

    def _log_cycle(self, outcome: str) -> None:
        try:
            log_path = self.root / "atlas_mapping_experiment" / "session.jsonl"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "cycle_id": self._cycle_id,
                "outcome": outcome,
                "state": str(self._state),
                "cycle_score": self.scorer.cycle_score,
                "total_score": self.scorer.total_score,
                "stashed_count": self._stashed_count,
                "sold_count": self._sold_count,
                "completed_cycles": self._completed_cycles,
                "safety_blocks": self._safety_blocks,
                "current_tier": self._current_tier,
                "monster_level": self._current_monster_level,
                "best_cleared_tier": self._best_cleared_tier,
                "safe_max_tier": self._safe_max_tier,
                "deaths": self._cycle_deaths,
                "last_reason": self._last_reason,
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception:
            pass

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": str(self._state),
                "cycle_id": self._cycle_id,
                "cycle_score": self.scorer.cycle_score,
                "total_score": self.scorer.total_score,
                "stashed_count": self._stashed_count,
                "sold_count": self._sold_count,
                "completed_cycles": self._completed_cycles,
                "safety_blocks": self._safety_blocks,
                "current_tier": self._current_tier,
                "monster_level": self._current_monster_level,
                "best_cleared_tier": self._best_cleared_tier,
                "safe_max_tier": self._safe_max_tier,
                "deaths": self._cycle_deaths,
                "last_event": self._last_event,
                "last_reason": self._last_reason,
            }

    def _trigger_safety_stop(self, now: float, reason: str) -> AtlasDecision:
        ev = self.scorer.penalize("unsafe_slot_blocked", PENALTY_UNSAFE_SLOT_BLOCKED, reason)
        self._safety_blocks += 1
        self._last_event = ev.event
        self._set_state(AtlasState.STOPPED, now, reason)
        self._log_cycle("unsafe_stopped")
        return AtlasDecision(state=self._state, blocked_reason=reason, reward_event=ev)

    def step(self, obs: AtlasObservation) -> AtlasDecision:
        now = float(obs.now) if obs.now is not None else time.monotonic()
        with self._lock:
            # 1) Hard foreground / Esc / destroy-confirm safety guard
            if obs.esc_pressed:
                self._set_state(AtlasState.STOPPED, now, "esc_pressed")
                return AtlasDecision(state=self._state, blocked_reason="esc_pressed")
            if not obs.foreground_ok:
                self._set_state(AtlasState.STOPPED, now, "foreground_lost")
                return AtlasDecision(state=self._state, blocked_reason="foreground_lost")
            if obs.destroy_confirm_open:
                return self._trigger_safety_stop(now, "destroy_confirm_open")

            if self._state == AtlasState.STOPPED:
                return AtlasDecision(state=self._state, blocked_reason=self._last_reason or "stopped")

            # 2) IDLE -> start cycle in hideout/town with an Atlas mapping goal
            if self._state == AtlasState.IDLE:
                if obs.zone_kind in ("hideout", "town") and is_atlas_mapping_goal(obs.goal_text):
                    self._begin_cycle_state()
                    self._set_state(AtlasState.FIND_MAP_DEVICE, now, "cycle_started")
                else:
                    return AtlasDecision(state=self._state, blocked_reason="not_atlas_hub_goal")

            # 3) Stage timeout check (not applied while actively hunting in map)
            if (
                self._state != AtlasState.HUNTING_IN_MAP
                and self._stage_started_at > 0.0
                and (now - self._stage_started_at) > self.stage_timeout_sec
            ):
                ev = self.scorer.penalize("retry_loop", PENALTY_RETRY_LOOP, "stage_timeout")
                self._last_event = ev.event
                self._set_state(AtlasState.STOPPED, now, "stage_timeout")
                self._log_cycle("timeout")
                return AtlasDecision(state=self._state, blocked_reason="stage_timeout", reward_event=ev)

            # 4) State transitions
            if self._state == AtlasState.FIND_MAP_DEVICE:
                if obs.atlas_ui_open:
                    ev = self.scorer.credit_milestone("map_device_opened", REWARD_MAP_DEVICE_OPENED)
                    if ev:
                        self._last_event = ev.event
                    self._set_state(AtlasState.SELECT_ATLAS_NODE, now, "atlas_ui_already_open")
                    return AtlasDecision(state=self._state, reward_event=ev)
                if obs.map_device_point is not None:
                    self._set_state(AtlasState.AWAITING_ATLAS_UI, now, "clicked_map_device")
                    return AtlasDecision(state=self._state, action="click_map_device", point=obs.map_device_point)
                return self._record_retry(now, "map_device_not_found")

            if self._state == AtlasState.AWAITING_ATLAS_UI:
                if obs.atlas_ui_open:
                    ev = self.scorer.credit_milestone("map_device_opened", REWARD_MAP_DEVICE_OPENED)
                    if ev:
                        self._last_event = ev.event
                    self._set_state(AtlasState.SELECT_ATLAS_NODE, now, "atlas_ui_opened")
                    return AtlasDecision(state=self._state, reward_event=ev)
                return self._record_retry(now, "awaiting_atlas_ui")

            if self._state == AtlasState.SELECT_ATLAS_NODE:
                if obs.atlas_node_selected:
                    ev = self.scorer.credit_milestone("atlas_node_selected", REWARD_ATLAS_NODE_SELECTED)
                    if ev:
                        self._last_event = ev.event
                    self._set_state(AtlasState.SELECT_WAYSTONE, now, "atlas_node_selected")
                    return AtlasDecision(state=self._state, reward_event=ev)
                reachable = [n for n in obs.atlas_nodes if n.reachable and not n.completed]
                if reachable:
                    node = reachable[0]
                    return AtlasDecision(state=self._state, action="select_atlas_node", point=(node.x, node.y))
                return self._record_retry(now, "no_reachable_atlas_node")

            if self._state == AtlasState.SELECT_WAYSTONE:
                if obs.waystone_inserted:
                    if obs.tier > 0:
                        self._current_tier = int(obs.tier)
                    if obs.monster_level > 0:
                        self._current_monster_level = int(obs.monster_level)
                    ev = self.scorer.credit_milestone("waystone_verified_inserted", REWARD_WAYSTONE_INSERTED)
                    if ev:
                        self._last_event = ev.event
                    self._set_state(AtlasState.ACTIVATE_MAP, now, "waystone_inserted")
                    return AtlasDecision(state=self._state, reward_event=ev)
                if not obs.candidates:
                    return self._record_retry(now, "no_waystone_candidates")
                preferred = select_preferred_waystone(
                    obs.candidates,
                    safe_max_tier=self._safe_max_tier,
                    destroy_confirm_open=obs.destroy_confirm_open,
                )
                if preferred is not None:
                    if preferred.tier > 0:
                        self._current_tier = int(preferred.tier)
                    if preferred.monster_level > 0:
                        self._current_monster_level = int(preferred.monster_level)
                    return AtlasDecision(state=self._state, action="insert_waystone", point=(preferred.x, preferred.y))
                safe_any = [
                    check_waystone_candidate_safety(c, destroy_confirm_open=obs.destroy_confirm_open)
                    for c in obs.candidates
                ]
                first_unsafe = next((reason for ok, reason in safe_any if not ok), None)
                if any(ok for ok, _ in safe_any):
                    return self._record_retry(now, "waystones_exceed_safe_max_tier")
                return self._trigger_safety_stop(now, first_unsafe or "unsafe_slot_blocked")

            if self._state == AtlasState.ACTIVATE_MAP:
                if obs.map_activated:
                    ev = self.scorer.credit_milestone("map_activated", REWARD_MAP_ACTIVATED)
                    if ev:
                        self._last_event = ev.event
                    self._set_state(AtlasState.AWAITING_PORTAL, now, "map_activated")
                    return AtlasDecision(state=self._state, reward_event=ev)
                if obs.activate_button_point is not None:
                    return AtlasDecision(state=self._state, action="click_activate", point=obs.activate_button_point)
                return self._record_retry(now, "activate_button_not_found")

            if self._state == AtlasState.AWAITING_PORTAL:
                if obs.portal_point is not None:
                    self._set_state(AtlasState.ENTERING_MAP, now, "clicked_portal")
                    return AtlasDecision(state=self._state, action="click_portal", point=obs.portal_point)
                return self._record_retry(now, "portal_not_found")

            if self._state == AtlasState.ENTERING_MAP:
                if obs.entered_field_zone or obs.zone_kind in ("field", "combat"):
                    ev = self.scorer.credit_milestone("portal_entered_field", REWARD_PORTAL_ENTERED_FIELD)
                    if ev:
                        self._last_event = ev.event
                    self._set_state(AtlasState.HUNTING_IN_MAP, now, "entered_field_zone")
                    return AtlasDecision(state=self._state, reward_event=ev)
                return self._record_retry(now, "awaiting_zone_transition")

            death_ev: Optional[AtlasRewardEvent] = None
            if (
                self._state in (AtlasState.ENTERING_MAP, AtlasState.HUNTING_IN_MAP, AtlasState.RETURN_TO_HIDEOUT)
                and int(obs.deaths) > self._cycle_deaths
            ):
                self._cycle_deaths = int(obs.deaths)
                if not self._death_penalized_in_cycle:
                    self._death_penalized_in_cycle = True
                    death_ev = self.scorer.penalize("map_death_penalty", PENALTY_MAP_DEATH, "map_death")
                    self._last_event = death_ev.event
                    if self._current_tier > 1:
                        self._safe_max_tier = max(1, min(self._safe_max_tier, self._current_tier - 1))
                    else:
                        self._safe_max_tier = max(1, self._safe_max_tier - 1)

            if self._state == AtlasState.HUNTING_IN_MAP:
                if obs.map_completed or obs.inventory_full:
                    reason = "map_completed" if obs.map_completed else "inventory_full"
                    self._set_state(AtlasState.RETURN_TO_HIDEOUT, now, reason)
                    return AtlasDecision(
                        state=self._state,
                        action="open_return_portal",
                        point=obs.return_portal_point,
                        reward_event=death_ev,
                    )
                return AtlasDecision(state=self._state, action="delegate_field_hunt", reward_event=death_ev)

            if self._state == AtlasState.RETURN_TO_HIDEOUT:
                if obs.zone_kind in ("hideout", "town"):
                    ev = self.scorer.credit_milestone("returned_to_hideout", REWARD_RETURNED_TO_HIDEOUT)
                    if ev:
                        self._last_event = ev.event
                    tier_bonus = 0.0
                    if self._current_tier > 0 and self._cycle_deaths == 0 and not self._tier_bonus_awarded_in_cycle:
                        bonus, is_new_best = tier_progression_bonus(
                            self._current_tier,
                            self._cycle_deaths,
                            self._best_cleared_tier,
                        )
                        self._tier_bonus_awarded_in_cycle = True
                        if bonus > 0.0:
                            t_ev = self.scorer.credit_milestone("tier_progression_bonus", bonus)
                            if t_ev:
                                self._last_event = t_ev.event
                                tier_bonus = bonus
                        if is_new_best:
                            self._best_cleared_tier = self._current_tier
                    self._set_state(AtlasState.CLEANUP_ITEMS, now, "returned_to_hideout")
                    return AtlasDecision(state=self._state, reward_event=ev, tier_bonus=tier_bonus)
                if obs.return_portal_point is not None:
                    return AtlasDecision(state=self._state, action="click_return_portal", point=obs.return_portal_point)
                return self._record_retry(now, "awaiting_hideout_return")

            if self._state == AtlasState.CLEANUP_ITEMS:
                stashed = 0
                sold = 0
                protected = 0
                for item in obs.cleanup_items:
                    cls = classify_cleanup_item(item)
                    if cls == CleanupAction.PROTECT:
                        protected += 1
                        if item.attempted_sell:
                            return self._trigger_safety_stop(now, f"protected_item_sell_blocked:{item.item_text}")
                    elif cls == CleanupAction.STASH:
                        stashed += 1
                    else:
                        sold += 1

                if stashed or sold:
                    self._stashed_count += stashed
                    self._sold_count += sold

                if obs.cleanup_done:
                    ev = self.scorer.credit_milestone("items_cleaned_up", REWARD_ITEMS_CLEANED_UP)
                    if ev:
                        self._last_event = ev.event
                    self._completed_cycles += 1
                    self._log_cycle("completed")
                    # Automatically start next cycle in hideout/town
                    self._begin_cycle_state()
                    self._set_state(AtlasState.FIND_MAP_DEVICE, now, "next_cycle_ready")
                    return AtlasDecision(
                        state=self._state,
                        action="start_next_cycle",
                        reward_event=ev,
                        cleanup_plan={"stash": stashed, "sell": sold, "protect": protected},
                    )
                return AtlasDecision(
                    state=self._state,
                    action="execute_cleanup",
                    cleanup_plan={"stash": stashed, "sell": sold, "protect": protected},
                )

            return AtlasDecision(state=self._state)

    def _record_retry(self, now: float, reason: str) -> AtlasDecision:
        self._stage_retries += 1
        self._last_reason = reason
        if self._stage_retries >= self.max_retries:
            ev = self.scorer.penalize("retry_loop", PENALTY_RETRY_LOOP, reason)
            self._last_event = ev.event
            self._set_state(AtlasState.STOPPED, now, f"max_retries:{reason}")
            self._log_cycle("retry_stopped")
            return AtlasDecision(state=self._state, blocked_reason=f"max_retries:{reason}", reward_event=ev)
        return AtlasDecision(state=self._state, blocked_reason=reason)
