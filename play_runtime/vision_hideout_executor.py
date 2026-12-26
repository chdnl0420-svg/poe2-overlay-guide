"""Safe hideout-only click & key executor for 3rd (Atlas/Stash), 4th (Trade/Craft), and 5th (Build/Passive) RL axes."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .vision_atlas_rl import (
    STASH_ANCHORS_DEFAULT,
    build_stash_loot_steps,
    build_stash_restock_steps,
)

# Equipped gear hard danger zone (NEVER click inside)
EQUIPPED_DANGER_BOUNDS = (0.678, 0.105, 0.992, 0.555)


def is_in_equipped_danger_zone(x: float, y: float) -> bool:
    x0, y0, x1, y1 = EQUIPPED_DANGER_BOUNDS
    return (x0 <= float(x) <= x1) and (y0 <= float(y) <= y1)


@dataclass(frozen=True)
class HideoutInputStep:
    kind: str  # "click" | "ctrl_click" | "press_key"
    label: str
    point: Optional[Tuple[float, float]] = None
    key: Optional[str] = None
    delay_sec: float = 0.55


def _load_json_anchor(filename: str) -> Dict[str, Any]:
    candidates = [
        Path(__file__).resolve().parent.parent / "data" / filename,
        Path(__file__).resolve().parent / filename,
    ]
    for path in candidates:
        try:
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            continue
    return {}


def build_hideout_action_steps(
    axis: str,
    action: str,
    *,
    is_hideout: bool,
    safe_loot_points: Sequence[Tuple[float, float]] = (),
    atlas_trade_anchors: Optional[Dict[str, Any]] = None,
    passive_anchors: Optional[Dict[str, Any]] = None,
) -> Tuple[HideoutInputStep, ...]:
    """Translate a 3rd/4th/5th RL axis action into safe hideout-only steps (0 Esc, 0 equipped clicks, 0 field steps)."""
    if not is_hideout:
        return ()

    trade_anc = atlas_trade_anchors if isinstance(atlas_trade_anchors, dict) else _load_json_anchor("atlas_trade_ui_anchors.json")
    pass_anc = passive_anchors if isinstance(passive_anchors, dict) else _load_json_anchor("passive_tree_ui_anchors.json")

    raw_steps: List[HideoutInputStep] = []

    # 3rd axis: Atlas / Stash
    if axis == "atlas_rl":
        if action == "restock_waystones":
            for st in build_stash_restock_steps(max_items=2):
                raw_steps.append(HideoutInputStep(st.action, st.label, point=st.point, delay_sec=0.65))
        elif action == "stash_loot" and safe_loot_points:
            for st in build_stash_loot_steps(tuple(safe_loot_points)[:12]):
                raw_steps.append(HideoutInputStep(st.action, st.label, point=st.point, delay_sec=0.55))

    # 4th axis: Trade / Crafting
    elif axis == "trade_rl":
        if action == "search_trade_upgrade":
            # Open in-game trade search with '/', inspect anchor, close with '/' (NEVER Esc)
            raw_steps.extend(
                [
                    HideoutInputStep("press_key", "open_trade_search", key="/", delay_sec=0.80),
                    HideoutInputStep("press_key", "close_trade_search", key="/", delay_sec=0.50),
                ]
            )
        elif action == "list_on_angie_market":
            angie_pt = (0.440, 0.360)
            hideout_cfg = trade_anc.get("hideout", {}) if isinstance(trade_anc, dict) else {}
            if isinstance(hideout_cfg, dict):
                raw_angie = (hideout_cfg.get("angie_npc") or {}).get("world_norm") if isinstance(hideout_cfg.get("angie_npc"), dict) else None
                if isinstance(raw_angie, (list, tuple)) and len(raw_angie) == 2:
                    angie_pt = (float(raw_angie[0]), float(raw_angie[1]))
            close_x = STASH_ANCHORS_DEFAULT["stash_close_x_norm"]
            raw_steps.extend(
                [
                    HideoutInputStep("click", "open_angie_market", point=angie_pt, delay_sec=0.85),
                    HideoutInputStep("click", "close_angie_market_x", point=close_x, delay_sec=0.50),
                ]
            )

    # 5th axis: Passive Tree / Weapon Set I & II
    elif axis == "build_rl":
        if action in ("invest_offense_passive", "invest_defense_passive", "tune_weapon_set_split"):
            raw_steps.append(HideoutInputStep("press_key", "open_passive_tree", key="p", delay_sec=0.85))
            if action == "tune_weapon_set_split":
                ws_pt = None
                ws_cfg = pass_anc.get("weapon_set_controls", {}) if isinstance(pass_anc, dict) else {}
                if isinstance(ws_cfg, dict):
                    raw_ws = ws_cfg.get("weapon_set_1_arrow_norm") or ws_cfg.get("weapon_set_2_arrow_norm")
                    if isinstance(raw_ws, (list, tuple)) and len(raw_ws) == 2:
                        ws_pt = (float(raw_ws[0]), float(raw_ws[1]))
                if ws_pt is not None and not is_in_equipped_danger_zone(*ws_pt):
                    raw_steps.append(HideoutInputStep("click", "toggle_weapon_set_arrow", point=ws_pt, delay_sec=0.55))
            # Close passive tree with 'p' (NEVER Esc)
            raw_steps.append(HideoutInputStep("press_key", "close_passive_tree", key="p", delay_sec=0.55))

    # Hard final safety filter: NEVER allow Esc key or clicks inside equipped danger zone
    safe_steps: List[HideoutInputStep] = []
    for st in raw_steps:
        if st.kind == "press_key" and str(st.key or "").strip().lower() in ("esc", "escape"):
            continue
        if st.kind in ("click", "ctrl_click"):
            if st.point is None or is_in_equipped_danger_zone(st.point[0], st.point[1]):
                continue
        safe_steps.append(st)
    return tuple(safe_steps)


class HideoutExecutor:
    """Cooldown-guarded executor for 3rd/4th/5th RL axis actions in hideout only."""

    def __init__(self, *, cooldown_sec: float = 12.0) -> None:
        self.cooldown_sec = max(1.0, float(cooldown_sec))
        self._lock = Lock()
        self._last_exec_mono: float = -999.0
        self._queue: List[HideoutInputStep] = []
        self._active_axis: Optional[str] = None
        self._active_action: Optional[str] = None
        self._last_step_mono: float = -999.0
        self._executions: int = 0
        self._steps_run: int = 0
        self._last_result: Dict[str, Any] = {
            "executed_axis": None,
            "executed_action": None,
            "ok": False,
            "steps_run": 0,
            "executions": 0,
        }

    def enqueue(
        self,
        axis: str,
        action: str,
        *,
        is_hideout: bool,
        now_mono: Optional[float] = None,
        safe_loot_points: Sequence[Tuple[float, float]] = (),
    ) -> Tuple[HideoutInputStep, ...]:
        now = float(now_mono) if now_mono is not None else time.monotonic()
        with self._lock:
            if not is_hideout:
                self._queue.clear()
                return ()
            if self._queue:
                return ()
            if (now - self._last_exec_mono) < self.cooldown_sec:
                return ()
            steps = build_hideout_action_steps(
                axis,
                action,
                is_hideout=is_hideout,
                safe_loot_points=safe_loot_points,
            )
            if not steps:
                return ()
            self._queue = list(steps)
            self._active_axis = str(axis)
            self._active_action = str(action)
            self._last_exec_mono = now
            self._last_step_mono = -999.0
            self._executions += 1
            return steps

    def pop_ready_step(
        self,
        *,
        is_hideout: bool,
        now_mono: Optional[float] = None,
    ) -> Tuple[Optional[HideoutInputStep], bool, Optional[str], Optional[str]]:
        """Return (step_to_run, sequence_completed, axis, action). Clears immediately if not in hideout."""
        now = float(now_mono) if now_mono is not None else time.monotonic()
        with self._lock:
            if not is_hideout:
                self._queue.clear()
                self._active_axis = None
                self._active_action = None
                return None, False, None, None
            if not self._queue:
                return None, False, None, None
            next_step = self._queue[0]
            if self._last_step_mono > 0 and (now - self._last_step_mono) < next_step.delay_sec:
                return None, False, self._active_axis, self._active_action
            step = self._queue.pop(0)
            self._last_step_mono = now
            self._steps_run += 1
            completed = len(self._queue) == 0
            axis = self._active_axis
            action = self._active_action
            if completed:
                self._last_result = {
                    "executed_axis": axis,
                    "executed_action": action,
                    "ok": True,
                    "steps_run": self._steps_run,
                    "executions": self._executions,
                }
                self._active_axis = None
                self._active_action = None
            return step, completed, axis, action

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._queue)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._last_result, pending_steps=len(self._queue))
