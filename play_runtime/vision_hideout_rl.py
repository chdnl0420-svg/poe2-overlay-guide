"""순수 비전 AI 은신처 창고 정리 → 지도 열기 → 다음 맵 재진입 온라인 강화학습 정책 (play_runtime/vision_hideout_rl.py).

- 전투/사냥터(`zone_kind not in ("hideout", "town", "hub")`)에서는 절대 개입하지 않는다(0건).
- 은신처(`hideout`/`town`/`hub`)에서만 순수 시각으로 3단계 루프를 수행한다:
  1) STASH_CLEANUP: 보관함이 열려 있을 때 보호 열(마지막 2열·경로석 여유 슬롯)을 제외한 비어 있지 않은
     인벤토리 슬롯을 Ctrl+좌클릭으로 창고에 넣고, 정리가 끝나면 Esc로 닫는다(+0.40 보상).
  2) MAP_OPEN: 아틀라스/지도장치 UI가 열려 있을 때 경로석 투입(Ctrl+좌클릭) 또는 활성화된 이동 버튼 클릭.
  3) ENTER_PORTAL: 은신처에 열린 파란/청록 맵 포탈을 순수 시각으로 감지해 좌클릭으로 사냥터 재진입.
- 사냥터(`field`/`combat`) 전환 성공 시 `+1.00` 보상, 실패 시 `-0.25` 감점 및 연속 실패 쿨다운으로
  무한 헛클릭을 원천 차단하며 `ppo_vision_hideout/<모델해시>/hideout_policy.json`에 원자적으로 저장한다.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .vision_portal_rl import PortalDetection, detect_nearby_portal_bgr


HIDEOUT_ACTIONS: Tuple[str, ...] = ("act", "wait")
NUM_HIDEOUT_ACTIONS = len(HIDEOUT_ACTIONS)
HIDEOUT_OBS_DIM = 6  # [stash_open, slots_norm, atlas_open, portal_visible, fail_norm, reentry_rate]
POLICY_VERSION = 1

REWARD_STASH_CLEANUP_DONE = 0.40
REWARD_MAP_REENTRY_SUCCESS = 1.00
REWARD_HIDEOUT_ACTION_FAIL = -0.25
REWARD_WAIT_NEUTRAL = -0.02

DEFAULT_ACTION_COOLDOWN_SEC = 1.0
DEFAULT_PORTAL_CLICK_COOLDOWN_SEC = 3.5
DEFAULT_VERIFY_TIMEOUT_SEC = 4.5
DEFAULT_FAIL_COOLDOWN_TRIGGER = 3
DEFAULT_FAIL_COOLDOWN_SEC = 20.0

HUB_ZONE_KINDS = ("hideout", "town", "hub")
FIELD_ZONE_KINDS = ("field", "combat")

# 우측 인벤토리 12x5 그리드 정규화 경계 (960x576 기준, 마지막 2열 col 10..11은 경로석·여유 슬롯 보호)
INV_GRID_X0, INV_GRID_X1 = 0.625, 0.945
INV_GRID_Y0, INV_GRID_Y1 = 0.475, 0.755
INV_COLS = 12
INV_ROWS = 5
PROTECTED_START_COL = 10


@dataclass
class VisionHideoutDecision:
    action_type: str  # "ctrl_click_stash" | "close_stash" | "insert_waystone" | "click_activate" | "enter_portal" | "wait"
    phase: str  # "STASH_CLEANUP" | "MAP_OPEN" | "ENTER_PORTAL"
    target_cx: Optional[float] = None
    target_cy: Optional[float] = None
    key: str = ""
    prob: float = 0.0
    entropy: float = 0.0
    obs: Tuple[float, ...] = ()
    reason: str = "vision_hideout_rl"


def _resolve_ppo_root(root_path: Path, subdir: str, model_hash: str) -> Path:
    root = Path(root_path)
    base = root if root.name.lower() == "training" else (root / "training")
    return base / subdir / model_hash


def detect_stash_inventory_open_bgr(frame_bgr: Optional[np.ndarray]) -> bool:
    """좌측 보관함 패널과 우측 인벤토리 패널이 동시에 열려 있는지 순수 시각으로 감지한다."""
    if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.size == 0:
        return False
    h0, w0 = frame_bgr.shape[:2]
    if h0 < 160 or w0 < 240:
        return False
    img = (
        cv2.resize(frame_bgr, (960, 576), interpolation=cv2.INTER_AREA)
        if (h0, w0) != (576, 960)
        else frame_bgr
    )
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    left_stash = gray[int(h * 0.16) : int(h * 0.76), int(w * 0.04) : int(w * 0.34)]
    right_inv = gray[int(h * INV_GRID_Y0) : int(h * INV_GRID_Y1), int(w * INV_GRID_X0) : int(w * INV_GRID_X1)]
    if left_stash.size == 0 or right_inv.size == 0:
        return False
    # 보관함/인벤토리 패널은 어두운 배경에 규칙적인 직선 격자 엣지가 뚜렷함
    left_dark = float((left_stash < 55).mean())
    right_dark = float((right_inv < 55).mean())
    if left_dark < 0.45 or right_dark < 0.40:
        return False
    le = cv2.Canny(left_stash, 40, 120)
    re = cv2.Canny(right_inv, 40, 120)
    return float((le > 0).mean()) >= 0.035 and float((re > 0).mean()) >= 0.045


def detect_depositable_inventory_slots_bgr(
    frame_bgr: Optional[np.ndarray],
    *,
    protect_from_col: int = PROTECTED_START_COL,
) -> List[Tuple[float, float]]:
    """인벤토리 12x5 그리드에서 보호 열(마지막 2열)을 제외하고 비어 있지 않은 슬롯 중심 좌표를 반환한다."""
    if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.size == 0:
        return []
    h0, w0 = frame_bgr.shape[:2]
    if h0 < 160 or w0 < 240:
        return []
    img = (
        cv2.resize(frame_bgr, (960, 576), interpolation=cv2.INTER_AREA)
        if (h0, w0) != (576, 960)
        else frame_bgr
    )
    h, w = img.shape[:2]
    x0, x1 = int(w * INV_GRID_X0), int(w * INV_GRID_X1)
    y0, y1 = int(h * INV_GRID_Y0), int(h * INV_GRID_Y1)
    cell_w = (x1 - x0) / float(INV_COLS)
    cell_h = (y1 - y0) / float(INV_ROWS)
    slots: List[Tuple[float, float]] = []
    max_col = max(0, min(INV_COLS, int(protect_from_col)))
    for col in range(max_col):
        for row in range(INV_ROWS):
            cx0 = int(x0 + col * cell_w + cell_w * 0.22)
            cx1 = int(x0 + (col + 1) * cell_w - cell_w * 0.22)
            cy0 = int(y0 + row * cell_h + cell_h * 0.22)
            cy1 = int(y0 + (row + 1) * cell_h - cell_h * 0.22)
            patch = img[cy0:cy1, cx0:cx1]
            if patch.size == 0:
                continue
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            # 빈 슬롯은 매우 어둡고 평탄함; 아이템 아이콘은 밝기·대비·채도가 뚜렷함
            mean_v = float(gray.mean())
            std_v = float(gray.std())
            high_sat = float(((hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 65)).mean())
            if mean_v >= 46.0 or std_v >= 18.0 or high_sat >= 0.14:
                nx = (x0 + (col + 0.5) * cell_w) / float(w)
                ny = (y0 + (row + 0.5) * cell_h) / float(h)
                slots.append((round(nx, 4), round(ny, 4)))
    return slots


def detect_atlas_activate_button_bgr(frame_bgr: Optional[np.ndarray]) -> Optional[Tuple[float, float]]:
    """아틀라스 지도장치 패널의 금빛 활성화된 '이동' 버튼 위치를 순수 시각으로 감지한다."""
    if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.size == 0:
        return None
    h0, w0 = frame_bgr.shape[:2]
    if h0 < 160 or w0 < 240:
        return None
    img = (
        cv2.resize(frame_bgr, (960, 576), interpolation=cv2.INTER_AREA)
        if (h0, w0) != (576, 960)
        else frame_bgr
    )
    h, w = img.shape[:2]
    # 지도장치 활성화 버튼 영역 (중앙 하단 y: 0.58..0.72, x: 0.36..0.56)
    y0, y1 = int(h * 0.58), int(h * 0.72)
    x0, x1 = int(w * 0.36), int(w * 0.56)
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gold = (
        (hsv[:, :, 0] >= 12)
        & (hsv[:, :, 0] <= 34)
        & (hsv[:, :, 1] >= 95)
        & (hsv[:, :, 2] >= 145)
    ).astype(np.uint8) * 255
    num, _labels, stats, centroids = cv2.connectedComponentsWithStats(gold)
    for i in range(1, num):
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if bw >= 36 and 12 <= bh <= 42 and area >= 320:
            cx = (x0 + float(centroids[i][0])) / float(w)
            cy = (y0 + float(centroids[i][1])) / float(h)
            return (round(cx, 4), round(cy, 4))
    return None


def _softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(max(-30.0, min(30.0, x - m))) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _policy_fingerprint(W: List[List[float]], b: List[float], V: List[float], vb: float) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({"W": W, "b": b, "V": V, "vb": vb}, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


class VisionHideoutPolicyRL:
    """은신처 창고 정리 → 지도 열기 → 포탈 재진입 3단계 온라인 Actor-Critic 강화학습 정책."""

    def __init__(
        self,
        root_path: Path,
        *,
        model_hash: str = "default",
        lr_actor: float = 0.08,
        lr_critic: float = 0.10,
        entropy_coef: float = 0.015,
        action_cooldown_sec: float = DEFAULT_ACTION_COOLDOWN_SEC,
        portal_click_cooldown_sec: float = DEFAULT_PORTAL_CLICK_COOLDOWN_SEC,
        verify_timeout_sec: float = DEFAULT_VERIFY_TIMEOUT_SEC,
        fail_cooldown_trigger: int = DEFAULT_FAIL_COOLDOWN_TRIGGER,
        fail_cooldown_sec: float = DEFAULT_FAIL_COOLDOWN_SEC,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.root_path = Path(root_path)
        clean_hash = (str(model_hash or "default").strip() or "default")[:16]
        self.model_hash = clean_hash
        self.policy_dir = _resolve_ppo_root(self.root_path, "ppo_vision_hideout", clean_hash)
        self.policy_path = self.policy_dir / "hideout_policy.json"
        self.lr_actor = float(lr_actor)
        self.lr_critic = float(lr_critic)
        self.entropy_coef = float(entropy_coef)
        self.action_cooldown_sec = float(action_cooldown_sec)
        self.portal_click_cooldown_sec = float(portal_click_cooldown_sec)
        self.verify_timeout_sec = float(verify_timeout_sec)
        self.fail_cooldown_trigger = max(1, int(fail_cooldown_trigger))
        self.fail_cooldown_sec = float(fail_cooldown_sec)
        self._rng = rng or random.Random()

        self.W: List[List[float]] = [[0.0] * HIDEOUT_OBS_DIM for _ in range(NUM_HIDEOUT_ACTIONS)]
        self.b: List[float] = [0.65, -0.65]
        self.V: List[float] = [0.0] * HIDEOUT_OBS_DIM
        self.vb: float = 0.0

        self.phase: str = "IDLE"
        self.decisions: int = 0
        self.learns: int = 0
        self.stash_deposits: int = 0
        self.maps_opened: int = 0
        self.reentries: int = 0
        self.last_reward: float = 0.0
        self.last_action: str = ""
        self.policy_changed: bool = False
        self.target_tier: int = 1
        self.selected_content: str = "ritual_standard"

        self._last_action_mono: float = -999.0
        self._last_portal_click_mono: float = -999.0
        self._pending_reentry: Optional[Dict[str, object]] = None
        self._consecutive_fails: int = 0
        self._fail_cooldown_until: float = 0.0

        self._offer = None
        self._prior_counts = dict.fromkeys(("decisions", "learns", "stash_deposits", "maps_opened", "reentries"), 0)
        self._load()
        self._initial_fp = _policy_fingerprint(self.W, self.b, self.V, self.vb)

    def _build_obs(
        self,
        *,
        stash_open: bool,
        slots_count: int,
        atlas_open: bool,
        portal_visible: bool,
    ) -> List[float]:
        fail_norm = min(1.0, float(self._consecutive_fails) / float(self.fail_cooldown_trigger))
        reentry_rate = float(self.reentries) / float(max(1, self.maps_opened + self.reentries))
        return [
            1.0 if stash_open else 0.0,
            round(min(1.0, float(slots_count) / 20.0), 4),
            1.0 if atlas_open else 0.0,
            1.0 if portal_visible else 0.0,
            round(fail_norm, 4),
            round(min(1.0, reentry_rate), 4),
        ]

    def _probs(self, obs: List[float]) -> List[float]:
        logits = [
            sum(self.W[a][j] * obs[j] for j in range(HIDEOUT_OBS_DIM)) + self.b[a]
            for a in range(NUM_HIDEOUT_ACTIONS)
        ]
        return _softmax(logits)

    def _update(self, obs: List[float], action_idx: int, reward: float) -> None:
        probs = self._probs(obs)
        v_pred = sum(self.V[j] * obs[j] for j in range(HIDEOUT_OBS_DIM)) + self.vb
        adv = float(reward) - v_pred
        for a in range(NUM_HIDEOUT_ACTIONS):
            p_a = probs[a]
            grad_log = (1.0 - p_a) if a == action_idx else (-p_a)
            ent_grad = -p_a * (math.log(max(p_a, 1e-8)) + 1.0)
            step = self.lr_actor * (adv * grad_log + self.entropy_coef * ent_grad)
            for j in range(HIDEOUT_OBS_DIM):
                self.W[a][j] = max(-4.0, min(4.0, self.W[a][j] + step * obs[j]))
            self.b[a] = max(-3.0, min(3.0, self.b[a] + step))
        for j in range(HIDEOUT_OBS_DIM):
            self.V[j] = max(-4.0, min(4.0, self.V[j] + self.lr_critic * adv * obs[j]))
        self.vb = max(-3.0, min(3.0, self.vb + self.lr_critic * adv))
        self.learns += 1
        self.last_reward = round(float(reward), 4)
        self.policy_changed = _policy_fingerprint(self.W, self.b, self.V, self.vb) != self._initial_fp
        self._save()

    def acknowledge(self, action: str, *, now_mono: float) -> bool:
        pending = self._pending_reentry if action == "enter_portal" else self._offer
        if not pending or action != pending.get("action", "enter_portal") or "ack" in pending:
            return False
        if not 0 <= now_mono - pending["at"] < self.verify_timeout_sec:
            return False
        pending["ack"] = now_mono
        self.decisions += 1
        return True

    def observe_outcome(
        self,
        *,
        zone_kind: str,
        now_mono: Optional[float] = None,
        new_portal_confirmed: bool = False,
        deposited_slot: Optional[Tuple[float, float]] = None,
    ) -> Optional[float]:
        now = time.monotonic() if now_mono is None else float(now_mono)
        zk = str(zone_kind or "").strip().lower()
        offer = self._offer
        if offer:
            age = now - offer.get("ack", offer["at"])
            if zk not in HUB_ZONE_KINDS or not 0 <= age < self.verify_timeout_sec:
                self._offer = None
            elif "ack" in offer and age > 0:
                if offer["action"] == "click_activate" and new_portal_confirmed is True:
                    self._offer = None
                    self.maps_opened += 1
                elif deposited_slot is not None and deposited_slot == offer.get("slot"):
                    self._offer = None
                    self.stash_deposits += 1
                    self._update(offer["obs"], 0, REWARD_STASH_CLEANUP_DONE)
                    return REWARD_STASH_CLEANUP_DONE
        if zk in FIELD_ZONE_KINDS:
            self.phase = "IDLE"

        if self._pending_reentry is None:
            return None

        pending = self._pending_reentry
        elapsed = now - float(pending.get("ack", pending["at"]))
        obs = list(pending["obs"])  # type: ignore[arg-type]
        action_idx = int(pending["action_idx"])

        if zk in FIELD_ZONE_KINDS:
            self._pending_reentry = None
            if "ack" not in pending or not 0 < elapsed < self.verify_timeout_sec:
                return None
            self.reentries += 1
            self._consecutive_fails = 0
            self._fail_cooldown_until = 0.0
            self._update(obs, action_idx, REWARD_MAP_REENTRY_SUCCESS)
            return REWARD_MAP_REENTRY_SUCCESS

        if elapsed >= self.verify_timeout_sec:
            self._pending_reentry = None
            self._consecutive_fails += 1
            if self._consecutive_fails >= self.fail_cooldown_trigger:
                self._fail_cooldown_until = now + self.fail_cooldown_sec
        return None

    def decide(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        zone_kind: str = "field",
        now_mono: Optional[float] = None,
        stash_open: Optional[bool] = None,
        depositable_slots: Optional[List[Tuple[float, float]]] = None,
        activate_button_pt: Optional[Tuple[float, float]] = None,
        waystone_slot_pt: Optional[Tuple[float, float]] = None,
        detected_portal: Optional[PortalDetection] = None,
        deterministic: bool = False,
    ) -> Optional[VisionHideoutDecision]:
        """은신처(`hideout`/`town`/`hub`)에서만 창고 정리 → 지도 열기 → 포탈 재진입 결정을 내린다."""
        zk = str(zone_kind or "").strip().lower()
        # 전투/사냥터에서는 절대 비개입(0건)
        if zk not in HUB_ZONE_KINDS:
            self.phase = "IDLE"
            return None

        now = time.monotonic() if now_mono is None else float(now_mono)
        if now < self._fail_cooldown_until or self._pending_reentry is not None:
            return None

        is_stash = detect_stash_inventory_open_bgr(frame_bgr) if stash_open is None else bool(stash_open)
        slots = (
            detect_depositable_inventory_slots_bgr(frame_bgr)
            if (is_stash and depositable_slots is None)
            else list(depositable_slots or [])
        )
        act_pt = (
            detect_atlas_activate_button_bgr(frame_bgr)
            if (not is_stash and activate_button_pt is None)
            else activate_button_pt
        )
        portal = (
            detect_nearby_portal_bgr(frame_bgr)
            if (not is_stash and act_pt is None and detected_portal is None)
            else detected_portal
        )

        obs = self._build_obs(
            stash_open=is_stash,
            slots_count=len(slots),
            atlas_open=(act_pt is not None or waystone_slot_pt is not None),
            portal_visible=(portal is not None),
        )
        probs = self._probs(obs)
        entropy = -sum(p * math.log(max(p, 1e-8)) for p in probs)

        # 1단계: 창고 정리 (STASH_CLEANUP)
        if is_stash:
            if (now - self._last_action_mono) < self.action_cooldown_sec:
                return None
            self.phase = "STASH_CLEANUP"
            action_idx = (0 if probs[0] >= probs[1] else 1) if deterministic else (0 if self._rng.random() < probs[0] else 1)
            self._last_action_mono = now
            if action_idx == 1:
                self.last_action = "wait"
                return VisionHideoutDecision(
                    action_type="wait",
                    phase="STASH_CLEANUP",
                    prob=round(probs[1], 4),
                    entropy=round(entropy, 4),
                    obs=tuple(obs),
                )
            if slots:
                tx, ty = slots[0]
                self._offer = {"action": "ctrl_click_stash", "at": now, "obs": obs, "slot": (tx, ty)}
                self.last_action = "ctrl_click_stash"
                return VisionHideoutDecision(
                    action_type="ctrl_click_stash",
                    phase="STASH_CLEANUP",
                    target_cx=float(tx),
                    target_cy=float(ty),
                    prob=round(probs[0], 4),
                    entropy=round(entropy, 4),
                    obs=tuple(obs),
                    reason="deposit_loot",
                )
            # 넣을 아이템이 모두 정리됐으면 Esc로 보관함 닫기 + 정리 완료 보상(+0.40)
            self._offer = None
            self.last_action = "close_stash"
            self.phase = "MAP_OPEN"
            return VisionHideoutDecision(
                action_type="close_stash",
                phase="STASH_CLEANUP",
                key="esc",
                prob=round(probs[0], 4),
                entropy=round(entropy, 4),
                obs=tuple(obs),
                reason="stash_cleanup_done",
            )

        # 2단계: 지도 장치·경로석 투입 (MAP_OPEN)
        if act_pt is not None or waystone_slot_pt is not None:
            if (now - self._last_action_mono) < self.action_cooldown_sec:
                return None
            self.phase = "MAP_OPEN"
            action_idx = (0 if probs[0] >= probs[1] else 1) if deterministic else (0 if self._rng.random() < probs[0] else 1)
            self._last_action_mono = now
            if action_idx == 1:
                self.last_action = "wait"
                return VisionHideoutDecision(
                    action_type="wait",
                    phase="MAP_OPEN",
                    prob=round(probs[1], 4),
                    entropy=round(entropy, 4),
                    obs=tuple(obs),
                )
            if act_pt is not None:
                self._offer = {"action": "click_activate", "at": now}
                self.last_action = "click_activate"
                self.phase = "ENTER_PORTAL"
                return VisionHideoutDecision(
                    action_type="click_activate",
                    phase="MAP_OPEN",
                    target_cx=float(act_pt[0]),
                    target_cy=float(act_pt[1]),
                    prob=round(probs[0], 4),
                    entropy=round(entropy, 4),
                    obs=tuple(obs),
                    reason="activate_atlas_map",
                )
            wx, wy = waystone_slot_pt  # type: ignore[misc]
            self._offer = None
            self.last_action = "insert_waystone"
            return VisionHideoutDecision(
                action_type="insert_waystone",
                phase="MAP_OPEN",
                target_cx=float(wx),
                target_cy=float(wy),
                prob=round(probs[0], 4),
                entropy=round(entropy, 4),
                obs=tuple(obs),
                reason="insert_waystone",
            )

        # 3단계: 은신처에 열린 맵 포탈 재진입 (ENTER_PORTAL)
        if portal is not None:
            if (now - self._last_portal_click_mono) < self.portal_click_cooldown_sec:
                return None
            self.phase = "ENTER_PORTAL"
            action_idx = (0 if probs[0] >= probs[1] else 1) if deterministic else (0 if self._rng.random() < probs[0] else 1)
            self._last_portal_click_mono = now
            if action_idx == 0:
                self.last_action = "enter_portal"
                self._offer = None
                self._pending_reentry = {"at": now, "obs": obs, "action_idx": 0}
                return VisionHideoutDecision(
                    action_type="enter_portal",
                    phase="ENTER_PORTAL",
                    target_cx=float(portal.cx),
                    target_cy=float(portal.cy),
                    prob=round(probs[0], 4),
                    entropy=round(entropy, 4),
                    obs=tuple(obs),
                    reason="reenter_map_portal",
                )
            self.last_action = "wait"
            return VisionHideoutDecision(
                action_type="wait",
                phase="ENTER_PORTAL",
                prob=round(probs[1], 4),
                entropy=round(entropy, 4),
                obs=tuple(obs),
            )

        return None

    def set_next_map_plan(self, *, target_tier: int, selected_content: str) -> None:
        """atlas_rl이 결정한 다음 맵 티어와 고수익 컨텐츠 계획을 은신처 재진입 단계에 반영한다."""
        self.target_tier = max(1, min(16, int(target_tier or 1)))
        self.selected_content = str(selected_content or "ritual_standard")

    def snapshot(self) -> Dict[str, object]:
        return {
            "active": True,
            "phase": str(self.phase),
            "decisions": int(self.decisions),
            "learns": int(self.learns),
            "stash_deposits": int(self.stash_deposits),
            "maps_opened": int(self.maps_opened),
            "reentries": int(self.reentries),
            "target_tier": int(self.target_tier),
            "selected_content": str(self.selected_content),
            "last_reward": round(float(self.last_reward), 4),
            "last_action": str(self.last_action),
            "policy_changed": bool(self.policy_changed),
            "policy_path": str(self.policy_path),
            "model_hash": str(self.model_hash),
        }

    def _load(self) -> None:
        if not self.policy_path.is_file():
            return
        try:
            raw = json.loads(self.policy_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or int(raw.get("policy_version", 0)) != POLICY_VERSION:
                return
            W, b, V, vb = raw.get("W"), raw.get("b"), raw.get("V"), raw.get("vb")
            if (
                isinstance(W, list)
                and len(W) == NUM_HIDEOUT_ACTIONS
                and all(isinstance(row, list) and len(row) == HIDEOUT_OBS_DIM for row in W)
                and isinstance(b, list)
                and len(b) == NUM_HIDEOUT_ACTIONS
                and isinstance(V, list)
                and len(V) == HIDEOUT_OBS_DIM
                and isinstance(vb, (int, float))
            ):
                self.W = [[float(x) for x in row] for row in W]
                self.b = [float(x) for x in b]
                self.V = [float(x) for x in V]
                self.vb = float(vb)
                for key in self._prior_counts:
                    value = raw.get(key)
                    if type(value) is int and value >= 0:
                        self._prior_counts[key] = value
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self.policy_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "policy_version": POLICY_VERSION,
                "model_hash": self.model_hash,
                "W": [[round(x, 6) for x in row] for row in self.W],
                "b": [round(x, 6) for x in self.b],
                "V": [round(x, 6) for x in self.V],
                "vb": round(self.vb, 6),
                "decisions": int(self.decisions),
                "learns": int(self.learns),
                "stash_deposits": int(self.stash_deposits),
                "maps_opened": int(self.maps_opened),
                "reentries": int(self.reentries),
                "last_reward": round(float(self.last_reward), 4),
                "last_action": str(self.last_action),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            for key, prior in self._prior_counts.items():
                payload[key] += prior
            fd, tmp = tempfile.mkstemp(prefix="hideout_pol_", suffix=".tmp", dir=str(self.policy_dir))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
                os.replace(tmp, str(self.policy_path))
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        except Exception:
            pass
