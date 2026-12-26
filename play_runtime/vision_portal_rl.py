"""순수 비전 AI 맵 완료·인벤 가득 시 포탈 귀환 온라인 강화학습 정책 (play_runtime/vision_portal_rl.py).

- 비전투 상태(교전 중에는 전투 최우선)에서 ① 지도 완료(배너 시각 신호 또는 아틀라스 귀환 상태) 또는
  ② 인벤 가득 신호(연속 줍기 실패 누적 등)가 충족되면:
  1) `vision_move_rl`의 탐험 보상을 중지하도록 `return_requested=True` 신호를 제공하고,
  2) 안전 쿨다운(기본 12초)으로 포탈 키(`t` 또는 바인딩된 포탈 키)를 1회 눌러 포탈을 개방한 뒤,
  3) 캐릭터 주변에 새로 열린 파란/청록 포탈을 순수 시각으로 감지해 좌클릭으로 은신처 복귀를 시도한다.
- 은신처/마을(`zone_kind in ("hideout", "town", "hub")`) 전환 성공 시 `+0.80` 보상,
  실패 시 `-0.25` 감점 및 연속 실패 쿨다운으로 무한 헛클릭을 원천 차단하며
  `ppo_vision_portal/<모델해시>/portal_policy.json`에 원자적으로 저장한다.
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


PORTAL_ACTIONS: Tuple[str, ...] = ("act", "wait")
NUM_PORTAL_ACTIONS = len(PORTAL_ACTIONS)
PORTAL_OBS_DIM = 6  # [map_completed, inventory_full, portal_visible, portal_conf, fail_norm, return_rate]
POLICY_VERSION = 1

REWARD_RETURN_SUCCESS = 0.80
REWARD_RETURN_FAIL = -0.25
REWARD_WAIT_NEUTRAL = -0.02

DEFAULT_OPEN_COOLDOWN_SEC = 12.0
DEFAULT_CLICK_COOLDOWN_SEC = 3.5
DEFAULT_VERIFY_TIMEOUT_SEC = 4.5
DEFAULT_FAIL_COOLDOWN_TRIGGER = 3
DEFAULT_FAIL_COOLDOWN_SEC = 20.0

HUB_ZONE_KINDS = ("hideout", "town", "hub")


@dataclass
class PortalDetection:
    cx: float
    cy: float
    confidence: float
    area: int


@dataclass
class VisionPortalDecision:
    action_type: str  # "open_portal" | "click_portal" | "wait"
    portal_key: str = "t"
    target_cx: Optional[float] = None
    target_cy: Optional[float] = None
    prob: float = 0.0
    entropy: float = 0.0
    obs: Tuple[float, ...] = ()
    reason: str = "vision_portal_rl"


def _resolve_ppo_root(root_path: Path, subdir: str, model_hash: str) -> Path:
    root = Path(root_path)
    base = root if root.name.lower() == "training" else (root / "training")
    return base / subdir / model_hash


def detect_map_completed_banner_bgr(frame_bgr: Optional[np.ndarray]) -> bool:
    """상단 중앙 영역에 PoE2 '지도 완료 / MAP COMPLETED' 금빛 배너가 떴는지 순수 시각으로 보조 감지한다."""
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
    # PoE2 상단 중앙 배너 영역 (HUD/버프바 제외)
    roi = img[int(h * 0.14) : int(h * 0.30), int(w * 0.32) : int(w * 0.68)]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 선명한 금빛/황금색 글자·장식 띠 (Hue 14..34, Sat >= 110, Val >= 165)
    gold = (
        (hsv[:, :, 0] >= 14)
        & (hsv[:, :, 0] <= 34)
        & (hsv[:, :, 1] >= 110)
        & (hsv[:, :, 2] >= 165)
    )
    gold_ratio = float(gold.mean())
    if gold_ratio < 0.028 or gold_ratio > 0.45:
        return False
    # 가로로 넓게 퍼진 배너인지 확인 (단일 작은 이펙트/불꽃 오탐 배제)
    col_has = gold.any(axis=0)
    span_ratio = float(col_has.mean())
    row_has = gold.any(axis=1)
    row_span = float(row_has.mean())
    return span_ratio >= 0.42 and 0.10 <= row_span <= 0.68


def detect_nearby_portal_bgr(
    frame_bgr: Optional[np.ndarray],
    *,
    before_bgr: Optional[np.ndarray] = None,
) -> Optional[PortalDetection]:
    """캐릭터 주변에서 새로 열린 파란/청록 포탈 소용돌이를 순수 시각으로 감지한다.

    - 중앙 플레이 영역(y: 0.16..0.68, x: 0.22..0.78)만 탐색해 하단 마나 구슬·상단 버프 오탐을 배제한다.
    - 캐릭터 바로 중앙 타원(날개·무기 이펙트)은 마스킹하고, 덩어리진 고채도 파랑/시안 포탈만 채택한다.
    - 포탈 키 입력 직전 프레임(`before_bgr`)이 있으면 새로 생긴 파란 변화 영역에 가중치를 부여한다.
    """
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
    y0, y1 = int(h * 0.16), int(h * 0.68)
    x0, x1 = int(w * 0.22), int(w * 0.78)
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # PoE2 파란/청록 포탈 소용돌이 (Hue 92..126, Sat >= 110, Val >= 120)
    blue = (
        (hsv[:, :, 0] >= 92)
        & (hsv[:, :, 0] <= 126)
        & (hsv[:, :, 1] >= 110)
        & (hsv[:, :, 2] >= 120)
    ).astype(np.uint8) * 255

    # 캐릭터 자기 몸통/날개 중심 타원 마스킹
    rh, rw = roi.shape[:2]
    cv2.ellipse(blue, (rw // 2, int(rh * 0.56)), (int(rw * 0.085), int(rh * 0.14)), 0, 0, 360, 0, -1)

    if before_bgr is not None and getattr(before_bgr, "ndim", 0) == 3 and before_bgr.size > 0:
        prev_img = (
            cv2.resize(before_bgr, (960, 576), interpolation=cv2.INTER_AREA)
            if before_bgr.shape[:2] != (576, 960)
            else before_bgr
        )
        prev_roi = prev_img[y0:y1, x0:x1]
        diff = cv2.cvtColor(cv2.absdiff(roi, prev_roi), cv2.COLOR_BGR2GRAY)
        changed = (diff >= 28).astype(np.uint8) * 255
        # 포탈이 새로 생겼다면 변화 영역과 겹치는 파란 덩어리만 유지
        new_blue = cv2.bitwise_and(blue, changed)
        if int(cv2.countNonZero(new_blue)) >= 140:
            blue = new_blue

    # 얇은 Tab 지도선 제거(모폴로지 열기로 덩어리진 포탈 본체만 남김)
    blob = cv2.morphologyEx(blue, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    blob = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    num, _labels, stats, centroids = cv2.connectedComponentsWithStats(blob)
    best: Optional[PortalDetection] = None
    best_score = -1.0
    for i in range(1, num):
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        # 포탈은 세로로 길거나 둥근 타원형 덩어리 (최소 면적 260px)
        if area < 260 or bw < 16 or bh < 22:
            continue
        if bh / max(1.0, float(bw)) < 0.75:
            continue
        cx = (x0 + float(centroids[i][0])) / float(w)
        cy = (y0 + float(centroids[i][1])) / float(h)
        dist = math.hypot(cx - 0.50, cy - 0.45)
        conf = min(0.98, max(0.55, 0.55 + min(0.40, area / 2400.0) - dist * 0.25))
        score = conf * math.sqrt(float(area)) / (1.0 + dist * 2.0)
        if score > best_score:
            best_score = score
            best = PortalDetection(cx=round(cx, 4), cy=round(cy, 4), confidence=round(conf, 4), area=area)
    return best


def _softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(max(-30.0, min(30.0, x - m))) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _policy_fingerprint(W: List[List[float]], b: List[float], V: List[float], vb: float) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({"W": W, "b": b, "V": V, "vb": vb}, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


class VisionPortalPolicyRL:
    """맵 완료·인벤 가득 시 포탈 개방 및 은신처 귀환 온라인 Actor-Critic 강화학습 정책."""

    def __init__(
        self,
        root_path: Path,
        *,
        model_hash: str = "default",
        portal_key: str = "t",
        lr_actor: float = 0.08,
        lr_critic: float = 0.10,
        entropy_coef: float = 0.015,
        open_cooldown_sec: float = DEFAULT_OPEN_COOLDOWN_SEC,
        click_cooldown_sec: float = DEFAULT_CLICK_COOLDOWN_SEC,
        verify_timeout_sec: float = DEFAULT_VERIFY_TIMEOUT_SEC,
        fail_cooldown_trigger: int = DEFAULT_FAIL_COOLDOWN_TRIGGER,
        fail_cooldown_sec: float = DEFAULT_FAIL_COOLDOWN_SEC,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.root_path = Path(root_path)
        clean_hash = (str(model_hash or "default").strip() or "default")[:16]
        self.model_hash = clean_hash
        self.portal_key = (str(portal_key or "t").strip().lower() or "t")
        self.policy_dir = _resolve_ppo_root(self.root_path, "ppo_vision_portal", clean_hash)
        self.policy_path = self.policy_dir / "portal_policy.json"
        self.lr_actor = float(lr_actor)
        self.lr_critic = float(lr_critic)
        self.entropy_coef = float(entropy_coef)
        self.open_cooldown_sec = float(open_cooldown_sec)
        self.click_cooldown_sec = float(click_cooldown_sec)
        self.verify_timeout_sec = float(verify_timeout_sec)
        self.fail_cooldown_trigger = max(1, int(fail_cooldown_trigger))
        self.fail_cooldown_sec = float(fail_cooldown_sec)
        self._rng = rng or random.Random()

        # 조건 충족 시 귀환 행동(act)을 우선 시도하도록 초기 바이어스 부여
        self.W: List[List[float]] = [[0.0] * PORTAL_OBS_DIM for _ in range(NUM_PORTAL_ACTIONS)]
        self.b: List[float] = [0.65, -0.65]
        self.V: List[float] = [0.0] * PORTAL_OBS_DIM
        self.vb: float = 0.0

        self.decisions: int = 0
        self.learns: int = 0
        self.portal_opens: int = 0
        self.returns: int = 0
        self.last_reward: float = 0.0
        self.last_action: str = ""
        self.return_requested: bool = False
        self.policy_changed: bool = False

        self._last_open_mono: float = -999.0
        self._last_click_mono: float = -999.0
        self._before_open_frame: Optional[np.ndarray] = None
        self._pending_return: Optional[Dict[str, object]] = None
        self._consecutive_fails: int = 0
        self._fail_cooldown_until: float = 0.0

        self._offer = None
        self._prior_counts = dict.fromkeys(("decisions", "learns", "portal_opens", "returns"), 0)
        self._load()
        self._initial_fp = _policy_fingerprint(self.W, self.b, self.V, self.vb)

    def _build_obs(
        self,
        *,
        map_completed: bool,
        inventory_full: bool,
        portal: Optional[PortalDetection],
    ) -> List[float]:
        fail_norm = min(1.0, float(self._consecutive_fails) / float(self.fail_cooldown_trigger))
        ret_rate = float(self.returns) / float(max(1, self.portal_opens))
        return [
            1.0 if map_completed else 0.0,
            1.0 if inventory_full else 0.0,
            1.0 if portal is not None else 0.0,
            round(float(portal.confidence), 4) if portal is not None else 0.0,
            round(fail_norm, 4),
            round(min(1.0, ret_rate), 4),
        ]

    def _probs(self, obs: List[float]) -> List[float]:
        logits = [
            sum(self.W[a][j] * obs[j] for j in range(PORTAL_OBS_DIM)) + self.b[a]
            for a in range(NUM_PORTAL_ACTIONS)
        ]
        return _softmax(logits)

    def _update(self, obs: List[float], action_idx: int, reward: float) -> None:
        probs = self._probs(obs)
        v_pred = sum(self.V[j] * obs[j] for j in range(PORTAL_OBS_DIM)) + self.vb
        adv = float(reward) - v_pred
        for a in range(NUM_PORTAL_ACTIONS):
            p_a = probs[a]
            grad_log = (1.0 - p_a) if a == action_idx else (-p_a)
            ent_grad = -p_a * (math.log(max(p_a, 1e-8)) + 1.0)
            step = self.lr_actor * (adv * grad_log + self.entropy_coef * ent_grad)
            for j in range(PORTAL_OBS_DIM):
                self.W[a][j] = max(-4.0, min(4.0, self.W[a][j] + step * obs[j]))
            self.b[a] = max(-3.0, min(3.0, self.b[a] + step))
        for j in range(PORTAL_OBS_DIM):
            self.V[j] = max(-4.0, min(4.0, self.V[j] + self.lr_critic * adv * obs[j]))
        self.vb = max(-3.0, min(3.0, self.vb + self.lr_critic * adv))
        self.learns += 1
        self.last_reward = round(float(reward), 4)
        self.policy_changed = _policy_fingerprint(self.W, self.b, self.V, self.vb) != self._initial_fp
        self._save()

    def acknowledge(self, action: str, *, now_mono: float) -> bool:
        pending = self._pending_return if action == "click_portal" else self._offer
        if not pending or action != pending.get("action", "click_portal") or "ack" in pending:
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
    ) -> Optional[float]:
        now = time.monotonic() if now_mono is None else float(now_mono)
        zk = str(zone_kind or "").strip().lower()
        offer = self._offer
        if offer:
            age = now - offer.get("ack", offer["at"])
            if zk not in ("field", "combat") or not 0 <= age < self.verify_timeout_sec:
                self._offer = None
            elif "ack" in offer and age > 0:
                if offer["action"] == "open_portal" and new_portal_confirmed is True:
                    self._offer = None
                    self.portal_opens += 1
        if zk in HUB_ZONE_KINDS:
            self.return_requested = False
            self._before_open_frame = None
        if self._pending_return is None:
            return None

        pending = self._pending_return
        elapsed = now - float(pending.get("ack", pending["at"]))
        obs = list(pending["obs"])  # type: ignore[arg-type]
        action_idx = int(pending["action_idx"])

        if zk in HUB_ZONE_KINDS:
            self._pending_return = None
            if "ack" not in pending or not 0 < elapsed < self.verify_timeout_sec:
                return None
            self.returns += 1
            self._consecutive_fails = 0
            self._fail_cooldown_until = 0.0
            self._update(obs, action_idx, REWARD_RETURN_SUCCESS)
            return REWARD_RETURN_SUCCESS

        if elapsed >= self.verify_timeout_sec:
            self._pending_return = None
            self._consecutive_fails += 1
            if self._consecutive_fails >= self.fail_cooldown_trigger:
                self._fail_cooldown_until = now + self.fail_cooldown_sec
        return None

    def decide(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        zone_kind: str = "field",
        combat_engaged: bool = False,
        map_completed: bool = False,
        inventory_full: bool = False,
        now_mono: Optional[float] = None,
        detected_portal: Optional[PortalDetection] = None,
        deterministic: bool = False,
    ) -> Optional[VisionPortalDecision]:
        """비전투 상태에서 맵 완료·인벤 가득 시 포탈 열기 → 포탈 클릭 결정을 내린다."""
        zk = str(zone_kind or "").strip().lower()
        if zk not in ("field", "combat"):
            self.return_requested = False
            return None

        banner_done = False if map_completed else detect_map_completed_banner_bgr(frame_bgr)
        effective_done = bool(map_completed or banner_done)
        should_return = bool(effective_done or inventory_full)
        self.return_requested = should_return
        if not should_return:
            return None

        # 전투 중에는 무조건 전투 최우선 (포탈 차단)
        if combat_engaged:
            return None

        now = time.monotonic() if now_mono is None else float(now_mono)
        if now < self._fail_cooldown_until:
            return None
        if self._pending_return is not None:
            return None

        portal = (
            detected_portal
            if detected_portal is not None
            else detect_nearby_portal_bgr(frame_bgr, before_bgr=self._before_open_frame)
        )
        obs = self._build_obs(
            map_completed=effective_done,
            inventory_full=bool(inventory_full),
            portal=portal,
        )
        probs = self._probs(obs)
        entropy = -sum(p * math.log(max(p, 1e-8)) for p in probs)

        # 1) 포탈이 이미 감지되면 클릭 시도 (클릭 쿨다운 준수)
        if portal is not None:
            if (now - self._last_click_mono) < self.click_cooldown_sec:
                return None
            action_idx = (0 if probs[0] >= probs[1] else 1) if deterministic else (0 if self._rng.random() < probs[0] else 1)
            if action_idx == 0:
                self._last_click_mono = now
                self.last_action = "click_portal"
                self._offer = None
                self._pending_return = {"at": now, "obs": obs, "action_idx": action_idx}
                return VisionPortalDecision(
                    action_type="click_portal",
                    portal_key=self.portal_key,
                    target_cx=portal.cx,
                    target_cy=portal.cy,
                    prob=round(probs[0], 4),
                    entropy=round(entropy, 4),
                    obs=tuple(obs),
                    reason="map_completed" if effective_done else "inventory_full",
                )
            self.last_action = "wait"
            self._last_click_mono = now
            return VisionPortalDecision(
                action_type="wait",
                portal_key=self.portal_key,
                prob=round(probs[1], 4),
                entropy=round(entropy, 4),
                obs=tuple(obs),
            )

        # 2) 포탈이 아직 없으면 안전 쿨다운(기본 12초) 확인 후 포탈 키 1회 개방
        if (now - self._last_open_mono) < self.open_cooldown_sec:
            return None
        action_idx = (0 if probs[0] >= probs[1] else 1) if deterministic else (0 if self._rng.random() < probs[0] else 1)
        if action_idx == 0:
            self._last_open_mono = now
            self._before_open_frame = frame_bgr.copy() if frame_bgr is not None else None
            self._offer = {"action": "open_portal", "at": now}
            self.last_action = "open_portal"
            return VisionPortalDecision(
                action_type="open_portal",
                portal_key=self.portal_key,
                prob=round(probs[0], 4),
                entropy=round(entropy, 4),
                obs=tuple(obs),
                reason="map_completed" if effective_done else "inventory_full",
            )
        self.last_action = "wait"
        self._last_open_mono = now
        return VisionPortalDecision(
            action_type="wait",
            portal_key=self.portal_key,
            prob=round(probs[1], 4),
            entropy=round(entropy, 4),
            obs=tuple(obs),
        )

    def snapshot(self) -> Dict[str, object]:
        return {
            "active": True,
            "decisions": int(self.decisions),
            "learns": int(self.learns),
            "portal_opens": int(self.portal_opens),
            "returns": int(self.returns),
            "last_reward": round(float(self.last_reward), 4),
            "last_action": str(self.last_action),
            "return_requested": bool(self.return_requested),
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
                and len(W) == NUM_PORTAL_ACTIONS
                and all(isinstance(row, list) and len(row) == PORTAL_OBS_DIM for row in W)
                and isinstance(b, list)
                and len(b) == NUM_PORTAL_ACTIONS
                and isinstance(V, list)
                and len(V) == PORTAL_OBS_DIM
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
                "portal_opens": int(self.portal_opens),
                "returns": int(self.returns),
                "last_reward": round(float(self.last_reward), 4),
                "last_action": str(self.last_action),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            for key, prior in self._prior_counts.items():
                payload[key] += prior
            fd, tmp = tempfile.mkstemp(prefix="portal_pol_", suffix=".tmp", dir=str(self.policy_dir))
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
