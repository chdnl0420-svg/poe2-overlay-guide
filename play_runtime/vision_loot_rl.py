"""순수 비전 AI 바닥 커런시·경로석 줍기 온라인 강화학습 정책 (play_runtime/vision_loot_rl.py).

- 예전 삭제된 로컬 봇 클릭 함수 없이, 화면에서 PoE2 바닥 드랍 아이템 이름표(어두운 박스 배경 +
  4면 선명한 컬러/고명도 테두리 + 밝은 글자 대비, HUD/버프/스킬바 제외)의 순수 시각 특징만 추출한다.
- 테두리가 없는 오브젝트 라벨(체크포인트·사다리·상자 등)은 4면 테두리 커버리지와 상·하단 직선 엣지로
  원천 배제한다.
- 비전투 상태(교전 중에는 전투 최우선)에서 아이템 라벨이 보이면 Softmax Actor-Critic 정책이
  [줍기 시도(pickup) / 무시하고 이동(skip)]을 선택하고, 클릭 후 0.6~1.0초 뒤 해당 위치의 라벨 소실
  여부로 환경 보상(+0.60 / -0.25)을 계산해 정책 가중치를 온라인 갱신·저장한다.
- 동일 좌표 연속 실패 시 쿨다운을 걸어 무한 헛클릭·제자리 멈춤을 원천 차단한다.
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


LOOT_ACTIONS: Tuple[str, ...] = ("pickup", "skip")
NUM_LOOT_ACTIONS = len(LOOT_ACTIONS)
LOOT_OBS_DIM = 6  # [dist_from_center, confidence, area_norm, border_cov, fail_norm, pickup_rate]
POLICY_VERSION = 1

REWARD_PICKUP_SUCCESS = 0.60
REWARD_PICKUP_FAIL = -0.25
REWARD_SKIP_NEUTRAL = -0.02

DEFAULT_VERIFY_MIN_SEC = 0.60
DEFAULT_VERIFY_MAX_SEC = 2.50
DEFAULT_FAIL_COOLDOWN_TRIGGER = 2
DEFAULT_FAIL_COOLDOWN_SEC = 18.0
DEFAULT_SAME_SPOT_RADIUS = 0.075


@dataclass
class GroundLootLabel:
    cx: float
    cy: float
    bw: int
    bh: int
    confidence: float
    dist_from_center: float
    border_cov: float
    edge_strength: float


@dataclass
class VisionLootDecision:
    action_idx: int
    action_name: str  # "pickup" or "skip"
    target_cx: float
    target_cy: float
    prob: float
    entropy: float
    obs: List[float]
    label: GroundLootLabel
    reason: str = "vision_loot_rl"


def detect_ground_loot_labels_bgr(frame_bgr: Optional[np.ndarray]) -> List[GroundLootLabel]:
    """960x576 정규화 게임 화면에서 4면 테두리가 선명한 PoE2 바닥 아이템 이름표만 순수 시각으로 추출한다.

    - 상단 버프바(y<0.10), 하단 HUD/구슬/스킬바(y>0.79), 좌우 가장자리(x<0.07 또는 x>0.93) 제외.
    - 어두운 배경 박스 + 밝은 글자 대비 + 4면 컬러/고명도 테두리(min_cov>=0.60, mean_cov>=0.72) +
      상·하단 선명한 직선 엣지(min>=115.0)를 모두 만족해야 포착하므로
      테두리 없는 체크포인트·사다리·상자 라벨 오탐을 원천 배제한다.
    """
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
    y0, y1 = int(h * 0.10), int(h * 0.79)
    x0, x1 = int(w * 0.07), int(w * 0.93)
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return []

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    # 1) 밝은 글자 주변의 어두운 배경 박스 후보 추출
    dark = (gray <= 38).astype(np.uint8) * 255
    bright = (gray >= 135).astype(np.uint8) * 255
    text_zone = cv2.dilate(bright, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 15)))
    dark_near_text = cv2.bitwise_and(dark, text_zone)
    box_mask = cv2.morphologyEx(
        dark_near_text,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (15, 13)),
    )
    box_mask = cv2.morphologyEx(
        box_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (11, 9)),
    )
    num, _labels, stats, _ = cv2.connectedComponentsWithStats(box_mask)
    rh, rw = roi.shape[:2]
    results: List[GroundLootLabel] = []

    def _side_border_cov(sl_bgr: np.ndarray, sl_hsv: np.ndarray, axis: int) -> float:
        if sl_bgr.size == 0:
            return 0.0
        b = sl_bgr[:, :, 0].astype(np.int16)
        g = sl_bgr[:, :, 1].astype(np.int16)
        r = sl_bgr[:, :, 2].astype(np.int16)
        chroma = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
        v = sl_hsv[:, :, 2]
        # 컬러 테두리(경로석 빨강·희귀 노랑·고유 주황·마법 파랑·젬 청록·커런시 금색) 또는 고명도 크림 테두리
        is_bdr = ((chroma >= 24) & (v >= 55)) | ((v >= 165) & (chroma >= 10))
        return float(is_bdr.any(axis=axis).mean())

    for i in range(1, num):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not (34 <= bw <= 260 and 13 <= bh <= 36):
            continue
        if bw < bh * 1.7:
            continue
        rect_fill = area / float(bw * bh)
        if rect_fill < 0.72:
            continue
        inner = gray[by + 2 : max(by + 3, by + bh - 2), bx + 3 : max(bx + 4, bx + bw - 3)]
        if inner.size == 0:
            continue
        text_r = float((inner >= 135).mean())
        dark_r = float((inner <= 45).mean())
        if text_r < 0.04 or dark_r < 0.35:
            continue

        ct = _side_border_cov(roi[max(0, by - 3) : min(rh, by + 1), bx : bx + bw], hsv[max(0, by - 3) : min(rh, by + 1), bx : bx + bw], 0)
        cb = _side_border_cov(roi[max(0, by + bh - 1) : min(rh, by + bh + 3), bx : bx + bw], hsv[max(0, by + bh - 1) : min(rh, by + bh + 3), bx : bx + bw], 0)
        cl = _side_border_cov(roi[by : by + bh, max(0, bx - 3) : min(rw, bx + 1)], hsv[by : by + bh, max(0, bx - 3) : min(rw, bx + 1)], 1)
        cr = _side_border_cov(roi[by : by + bh, max(0, bx + bw - 1) : min(rw, bx + bw + 3)], hsv[by : by + bh, max(0, bx + bw - 1) : min(rw, bx + bw + 3)], 1)
        min_cov = min(ct, cb, cl, cr)
        mean_cov = (ct + cb + cl + cr) * 0.25
        if min_cov < 0.60 or mean_cov < 0.72:
            continue

        top_edge = float(gy[max(0, by - 2) : min(rh, by + 2), bx : bx + bw].max(axis=0).mean())
        bot_edge = float(gy[max(0, by + bh - 2) : min(rh, by + bh + 2), bx : bx + bw].max(axis=0).mean())
        edge_strength = min(top_edge, bot_edge)
        if edge_strength < 115.0:
            continue

        cx = (x0 + bx + bw * 0.5) / float(w)
        cy = (y0 + by + bh * 0.5) / float(h)
        dist = math.hypot(cx - 0.50, cy - 0.48)
        conf = min(
            0.99,
            max(
                0.50,
                0.45 * mean_cov + 0.30 * min(1.0, edge_strength / 350.0) + 0.25 * min(1.0, text_r / 0.15),
            ),
        )
        results.append(
            GroundLootLabel(
                cx=round(cx, 4),
                cy=round(cy, 4),
                bw=bw,
                bh=bh,
                confidence=round(conf, 4),
                dist_from_center=round(dist, 4),
                border_cov=round(mean_cov, 4),
                edge_strength=round(edge_strength, 1),
            )
        )

    results.sort(key=lambda lbl: (lbl.dist_from_center, -lbl.confidence))
    return results


def has_ground_loot_near(
    labels: List[GroundLootLabel],
    cx: float,
    cy: float,
    radius: float = DEFAULT_SAME_SPOT_RADIUS,
) -> bool:
    """주어진 정규화 좌표 반경 내에 아이템 라벨이 아직 남아 있는지 반환한다."""
    for lbl in labels:
        if math.hypot(lbl.cx - cx, lbl.cy - cy) <= radius:
            return True
    return False


def _softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(max(-30.0, min(30.0, x - m))) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _policy_fingerprint(W: List[List[float]], b: List[float], V: List[float], vb: float) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({"W": W, "b": b, "V": V, "vb": vb}, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


class VisionLootPolicyRL:
    """순수 시각 바닥 아이템 줍기 온라인 Actor-Critic 강화학습 정책."""

    def __init__(
        self,
        root_path: Path,
        *,
        model_hash: str = "default",
        lr_actor: float = 0.08,
        lr_critic: float = 0.10,
        entropy_coef: float = 0.015,
        verify_min_sec: float = DEFAULT_VERIFY_MIN_SEC,
        verify_max_sec: float = DEFAULT_VERIFY_MAX_SEC,
        fail_cooldown_trigger: int = DEFAULT_FAIL_COOLDOWN_TRIGGER,
        fail_cooldown_sec: float = DEFAULT_FAIL_COOLDOWN_SEC,
        same_spot_radius: float = DEFAULT_SAME_SPOT_RADIUS,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.root_path = Path(root_path)
        clean_hash = (str(model_hash or "default").strip() or "default")[:16]
        self.model_hash = clean_hash
        _base_dir = self.root_path if self.root_path.name.lower() == "training" else (self.root_path / "training")
        self.policy_dir = _base_dir / "ppo_vision_loot" / clean_hash
        self.policy_path = self.policy_dir / "loot_policy.json"
        self._legacy_dup_policy_path = self.root_path / "training" / "ppo_vision_loot" / clean_hash / "loot_policy.json"
        self.lr_actor = float(lr_actor)
        self.lr_critic = float(lr_critic)
        self.entropy_coef = float(entropy_coef)
        self.verify_min_sec = float(verify_min_sec)
        self.verify_max_sec = float(verify_max_sec)
        self.fail_cooldown_trigger = max(1, int(fail_cooldown_trigger))
        self.fail_cooldown_sec = float(fail_cooldown_sec)
        self.same_spot_radius = float(same_spot_radius)
        self._rng = rng or random.Random()

        # 초기 정책: 바닥 아이템이 선명히 잡히면 우선 줍기(pickup)를 시도하도록 약한 선행 바이어스 부여
        self.W: List[List[float]] = [[0.0] * LOOT_OBS_DIM for _ in range(NUM_LOOT_ACTIONS)]
        self.b: List[float] = [0.45, -0.45]
        self.V: List[float] = [0.0] * LOOT_OBS_DIM
        self.vb: float = 0.0

        self.decisions: int = 0
        self.learns: int = 0
        self.pickups: int = 0
        self.attempts: int = 0
        self.skips: int = 0
        self.last_reward: float = 0.0
        self.last_action: str = ""
        self.policy_changed: bool = False
        self.consecutive_fails: int = 0

        self._pending: Optional[Dict[str, object]] = None
        self._spot_fails: Dict[Tuple[int, int], int] = {}
        self._spot_cooldown_until: Dict[Tuple[int, int], float] = {}
        self._last_attempt_mono: float = -999.0

        self._prior_counts = dict.fromkeys(("decisions", "learns", "pickups", "attempts", "skips"), 0)
        self._load()
        self._initial_fp = _policy_fingerprint(self.W, self.b, self.V, self.vb)

    def _spot_key(self, cx: float, cy: float) -> Tuple[int, int]:
        cell = max(0.03, self.same_spot_radius * 0.8)
        return (int(round(cx / cell)), int(round(cy / cell)))

    def _is_spot_on_cooldown(self, cx: float, cy: float, now: float) -> bool:
        expired = [k for k, until in self._spot_cooldown_until.items() if until <= now]
        for k in expired:
            self._spot_cooldown_until.pop(k, None)
            self._spot_fails.pop(k, None)
        key = self._spot_key(cx, cy)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                until = self._spot_cooldown_until.get((key[0] + dx, key[1] + dy), 0.0)
                if until > now:
                    return True
        return False

    def _spot_fail_count(self, cx: float, cy: float) -> int:
        key = self._spot_key(cx, cy)
        best = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                best = max(best, self._spot_fails.get((key[0] + dx, key[1] + dy), 0))
        return best

    def _build_obs(self, label: GroundLootLabel) -> List[float]:
        area_norm = min(1.0, float(label.bw * label.bh) / 3500.0)
        fail_norm = min(1.0, float(self._spot_fail_count(label.cx, label.cy)) / float(self.fail_cooldown_trigger))
        pickup_rate = float(self.pickups) / float(max(1, self.attempts))
        return [
            round(min(1.0, label.dist_from_center / 0.65), 4),
            round(label.confidence, 4),
            round(area_norm, 4),
            round(label.border_cov, 4),
            round(fail_norm, 4),
            round(pickup_rate, 4),
        ]

    def _probs(self, obs: List[float]) -> List[float]:
        logits = [
            sum(self.W[a][j] * obs[j] for j in range(LOOT_OBS_DIM)) + self.b[a]
            for a in range(NUM_LOOT_ACTIONS)
        ]
        return _softmax(logits)

    def _update(self, obs: List[float], action_idx: int, reward: float) -> None:
        probs = self._probs(obs)
        v_pred = sum(self.V[j] * obs[j] for j in range(LOOT_OBS_DIM)) + self.vb
        adv = float(reward) - v_pred
        for a in range(NUM_LOOT_ACTIONS):
            p_a = probs[a]
            grad_log = (1.0 - p_a) if a == action_idx else (-p_a)
            # 엔트로피 보너스 항으로 정책이 한쪽으로 완전히 굳지 않게 유지
            ent_grad = -p_a * (math.log(max(p_a, 1e-8)) + 1.0)
            step = self.lr_actor * (adv * grad_log + self.entropy_coef * ent_grad)
            for j in range(LOOT_OBS_DIM):
                self.W[a][j] = max(-4.0, min(4.0, self.W[a][j] + step * obs[j]))
            self.b[a] = max(-3.0, min(3.0, self.b[a] + step))
        for j in range(LOOT_OBS_DIM):
            self.V[j] = max(-4.0, min(4.0, self.V[j] + self.lr_critic * adv * obs[j]))
        self.vb = max(-3.0, min(3.0, self.vb + self.lr_critic * adv))
        self.learns += 1
        self.last_reward = round(float(reward), 4)
        self.policy_changed = _policy_fingerprint(self.W, self.b, self.V, self.vb) != self._initial_fp
        self._save()

    def acknowledge(self, action: str, *, now_mono: float) -> bool:
        pending = self._pending
        if not pending or action != pending.get("action", "pickup") or "ack" in pending:
            return False
        if not 0 <= now_mono - pending["at"] < self.verify_max_sec:
            return False
        pending["ack"] = now_mono
        self.decisions += 1
        self.attempts += 1
        return True

    def observe_outcome(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        now_mono: Optional[float] = None,
        detected_labels: Optional[List[GroundLootLabel]] = None,
        camera_stable: bool = False,
        inventory_delta: Optional[int] = None,
    ) -> Optional[float]:
        if self._pending is None:
            return None
        now = time.monotonic() if now_mono is None else float(now_mono)
        sent_at = float(self._pending.get("ack", self._pending["at"]))
        elapsed = now - sent_at
        if elapsed < self.verify_min_sec:
            return None

        pending = self._pending
        self._pending = None
        cx = float(pending["cx"])
        cy = float(pending["cy"])
        obs = list(pending["obs"])  # type: ignore[arg-type]
        action_idx = int(pending["action_idx"])

        if "ack" not in pending or not self.verify_min_sec <= elapsed <= self.verify_max_sec:
            return None
        if camera_stable is not True or type(inventory_delta) is not int:
            return None
        if detected_labels is None and (frame_bgr is None or frame_bgr.ndim != 3
                                        or frame_bgr.shape[0] < 160 or frame_bgr.shape[1] < 240):
            return None

        labels = detected_labels if detected_labels is not None else detect_ground_loot_labels_bgr(frame_bgr)
        still_present = has_ground_loot_near(labels, cx, cy, radius=self.same_spot_radius)
        if inventory_delta != (0 if still_present else 1):
            return None
        key = self._spot_key(cx, cy)
        if not still_present:
            self.pickups += 1
            self.consecutive_fails = 0
            self._spot_fails.pop(key, None)
            self._spot_cooldown_until.pop(key, None)
            reward = REWARD_PICKUP_SUCCESS
        else:
            fails = self._spot_fails.get(key, 0) + 1
            self._spot_fails[key] = fails
            self.consecutive_fails += 1
            if fails >= self.fail_cooldown_trigger:
                self._spot_cooldown_until[key] = now + self.fail_cooldown_sec
            reward = REWARD_PICKUP_FAIL

        self._update(obs, action_idx, reward)
        return reward

    def decide(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        combat_engaged: bool = False,
        now_mono: Optional[float] = None,
        detected_labels: Optional[List[GroundLootLabel]] = None,
        min_attempt_interval_sec: float = 0.85,
        deterministic: bool = False,
    ) -> Optional[VisionLootDecision]:
        """비전투 상태에서 바닥 아이템 라벨을 포착하면 [pickup / skip] 결정을 내린다."""
        if combat_engaged:
            return None
        now = time.monotonic() if now_mono is None else float(now_mono)
        # 이미 직전 줍기 시도 결과를 기다리는 중이면 중복 클릭 차단
        if self._pending is not None:
            return None
        if (now - self._last_attempt_mono) < float(min_attempt_interval_sec):
            return None

        labels = detected_labels if detected_labels is not None else detect_ground_loot_labels_bgr(frame_bgr)
        eligible = [lbl for lbl in labels if not self._is_spot_on_cooldown(lbl.cx, lbl.cy, now)]
        if not eligible:
            return None

        target = eligible[0]
        obs = self._build_obs(target)
        probs = self._probs(obs)
        entropy = -sum(p * math.log(max(p, 1e-8)) for p in probs)
        if deterministic:
            action_idx = 0 if probs[0] >= probs[1] else 1
        else:
            action_idx = 0 if self._rng.random() < probs[0] else 1

        action_name = LOOT_ACTIONS[action_idx]
        self.last_action = action_name

        if action_name == "pickup":
            self._last_attempt_mono = now
            self._pending = {
                "at": now,
                "cx": target.cx,
                "cy": target.cy,
                "obs": obs,
                "action_idx": action_idx,
            }
        else:
            self._last_attempt_mono = now

        return VisionLootDecision(
            action_idx=action_idx,
            action_name=action_name,
            target_cx=target.cx,
            target_cy=target.cy,
            prob=round(probs[action_idx], 4),
            entropy=round(entropy, 4),
            obs=obs,
            label=target,
        )

    def snapshot(self) -> Dict[str, object]:
        return {
            "active": True,
            "decisions": int(self.decisions),
            "learns": int(self.learns),
            "pickups": int(self.pickups),
            "attempts": int(self.attempts),
            "skips": int(self.skips),
            "last_reward": round(float(self.last_reward), 4),
            "last_action": str(self.last_action),
            "policy_changed": bool(self.policy_changed),
            "policy_path": str(self.policy_path),
            "model_hash": str(self.model_hash),
        }

    def _load(self) -> None:
        src = self.policy_path
        if not src.is_file() and getattr(self, "_legacy_dup_policy_path", None) is not None and self._legacy_dup_policy_path.is_file():
            src = self._legacy_dup_policy_path
        if not src.is_file():
            return
        try:
            raw = json.loads(src.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            if int(raw.get("policy_version", 0)) != POLICY_VERSION:
                return
            W = raw.get("W")
            b = raw.get("b")
            V = raw.get("V")
            vb = raw.get("vb")
            if (
                isinstance(W, list)
                and len(W) == NUM_LOOT_ACTIONS
                and all(isinstance(row, list) and len(row) == LOOT_OBS_DIM for row in W)
                and isinstance(b, list)
                and len(b) == NUM_LOOT_ACTIONS
                and isinstance(V, list)
                and len(V) == LOOT_OBS_DIM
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
                "pickups": int(self.pickups),
                "attempts": int(self.attempts),
                "skips": int(self.skips),
                "last_reward": round(float(self.last_reward), 4),
                "last_action": str(self.last_action),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            for key, prior in self._prior_counts.items():
                payload[key] += prior
            fd, tmp = tempfile.mkstemp(prefix="loot_pol_", suffix=".tmp", dir=str(self.policy_dir))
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
