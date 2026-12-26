"""순수 비전 AI 자율 이동·탐색 온라인 PPO/REINFORCE 정책 (play_runtime/vision_move_rl.py).

- 규칙 기반 길찾기(A*)나 고정 8방향 순환 없이, 화면 시각 특징(배경 모션, 정지 연쇄, 4사분면 시각 밀도,
  직전 행동의 막힘 여부)을 입력받아 8방향 이동 확률 분포(Softmax Actor-Critic)에서 스스로 행동을 샘플링한다.
- 실행 후 다음 프레임의 실제 화면 변위(시각적 전진/탈출 여부)로 즉각 환경 보상을 계산해 정책 가중치를
  온라인으로 갱신하고, `training/ppo_vision_move/<모델해시>/move_policy.json`에 원자적으로 저장한다.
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


VISION_MOVE_ACTIONS: Tuple[str, ...] = (
    "move_up",
    "move_up+move_right",
    "move_right",
    "move_down+move_right",
    "move_down",
    "move_down+move_left",
    "move_left",
    "move_up+move_left",
)
NUM_MOVE_ACTIONS = len(VISION_MOVE_ACTIONS)
OBS_DIM = 14  # 4-quadrant edge density (4) + flow (2) + static_norm (1) + last_action_blocked (1) + last_dir_sin/cos (2) + 4-quadrant brightness (4)
POLICY_VERSION = 1

ACTION_DIR_UNIT: Tuple[Tuple[float, float], ...] = (
    (0.0, -1.0),
    (0.7071, -0.7071),
    (1.0, 0.0),
    (0.7071, 0.7071),
    (0.0, 1.0),
    (-0.7071, 0.7071),
    (-1.0, 0.0),
    (-0.7071, -0.7071),
)


@dataclass
class VisionMoveDecision:
    action_idx: int
    action_name: str
    keys: List[str]
    prob: float
    entropy: float
    obs: List[float]
    reason: str = "vision_move_rl"


def extract_visual_move_obs(
    frame_bgr: np.ndarray,
    *,
    flow_dx: float = 0.0,
    flow_dy: float = 0.0,
    static_streak: int = 0,
    last_action_idx: int = -1,
    last_blocked: bool = False,
) -> List[float]:
    """960x576 게임 화면의 중앙 시야 영역에서 14차원 순수 시각 특징 벡터를 추출한다."""
    if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3:
        return [0.0] * OBS_DIM
    h, w = frame_bgr.shape[:2]
    y0, y1 = int(h * 0.14), int(h * 0.78)
    x0, x1 = int(w * 0.12), int(w * 0.88)
    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return [0.0] * OBS_DIM
    small = cv2.resize(roi, (64, 40), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 120)
    mh, mw = gray.shape[0] // 2, gray.shape[1] // 2
    quads_e = (
        edges[:mh, :mw],
        edges[:mh, mw:],
        edges[mh:, :mw],
        edges[mh:, mw:],
    )
    quads_g = (
        gray[:mh, :mw],
        gray[:mh, mw:],
        gray[mh:, :mw],
        gray[mh:, mw:],
    )
    e_feats = [round(float(q.mean()) / 255.0, 4) for q in quads_e]
    g_feats = [round(float(q.mean()) / 255.0, 4) for q in quads_g]
    fx = max(-1.0, min(1.0, float(flow_dx) / 16.0))
    fy = max(-1.0, min(1.0, float(flow_dy) / 16.0))
    st = max(0.0, min(1.0, float(static_streak) / 10.0))
    blk = 1.0 if last_blocked else 0.0
    if 0 <= last_action_idx < NUM_MOVE_ACTIONS:
        ux, uy = ACTION_DIR_UNIT[last_action_idx]
    else:
        ux, uy = 0.0, 0.0
    return e_feats + [round(fx, 4), round(fy, 4), round(st, 4), blk, round(ux, 4), round(uy, 4)] + g_feats


def measure_frame_motion_mag(prev_bgr: Optional[np.ndarray], curr_bgr: Optional[np.ndarray]) -> Tuple[float, float, float]:
    """두 연속 프레임 간 중앙 월드 배경의 시각적 변위(dx, dy, mag)를 phaseCorrelate + 픽셀 차이로 실측한다."""
    if (
        prev_bgr is None
        or curr_bgr is None
        or getattr(prev_bgr, "shape", None) != getattr(curr_bgr, "shape", None)
        or getattr(curr_bgr, "ndim", 0) != 3
    ):
        return 0.0, 0.0, 0.0
    h, w = curr_bgr.shape[:2]
    y0, y1 = int(h * 0.16), int(h * 0.74)
    x0, x1 = int(w * 0.18), int(w * 0.82)
    a = cv2.resize(cv2.cvtColor(prev_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (160, 96), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cv2.cvtColor(curr_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (160, 96), interpolation=cv2.INTER_AREA)
    diff_mean = float(cv2.absdiff(a, b).mean())
    try:
        (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32))
        if not (math.isfinite(dx) and math.isfinite(dy) and resp > 0.05):
            dx, dy = 0.0, 0.0
    except Exception:
        dx, dy = 0.0, 0.0
    shift_mag = math.hypot(dx, dy)
    # Combine phase-correlation shift with mean luminance change so true character movement registers reliably
    effective_mag = max(shift_mag, diff_mean * 0.45 if diff_mean >= 3.5 else 0.0)
    return float(dx), float(dy), float(effective_mag)


def extract_scene_fingerprint(frame_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """중앙 시야에서 16x10 저해상도 대비-정규화 시각 지문을 추출한다 (어두운 맵에서도 새 구역 변화를 민감하게 포착)."""
    if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    if h < 120 or w < 200:
        return None
    roi = frame_bgr[int(h * 0.16) : int(h * 0.74), int(w * 0.16) : int(w * 0.84)]
    if roi.size == 0:
        return None
    small = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (16, 10), interpolation=cv2.INTER_AREA).astype(np.float32)
    flat = (small / 255.0).ravel()
    # Combine absolute luminance (50%) + contrast-normalized structure (50%) so dark maps still distinguish new areas cleanly
    std = float(flat.std())
    if std > 0.015:
        norm = np.clip((flat - float(flat.mean())) / (std * 3.0) + 0.5, 0.0, 1.0)
        return (0.5 * flat + 0.5 * norm).astype(np.float32)
    return flat


def compute_move_reward(
    motion_mag: float,
    *,
    was_static: bool = False,
    static_streak: int = 0,
    repeated_blocked_action: bool = False,
    novelty_dist: Optional[float] = None,
    combat_engaged: bool = False,
    map_completed: bool = False,
    just_escaped_block: bool = False,
) -> float:
    """환경 시각 변화 실측 + 새 구역 탐험/재방문 판별 기반 순수 강화학습 보상."""
    if motion_mag >= 4.0:
        base = 0.75 if was_static else 0.40
    elif motion_mag >= 2.0:
        base = 0.35 if was_static else 0.20
    else:
        penalty = -0.45
        if repeated_blocked_action:
            penalty -= 0.25
        if static_streak >= 4:
            penalty -= 0.10
        return max(-1.0, penalty)

    # 교전·보스 중이거나 지도 완료 상태에서는 탐험 보상·재방문 감점을 0으로 중지한다.
    if novelty_dist is not None and not combat_engaged and not map_completed:
        if novelty_dist >= 0.095:
            # 새로 열린 안 가본 구역 진입 -> 탐험 보상 가점
            base += 0.30
        elif novelty_dist <= 0.048 and not just_escaped_block and not was_static:
            # 막다른 길 탈출 직후 뒤돌아 나올 때는 감점 면제; 일반 빈 방 맴돌기만 -0.12 완화 감점
            base -= 0.12
    return max(-1.0, min(1.0, round(float(base), 4)))


def _softmax(logits: List[float], temperature: float = 1.0) -> List[float]:
    t = max(0.2, float(temperature))
    scaled = [x / t for x in logits]
    m = max(scaled)
    exps = [math.exp(max(-30.0, min(30.0, x - m))) for x in scaled]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp_name, str(path))
    except Exception:
        try:
            Path(tmp_name).unlink(missing_ok=True)
        except Exception:
            pass
        raise


class VisionMovePolicyRL:
    """시각 특징 기반 8방향 자율 이동 Softmax Actor-Critic 온라인 강화학습기."""

    def __init__(
        self,
        training_root: Path,
        *,
        model_hash: str = "default",
        lr: float = 0.12,
        critic_lr: float = 0.08,
        entropy_bonus: float = 0.02,
        seed: Optional[int] = None,
    ) -> None:
        self.training_root = Path(training_root)
        self.model_hash = str(model_hash or "default")
        self.lr = float(lr)
        self.critic_lr = float(critic_lr)
        self.entropy_bonus = float(entropy_bonus)
        self._rng = random.Random(seed)
        self.policy_dir = self.training_root / "ppo_vision_move" / self.model_hash
        self.policy_path = self.policy_dir / "move_policy.json"
        self.log_path = self.training_root / "ppo_vision_move" / "session.jsonl"

        self.weights: List[List[float]] = [[0.0] * OBS_DIM for _ in range(NUM_MOVE_ACTIONS)]
        self.bias: List[float] = [0.0] * NUM_MOVE_ACTIONS
        self.critic_w: List[float] = [0.0] * OBS_DIM
        self.critic_b: float = 0.0

        self.decisions: int = 0
        self.learns: int = 0
        self.escape_successes: int = 0
        self.novelty_discoveries: int = 0
        self.revisit_penalties: int = 0
        self.last_novelty: float = 0.0
        self.policy_changed: bool = False
        self.last_action: str = ""
        self.last_reward: float = 0.0
        self.last_motion_mag: float = 0.0
        self.last_probs: List[float] = [1.0 / NUM_MOVE_ACTIONS] * NUM_MOVE_ACTIONS

        self._pending: Optional[VisionMoveDecision] = None
        self._pending_was_static: bool = False
        self._last_action_idx: int = -1
        self._last_blocked: bool = False
        self._recent_blocked_counts: List[int] = [0] * NUM_MOVE_ACTIONS
        self._visited_fingerprints: List[np.ndarray] = []
        self._hold_action_idx: int = -1
        self._hold_until_mono: float = 0.0
        self._hold_duration_sec: float = 1.25
        self._policy_sha: str = ""

        self._load()

    def _compute_sha(self) -> str:
        raw = json.dumps(
            {
                "v": POLICY_VERSION,
                "w": [[round(x, 6) for x in row] for row in self.weights],
                "b": [round(x, 6) for x in self.bias],
                "cw": [round(x, 6) for x in self.critic_w],
                "cb": round(self.critic_b, 6),
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _load(self) -> None:
        if not self.policy_path.is_file():
            self._policy_sha = self._compute_sha()
            return
        try:
            data = json.loads(self.policy_path.read_text(encoding="utf-8"))
            if int(data.get("version", 0)) != POLICY_VERSION:
                self._policy_sha = self._compute_sha()
                return
            w = data.get("weights")
            b = data.get("bias")
            cw = data.get("critic_w")
            cb = data.get("critic_b", 0.0)
            if (
                isinstance(w, list)
                and len(w) == NUM_MOVE_ACTIONS
                and all(isinstance(r, list) and len(r) == OBS_DIM for r in w)
                and isinstance(b, list)
                and len(b) == NUM_MOVE_ACTIONS
                and isinstance(cw, list)
                and len(cw) == OBS_DIM
            ):
                self.weights = [[float(v) for v in r] for r in w]
                self.bias = [float(v) for v in b]
                self.critic_w = [float(v) for v in cw]
                self.critic_b = float(cb)
                expected = str(data.get("sha256") or "")
                actual = self._compute_sha()
                if expected and expected != actual:
                    # Corrupted payload: reset cleanly
                    self.weights = [[0.0] * OBS_DIM for _ in range(NUM_MOVE_ACTIONS)]
                    self.bias = [0.0] * NUM_MOVE_ACTIONS
                    self.critic_w = [0.0] * OBS_DIM
                    self.critic_b = 0.0
                    self._policy_sha = self._compute_sha()
                else:
                    self._policy_sha = actual
        except Exception:
            self._policy_sha = self._compute_sha()

    def _save(self) -> None:
        self._policy_sha = self._compute_sha()
        payload = {
            "version": POLICY_VERSION,
            "model_hash": self.model_hash,
            "weights": self.weights,
            "bias": self.bias,
            "critic_w": self.critic_w,
            "critic_b": self.critic_b,
            "decisions": self.decisions,
            "learns": self.learns,
            "escape_successes": self.escape_successes,
            "sha256": self._policy_sha,
            "updated_at": time.time(),
        }
        _atomic_write_json(self.policy_path, payload)

    def _logits(self, obs: List[float]) -> List[float]:
        out: List[float] = []
        for a in range(NUM_MOVE_ACTIONS):
            row = self.weights[a]
            val = self.bias[a]
            for i in range(OBS_DIM):
                val += row[i] * obs[i]
            # Soft penalty on repeatedly blocked directions in the current episode so exploration escapes naturally
            val -= 0.55 * float(self._recent_blocked_counts[a])
            out.append(max(-8.0, min(8.0, val)))
        return out

    def _value(self, obs: List[float]) -> float:
        val = self.critic_b
        for i in range(OBS_DIM):
            val += self.critic_w[i] * obs[i]
        return max(-5.0, min(5.0, val))

    def decide(
        self,
        frame_bgr: np.ndarray,
        *,
        flow_dx: float = 0.0,
        flow_dy: float = 0.0,
        static_streak: int = 0,
        allowed_keys: Optional[set] = None,
    ) -> VisionMoveDecision:
        obs = extract_visual_move_obs(
            frame_bgr,
            flow_dx=flow_dx,
            flow_dy=flow_dy,
            static_streak=static_streak,
            last_action_idx=self._last_action_idx,
            last_blocked=self._last_blocked,
        )
        logits = self._logits(obs)
        # Higher temperature when stuck so the AI explores alternative open directions probabilistically
        temp = 1.25 if static_streak >= 3 else 1.0
        probs = _softmax(logits, temperature=temp)
        if allowed_keys is not None:
            masked = []
            for idx, name in enumerate(VISION_MOVE_ACTIONS):
                ks = name.split("+")
                masked.append(probs[idx] if all(k in allowed_keys for k in ks) else 0.0)
            s = sum(masked)
            if s > 0.0:
                probs = [p / s for p in masked]
        entropy = -sum(p * math.log(max(p, 1e-9)) for p in probs if p > 0.0)
        now_m = time.monotonic()
        # Standard RL action-repeat momentum: keep pushing in the AI-chosen direction for ~1.25s unless blocked/static
        can_keep_hold = (
            0 <= self._hold_action_idx < NUM_MOVE_ACTIONS
            and now_m < self._hold_until_mono
            and not self._last_blocked
            and static_streak < 2
            and probs[self._hold_action_idx] > 0.0
        )
        if can_keep_hold:
            chosen = self._hold_action_idx
        else:
            r = self._rng.random()
            acc = 0.0
            chosen = NUM_MOVE_ACTIONS - 1
            for idx, p in enumerate(probs):
                acc += p
                if r <= acc:
                    chosen = idx
                    break
            self._hold_action_idx = chosen
            self._hold_until_mono = now_m + self._hold_duration_sec
        action_name = VISION_MOVE_ACTIONS[chosen]
        keys = action_name.split("+")
        dec = VisionMoveDecision(
            action_idx=chosen,
            action_name=action_name,
            keys=keys,
            prob=float(probs[chosen]),
            entropy=float(entropy),
            obs=obs,
        )
        self._pending = dec
        self._pending_was_static = bool(static_streak >= 3)
        self.decisions += 1
        self.last_action = action_name
        self.last_probs = [round(p, 4) for p in probs]
        return dec

    def reset_exploration_memory(self) -> None:
        """구역/층 전환 성공 시 이전 층의 방문 시각 지문과 재방문 카운트를 초기화한다."""
        self._visited_fingerprints.clear()
        self.revisit_penalties = 0
        self.last_novelty = 0.0

    def _score_novelty(self, frame_bgr: Optional[np.ndarray]) -> Optional[float]:
        fp = extract_scene_fingerprint(frame_bgr)
        if fp is None:
            return None
        if not self._visited_fingerprints:
            self._visited_fingerprints.append(fp)
            return None
        min_dist = min(float(np.abs(fp - prev).mean()) for prev in self._visited_fingerprints)
        # Only append sufficiently distinct snapshots to keep rolling memory of 30 recent scenes
        if min_dist >= 0.075:
            self._visited_fingerprints.append(fp)
            if len(self._visited_fingerprints) > 30:
                self._visited_fingerprints.pop(0)
        return round(min_dist, 4)

    def observe_outcome(
        self,
        motion_mag: float,
        *,
        static_streak: int = 0,
        frame_bgr: Optional[np.ndarray] = None,
        combat_engaged: bool = False,
        map_completed: bool = False,
    ) -> Optional[float]:
        dec = self._pending
        if dec is None:
            return None
        self._pending = None
        a_idx = dec.action_idx
        obs = dec.obs
        was_blocked = motion_mag < 2.0
        just_escaped_block = (not was_blocked) and bool(self._last_blocked or self._pending_was_static)
        repeated_blocked = was_blocked and (self._last_action_idx == a_idx and self._last_blocked)
        exploration_allowed = (not combat_engaged) and (not map_completed)
        novelty_dist = (
            self._score_novelty(frame_bgr)
            if (exploration_allowed and frame_bgr is not None and not was_blocked)
            else None
        )
        if novelty_dist is not None:
            self.last_novelty = novelty_dist
            if novelty_dist >= 0.095:
                self.novelty_discoveries += 1
            elif novelty_dist <= 0.048 and not just_escaped_block:
                self.revisit_penalties += 1
        reward = compute_move_reward(
            motion_mag,
            was_static=self._pending_was_static,
            static_streak=static_streak,
            repeated_blocked_action=repeated_blocked,
            novelty_dist=novelty_dist,
            combat_engaged=combat_engaged,
            map_completed=map_completed,
            just_escaped_block=just_escaped_block,
        )
        if was_blocked:
            self._recent_blocked_counts[a_idx] = min(6, self._recent_blocked_counts[a_idx] + 1)
            # Break action-repeat momentum immediately when blocked by a wall
            self._hold_until_mono = 0.0
        else:
            # Successful movement clears short-term local wall blocks and counts as escape if previously static
            self._recent_blocked_counts = [max(0, c - 1) for c in self._recent_blocked_counts]
            self._recent_blocked_counts[a_idx] = 0
            if self._pending_was_static:
                self.escape_successes += 1

        self._last_action_idx = a_idx
        self._last_blocked = was_blocked
        self.last_reward = round(float(reward), 4)
        self.last_motion_mag = round(float(motion_mag), 4)

        # Actor-Critic online policy gradient update
        before_sha = self._policy_sha
        probs_before = _softmax(self._logits(obs))
        value = self._value(obs)
        advantage = max(-1.5, min(1.5, reward - value))

        for k in range(NUM_MOVE_ACTIONS):
            grad_logit = (1.0 if k == a_idx else 0.0) - probs_before[k]
            step = self.lr * advantage * grad_logit
            self.bias[k] = max(-4.0, min(4.0, self.bias[k] + step))
            row = self.weights[k]
            for i in range(OBS_DIM):
                row[i] = max(-3.0, min(3.0, row[i] + step * obs[i]))

        # Critic update
        td_err = reward - value
        self.critic_b = max(-3.0, min(3.0, self.critic_b + self.critic_lr * td_err))
        for i in range(OBS_DIM):
            self.critic_w[i] = max(-3.0, min(3.0, self.critic_w[i] + self.critic_lr * td_err * obs[i]))

        self.learns += 1
        self._save()
        if self._policy_sha != before_sha:
            self.policy_changed = True

        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "ts": time.time(),
                            "action": dec.action_name,
                            "motion_mag": round(float(motion_mag), 3),
                            "reward": round(float(reward), 4),
                            "advantage": round(float(advantage), 4),
                            "prob_before": round(float(probs_before[a_idx]), 4),
                            "entropy": round(float(dec.entropy), 4),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        except Exception:
            pass
        return reward

    def clear_pending(self) -> None:
        self._pending = None

    def snapshot(self) -> Dict[str, object]:
        return {
            "active": True,
            "decisions": self.decisions,
            "learns": self.learns,
            "escape_successes": self.escape_successes,
            "novelty_discoveries": self.novelty_discoveries,
            "revisit_penalties": self.revisit_penalties,
            "last_novelty": self.last_novelty,
            "last_action": self.last_action,
            "last_reward": self.last_reward,
            "last_motion_mag": self.last_motion_mag,
            "policy_changed": self.policy_changed,
            "policy_path": str(self.policy_path),
            "model_hash": self.model_hash,
        }
