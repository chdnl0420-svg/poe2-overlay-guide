"""Isolated PPO combat reinforcement learning (ppo_combat_experiment) for POE2 field combat."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import secrets
import shutil
import tempfile
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

COMBAT_OBS_DIM = 6
COMBAT_ACTIONS: Tuple[str, ...] = (
    "attack_burst",
    "kite_attack",
    "dodge_evade",
    "flask_and_attack",
    "reposition",
)
COMBAT_ACTION_DIM = len(COMBAT_ACTIONS)
COMBAT_INPUT_SCHEMA = "combat_obs_v1"
COMBAT_ACTION_SCHEMA = "combat_act5_v1"
MAX_COMBAT_POLICY_BYTES = 65536

REWARD_ENEMY_KILLED = 0.30
REWARD_CLEAN_ATTACK = 0.08
REWARD_SURVIVE_DEFENSE = 0.15
PENALTY_HIT_TAKEN = -0.20
PENALTY_DEATH = -1.00
PENALTY_PASSIVE_HIT = -0.15


def _require(valid: bool, msg: str = "invalid combat RL state") -> None:
    if not valid:
        raise ValueError(msg)


def _finite_list(values: Sequence[Any], expected_len: int) -> List[float]:
    _require(isinstance(values, (list, tuple)) and len(values) == expected_len, "bad vector length")
    out: List[float] = []
    for x in values:
        _require(type(x) in (int, float) and math.isfinite(float(x)), "non-finite value")
        out.append(float(x))
    return out


def _softmax_masked(logits: Sequence[float], mask: Sequence[bool]) -> List[float]:
    legal = [logits[i] for i, ok in enumerate(mask) if ok]
    _require(bool(legal), "mask must allow at least one combat action")
    max_l = max(legal)
    exps = [math.exp(logits[i] - max_l) if mask[i] else 0.0 for i in range(len(logits))]
    total = sum(exps)
    _require(total > 0.0 and math.isfinite(total), "degenerate combat softmax")
    return [e / total for e in exps]


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    raw = json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class CombatStateFeatures:
    enemy_count: int
    enemy_dist_norm: float
    hp_ratio: float
    hp_drop: float
    mp_ratio: float
    since_attack_sec: float

    def to_vector(self) -> List[float]:
        return [
            round(min(max(0, int(self.enemy_count)), 5) / 5.0, 6),
            round(max(0.0, min(1.0, float(self.enemy_dist_norm))), 6),
            round(max(0.0, min(1.0, float(self.hp_ratio))), 6),
            round(max(0.0, min(1.0, float(self.hp_drop))), 6),
            round(max(0.0, min(1.0, float(self.mp_ratio))), 6),
            round(min(max(0.0, float(self.since_attack_sec)), 5.0) / 5.0, 6),
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enemy_count": int(self.enemy_count),
            "enemy_dist_norm": round(float(self.enemy_dist_norm), 4),
            "hp_ratio": round(float(self.hp_ratio), 4),
            "hp_drop": round(float(self.hp_drop), 4),
            "mp_ratio": round(float(self.mp_ratio), 4),
            "since_attack_sec": round(float(self.since_attack_sec), 3),
        }


@dataclass(frozen=True)
class CombatRLDecision:
    active: bool
    action: Optional[str] = None
    action_idx: int = -1
    prob: float = 0.0
    blocked_reason: Optional[str] = None


def extract_visual_combat_signal(
    prev_bgr: Any,
    curr_bgr: Any,
    *,
    hp_ratio: float,
    mp_ratio: float,
    prev_hp_ratio: Optional[float] = None,
    since_attack_sec: float = 5.0,
    model_attack_intent: bool = False,
) -> Dict[str, Any]:
    """구 몬스터 탐지기 없이 중앙 캐릭터/날개 제외 잔차 움직임 + 피격/HP + 신경망 의도로 순수 전투 신호를 추출한다."""
    import cv2
    import numpy as np

    hp_val = max(0.0, min(1.0, float(hp_ratio)))
    mp_val = max(0.0, min(1.0, float(mp_ratio)))
    hp_drop = max(0.0, float(prev_hp_ratio) - hp_val) if prev_hp_ratio is not None else 0.0
    aim_x, aim_y = 0.56, 0.44
    active_cells = 0
    peak_diff = 0.0
    bg_median = 0.0
    dist_norm = 0.55

    if (
        prev_bgr is not None
        and curr_bgr is not None
        and getattr(prev_bgr, "shape", None) == getattr(curr_bgr, "shape", None)
        and getattr(curr_bgr, "ndim", 0) == 3
    ):
        h, w = curr_bgr.shape[:2]
        y0, y1 = int(h * 0.14), int(h * 0.74)
        x0, x1 = int(w * 0.14), int(w * 0.86)
        a_bgr = cv2.resize(prev_bgr[y0:y1, x0:x1], (120, 72), interpolation=cv2.INTER_AREA)
        b_bgr = cv2.resize(curr_bgr[y0:y1, x0:x1], (120, 72), interpolation=cv2.INTER_AREA)
        a = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY)
        try:
            (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32))
            if not (math.isfinite(dx) and math.isfinite(dy) and resp > 0.08):
                dx, dy = 0.0, 0.0
        except Exception:
            dx, dy = 0.0, 0.0
        dx = max(-24.0, min(24.0, float(dx)))
        dy = max(-18.0, min(18.0, float(dy)))
        mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        warped_a = cv2.warpAffine(a, mat, (120, 72), borderMode=cv2.BORDER_REPLICATE)
        warped_a_bgr = cv2.warpAffine(a_bgr, mat, (120, 72), borderMode=cv2.BORDER_REPLICATE)
        diff = cv2.absdiff(warped_a, b)
        # Suppress translucent blue/cyan Tab overlay map lines so moving with Tab map open never causes empty-air attacks
        tab_blue_a = (warped_a_bgr[:, :, 0].astype(np.int16) - warped_a_bgr[:, :, 2].astype(np.int16) >= 22) & (warped_a_bgr[:, :, 0] >= 95)
        tab_blue_b = (b_bgr[:, :, 0].astype(np.int16) - b_bgr[:, :, 2].astype(np.int16) >= 22) & (b_bgr[:, :, 0] >= 95)
        diff[tab_blue_a | tab_blue_b] = 0
        # Ignore warped borders
        diff[:8, :] = 0
        diff[-8:, :] = 0
        diff[:, :10] = 0
        diff[:, -10:] = 0
        # Mask out central player body, wings, footsteps, and immediate cast VFX ellipse
        cv2.ellipse(diff, (60, 38), (24, 22), 0, 0, 360, 0, -1)

        bg_median = float(np.median(diff[8:-8, 10:-10]))
        rows, cols = 3, 4
        ch, cw = 72 // rows, 120 // cols
        best_score = 0.0
        best_rc = (1, 2)
        for r in range(rows):
            for c in range(cols):
                cell = diff[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
                score = float(np.percentile(cell, 92))
                if score >= 62.0 and score >= max(62.0, bg_median * 6.0):
                    active_cells += 1
                if score > best_score:
                    best_score = score
                    best_rc = (r, c)
        peak_diff = best_score
        if best_score >= 62.0:
            br, bc = best_rc
            aim_x = max(0.20, min(0.80, 0.14 + ((bc + 0.5) / cols) * 0.72))
            aim_y = max(0.20, min(0.68, 0.14 + ((br + 0.5) / rows) * 0.60))
            dist_norm = max(0.15, min(1.0, math.hypot(aim_x - 0.50, aim_y - 0.47) / 0.45))

    # Suppress self-projectile VFX feedback loop right after our own attack
    self_vfx_window = float(since_attack_sec) < 1.2
    # Localized strong motion (1..3 cells, not global camera parallax shaking >= 4 cells)
    strong_localized_motion = (not self_vfx_window) and (1 <= active_cells <= 3) and (peak_diff >= 62.0) and (peak_diff >= bg_median * 6.0)
    engaged = bool(
        hp_drop >= 0.015
        or bool(model_attack_intent)
        or strong_localized_motion
    )
    eff_count = active_cells if strong_localized_motion else (1 if engaged else 0)
    features = CombatStateFeatures(
        enemy_count=min(5, eff_count),
        enemy_dist_norm=round(float(dist_norm), 4),
        hp_ratio=round(hp_val, 4),
        hp_drop=round(hp_drop, 4),
        mp_ratio=round(mp_val, 4),
        since_attack_sec=round(max(0.0, float(since_attack_sec)), 3),
    )
    return {
        "engaged": engaged,
        "features": features,
        "aim_x": round(float(aim_x), 4),
        "aim_y": round(float(aim_y), 4),
        "peak_diff": round(float(peak_diff), 3),
        "bg_median": round(float(bg_median), 3),
        "active_cells": int(active_cells),
        "hp_drop": round(hp_drop, 4),
        "strong_localized_motion": bool(strong_localized_motion),
    }


class VisualMotionPersistenceTracker:
    """1프레임 파도 반짝임·그림자 노이즈를 걸러내고 연속 N프레임 이상 같은/인접 구역 움직임만 인정한다."""

    def __init__(self, required_frames: int = 3, max_shift: float = 0.22) -> None:
        self.required_frames = max(2, int(required_frames))
        self.max_shift = float(max_shift)
        self._streak: int = 0
        self._last_xy: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self._streak = 0
        self._last_xy = None

    def update(self, strong_motion: bool, aim_x: float, aim_y: float) -> bool:
        if not strong_motion:
            self._streak = 0
            self._last_xy = None
            return False
        if self._last_xy is not None:
            if abs(aim_x - self._last_xy[0]) <= self.max_shift and abs(aim_y - self._last_xy[1]) <= self.max_shift:
                self._streak += 1
            else:
                self._streak = 1
        else:
            self._streak = 1
        self._last_xy = (float(aim_x), float(aim_y))
        return self._streak >= self.required_frames


def estimate_xp_bar_fill_bgr(frame_bgr: Any) -> Optional[float]:
    """PoE2 최하단 경험치 바 영역의 밝은 채움 비율(0.0~1.0)을 순수 시각으로 측정한다."""
    if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3:
        return None
    h, w = frame_bgr.shape[:2]
    if h < 120 or w < 200:
        return None
    y0, y1 = max(0, int(h * 0.990)), h
    x0, x1 = int(w * 0.18), int(w * 0.82)
    strip = frame_bgr[y0:y1, x0:x1]
    if strip.size == 0:
        return None
    # Experience bar is golden/bright yellow-white along the bottom strip
    b = strip[:, :, 0].astype(float)
    g = strip[:, :, 1].astype(float)
    r = strip[:, :, 2].astype(float)
    lit = ((r + g) * 0.5 > 110.0) & (r > b + 20.0)
    return round(float(lit.mean()), 5)


def compute_combat_reward(
    *,
    action: str,
    prev_state: CombatStateFeatures,
    next_state: CombatStateFeatures,
    deaths_delta: int = 0,
    verified_combat: bool = True,
    xp_gained: bool = False,
) -> float:
    """Compute verified objective combat reward from observed transition."""
    reward = 0.0
    attacked = action in ("attack_burst", "kite_attack", "flask_and_attack")
    next_hp_drop = max(0.0, float(prev_state.hp_ratio) - float(next_state.hp_ratio))
    mana_spent = float(prev_state.mp_ratio) - float(next_state.mp_ratio)

    if not verified_combat:
        # Pure vision safety: NEVER award fake +0.30/+0.08 kill reward when a transient shimmer disappears
        # without any real combat evidence (HP hit or XP gain).
        if attacked and int(deaths_delta) <= 0:
            reward -= 0.15
        if int(deaths_delta) > 0:
            reward += PENALTY_DEATH
        return round(float(reward), 6)

    if attacked and int(deaths_delta) <= 0 and (
        xp_gained or int(prev_state.enemy_count) > int(next_state.enemy_count)
    ):
        reward += REWARD_ENEMY_KILLED
    if attacked and next_hp_drop < 0.08 and int(deaths_delta) <= 0:
        if (
            not xp_gained
            and int(prev_state.enemy_count) <= int(next_state.enemy_count)
            and prev_state.hp_drop < 0.015
            and next_hp_drop < 0.015
            and mana_spent > 0.01
        ):
            reward -= 0.15
        else:
            reward += REWARD_CLEAN_ATTACK
    if (
        action == "dodge_evade"
        and prev_state.hp_ratio > 0.72
        and prev_state.hp_drop <= 0.02
        and prev_state.enemy_dist_norm > 0.45
    ):
        reward -= 0.08
    if (
        action in ("dodge_evade", "flask_and_attack")
        and (prev_state.hp_ratio <= 0.65 or prev_state.hp_drop >= 0.08)
        and int(deaths_delta) <= 0
        and next_state.hp_ratio >= (prev_state.hp_ratio - 0.02)
    ):
        reward += REWARD_SURVIVE_DEFENSE
    if next_hp_drop >= 0.08:
        reward += PENALTY_HIT_TAKEN
    if int(deaths_delta) > 0:
        reward += PENALTY_DEATH
    if int(prev_state.enemy_count) > 0 and not attacked and next_hp_drop >= 0.08:
        reward += PENALTY_PASSIVE_HIT

    return round(float(reward), 6)


class CombatPolicyAgent:
    """Lightweight linear actor-critic PPO policy for 5-action POE2 combat."""

    def __init__(
        self,
        *,
        seed: Optional[int] = None,
        lr: float = 0.08,
        clip_eps: float = 0.2,
    ) -> None:
        self.obs_dim = COMBAT_OBS_DIM
        self.action_dim = COMBAT_ACTION_DIM
        self.lr = float(lr)
        self.clip_eps = float(clip_eps)
        self.rng = random.Random(seed if seed is not None else secrets.randbits(63))
        self.actor_weight: List[List[float]] = [
            [0.0 for _ in range(self.obs_dim)] for _ in range(self.action_dim)
        ]
        # Mild aggressive combat prior: favor attacking first, then adapt via real rewards
        self.actor_bias: List[float] = [0.35, 0.15, 0.0, 0.05, -0.10]
        self.critic_weight: List[float] = [0.0 for _ in range(self.obs_dim)]
        self.critic_bias: float = 0.0
        self.policy_id: str = self._compute_policy_id()

    def _compute_policy_id(self) -> str:
        raw = json.dumps(
            {
                "aw": self.actor_weight,
                "ab": self.actor_bias,
                "cw": self.critic_weight,
                "cb": self.critic_bias,
            },
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def _logits(self, obs: Sequence[float]) -> List[float]:
        return [
            self.actor_bias[a] + sum(self.actor_weight[a][i] * obs[i] for i in range(self.obs_dim))
            for a in range(self.action_dim)
        ]

    def value(self, obs: Sequence[float]) -> float:
        return self.critic_bias + sum(self.critic_weight[i] * obs[i] for i in range(self.obs_dim))

    def probabilities(self, obs: Sequence[float], mask: Sequence[bool]) -> List[float]:
        x = _finite_list(obs, self.obs_dim)
        _require(len(mask) == self.action_dim, "bad combat mask length")
        return _softmax_masked(self._logits(x), mask)

    def act(
        self,
        obs: Sequence[float],
        mask: Sequence[bool],
        *,
        greedy: bool = False,
    ) -> Tuple[int, float, List[float]]:
        probs = self.probabilities(obs, mask)
        if greedy:
            best_i = max((i for i, ok in enumerate(mask) if ok), key=lambda i: probs[i])
            return best_i, probs[best_i], probs
        r = self.rng.random()
        acc = 0.0
        chosen = next(i for i, ok in enumerate(mask) if ok)
        for i, p in enumerate(probs):
            if not mask[i]:
                continue
            acc += p
            chosen = i
            if r <= acc:
                break
        return chosen, probs[chosen], probs

    def update_step(
        self,
        obs: Sequence[float],
        mask: Sequence[bool],
        action_idx: int,
        old_prob: float,
        reward: float,
    ) -> Dict[str, float]:
        x = _finite_list(obs, self.obs_dim)
        _require(0 <= int(action_idx) < self.action_dim and mask[action_idx], "illegal combat action")
        _require(math.isfinite(float(reward)), "non-finite combat reward")

        probs_before = self.probabilities(x, mask)
        p_before = max(1e-6, probs_before[action_idx])
        v_pred = self.value(x)
        adv = float(reward) - v_pred
        # Preserve reward sign when advantage matches zero-centered initial critic
        if abs(adv) < 1e-6 and abs(float(reward)) > 1e-6:
            adv = float(reward)

        ratio = p_before / max(1e-6, float(old_prob))
        clipped = max(1.0 - self.clip_eps, min(1.0 + self.clip_eps, ratio))
        eff_adv = min(ratio * adv, clipped * adv) if adv >= 0.0 else max(ratio * adv, clipped * adv)
        policy_loss = -eff_adv * math.log(p_before)
        value_loss = 0.5 * ((float(reward) - v_pred) ** 2)

        # Policy gradient step: d log pi(a|s) / d logit_k = (1_{k==a} - pi(k|s))
        step = self.lr * max(-2.0, min(2.0, eff_adv))
        for k in range(self.action_dim):
            if not mask[k]:
                continue
            grad_k = (1.0 if k == action_idx else 0.0) - probs_before[k]
            self.actor_bias[k] = round(self.actor_bias[k] + step * grad_k, 8)
            for i in range(self.obs_dim):
                self.actor_weight[k][i] = round(self.actor_weight[k][i] + step * grad_k * x[i], 8)

        # Critic MSE update
        v_step = self.lr * 0.5 * max(-2.0, min(2.0, float(reward) - v_pred))
        self.critic_bias = round(self.critic_bias + v_step, 8)
        for i in range(self.obs_dim):
            self.critic_weight[i] = round(self.critic_weight[i] + v_step * x[i], 8)

        self.policy_id = self._compute_policy_id()
        probs_after = self.probabilities(x, mask)
        p_after = probs_after[action_idx]
        return {
            "prob_before": round(p_before, 6),
            "prob_after": round(p_after, 6),
            "policy_loss": round(policy_loss, 6),
            "value_loss": round(value_loss, 6),
        }

    def to_payload(self, model_hash: str) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "policy_version": 3,
            "input_schema": COMBAT_INPUT_SCHEMA,
            "action_schema": COMBAT_ACTION_SCHEMA,
            "model_hash": str(model_hash or "default"),
            "policy_id": self.policy_id,
            "actor_weight": self.actor_weight,
            "actor_bias": self.actor_bias,
            "critic_weight": self.critic_weight,
            "critic_bias": self.critic_bias,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        payload["sha256"] = _canonical_sha256(payload)
        return payload

    def load_payload(self, payload: Dict[str, Any]) -> bool:
        if not isinstance(payload, dict):
            return False
        if payload.get("input_schema") != COMBAT_INPUT_SCHEMA or payload.get("action_schema") != COMBAT_ACTION_SCHEMA:
            return False
        expected_sha = str(payload.get("sha256") or "")
        if not expected_sha or _canonical_sha256(payload) != expected_sha:
            return False
        aw = payload.get("actor_weight")
        ab = payload.get("actor_bias")
        cw = payload.get("critic_weight")
        cb = payload.get("critic_bias")
        if not (isinstance(aw, list) and len(aw) == self.action_dim):
            return False
        try:
            new_aw = [_finite_list(row, self.obs_dim) for row in aw]
            new_ab = _finite_list(ab, self.action_dim)
            new_cw = _finite_list(cw, self.obs_dim)
            _require(type(cb) in (int, float) and math.isfinite(float(cb)))
        except ValueError:
            return False
        self.actor_weight = new_aw
        self.actor_bias = new_ab
        self.critic_weight = new_cw
        self.critic_bias = float(cb)
        self.policy_id = self._compute_policy_id()
        return True


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    fd, tmp_name = tempfile.mkstemp(prefix=".combat_policy_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


class CombatRLRuntime:
    """Field-only PPO combat decision & online learning runtime."""

    def __init__(
        self,
        root: Path | str,
        *,
        model_hash: str = "default",
        seed: Optional[int] = None,
    ) -> None:
        self.root = Path(root)
        safe_hash = "".join(c for c in str(model_hash or "default") if c.isalnum() or c in ("_", "-"))[:64] or "default"
        self.model_hash = safe_hash
        self.exp_dir = self.root / "ppo_combat_experiment"
        self.policy_path = self.exp_dir / self.model_hash / "combat_policy.json"
        self.session_log_path = self.exp_dir / "session.jsonl"
        self.agent = CombatPolicyAgent(seed=seed)
        self._initial_policy_id = self.agent.policy_id
        self._load_existing_policy()
        self._initial_policy_id = self.agent.policy_id
        self._lock = Lock()
        self._pending: Optional[Tuple[CombatStateFeatures, List[float], List[bool], int, float]] = None
        self._decisions = 0
        self._learns = 0
        self._attacks = 0
        self._dodges = 0
        self._flasks = 0
        self._last_action: Optional[str] = None
        self._last_reward: Optional[float] = None
        self._last_before_prob: Optional[float] = None
        self._last_after_prob: Optional[float] = None

    def _load_existing_policy(self) -> None:
        try:
            if not self.policy_path.is_file():
                return
            if self.policy_path.stat().st_size > MAX_COMBAT_POLICY_BYTES:
                return
            data = json.loads(self.policy_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and int(data.get("policy_version", 1) or 1) < 3:
                old_ver = int(data.get("policy_version", 1) or 1)
                bak_path = self.policy_path.with_suffix(f".json.v{old_ver}.bak")
                if not bak_path.exists():
                    try:
                        shutil.copy2(self.policy_path, bak_path)
                    except OSError:
                        pass
                self.agent.actor_weight = [[0.0 for _ in range(self.agent.obs_dim)] for _ in range(self.agent.action_dim)]
                self.agent.actor_bias = [0.35, 0.15, 0.0, 0.05, -0.10]
                self.agent.critic_weight = [0.0 for _ in range(self.agent.obs_dim)]
                self.agent.critic_bias = 0.0
                self.agent.policy_id = self.agent._compute_policy_id()
                self._save_policy()
                return
            self.agent.load_payload(data)
        except Exception:
            pass

    def _save_policy(self) -> None:
        try:
            _atomic_write_json(self.policy_path, self.agent.to_payload(self.model_hash))
        except Exception:
            pass

    def _append_log(self, entry: Dict[str, Any]) -> None:
        try:
            self.session_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.session_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception:
            pass

    def decide(
        self,
        state: CombatStateFeatures,
        *,
        zone_kind: str,
        panel_open: bool = False,
        esc_pressed: bool = False,
        foreground_ok: bool = True,
        can_dodge: bool = True,
        can_flask: bool = True,
        greedy: bool = False,
        post_dodge_counter: bool = False,
    ) -> CombatRLDecision:
        """Select one of 5 combat actions ONLY in active field/combat zones with no UI panels."""
        with self._lock:
            if esc_pressed:
                self._pending = None
                return CombatRLDecision(active=False, blocked_reason="esc_pressed")
            if not foreground_ok:
                self._pending = None
                return CombatRLDecision(active=False, blocked_reason="foreground_lost")
            if panel_open:
                self._pending = None
                return CombatRLDecision(active=False, blocked_reason="panel_open")
            if zone_kind not in ("field", "combat"):
                self._pending = None
                return CombatRLDecision(active=False, blocked_reason="non_combat_zone")

            # Legal action mask
            # 0: attack_burst, 1: kite_attack, 2: dodge_evade, 3: flask_and_attack, 4: reposition
            low_hp_urgent = (0.05 <= state.hp_ratio <= 0.62) or (state.hp_drop >= 0.08)
            safe_ranged = (state.hp_ratio > 0.72 and state.hp_drop <= 0.02 and state.enemy_dist_norm > 0.45)
            mask = [
                True,
                True,
                bool(can_dodge and not safe_ranged and not post_dodge_counter),
                bool(can_flask and low_hp_urgent),
                bool(not post_dodge_counter),
            ]
            vec = state.to_vector()
            act_idx, prob, _probs = self.agent.act(vec, mask, greedy=greedy)
            action = COMBAT_ACTIONS[act_idx]
            self._pending = (state, vec, mask, act_idx, prob)
            self._decisions += 1
            self._last_action = action
            if action in ("attack_burst", "kite_attack", "flask_and_attack"):
                self._attacks += 1
            if action == "dodge_evade":
                self._dodges += 1
            if action == "flask_and_attack":
                self._flasks += 1
            return CombatRLDecision(active=True, action=action, action_idx=act_idx, prob=round(prob, 6))

    def observe_outcome(
        self,
        next_state: CombatStateFeatures,
        *,
        deaths_delta: int = 0,
        verified_combat: bool = True,
        xp_gained: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Evaluate previous combat decision, run PPO update, persist policy & session.jsonl."""
        with self._lock:
            if self._pending is None:
                return None
            prev_state, prev_vec, prev_mask, act_idx, old_prob = self._pending
            self._pending = None
            action = COMBAT_ACTIONS[act_idx]
            reward = compute_combat_reward(
                action=action,
                prev_state=prev_state,
                next_state=next_state,
                deaths_delta=deaths_delta,
                verified_combat=verified_combat,
                xp_gained=xp_gained,
            )
            stats = self.agent.update_step(prev_vec, prev_mask, act_idx, old_prob, reward)
            self._learns += 1
            self._last_reward = reward
            self._last_before_prob = stats["prob_before"]
            self._last_after_prob = stats["prob_after"]
            self._save_policy()
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_hash": self.model_hash,
                "action": action,
                "reward": reward,
                "prob_before": stats["prob_before"],
                "prob_after": stats["prob_after"],
                "policy_loss": stats["policy_loss"],
                "value_loss": stats["value_loss"],
                "policy_id": self.agent.policy_id,
                "state_features": prev_state.to_dict(),
            }
            self._append_log(entry)
            return entry

    def clear_pending(self) -> None:
        with self._lock:
            self._pending = None

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "decisions": self._decisions,
                "learns": self._learns,
                "attacks": self._attacks,
                "dodges": self._dodges,
                "flasks": self._flasks,
                "last_action": self._last_action,
                "last_reward": self._last_reward,
                "last_before_prob": self._last_before_prob,
                "last_after_prob": self._last_after_prob,
                "policy_changed": self.agent.policy_id != self._initial_policy_id,
                "policy_id": self.agent.policy_id,
                "policy_path": str(self.policy_path),
            }
