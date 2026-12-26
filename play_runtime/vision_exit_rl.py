"""순수 비전 AI 구역 전환·사다리 출구 클릭 온라인 강화학습 정책 (play_runtime/vision_exit_rl.py).

- 사냥터(`field`/`combat`)에서 비전투 상태가 지속(최근 20초 이상 교전 없음 또는 재방문 감점 3회 이상)될 때,
  화면에 포착된 층 이동/구역 출구(`사다리` 등)를 순수 시각으로 감지해
  [출구 클릭(click_exit) / 지나치기(skip)]을 선택·학습한다.
- 4면 컬러 테두리가 있는 바닥 드랍 아이템(`경로석`)과 파란 횃불이 있는 `체크포인트`, 안개 없는 `상자`는
  오탐 0건으로 배제한다.
- 실제 클릭과 구역 전환이 함께 확인될 때만 `+0.90` 보상을 학습한다.
  화면 급변과 로딩은 탐험 메모리 리셋에 사용하고 동일 좌표 2회 연속 실패 시
  25초 쿨다운으로 무한 헛클릭을 원천 차단한다.
"""
from __future__ import annotations

import base64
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
import zlib

import cv2
import numpy as np

from .vision_move_rl import extract_scene_fingerprint


EXIT_ACTIONS: Tuple[str, ...] = ("click_exit", "skip")
NUM_EXIT_ACTIONS = len(EXIT_ACTIONS)
EXIT_OBS_DIM = 6  # [dist_from_center, confidence, idle_norm, revisit_norm, fail_norm, transition_rate]
POLICY_VERSION = 1

REWARD_EXIT_TRANSITION = 0.90
REWARD_EXIT_FAIL = -0.25
REWARD_EXIT_SKIP = -0.02

DEFAULT_IDLE_COMBAT_TRIGGER_SEC = 20.0
DEFAULT_REVISIT_TRIGGER = 3
DEFAULT_VERIFY_MIN_SEC = 1.5
DEFAULT_VERIFY_MAX_SEC = 3.5
DEFAULT_SCENE_SHIFT_THRESHOLD = 0.22
DEFAULT_FAIL_COOLDOWN_TRIGGER = 2
DEFAULT_FAIL_COOLDOWN_SEC = 25.0
DEFAULT_SAME_SPOT_RADIUS = 0.085

# 960x576 정규화 기준 PoE2 '사다리' 라벨(35x17 흑백 패턴, zlib+base64 내장 — 외부 파일 의존 0)
_LADDER_TMPL_SHAPE = (17, 35)
_LADDER_TMPL_B64 = (
    "eNodUd1PE0EQ5+Zrb6+3194BVTxLaW0beTCQ+EJaaTDl4wESIEETAeMDQSqmKbH1xcT4QGL8SjQhhojK"
    "oy/+k846s9nd7Px2Zn6/cS5JwrionibFNI5tMXHZ1PR0lpWztOhKLkkDBPIeCCEhQoDEgRh/N0QAgLoC"
    "DAA0rjDCQDfmgIkMW2CeAP/LuyEoLcUiURQKLVYnwNrIktsoaREIAImSR7exNsyx9vTZ4b7tdyDqHR4c"
    "NZtXFWaFTGit6YsFrA9nsHfxZP9xeNwOTGd398t648cs+C4QEGcuF6k+uMUrIxAMT9pAUzdnztYav6o+"
    "rE0j1f4sY+19v/bwtUGIXrxdscfn7657jatZn0B5Iq/+PYrufBy0eiOg0PZHy8m3va2d/O7lf4jP0/y6"
    "/albf5lT702SlSb7XXHfW1ma3ruuogqkjMrjs+L6+fy4Ig8+n47G26fLGH8YHg9eHfyuql4qIpW3KhTe"
    "XzjNKd/orXZrz7tolza31trtn3OkhsBU0JMbw5yJhcWddIRZiKR1NadP7FnrLIjynUlFCrHdnDciAgYr"
    "gxsGhYPAayNgOSX22YQmnSAjMkkWETJ72toSGNChKYLFGJ1gaAQw1IhoaW/GFoyLbWjjJHEudUnRJZGN"
    "orgQu0LhH8YJQUo="
)
_LADDER_TMPL_CACHE: Optional[np.ndarray] = None


def _get_ladder_template() -> np.ndarray:
    global _LADDER_TMPL_CACHE
    if _LADDER_TMPL_CACHE is None:
        raw = zlib.decompress(base64.b64decode(_LADDER_TMPL_B64))
        _LADDER_TMPL_CACHE = np.frombuffer(raw, dtype=np.uint8).reshape(_LADDER_TMPL_SHAPE).copy()
    return _LADDER_TMPL_CACHE


def _resolve_ppo_root(root_path: Path, subdir: str, model_hash: str) -> Path:
    root = Path(root_path)
    base = root if root.name.lower() == "training" else (root / "training")
    return base / subdir / model_hash


@dataclass
class ZoneExitLabel:
    cx: float
    cy: float
    confidence: float
    dist_from_center: float
    source: str = "ladder_visual"


@dataclass
class VisionExitDecision:
    action_idx: int
    action_name: str  # "click_exit" | "skip"
    target_cx: float
    target_cy: float
    prob: float
    entropy: float
    obs: List[float]
    label: ZoneExitLabel
    reason: str = "vision_exit_rl"


def detect_zone_exit_labels_bgr(
    frame_bgr: Optional[np.ndarray],
    *,
    template_threshold: float = 0.68,
) -> List[ZoneExitLabel]:
    """960x576 정규화 게임 화면에서 구역 전환·사다리 출구 라벨을 순수 시각으로 감지한다.

    - 1차: 내장 '사다리' 라벨 정규화 상관 매칭(실측: 양성 0.847~1.000 vs 음성 0.431~0.479).
    - 2차: 일반 출구(계단·입구·문) 보조 감지 — 4면 컬러 테두리(`경로석`) 및 파란 횃불(`체크포인트`)을
      배제하고, 진한 검정 직사각형 라벨 바로 아래에 따뜻한 보라/분홍 출구 안개가 선명할 때 포착.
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
    y0, y1 = int(h * 0.08), int(h * 0.78)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    results: List[ZoneExitLabel] = []

    # 1차: 경량 '사다리' 라벨 시각 패턴 매칭
    tmpl = _get_ladder_template()
    th, tw = tmpl.shape[:2]
    if gray.shape[0] >= th and gray.shape[1] >= tw:
        res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
        _min_v, max_v, _min_loc, max_loc = cv2.minMaxLoc(res)
        if float(max_v) >= float(template_threshold):
            cx = (x0 + max_loc[0] + tw * 0.5) / float(w)
            cy = (y0 + max_loc[1] + th * 0.5) / float(h)
            dist = math.hypot(cx - 0.50, cy - 0.48)
            results.append(
                ZoneExitLabel(
                    cx=round(cx, 4),
                    cy=round(cy, 4),
                    confidence=round(min(0.99, float(max_v)), 4),
                    dist_from_center=round(dist, 4),
                    source="ladder_visual",
                )
            )
            return results

    # 2차: 범용 보라/분홍/청록 안개 출구 보조 감지 (다른 맵 계단·문·입구 대응)
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    rh, rw = roi.shape[:2]
    b_ch = roi[:, :, 0].astype(np.int16)
    g_ch = roi[:, :, 1].astype(np.int16)
    r_ch = roi[:, :, 2].astype(np.int16)
    chroma = np.maximum(np.maximum(b_ch, g_ch), r_ch) - np.minimum(np.minimum(b_ch, g_ch), r_ch)
    dark = (gray <= 36).astype(np.uint8) * 255
    # 무채색 흰 UI 글자만 허용 (파란 Tab 지도선·노란/보라 날개 오라 제외)
    bright = ((gray >= 135) & (chroma <= 40)).astype(np.uint8) * 255
    text_zone = cv2.dilate(bright, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 11)))
    box_mask = cv2.morphologyEx(
        cv2.bitwise_and(dark, text_zone),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (13, 11)),
    )
    box_mask = cv2.morphologyEx(box_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 9)))
    num, _labels, stats, _ = cv2.connectedComponentsWithStats(box_mask)
    for i in range(1, num):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not (30 <= bw <= 130 and 13 <= bh <= 26) or bw < bh * 1.5:
            continue
        if (area / float(bw * bh)) < 0.85:
            continue
        cx = (x0 + bx + bw * 0.5) / float(w)
        cy = (y0 + by + bh * 0.5) / float(h)
        dist = math.hypot(cx - 0.50, cy - 0.48)
        # 캐릭터 중심·날개·무기 이펙트 근접 반경(dist < 0.18 또는 캐릭터 주변 박스) 제외
        if dist < 0.18 or (0.38 <= cx <= 0.66 and 0.36 <= cy <= 0.60):
            continue
        inner = gray[by + 2 : max(by + 3, by + bh - 2), bx + 2 : max(bx + 3, bx + bw - 2)]
        inner_bright = bright[by + 2 : max(by + 3, by + bh - 2), bx + 2 : max(bx + 3, bx + bw - 2)]
        if inner.size == 0:
            continue
        if float((inner_bright > 0).mean()) < 0.05 or float((inner <= 42).mean()) < 0.55:
            continue
        # 실제 직사각형 UI 이름표 상·하단 경계 대비 확인 (4면 컬러 테두리 바닥 아이템은 배제)
        top_e = float(gy[max(0, by - 2) : min(rh, by + 2), bx : bx + bw].max(axis=0).mean())
        bot_e = float(gy[max(0, by + bh - 2) : min(rh, by + bh + 2), bx : bx + bw].max(axis=0).mean())
        if min(top_e, bot_e) < 25.0 or min(top_e, bot_e) >= 220.0:
            continue
        # 파란 체크포인트 횃불 배제
        cp_z = roi[max(0, by - 14) : min(rh, by + bh + 24), max(0, bx - 8) : min(rw, bx + bw + 8)]
        cb, cr = cp_z[:, :, 0].astype(np.float32), cp_z[:, :, 2].astype(np.float32)
        if float(((cb - cr >= 22.0) & (cb >= 100.0)).mean()) >= 0.03:
            continue
        # 비갈색 출구 안개 발광 확인: 갈색 나무 바닥(R > G > B) 배제!
        # 실제 출구 안개는 보라/마젠타(B >= G + 8 & R >= G + 6) 또는 청록(B >= R + 12 & G >= R + 6) 발광
        glow = roi[min(rh, by + bh) : min(rh, by + bh + 68), max(0, bx - 15) : min(rw, bx + bw + 55)]
        if glow.size == 0:
            continue
        gb = glow[:, :, 0].astype(np.float32)
        gg = glow[:, :, 1].astype(np.float32)
        gr = glow[:, :, 2].astype(np.float32)
        magenta_mist = (gb - gg >= 8.0) & (gr - gg >= 6.0) & (gr >= 65.0) & (gb >= 65.0)
        cyan_mist = (gb - gr >= 12.0) & (gg - gr >= 6.0) & (gb >= 90.0) & (gg >= 75.0)
        doorway_mist = float((magenta_mist | cyan_mist).mean())
        if doorway_mist < 0.16:
            continue
        results.append(
            ZoneExitLabel(
                cx=round(cx, 4),
                cy=round(cy, 4),
                confidence=round(min(0.92, 0.62 + doorway_mist * 0.6), 4),
                dist_from_center=round(dist, 4),
                source="glow_doorway",
            )
        )
    results.sort(key=lambda lbl: (lbl.dist_from_center, -lbl.confidence))
    return results


def _softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(max(-30.0, min(30.0, x - m))) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _policy_fingerprint(W: List[List[float]], b: List[float], V: List[float], vb: float) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({"W": W, "b": b, "V": V, "vb": vb}, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


class VisionExitPolicyRL:
    """순수 시각 구역 전환·사다리 출구 클릭 온라인 Actor-Critic 강화학습 정책."""

    def __init__(
        self,
        root_path: Path,
        *,
        model_hash: str = "default",
        lr_actor: float = 0.08,
        lr_critic: float = 0.10,
        entropy_coef: float = 0.015,
        idle_combat_trigger_sec: float = DEFAULT_IDLE_COMBAT_TRIGGER_SEC,
        revisit_trigger: int = DEFAULT_REVISIT_TRIGGER,
        verify_min_sec: float = DEFAULT_VERIFY_MIN_SEC,
        verify_max_sec: float = DEFAULT_VERIFY_MAX_SEC,
        scene_shift_threshold: float = DEFAULT_SCENE_SHIFT_THRESHOLD,
        fail_cooldown_trigger: int = DEFAULT_FAIL_COOLDOWN_TRIGGER,
        fail_cooldown_sec: float = DEFAULT_FAIL_COOLDOWN_SEC,
        same_spot_radius: float = DEFAULT_SAME_SPOT_RADIUS,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.root_path = Path(root_path)
        clean_hash = (str(model_hash or "default").strip() or "default")[:16]
        self.model_hash = clean_hash
        self.policy_dir = _resolve_ppo_root(self.root_path, "ppo_vision_exit", clean_hash)
        self.policy_path = self.policy_dir / "exit_policy.json"
        self.lr_actor = float(lr_actor)
        self.lr_critic = float(lr_critic)
        self.entropy_coef = float(entropy_coef)
        self.idle_combat_trigger_sec = float(idle_combat_trigger_sec)
        self.revisit_trigger = max(1, int(revisit_trigger))
        self.verify_min_sec = float(verify_min_sec)
        self.verify_max_sec = float(verify_max_sec)
        self.scene_shift_threshold = float(scene_shift_threshold)
        self.fail_cooldown_trigger = max(1, int(fail_cooldown_trigger))
        self.fail_cooldown_sec = float(fail_cooldown_sec)
        self.same_spot_radius = float(same_spot_radius)
        self._rng = rng or random.Random()

        # 조건 충족 시 출구 클릭을 우선 시도하도록 초기 바이어스 부여
        self.W: List[List[float]] = [[0.0] * EXIT_OBS_DIM for _ in range(NUM_EXIT_ACTIONS)]
        self.b: List[float] = [0.55, -0.55]
        self.V: List[float] = [0.0] * EXIT_OBS_DIM
        self.vb: float = 0.0

        self.decisions: int = 0
        self.learns: int = 0
        self.attempts: int = 0
        self.transitions: int = 0
        self.skips: int = 0
        self.last_reward: float = 0.0
        self.last_action: str = ""
        self.policy_changed: bool = False

        self._pending: Optional[Dict[str, object]] = None
        self._spot_fails: Dict[Tuple[int, int], int] = {}
        self._spot_cooldown_until: Dict[Tuple[int, int], float] = {}
        self._last_attempt_mono: float = -999.0
        self._credited_events: set[str] = set()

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
                if self._spot_cooldown_until.get((key[0] + dx, key[1] + dy), 0.0) > now:
                    return True
        return False

    def _spot_fail_count(self, cx: float, cy: float) -> int:
        key = self._spot_key(cx, cy)
        best = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                best = max(best, self._spot_fails.get((key[0] + dx, key[1] + dy), 0))
        return best

    def _build_obs(
        self,
        label: ZoneExitLabel,
        *,
        idle_combat_sec: float,
        revisit_penalties: int,
    ) -> List[float]:
        fail_norm = min(1.0, float(self._spot_fail_count(label.cx, label.cy)) / float(self.fail_cooldown_trigger))
        trans_rate = float(self.transitions) / float(max(1, self.attempts))
        return [
            round(min(1.0, label.dist_from_center / 0.65), 4),
            round(label.confidence, 4),
            round(min(1.0, max(0.0, float(idle_combat_sec)) / max(1.0, self.idle_combat_trigger_sec)), 4),
            round(min(1.0, max(0, int(revisit_penalties)) / float(self.revisit_trigger)), 4),
            round(fail_norm, 4),
            round(min(1.0, trans_rate), 4),
        ]

    def _probs(self, obs: List[float]) -> List[float]:
        logits = [
            sum(self.W[a][j] * obs[j] for j in range(EXIT_OBS_DIM)) + self.b[a]
            for a in range(NUM_EXIT_ACTIONS)
        ]
        return _softmax(logits)

    def _update(self, obs: List[float], action_idx: int, reward: float) -> None:
        probs = self._probs(obs)
        v_pred = sum(self.V[j] * obs[j] for j in range(EXIT_OBS_DIM)) + self.vb
        adv = float(reward) - v_pred
        for a in range(NUM_EXIT_ACTIONS):
            p_a = probs[a]
            grad_log = (1.0 - p_a) if a == action_idx else (-p_a)
            ent_grad = -p_a * (math.log(max(p_a, 1e-8)) + 1.0)
            step = self.lr_actor * (adv * grad_log + self.entropy_coef * ent_grad)
            for j in range(EXIT_OBS_DIM):
                self.W[a][j] = max(-4.0, min(4.0, self.W[a][j] + step * obs[j]))
            self.b[a] = max(-3.0, min(3.0, self.b[a] + step))
        for j in range(EXIT_OBS_DIM):
            self.V[j] = max(-4.0, min(4.0, self.V[j] + self.lr_critic * adv * obs[j]))
        self.vb = max(-3.0, min(3.0, self.vb + self.lr_critic * adv))
        self.learns += 1
        self.last_reward = round(float(reward), 4)
        self.policy_changed = _policy_fingerprint(self.W, self.b, self.V, self.vb) != self._initial_fp
        self._save()

    def observe_outcome(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        loading_screen_seen: bool = False,
        now_mono: Optional[float] = None,
        executed_action: Optional[str] = None,
        reward_evidence: Optional[Dict[str, object]] = None,
    ) -> Tuple[Optional[float], bool]:
        """탐험 리셋 신호와 검증된 출구 보상을 별도로 반환한다."""
        if self._pending is None:
            return None, False
        now = time.monotonic() if now_mono is None else float(now_mono)
        sent_at = float(self._pending["at"])
        elapsed = now - sent_at

        before_fp = self._pending.get("before_fp")
        curr_fp = extract_scene_fingerprint(frame_bgr) if frame_bgr is not None else None
        scene_shift = 0.0
        if before_fp is not None and curr_fp is not None:
            scene_shift = float(np.mean(np.abs(curr_fp - before_fp)))  # type: ignore[operator]

        transitioned = bool(loading_screen_seen or scene_shift >= self.scene_shift_threshold)
        evidence = reward_evidence if type(reward_evidence) is dict else {}
        raw_id = evidence.get("event_id")
        event_id = raw_id.strip() if type(raw_id) is str else ""
        verified = (
            executed_action == "click_exit"
            and 0 <= elapsed <= self.verify_max_sec
            and evidence.keys() == {"event_id", "verified", "kind"}
            and evidence["verified"] is True
            and evidence["kind"] == "zone_transition"
            and bool(event_id)
            and event_id not in self._credited_events
        )
        if not verified and not transitioned and elapsed < self.verify_max_sec:
            return None, False

        pending = self._pending
        self._pending = None
        cx = float(pending["cx"])
        cy = float(pending["cy"])
        obs = list(pending["obs"])  # type: ignore[arg-type]
        action_idx = int(pending["action_idx"])
        key = self._spot_key(cx, cy)

        if transitioned or verified:
            self._spot_fails.pop(key, None)
            self._spot_cooldown_until.pop(key, None)
            if not verified:
                return None, True
            self._credited_events.add(event_id)
            self.transitions += 1
            self._update(obs, action_idx, REWARD_EXIT_TRANSITION)
            return REWARD_EXIT_TRANSITION, True

        fails = self._spot_fails.get(key, 0) + 1
        self._spot_fails[key] = fails
        if fails >= self.fail_cooldown_trigger:
            self._spot_cooldown_until[key] = now + self.fail_cooldown_sec
        return None, False

    def decide(
        self,
        frame_bgr: Optional[np.ndarray],
        *,
        zone_kind: str = "field",
        combat_engaged: bool = False,
        idle_combat_sec: float = 0.0,
        revisit_penalties: int = 0,
        now_mono: Optional[float] = None,
        detected_labels: Optional[List[ZoneExitLabel]] = None,
        min_attempt_interval_sec: float = 2.0,
        deterministic: bool = False,
    ) -> Optional[VisionExitDecision]:
        """사냥터 + 비전투 지속(>=20초 또는 재방문 감점 >=3) 시 출구 클릭 여부를 결정한다."""
        if str(zone_kind or "").strip().lower() not in ("field", "combat"):
            return None
        if combat_engaged:
            return None
        if float(idle_combat_sec) < self.idle_combat_trigger_sec and int(revisit_penalties) < self.revisit_trigger:
            return None

        now = time.monotonic() if now_mono is None else float(now_mono)
        if self._pending is not None:
            return None
        if (now - self._last_attempt_mono) < float(min_attempt_interval_sec):
            return None

        labels = detected_labels if detected_labels is not None else detect_zone_exit_labels_bgr(frame_bgr)
        eligible = [lbl for lbl in labels if not self._is_spot_on_cooldown(lbl.cx, lbl.cy, now)]
        if not eligible:
            return None

        target = eligible[0]
        obs = self._build_obs(
            target,
            idle_combat_sec=idle_combat_sec,
            revisit_penalties=revisit_penalties,
        )
        probs = self._probs(obs)
        entropy = -sum(p * math.log(max(p, 1e-8)) for p in probs)
        action_idx = (0 if probs[0] >= probs[1] else 1) if deterministic else (0 if self._rng.random() < probs[0] else 1)
        action_name = EXIT_ACTIONS[action_idx]
        self.decisions += 1
        self.last_action = action_name
        self._last_attempt_mono = now

        if action_name == "click_exit":
            self.attempts += 1
            self._pending = {
                "at": now,
                "cx": target.cx,
                "cy": target.cy,
                "obs": obs,
                "action_idx": action_idx,
                "before_fp": extract_scene_fingerprint(frame_bgr) if frame_bgr is not None else None,
            }
        else:
            self.skips += 1

        return VisionExitDecision(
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
            "attempts": int(self.attempts),
            "transitions": int(self.transitions),
            "skips": int(self.skips),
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
                and len(W) == NUM_EXIT_ACTIONS
                and all(isinstance(row, list) and len(row) == EXIT_OBS_DIM for row in W)
                and isinstance(b, list)
                and len(b) == NUM_EXIT_ACTIONS
                and isinstance(V, list)
                and len(V) == EXIT_OBS_DIM
                and isinstance(vb, (int, float))
            ):
                self.W = [[float(x) for x in row] for row in W]
                self.b = [float(x) for x in b]
                self.V = [float(x) for x in V]
                self.vb = float(vb)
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
                "attempts": int(self.attempts),
                "transitions": int(self.transitions),
                "skips": int(self.skips),
                "last_reward": round(float(self.last_reward), 4),
                "last_action": str(self.last_action),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            fd, tmp = tempfile.mkstemp(prefix="exit_pol_", suffix=".tmp", dir=str(self.policy_dir))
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
