"""v1.1.351 출구 오탐 방지 + 전투 순수 시각 조준 보정·회피 강화 회귀 테스트."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from play_runtime.vision_combat_rl import (
    CombatRLRuntime,
    CombatStateFeatures,
    REWARD_SURVIVE_DEFENSE,
    compute_combat_reward,
    detect_enemy_healthbar_cluster_bgr,
    extract_visual_combat_signal,
)
from play_runtime.vision_exit_rl import detect_zone_exit_labels_bgr


def _make_enemy_healthbar_frame(bar_x: int = 260, bar_y: int = 340, bw: int = 44, bh: int = 5) -> np.ndarray:
    """좌하단 등 지정 위치에 어두운 테두리 + 붉은 적 체력바가 있는 960x576 합성 프레임."""
    frame = np.full((576, 960, 3), 38, dtype=np.uint8)
    # 어두운 체력바 테두리
    cv2.rectangle(frame, (bar_x - 2, bar_y - 2), (bar_x + bw + 2, bar_y + bh + 2), (12, 12, 12), -1)
    # 붉은 적 체력바 (BGR: red=(30, 35, 215))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bw, bar_y + bh), (30, 35, 215), -1)
    return frame


class TestVisionCombatAimDodgeV351(unittest.TestCase):
    def test_exit_detector_rejects_brown_wood_and_player_wing_aura_synthetic(self) -> None:
        # 캐릭터 근접 반경(0.60, 0.50) + 갈색 나무 갑판(R>G>B) -> 출구 오탐 0건
        frame = np.full((576, 960, 3), (38, 56, 82), dtype=np.uint8)  # 갈색 나무 갑판
        cv2.rectangle(frame, (555, 275), (605, 294), (18, 18, 18), -1)
        cv2.line(frame, (562, 284), (598, 284), (210, 210, 210), 2)
        self.assertEqual(detect_zone_exit_labels_bgr(frame), [])

    def test_enemy_healthbar_cluster_aims_at_bottom_left_and_ignores_hud(self) -> None:
        # 1) 좌하단(x=250, y=340 -> norm ~(0.28, 0.62)) 적 체력바 -> 조준이 좌하단으로 정확히 유도
        prev = np.full((576, 960, 3), 38, dtype=np.uint8)
        curr = _make_enemy_healthbar_frame(bar_x=250, bar_y=340, bw=44, bh=5)
        hit = detect_enemy_healthbar_cluster_bgr(curr)
        self.assertIsNotNone(hit)
        hx, hy, cnt = hit  # type: ignore[misc]
        self.assertEqual(cnt, 1)
        self.assertLess(hx, 0.36)
        self.assertGreater(hy, 0.55)

        sig = extract_visual_combat_signal(prev, curr, hp_ratio=0.95, mp_ratio=0.90, prev_hp_ratio=0.95)
        self.assertTrue(sig["engaged"])
        self.assertEqual(sig["aim_source"], "enemy_healthbar_cluster")
        self.assertLess(sig["aim_x"], 0.36)
        self.assertGreater(sig["aim_y"], 0.55)

        # 2) 하단 HUD 영역(y=500 -> norm 0.87)의 붉은 체력 구슬/바는 절대 무시
        hud_only = _make_enemy_healthbar_frame(bar_x=60, bar_y=500, bw=44, bh=5)
        self.assertIsNone(detect_enemy_healthbar_cluster_bgr(hud_only))

    def test_dodge_evade_triggered_on_hit_or_close_pressure_and_rewarded(self) -> None:
        # 1) 피격(hp_drop=0.05) + 적 근접(dist_norm=0.25) -> dodge_evade 확률이 상승해 greedy 선택
        with tempfile.TemporaryDirectory() as td:
            rt = CombatRLRuntime(Path(td), model_hash="ed23b488db07d5c1", seed=1)
            threat_state = CombatStateFeatures(
                enemy_count=2,
                enemy_dist_norm=0.25,
                hp_ratio=0.75,
                hp_drop=0.05,
                mp_ratio=0.80,
                since_attack_sec=0.5,
            )
            dec = rt.decide(threat_state, zone_kind="combat", esc_pressed=False, foreground_ok=True, greedy=True)
            self.assertTrue(dec.active)
            self.assertEqual(dec.action, "dodge_evade")
            self.assertEqual(rt.snapshot()["dodges"], 1)

            # Verified dodge evidence permits the defensive reward.
            next_safe = CombatStateFeatures(
                enemy_count=2,
                enemy_dist_norm=0.48,
                hp_ratio=0.75,
                hp_drop=0.0,
                mp_ratio=0.80,
                since_attack_sec=1.0,
            )
            proof = dict(executed_action="dodge_evade", reward_evidence=dict(event_id="e1", kind="verified_dodge", verified=True))
            rew = compute_combat_reward(
                **proof,
                action="dodge_evade",
                prev_state=threat_state,
                next_state=next_safe,
                deaths_delta=0,
                verified_combat=True,
            )
            self.assertGreaterEqual(rew, REWARD_SURVIVE_DEFENSE)
            entry = rt.observe_outcome(next_safe, **proof)
            self.assertIsNotNone(entry)
            self.assertTrue(rt.snapshot()["policy_changed"])


if __name__ == "__main__":
    unittest.main()
