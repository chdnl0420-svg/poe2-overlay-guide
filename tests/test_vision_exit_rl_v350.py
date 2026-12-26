"""v1.1.350 구역 전환·사다리 출구 순수 시각 RL (vision_exit_rl.py) 회귀 테스트."""
from __future__ import annotations

from pathlib import Path
import random
import tempfile
import unittest

import cv2
import numpy as np

from play_runtime.vision_exit_rl import (
    REWARD_EXIT_FAIL,
    REWARD_EXIT_TRANSITION,
    VisionExitPolicyRL,
    ZoneExitLabel,
    detect_zone_exit_labels_bgr,
)
from play_runtime.vision_move_rl import VisionMovePolicyRL


class TestVisionExitRLV350(unittest.TestCase):
    def test_real_screenshots_positive_ladder_vs_negative_objects(self) -> None:
        positives = [
            (
                Path(r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\scratch\mon_v349_1h_1.jpg"),
                0.482,
                0.206,
            ),
            (
                Path(r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\scratch\mon_v343_3.jpg"),
                0.611,
                0.451,
            ),
            (
                Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\v345_f449.jpg"),
                0.843,
                0.489,
            ),
        ]
        for p, exp_x, exp_y in positives:
            if p.is_file():
                img = cv2.imread(str(p))
                found = detect_zone_exit_labels_bgr(img)
                self.assertGreaterEqual(len(found), 1, f"Expected ladder exit in {p.name}")
                self.assertAlmostEqual(found[0].cx, exp_x, delta=0.04)
                self.assertAlmostEqual(found[0].cy, exp_y, delta=0.04)

        negatives = [
            Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\v350_exit_hit_357.jpg"),
            Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\v344_f449.jpg"),
            Path(r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\scratch\mon_v345_3.jpg"),
            Path(r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\scratch\mon_v349_1.jpg"),
            Path(r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\scratch\mon_v344_1.jpg"),
            Path(r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\scratch\mon_v344_2.jpg"),
        ]
        for p in negatives:
            if p.is_file():
                img = cv2.imread(str(p))
                found = detect_zone_exit_labels_bgr(img)
                self.assertEqual(found, [], f"False positive exit in {p.name}: {found}")

    def test_combat_and_short_idle_block_exit_click(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rl = VisionExitPolicyRL(Path(td), model_hash="ed23b488db07d5c1", rng=random.Random(2))
            lbl = [ZoneExitLabel(cx=0.48, cy=0.21, confidence=0.90, dist_from_center=0.27)]
            # 전투 중 차단
            self.assertIsNone(
                rl.decide(
                    None,
                    zone_kind="field",
                    combat_engaged=True,
                    idle_combat_sec=35.0,
                    revisit_penalties=5,
                    now_mono=10.0,
                    detected_labels=lbl,
                    deterministic=True,
                )
            )
            # 비전투 지속 부족 + 재방문 부족 -> 차단
            self.assertIsNone(
                rl.decide(
                    None,
                    zone_kind="field",
                    combat_engaged=False,
                    idle_combat_sec=5.0,
                    revisit_penalties=1,
                    now_mono=12.0,
                    detected_labels=lbl,
                    deterministic=True,
                )
            )
            self.assertEqual(rl.decisions, 0)

    def test_exit_transition_reward_persistence_and_move_memory_reset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td) / "training"
            tr.mkdir()
            rl = VisionExitPolicyRL(tr, model_hash="ed23b488db07d5c1", rng=random.Random(3))
            self.assertNotIn("training\\training", str(rl.policy_path).lower())
            self.assertNotIn("training/training", str(rl.policy_path).lower())

            floor1 = np.full((576, 960, 3), 30, dtype=np.uint8)
            floor2 = np.full((576, 960, 3), 180, dtype=np.uint8)
            lbl = [ZoneExitLabel(cx=0.48, cy=0.21, confidence=0.91, dist_from_center=0.27)]

            dec = rl.decide(
                floor1,
                zone_kind="field",
                combat_engaged=False,
                idle_combat_sec=25.0,
                revisit_penalties=0,
                now_mono=50.0,
                detected_labels=lbl,
                deterministic=True,
            )
            self.assertIsNotNone(dec)
            self.assertEqual(dec.action_name, "click_exit")
            self.assertEqual(rl.attempts, 1)

            # 2초 뒤 큰 화면 전환(층 이동) -> +0.90 보상 + reset=True + 영속 저장
            rew, should_reset = rl.observe_outcome(floor2, now_mono=52.0)
            self.assertAlmostEqual(rew, REWARD_EXIT_TRANSITION, places=4)
            self.assertTrue(should_reset)
            self.assertEqual(rl.transitions, 1)
            self.assertTrue(rl.policy_changed)
            self.assertTrue(rl.policy_path.is_file())

            # 영속 로드 확인
            rl2 = VisionExitPolicyRL(tr, model_hash="ed23b488db07d5c1")
            self.assertEqual(rl2.transitions, 1)
            self.assertEqual(rl2.attempts, 1)

            # vision_move_rl 탐험 메모리 리셋 연동 확인
            move_rl = VisionMovePolicyRL(tr, model_hash="ed23b488db07d5c1")
            move_rl.revisit_penalties = 5
            move_rl.reset_exploration_memory()
            self.assertEqual(move_rl.revisit_penalties, 0)

    def test_exit_fail_penalty_and_cooldown_blocks_infinite_clicks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rl = VisionExitPolicyRL(
                Path(td),
                model_hash="ed23b488db07d5c1",
                fail_cooldown_trigger=2,
                fail_cooldown_sec=25.0,
                rng=random.Random(7),
            )
            same_frame = np.full((576, 960, 3), 40, dtype=np.uint8)
            lbl = [ZoneExitLabel(cx=0.61, cy=0.45, confidence=0.86, dist_from_center=0.11)]

            # 1차 실패 -> -0.25
            d1 = rl.decide(same_frame, zone_kind="field", combat_engaged=False, revisit_penalties=4, now_mono=10.0, detected_labels=lbl, deterministic=True)
            self.assertIsNotNone(d1)
            r1, rst1 = rl.observe_outcome(same_frame, now_mono=14.0)
            self.assertAlmostEqual(r1, REWARD_EXIT_FAIL, places=4)
            self.assertFalse(rst1)

            # 2차 실패 -> -0.25 + 25초 쿨다운 발동
            d2 = rl.decide(same_frame, zone_kind="field", combat_engaged=False, revisit_penalties=4, now_mono=17.0, detected_labels=lbl, deterministic=True)
            self.assertIsNotNone(d2)
            r2, rst2 = rl.observe_outcome(same_frame, now_mono=21.0)
            self.assertAlmostEqual(r2, REWARD_EXIT_FAIL, places=4)
            self.assertFalse(rst2)

            # 쿨다운 중 동일 좌표 차단
            self.assertIsNone(
                rl.decide(same_frame, zone_kind="field", combat_engaged=False, revisit_penalties=4, now_mono=30.0, detected_labels=lbl, deterministic=True)
            )

    def test_session_diag_exposes_vision_exit_rl(self) -> None:
        from play_runtime.vision_session import _SessionDiag

        with tempfile.TemporaryDirectory() as td:
            diag = _SessionDiag(Path(td), preview=False, practice=True)
            try:
                diag.record_vision_exit_rl(
                    {
                        "active": True,
                        "decisions": 2,
                        "learns": 1,
                        "attempts": 1,
                        "transitions": 1,
                        "skips": 1,
                        "last_reward": 0.9,
                        "policy_changed": True,
                    }
                )
                payload = diag._build_status_payload_locked()
                self.assertIn("vision_exit_rl", payload)
                self.assertEqual(payload["vision_exit_rl"]["transitions"], 1)
                self.assertTrue(payload["vision_exit_rl"]["policy_changed"])
            finally:
                diag.close()


if __name__ == "__main__":
    unittest.main()
