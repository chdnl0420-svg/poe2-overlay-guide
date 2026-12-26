"""v1.1.347 체크리스트 3-2 맵 완료·인벤 가득 시 포탈 귀환 순수 시각 RL 회귀 테스트."""
from __future__ import annotations

from pathlib import Path
import random
import tempfile
import unittest

import cv2
import numpy as np

from play_runtime.vision_loot_rl import VisionLootPolicyRL
from play_runtime.vision_move_rl import VisionMovePolicyRL
from play_runtime.vision_portal_rl import (
    REWARD_RETURN_FAIL,
    REWARD_RETURN_SUCCESS,
    VisionPortalPolicyRL,
    detect_map_completed_banner_bgr,
    detect_nearby_portal_bgr,
)


def _make_field_frame() -> np.ndarray:
    return np.full((576, 960, 3), 38, dtype=np.uint8)


def _make_portal_frame(cx: int = 370, cy: int = 230) -> np.ndarray:
    frame = _make_field_frame()
    # 캐릭터 좌상단에 열린 선명한 파란/청록 포탈 소용돌이 타원
    cv2.ellipse(frame, (cx, cy), (22, 42), 0, 0, 360, (240, 180, 45), -1)
    cv2.ellipse(frame, (cx, cy), (10, 24), 0, 0, 360, (255, 220, 120), -1)
    return frame


def _make_map_completed_banner_frame() -> np.ndarray:
    frame = _make_field_frame()
    # 상단 중앙 금빛 '지도 완료' 배너 띠 (BGR: gold/yellow = (40, 190, 235))
    cv2.rectangle(frame, (360, 110), (600, 134), (40, 190, 235), -1)
    return frame


class TestVisionPortalRLV347(unittest.TestCase):
    def test_no_false_portal_during_normal_exploration_or_combat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rl = VisionPortalPolicyRL(Path(td), model_hash="ed23b488db07d5c1", rng=random.Random(3))
            frame = _make_field_frame()
            for t in (10.0, 25.0, 40.0):
                dec = rl.decide(
                    frame,
                    zone_kind="field",
                    combat_engaged=False,
                    map_completed=False,
                    inventory_full=False,
                    now_mono=t,
                    deterministic=True,
                )
                self.assertIsNone(dec)
            self.assertEqual(rl.decisions, 0)
            self.assertEqual(rl.portal_opens, 0)
            self.assertFalse(rl.return_requested)

    def test_map_completed_and_inv_full_full_portal_return_loop_and_reward(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rl = VisionPortalPolicyRL(Path(td), model_hash="ed23b488db07d5c1", rng=random.Random(5))
            before_frame = _make_field_frame()
            portal_frame = _make_portal_frame(cx=365, cy=235)

            # 1) 맵 완료 + 비전투 -> 포탈 열기('t') 결정
            d_open = rl.decide(
                before_frame,
                zone_kind="field",
                combat_engaged=False,
                map_completed=True,
                inventory_full=False,
                now_mono=100.0,
                deterministic=True,
            )
            self.assertIsNotNone(d_open)
            self.assertEqual(d_open.action_type, "open_portal")
            self.assertEqual(d_open.portal_key, "t")
            rl.acknowledge("open_portal", now_mono=100.1)
            rl.observe_outcome(zone_kind="field", now_mono=101, new_portal_confirmed=True)
            self.assertEqual(rl.portal_opens, 1)
            self.assertTrue(rl.return_requested)

            # 2) 12초 쿨다운 중 포탈이 아직 안 보이면 중복 포탈 키 차단
            self.assertIsNone(
                rl.decide(
                    before_frame,
                    zone_kind="field",
                    combat_engaged=False,
                    map_completed=True,
                    now_mono=103.0,
                    deterministic=True,
                )
            )

            # 3) 포탈 출현 감지 -> 포탈 좌클릭 결정
            det = detect_nearby_portal_bgr(portal_frame, before_bgr=before_frame)
            self.assertIsNotNone(det)
            d_click = rl.decide(
                portal_frame,
                zone_kind="field",
                combat_engaged=False,
                map_completed=True,
                now_mono=102.0,
                deterministic=True,
            )
            self.assertIsNotNone(d_click)
            self.assertEqual(d_click.action_type, "click_portal")
            self.assertAlmostEqual(d_click.target_cx, 365 / 960.0, delta=0.04)
            self.assertAlmostEqual(d_click.target_cy, 235 / 576.0, delta=0.04)

            # 4) 은신처('hideout') 전환 성공 -> +0.80 보상, returns=1, policy_changed=True, 영속 저장
            rl.acknowledge("click_portal", now_mono=102.1)
            rew = rl.observe_outcome(zone_kind="hideout", now_mono=103.5)
            self.assertAlmostEqual(rew, REWARD_RETURN_SUCCESS, places=4)
            self.assertEqual(rl.returns, 1)
            self.assertEqual(rl.learns, 1)
            self.assertTrue(rl.policy_changed)
            self.assertFalse(rl.return_requested)
            self.assertTrue(rl.policy_path.is_file())

            # 영속 로드 확인
            rl2 = VisionPortalPolicyRL(Path(td), model_hash="ed23b488db07d5c1")
            self.assertEqual(rl2.returns, 0)
            self.assertEqual(rl2.portal_opens, 0)

            # 5) map_completed=True 전달 시 vision_move_rl의 탐험 보상이 0으로 중지되는지 확인
            move_rl = VisionMovePolicyRL(Path(td), model_hash="ed23b488db07d5c1")
            move_rl.decide(before_frame, allowed_keys={"move_up", "move_right"})
            move_rl.observe_outcome(6.0, frame_bgr=portal_frame, map_completed=True)
            self.assertEqual(move_rl.novelty_discoveries, 0)
            self.assertEqual(move_rl.revisit_penalties, 0)

    def test_combat_engaged_blocks_portal_and_fail_cooldown_stops_infinite_clicks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rl = VisionPortalPolicyRL(
                Path(td),
                model_hash="ed23b488db07d5c1",
                click_cooldown_sec=1.0,
                verify_timeout_sec=2.0,
                fail_cooldown_trigger=2,
                fail_cooldown_sec=20.0,
                rng=random.Random(9),
            )
            portal_frame = _make_portal_frame(cx=365, cy=235)

            # 교전 중에는 인벤 가득 + 맵 완료여도 포탈 차단
            self.assertIsNone(
                rl.decide(
                    portal_frame,
                    zone_kind="combat",
                    combat_engaged=True,
                    map_completed=True,
                    inventory_full=True,
                    now_mono=50.0,
                    deterministic=True,
                )
            )
            self.assertEqual(rl.decisions, 0)

            # 비전투 인벤 가득 -> 포탈 클릭 실패 2회 누적 시 -0.25 감점 + 20초 쿨다운
            d1 = rl.decide(portal_frame, zone_kind="field", combat_engaged=False, inventory_full=True, now_mono=60.0, deterministic=True)
            self.assertIsNotNone(d1)
            self.assertEqual(d1.action_type, "click_portal")
            r1 = rl.observe_outcome(zone_kind="field", now_mono=62.5)
            self.assertIsNone(r1)

            d2 = rl.decide(portal_frame, zone_kind="field", combat_engaged=False, inventory_full=True, now_mono=64.0, deterministic=True)
            self.assertIsNotNone(d2)
            r2 = rl.observe_outcome(zone_kind="field", now_mono=66.5)
            self.assertIsNone(r2)

            # 2회 실패 후 20초 쿨다운 -> 무한 헛클릭 차단
            self.assertIsNone(
                rl.decide(portal_frame, zone_kind="field", combat_engaged=False, inventory_full=True, now_mono=70.0, deterministic=True)
            )

    def test_banner_detection_and_game_worker_allows_portal_key_and_no_dup_training_path(self) -> None:
        self.assertTrue(detect_map_completed_banner_bgr(_make_map_completed_banner_frame()))
        self.assertFalse(detect_map_completed_banner_bgr(_make_field_frame()))

        # game_worker.ps1 Test-SkillBinding이 't' 포탈 키를 허용하는지 확인
        ps1 = Path(__file__).resolve().parent.parent / "play_runtime" / "game_worker.ps1"
        text = ps1.read_text(encoding="utf-8")
        self.assertIn("-or $Key -ieq 't'", text)
        self.assertIn("open_portal", text)

        # root_path가 .../training일 때 training/training 중복 경로가 생기지 않는지 확인
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td) / "training"
            tr.mkdir()
            loot_rl = VisionLootPolicyRL(tr, model_hash="ed23b488db07d5c1")
            portal_rl = VisionPortalPolicyRL(tr, model_hash="ed23b488db07d5c1")
            self.assertNotIn("training\\training", str(loot_rl.policy_path).lower())
            self.assertNotIn("training/training", str(loot_rl.policy_path).lower())
            self.assertNotIn("training\\training", str(portal_rl.policy_path).lower())
            self.assertNotIn("training/training", str(portal_rl.policy_path).lower())

    def test_session_diag_exposes_vision_portal_rl(self) -> None:
        from play_runtime.vision_session import _SessionDiag

        with tempfile.TemporaryDirectory() as td:
            diag = _SessionDiag(Path(td), preview=False, practice=True)
            try:
                diag.record_vision_portal_rl(
                    {
                        "active": True,
                        "decisions": 2,
                        "learns": 1,
                        "portal_opens": 1,
                        "returns": 1,
                        "last_reward": 0.8,
                        "policy_changed": True,
                    }
                )
                payload = diag._build_status_payload_locked()
                self.assertIn("vision_portal_rl", payload)
                self.assertEqual(payload["vision_portal_rl"]["returns"], 1)
                self.assertTrue(payload["vision_portal_rl"]["policy_changed"])
            finally:
                diag.close()


if __name__ == "__main__":
    unittest.main()
