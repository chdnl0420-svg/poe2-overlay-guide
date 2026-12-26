"""v1.1.346 체크리스트 3-1 바닥 커런시·경로석 순수 시각 줍기 RL 회귀 테스트."""
from __future__ import annotations

from pathlib import Path
import random
import tempfile
import unittest

import cv2
import numpy as np

from play_runtime.vision_loot_rl import (
    GroundLootLabel,
    REWARD_PICKUP_FAIL,
    REWARD_PICKUP_SUCCESS,
    VisionLootPolicyRL,
    detect_ground_loot_labels_bgr,
)


def _make_synthetic_item_frame(
    *,
    cx: int = 480,
    cy: int = 270,
    bw: int = 86,
    bh: int = 24,
    border_bgr: tuple[int, int, int] | None = (40, 45, 220),
) -> np.ndarray:
    """PoE2 바닥 드랍 아이템(테두리 있음) 또는 오브젝트 라벨(테두리 없음) 합성 960x576 프레임."""
    frame = np.full((576, 960, 3), 55, dtype=np.uint8)
    x0, y0 = cx - bw // 2, cy - bh // 2
    x1, y1 = x0 + bw, y0 + bh
    # 어두운 박스 내부
    cv2.rectangle(frame, (x0, y0), (x1, y1), (18, 16, 16), -1)
    # 밝은 글자 패턴
    for tx in range(x0 + 8, x1 - 8, 9):
        cv2.line(frame, (tx, y0 + 6), (tx + 3, y1 - 6), (225, 225, 225), 2)
    # 4면 테두리 (드랍 아이템만 존재, 체크포인트·사다리·상자는 None)
    if border_bgr is not None:
        cv2.rectangle(frame, (x0 - 1, y0 - 1), (x1 + 1, y1 + 1), border_bgr, 2)
    return frame


class TestVisionLootRLV346(unittest.TestCase):
    def test_detects_bordered_item_and_rejects_borderless_object_and_hud(self) -> None:
        # 1) 빨강 테두리 경로석 & 금색 테두리 커런시 -> 포착
        waystone = _make_synthetic_item_frame(cx=510, cy=268, border_bgr=(45, 50, 215))
        labels = detect_ground_loot_labels_bgr(waystone)
        self.assertGreaterEqual(len(labels), 1)
        self.assertAlmostEqual(labels[0].cx, 510 / 960.0, delta=0.03)
        self.assertAlmostEqual(labels[0].cy, 268 / 576.0, delta=0.03)

        currency = _make_synthetic_item_frame(cx=430, cy=300, border_bgr=(115, 185, 225))
        c_labels = detect_ground_loot_labels_bgr(currency)
        self.assertGreaterEqual(len(c_labels), 1)

        # 2) 테두리 없는 검정 라벨(체크포인트·사다리·상자) -> 0건
        borderless = _make_synthetic_item_frame(cx=510, cy=268, border_bgr=None)
        self.assertEqual(detect_ground_loot_labels_bgr(borderless), [])

        # 3) 상단 버프바(y=30) · 하단 스킬바(y=520) 영역 -> 제외
        top_hud = _make_synthetic_item_frame(cx=480, cy=30, border_bgr=(45, 50, 215))
        bot_hud = _make_synthetic_item_frame(cx=480, cy=520, border_bgr=(45, 50, 215))
        self.assertEqual(detect_ground_loot_labels_bgr(top_hud), [])
        self.assertEqual(detect_ground_loot_labels_bgr(bot_hud), [])

    def test_real_screenshots_waystone_vs_checkpoint_ladder_chest(self) -> None:
        p_waystone = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\v344_f449.jpg")
        p_cp_ladder = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\v345_f449.jpg")
        p_chest = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\scratch\mon_v345_3.jpg"
        )
        if p_waystone.is_file():
            img = cv2.imread(str(p_waystone))
            found = detect_ground_loot_labels_bgr(img)
            self.assertEqual(len(found), 1, f"Expected 1 waystone label, got {found}")
            self.assertAlmostEqual(found[0].cx, 0.535, delta=0.04)
            self.assertAlmostEqual(found[0].cy, 0.465, delta=0.04)
        if p_cp_ladder.is_file():
            img = cv2.imread(str(p_cp_ladder))
            self.assertEqual(detect_ground_loot_labels_bgr(img), [])
        if p_chest.is_file():
            img = cv2.imread(str(p_chest))
            self.assertEqual(detect_ground_loot_labels_bgr(img), [])

    def test_rl_pickup_success_reward_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rl = VisionLootPolicyRL(Path(td), model_hash="ed23b488db07d5c1", rng=random.Random(7))
            item_frame = _make_synthetic_item_frame(cx=500, cy=270, border_bgr=(45, 50, 215))
            empty_frame = np.full((576, 960, 3), 55, dtype=np.uint8)

            dec = rl.decide(item_frame, combat_engaged=False, now_mono=10.0, deterministic=True)
            self.assertIsNotNone(dec)
            self.assertEqual(dec.action_name, "pickup")
            self.assertTrue(rl.acknowledge("pickup", now_mono=10.05))
            self.assertEqual(rl.attempts, 1)

            # 0.3초 뒤에는 아직 평가 대기 (None)
            self.assertIsNone(rl.observe_outcome(empty_frame, now_mono=10.3))
            # 0.75초 뒤 라벨 사라짐 -> +0.60 보상, pickups=1, policy_changed=True
            rew = rl.observe_outcome(empty_frame, now_mono=10.75, camera_stable=True, inventory_delta=1)
            self.assertAlmostEqual(rew, REWARD_PICKUP_SUCCESS, places=4)
            self.assertEqual(rl.pickups, 1)
            self.assertEqual(rl.learns, 1)
            self.assertTrue(rl.policy_changed)
            self.assertTrue(rl.policy_path.is_file())

            # 새 인스턴스 영속 로드 확인
            rl2 = VisionLootPolicyRL(Path(td), model_hash="ed23b488db07d5c1")
            self.assertEqual(rl2.pickups, 0)
            self.assertEqual(rl2.learns, 0)

    def test_rl_fail_penalty_cooldown_blocks_infinite_retry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rl = VisionLootPolicyRL(
                Path(td),
                model_hash="ed23b488db07d5c1",
                fail_cooldown_trigger=2,
                fail_cooldown_sec=18.0,
                rng=random.Random(1),
            )
            lbl = [GroundLootLabel(cx=0.52, cy=0.46, bw=74, bh=22, confidence=0.90, dist_from_center=0.03, border_cov=0.95, edge_strength=400.0)]

            # 1차 시도 -> 실패 (-0.25)
            d1 = rl.decide(None, combat_engaged=False, now_mono=10.0, detected_labels=lbl, deterministic=True)
            self.assertIsNotNone(d1)
            self.assertEqual(d1.action_name, "pickup")
            rl.acknowledge("pickup", now_mono=10.05)
            r1 = rl.observe_outcome(None, now_mono=10.8, detected_labels=lbl, camera_stable=True, inventory_delta=0)
            self.assertAlmostEqual(r1, REWARD_PICKUP_FAIL, places=4)

            # 2차 시도 -> 연속 2회 실패 -> 18초 쿨다운 발동
            d2 = rl.decide(None, combat_engaged=False, now_mono=12.0, detected_labels=lbl, deterministic=True)
            self.assertIsNotNone(d2)
            rl.acknowledge("pickup", now_mono=12.05)
            r2 = rl.observe_outcome(None, now_mono=12.8, detected_labels=lbl, camera_stable=True, inventory_delta=0)
            self.assertAlmostEqual(r2, REWARD_PICKUP_FAIL, places=4)

            # 쿨다운 동안 동일 좌표 차단 -> None 반환 (무한 헛클릭 방지)
            d3 = rl.decide(None, combat_engaged=False, now_mono=15.0, detected_labels=lbl, deterministic=True)
            self.assertIsNone(d3)

            # 쿨다운 만료 후에는 다시 후보 진입 가능
            d4 = rl.decide(None, combat_engaged=False, now_mono=32.0, detected_labels=lbl, deterministic=True)
            self.assertIsNotNone(d4)

    def test_combat_engaged_has_priority_over_loot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rl = VisionLootPolicyRL(Path(td), model_hash="ed23b488db07d5c1")
            item_frame = _make_synthetic_item_frame(cx=500, cy=270, border_bgr=(45, 50, 215))
            # 전투 중(combat_engaged=True)에는 바닥 아이템이 있어도 절대 줍기 끼어들기 금지
            self.assertIsNone(rl.decide(item_frame, combat_engaged=True, now_mono=10.0, deterministic=True))
            self.assertEqual(rl.decisions, 0)

    def test_session_diag_exposes_vision_loot_rl(self) -> None:
        from play_runtime.vision_session import _SessionDiag

        with tempfile.TemporaryDirectory() as td:
            diag = _SessionDiag(Path(td), preview=False, practice=True)
            try:
                diag.record_vision_loot_rl(
                    {
                        "active": True,
                        "decisions": 3,
                        "learns": 2,
                        "pickups": 1,
                        "attempts": 2,
                        "skips": 1,
                        "last_reward": 0.6,
                        "policy_changed": True,
                    }
                )
                payload = diag._build_status_payload_locked()
                self.assertIn("vision_loot_rl", payload)
                self.assertEqual(payload["vision_loot_rl"]["pickups"], 1)
                self.assertTrue(payload["vision_loot_rl"]["policy_changed"])
            finally:
                diag.close()


if __name__ == "__main__":
    unittest.main()
