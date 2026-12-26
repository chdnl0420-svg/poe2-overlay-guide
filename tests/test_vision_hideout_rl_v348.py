"""v1.1.348 체크리스트 3-3 은신처 창고 정리 → 지도 열기 → 다음 맵 재진입 순수 시각 RL 회귀 테스트."""
from __future__ import annotations

from pathlib import Path
import random
import tempfile
import unittest

import cv2
import numpy as np

from play_runtime.vision_hideout_rl import (
    INV_COLS,
    INV_GRID_X0,
    INV_GRID_X1,
    INV_GRID_Y0,
    INV_GRID_Y1,
    INV_ROWS,
    PROTECTED_START_COL,
    REWARD_HIDEOUT_ACTION_FAIL,
    REWARD_MAP_REENTRY_SUCCESS,
    REWARD_STASH_CLEANUP_DONE,
    VisionHideoutPolicyRL,
    detect_atlas_activate_button_bgr,
    detect_depositable_inventory_slots_bgr,
)
from play_runtime.vision_portal_rl import PortalDetection


def _make_inventory_frame(occupied_cells: list[tuple[int, int]]) -> np.ndarray:
    """960x576 합성 보관함+인벤토리 화면 (지정된 (col, row) 셀에만 밝은 아이템 아이콘 배치)."""
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    x0, x1 = int(960 * INV_GRID_X0), int(960 * INV_GRID_X1)
    y0, y1 = int(576 * INV_GRID_Y0), int(576 * INV_GRID_Y1)
    cw = (x1 - x0) / float(INV_COLS)
    ch = (y1 - y0) / float(INV_ROWS)
    for col, row in occupied_cells:
        px0 = int(x0 + col * cw + 4)
        py0 = int(y0 + row * ch + 4)
        px1 = int(x0 + (col + 1) * cw - 4)
        py1 = int(y0 + (row + 1) * ch - 4)
        cv2.rectangle(frame, (px0, py0), (px1, py1), (70, 170, 230), -1)
    return frame


class TestVisionHideoutRLV348(unittest.TestCase):
    def test_zero_interference_in_combat_or_field(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rl = VisionHideoutPolicyRL(Path(td), model_hash="ed23b488db07d5c1", rng=random.Random(1))
            portal = PortalDetection(cx=0.45, cy=0.40, confidence=0.92, area=800)
            for zk in ("field", "combat"):
                dec = rl.decide(
                    None,
                    zone_kind=zk,
                    now_mono=10.0,
                    stash_open=True,
                    depositable_slots=[(0.65, 0.50)],
                    detected_portal=portal,
                    deterministic=True,
                )
                self.assertIsNone(dec)
            self.assertEqual(rl.decisions, 0)
            self.assertEqual(rl.stash_deposits, 0)
            self.assertEqual(rl.reentries, 0)

    def test_inventory_slot_detection_protects_last_two_columns(self) -> None:
        # col=0 (일반 전리품) + col=11 (보호 열: 경로석·여유 슬롯) 배치
        frame = _make_inventory_frame([(0, 0), (PROTECTED_START_COL, 0), (11, 2)])
        slots = detect_depositable_inventory_slots_bgr(frame)
        self.assertEqual(len(slots), 1)
        # col=0의 중심 x ≈ 0.638
        self.assertLess(slots[0][0], 0.68)

    def test_full_hideout_loop_stash_map_open_reentry_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td) / "training"
            tr.mkdir()
            rl = VisionHideoutPolicyRL(tr, model_hash="ed23b488db07d5c1", rng=random.Random(4))
            # 중복 경로 training/training 없음 확인
            self.assertNotIn("training\\training", str(rl.policy_path).lower())
            self.assertNotIn("training/training", str(rl.policy_path).lower())

            # 1) 창고 정리: 아이템 1개 Ctrl+클릭 -> 빈 후 Esc 닫기(+0.40 보상)
            d1 = rl.decide(
                None,
                zone_kind="hideout",
                now_mono=10.0,
                stash_open=True,
                depositable_slots=[(0.65, 0.52)],
                deterministic=True,
            )
            self.assertIsNotNone(d1)
            self.assertEqual(d1.action_type, "ctrl_click_stash")
            rl.acknowledge("ctrl_click_stash", now_mono=10.1)
            rl.observe_outcome(zone_kind="hideout", now_mono=11, deposited_slot=(0.65, 0.52))
            self.assertEqual(rl.stash_deposits, 1)

            d2 = rl.decide(
                None,
                zone_kind="hideout",
                now_mono=12.0,
                stash_open=True,
                depositable_slots=[],
                deterministic=True,
            )
            self.assertIsNotNone(d2)
            self.assertEqual(d2.action_type, "close_stash")
            self.assertEqual(d2.key, "esc")
            self.assertAlmostEqual(rl.last_reward, REWARD_STASH_CLEANUP_DONE, places=4)

            # 2) 지도 열기: 경로석 투입 -> 이동 버튼 클릭
            d3 = rl.decide(
                None,
                zone_kind="hideout",
                now_mono=14.0,
                stash_open=False,
                waystone_slot_pt=(0.91, 0.52),
                deterministic=True,
            )
            self.assertIsNotNone(d3)
            self.assertEqual(d3.action_type, "insert_waystone")

            d4 = rl.decide(
                None,
                zone_kind="hideout",
                now_mono=16.0,
                stash_open=False,
                activate_button_pt=(0.45, 0.65),
                deterministic=True,
            )
            self.assertIsNotNone(d4)
            self.assertEqual(d4.action_type, "click_activate")
            rl.acknowledge("click_activate", now_mono=16.1)
            rl.observe_outcome(zone_kind="hideout", now_mono=17, new_portal_confirmed=True)
            self.assertEqual(rl.maps_opened, 1)

            # 3) 은신처 포탈 재진입 -> 사냥터('field') 전환 시 +1.00 보상 + 영속 저장
            portal = PortalDetection(cx=0.46, cy=0.39, confidence=0.93, area=900)
            d5 = rl.decide(
                None,
                zone_kind="hideout",
                now_mono=20.0,
                stash_open=False,
                detected_portal=portal,
                deterministic=True,
            )
            self.assertIsNotNone(d5)
            self.assertEqual(d5.action_type, "enter_portal")

            rl.acknowledge("enter_portal", now_mono=20.1)
            rew = rl.observe_outcome(zone_kind="field", now_mono=21.5)
            self.assertAlmostEqual(rew, REWARD_MAP_REENTRY_SUCCESS, places=4)
            self.assertEqual(rl.reentries, 1)
            self.assertTrue(rl.policy_changed)
            self.assertTrue(rl.policy_path.is_file())

            # 영속 로드 확인
            rl2 = VisionHideoutPolicyRL(tr, model_hash="ed23b488db07d5c1")
            self.assertEqual(rl2.reentries, 0)
            self.assertEqual(rl2.stash_deposits, 0)
            self.assertEqual(rl2.maps_opened, 0)

    def test_reentry_timeout_and_cooldown_and_activate_button_detect(self) -> None:
        # 금빛 활성화 버튼 감지 확인
        btn_frame = np.full((576, 960, 3), 25, dtype=np.uint8)
        cv2.rectangle(btn_frame, (400, 365), (480, 390), (45, 175, 225), -1)
        self.assertIsNotNone(detect_atlas_activate_button_bgr(btn_frame))

        with tempfile.TemporaryDirectory() as td:
            rl = VisionHideoutPolicyRL(
                Path(td),
                model_hash="ed23b488db07d5c1",
                portal_click_cooldown_sec=1.0,
                verify_timeout_sec=2.0,
                fail_cooldown_trigger=2,
                fail_cooldown_sec=20.0,
                rng=random.Random(7),
            )
            portal = PortalDetection(cx=0.46, cy=0.39, confidence=0.90, area=800)

            d1 = rl.decide(None, zone_kind="hideout", now_mono=10.0, stash_open=False, detected_portal=portal, deterministic=True)
            self.assertIsNotNone(d1)
            r1 = rl.observe_outcome(zone_kind="hideout", now_mono=12.5)
            self.assertIsNone(r1)

            d2 = rl.decide(None, zone_kind="hideout", now_mono=14.0, stash_open=False, detected_portal=portal, deterministic=True)
            self.assertIsNotNone(d2)
            r2 = rl.observe_outcome(zone_kind="hideout", now_mono=16.5)
            self.assertIsNone(r2)

            # 2회 연속 실패 후 20초 쿨다운 -> 무한 헛클릭 차단
            self.assertIsNone(
                rl.decide(None, zone_kind="hideout", now_mono=20.0, stash_open=False, detected_portal=portal, deterministic=True)
            )

    def test_session_diag_exposes_vision_hideout_rl_and_worker_supports_esc_and_ctrl_click(self) -> None:
        from play_runtime.vision_session import _SessionDiag

        ps1 = Path(__file__).resolve().parent.parent / "play_runtime" / "game_worker.ps1"
        text = ps1.read_text(encoding="utf-8")
        self.assertIn("-or $Key -ieq 'esc'", text)
        self.assertIn("'ctrl_click'", text)

        with tempfile.TemporaryDirectory() as td:
            diag = _SessionDiag(Path(td), preview=False, practice=True)
            try:
                diag.record_vision_hideout_rl(
                    {
                        "active": True,
                        "phase": "ENTER_PORTAL",
                        "decisions": 4,
                        "learns": 2,
                        "stash_deposits": 3,
                        "maps_opened": 1,
                        "reentries": 1,
                        "last_reward": 1.0,
                        "policy_changed": True,
                    }
                )
                payload = diag._build_status_payload_locked()
                self.assertIn("vision_hideout_rl", payload)
                self.assertEqual(payload["vision_hideout_rl"]["reentries"], 1)
                self.assertEqual(payload["vision_hideout_rl"]["stash_deposits"], 3)
            finally:
                diag.close()


if __name__ == "__main__":
    unittest.main()
