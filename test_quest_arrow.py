"""quest_arrow.py 및 acts_zones.json 방향 메타데이터 단위·GUI 스모크 테스트."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import cv2
import numpy as np

from quest_arrow import (
    QuestFootArrowOverlay,
    angle_to_compass_ko,
    detect_minimap_quest_angle,
    smooth_angle_deg,
)

REPO_DIR = Path(__file__).resolve().parent


def _make_synthetic_minimap_frame(
    marker_rel_dx: float | None = None,
    marker_rel_dy: float | None = None,
    w: int = 1280,
    h: int = 720,
) -> np.ndarray:
    """우측 상단 미니맵 ROI(x:78~99%, y:2~26%)에 노랑/주황 퀘스트 마커를 합성한 BGR 이미지 생성."""
    img = np.full((h, w, 3), 18, dtype=np.uint8)
    x0, x1 = int(round(w * 0.78)), int(round(w * 0.99))
    y0, y1 = int(round(h * 0.02)), int(round(h * 0.26))
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    if marker_rel_dx is not None and marker_rel_dy is not None:
        mx = int(round(cx + marker_rel_dx * (x1 - x0) * 0.5))
        my = int(round(cy + marker_rel_dy * (y1 - y0) * 0.5))
        # BGR 노랑/주황 (H~24, S~235, V~250)
        cv2.circle(img, (mx, my), 6, (20, 200, 250), -1)
    return img


class TestQuestArrowLogic(unittest.TestCase):
    def test_acts_zones_all_23_have_nav_metadata(self):
        data = json.loads((REPO_DIR / "data" / "acts_zones.json").read_text(encoding="utf-8"))
        zones = data["zones"]
        self.assertEqual(len(zones), 23)
        for z in zones:
            self.assertIn("nav_angle_deg", z)
            self.assertIn("nav_hint", z)
            self.assertIn("is_town", z)
            self.assertIsInstance(z["nav_angle_deg"], (int, float))
            self.assertGreaterEqual(z["nav_angle_deg"], -180)
            self.assertLessEqual(z["nav_angle_deg"], 180)
            self.assertTrue(len(str(z["nav_hint"]).strip()) > 0)
            self.assertIsInstance(z["is_town"], bool)

    def test_detect_minimap_quest_angle_northeast_southwest_and_empty(self):
        # 1) 우측 상단(북동쪽, -45°): dx > 0, dy < 0 (ROI 종횡비 고려해 동일 픽셀 오프셋 사용)
        img_ne = np.full((720, 1280, 3), 18, dtype=np.uint8)
        x0, x1 = int(round(1280 * 0.78)), int(round(1280 * 0.99))
        y0, y1 = int(round(720 * 0.02)), int(round(720 * 0.26))
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        cv2.circle(img_ne, (int(round(cx + 50)), int(round(cy - 50))), 6, (20, 200, 250), -1)
        res_ne = detect_minimap_quest_angle(img_ne)
        self.assertIsNotNone(res_ne)
        ang_ne, dist_ne = res_ne
        self.assertLessEqual(abs(ang_ne - (-45.0)), 10.0, f"Expected ~-45°, got {ang_ne}")
        self.assertGreater(dist_ne, 0.2)

        # 2) 좌하단(남서쪽, +135°): dx < 0, dy > 0
        img_sw = np.full((720, 1280, 3), 18, dtype=np.uint8)
        cv2.circle(img_sw, (int(round(cx - 50)), int(round(cy + 50))), 6, (15, 185, 245), -1)
        res_sw = detect_minimap_quest_angle(img_sw)
        self.assertIsNotNone(res_sw)
        ang_sw, _ = res_sw
        self.assertLessEqual(abs(ang_sw - 135.0), 10.0, f"Expected ~135°, got {ang_sw}")

        # 3) 빈 미니맵 -> None
        img_empty = _make_synthetic_minimap_frame(None, None)
        self.assertIsNone(detect_minimap_quest_angle(img_empty))

    def test_smooth_angle_deg_shortest_wrap_across_180(self):
        mid = smooth_angle_deg(170.0, -170.0, alpha=0.5)
        # 170° -> -170° 최단 거리는 +20°이므로 절반은 ±180° (0°가 되면 안 됨!)
        self.assertAlmostEqual(abs(mid), 180.0, delta=0.5)
        step = smooth_angle_deg(170.0, -170.0, alpha=0.25)
        self.assertAlmostEqual(step, 175.0, delta=0.5)
        self.assertEqual(angle_to_compass_ko(-45.0), "북동쪽")
        self.assertEqual(angle_to_compass_ko(135.0), "남서쪽")


class TestQuestFootArrowGUISmoke(unittest.TestCase):
    def test_overlay_only_shows_on_real_quest_marker_and_hides_in_town_or_empty(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        ov = QuestFootArrowOverlay()

        # 1) 초기 상태 및 빈 미니맵(퀘스트 없음) -> 항상 숨김
        self.assertFalse(ov.has_active_quest_marker())
        self.assertFalse(ov.isVisible())
        ov.set_zone_guide({"nav_angle_deg": -45, "nav_hint": "진흙 토굴", "is_town": False}, zone_name="진흙 토굴")
        self.assertFalse(ov.update_minimap_frame(_make_synthetic_minimap_frame(None, None), now=10.0))
        self.assertFalse(ov.has_active_quest_marker(now=10.0))
        self.assertFalse(ov.isVisible())

        # 2) 실제 노란 퀘스트 마커 감지 -> 활성 + 표시
        img_ne = _make_synthetic_minimap_frame(0.5, -0.5)
        self.assertTrue(ov.update_minimap_frame(img_ne, now=20.0))
        self.assertTrue(ov.has_active_quest_marker(now=20.0))
        ov.sync_to_poe_client_rect(0, 0, 1920, 1080)
        ov.show()
        ov.repaint()
        self.assertTrue(ov.isVisible())

        # 3) 마커 사라진 뒤 1.5초 유예 초과 -> 자동 숨김!
        self.assertFalse(ov.update_minimap_frame(_make_synthetic_minimap_frame(None, None), now=22.0))
        self.assertFalse(ov.has_active_quest_marker(now=22.0))
        self.assertFalse(ov.isVisible())

        # 4) 마을(클리어펠 야영지)에서는 노란 마커가 있어도 절대 표시 안 함!
        ov.set_zone_guide({"is_town": True, "name_ko": "클리어펠 야영지"}, zone_name="클리어펠 야영지")
        self.assertFalse(ov.update_minimap_frame(img_ne, now=30.0))
        self.assertFalse(ov.has_active_quest_marker(now=30.0))
        self.assertFalse(ov.isVisible())

        ov.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
