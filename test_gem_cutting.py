"""gem_cutting_overlay.py 단위 · 실제 스샷 검출 · 오탐 방지 · GUI 스모크 테스트."""
from __future__ import annotations

import os
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from gem_cutting_overlay import (
    BOW_GEM_POSITIONS,
    GemCuttingOverlay,
    detect_gem_cutting_mode,
    detect_gem_cutting_panel,
    get_gem_card_rel_rect,
    get_recommended_bow_gems,
    get_recommended_support_gems,
)

GEM_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797249211678_bfd7f07e.jpg"
)
SKILL_SHOT_2 = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797250072421_3bf43edf.jpg"
)
SUPPORT_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797250079938_f0f190fa.jpg"
)
PASSIVE_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797232734977_0d00e198.jpg"
)
SOCIAL_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797250039664_752e16d0.jpg"
)


class TestGemCuttingOverlay(unittest.TestCase):
    def test_bow_gem_grid_has_all_24_gems_and_valid_rects(self) -> None:
        self.assertEqual(len(BOW_GEM_POSITIONS), 24)
        for name in ("번개 화살", "피뢰침", "얼음 화살", "저격수의 징표", "회오리 사격"):
            rect = get_gem_card_rel_rect(name)
            self.assertIsNotNone(rect)
            rx, ry, rw, rh = rect
            self.assertTrue(0.0 <= rx < 1.0 and 0.0 <= ry < 1.0)
            self.assertTrue(0.15 < rw < 0.30 and 0.08 < rh < 0.16)

    def test_recommended_gems_by_level_early_vs_mid(self) -> None:
        early = get_recommended_bow_gems(10)
        early_names = [x["name"] for x in early]
        self.assertEqual(early_names, ["번개 화살", "피뢰침", "저격수의 징표", "얼음 화살"])

        mid = get_recommended_bow_gems(35)
        mid_names = [x["name"] for x in mid]
        self.assertEqual(mid_names, ["얼음 화살", "저격수의 징표", "회오리 사격"])

    def test_detect_gem_cutting_panel_on_real_screenshot_and_reject_passive_tree(self) -> None:
        if GEM_SHOT.is_file():
            bgr = cv2.imread(str(GEM_SHOT))
            t0 = time.perf_counter()
            rect = detect_gem_cutting_panel(bgr)
            ms = (time.perf_counter() - t0) * 1000.0
            self.assertIsNotNone(rect, "실제 젬 가공 창을 감지해야 합니다")
            px, py, pw, ph = rect
            # 실측 그리드(244, 38, 711, 832)와 ±12px 이내 일치 확인
            self.assertAlmostEqual(px, 244, delta=12)
            self.assertAlmostEqual(py, 38, delta=12)
            self.assertAlmostEqual(pw, 711, delta=18)
            self.assertAlmostEqual(ph, 832, delta=25)
            self.assertLess(ms, 40.0)

        # 패시브 트리 스샷에서는 반드시 None (오탐 0%)
        if PASSIVE_SHOT.is_file():
            bgr_p = cv2.imread(str(PASSIVE_SHOT))
            self.assertIsNone(detect_gem_cutting_panel(bgr_p))

        # 빈 어두운 화면에서도 반드시 None
        blank = np.full((720, 1280, 3), 15, dtype=np.uint8)
        self.assertIsNone(detect_gem_cutting_panel(blank))

    def test_reject_social_window_and_purple_free_ui_panels(self) -> None:
        # 1) 실제 소셜 창 단독 + 16:9 전체 화면 좌측 배치 모두 반드시 None!
        if SOCIAL_SHOT.is_file():
            soc = cv2.imread(str(SOCIAL_SHOT))
            self.assertIsNone(detect_gem_cutting_panel(soc))

            full_16_9 = np.full((720, 1280, 3), 18, dtype=np.uint8)
            sh, sw = soc.shape[:2]
            sc = min(680.0 / sh, 500.0 / sw)
            resized = cv2.resize(soc, (int(sw * sc), int(sh * sc)))
            full_16_9[20 : 20 + resized.shape[0], 10 : 10 + resized.shape[1]] = resized
            self.assertIsNone(detect_gem_cutting_panel(full_16_9))

        # 2) 실제 젬 가공 스샷에서 우측 보라색 수정만 지우면(타 UI 모사) 반드시 None!
        if GEM_SHOT.is_file():
            no_purple = cv2.imread(str(GEM_SHOT))
            no_purple[:, 956:] = 15
            self.assertIsNone(detect_gem_cutting_panel(no_purple))

    def test_distinguish_skill_gem_vs_support_gem_windows(self) -> None:
        # 1) 스킬 젬 창 -> mode == "skill"
        if SKILL_SHOT_2.is_file():
            bgr_sk = cv2.imread(str(SKILL_SHOT_2))
            rect_sk = detect_gem_cutting_panel(bgr_sk)
            self.assertIsNotNone(rect_sk)
            self.assertEqual(detect_gem_cutting_mode(bgr_sk, rect_sk), "skill")

        # 2) 보조 젬 창 -> mode == "support"
        if SUPPORT_SHOT.is_file():
            bgr_sp = cv2.imread(str(SUPPORT_SHOT))
            rect_sp = detect_gem_cutting_panel(bgr_sp)
            self.assertIsNotNone(rect_sp)
            self.assertEqual(detect_gem_cutting_mode(bgr_sp, rect_sp), "support")

        # 3) 레벨별 보조 젬 추천 목록 확인
        self.assertEqual(get_recommended_support_gems(10)[0]["skill"], "번개 화살")
        self.assertEqual(get_recommended_support_gems(35)[0]["skill"], "얼음 화살")

    def test_gem_cutting_overlay_gui_smoke(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtCore, QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        ov = GemCuttingOverlay()
        try:
            self.assertTrue(bool(ov.windowFlags() & QtCore.Qt.WindowType.WindowTransparentForInput))
            self.assertTrue(bool(ov.windowFlags() & QtCore.Qt.WindowType.WindowDoesNotAcceptFocus))
            ov.set_level(10)
            ov.resize(711, 832)
            ov.show()
            ov.repaint()
            self.assertTrue(ov.isVisible())
            ov.set_level(35)
            ov.repaint()
            ov.hide()
            self.assertFalse(ov.isVisible())
        finally:
            ov.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
