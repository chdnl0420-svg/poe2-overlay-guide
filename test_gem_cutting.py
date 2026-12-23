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
    SkillLinksOverlay,
    detect_gem_cutting_mode,
    detect_gem_cutting_panel,
    detect_skills_panel,
    get_gem_card_rel_rect,
    get_recommended_bow_gems,
    get_recommended_support_gems,
    get_skill_links_guide,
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
SUPPORT_SHOT_2 = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797251656055_993d4e25.jpg"
)
SUPPORT_SHOT_3 = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797252406207_168947df.jpg"
)
SUPPORT_ALL_GEMS_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797298330118_816c099b.jpg"
)
SKILLS_PANEL_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797251666605_6d73336b.jpg"
)
SKILLS_PANEL_SHOT_2 = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797252414668_730d3ee4.jpg"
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
        start = get_recommended_bow_gems(4)
        self.assertEqual([x["name"] for x in start], ["번개 화살", "피뢰침", "탈출 사격", "얼음 화살"])

        early = get_recommended_bow_gems(10)
        early_names = [x["name"] for x in early]
        self.assertEqual(early_names, ["번개 화살", "저격", "피뢰침", "탈출 사격", "얼음 화살"])
        self.assertTrue(all("Lv." in x["badge"] for x in early))

        lv41 = get_recommended_bow_gems(41)
        lv41_names = [x["name"] for x in lv41]
        self.assertEqual(lv41_names, ["얼음 화살", "저격", "저격수의 징표", "연발 사격"])
        self.assertNotIn("얼어붙는 포화", lv41_names)

        mid = get_recommended_bow_gems(55)
        mid_names = [x["name"] for x in mid]
        self.assertEqual(mid_names, ["얼음 화살", "저격", "저격수의 징표", "회오리 사격"])
        self.assertTrue(all("Lv." in x["badge"] for x in mid))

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

        # 2) 보조 젬 창 (기존 + 신규 스샷 단독 및 16:9 768w 축소) -> mode == "support"
        for sp_path in (SUPPORT_SHOT, SUPPORT_SHOT_2):
            if sp_path.is_file():
                bgr_sp = cv2.imread(str(sp_path))
                rect_sp = detect_gem_cutting_panel(bgr_sp)
                self.assertIsNotNone(rect_sp, f"보조 젬 창 단독 감지 실패: {sp_path.name}")
                self.assertEqual(detect_gem_cutting_mode(bgr_sp, rect_sp), "support")

                # 16:9 전체 화면(1920x1080) 중앙 배치 + 실제 폴링과 동일한 768w 축소 검증
                canvas = np.full((1080, 1920, 3), 22, dtype=np.uint8)
                sh, sw = bgr_sp.shape[:2]
                sc = min(900.0 / sh, 1020.0 / sw)
                rz = cv2.resize(bgr_sp, (int(sw * sc), int(sh * sc)))
                cy, cx = (1080 - rz.shape[0]) // 2, (1920 - rz.shape[1]) // 2
                canvas[cy : cy + rz.shape[0], cx : cx + rz.shape[1]] = rz
                ds768 = cv2.resize(canvas, (768, 432), interpolation=cv2.INTER_AREA)
                rect_full = detect_gem_cutting_panel(ds768)
                self.assertIsNotNone(rect_full, f"16:9 768w 보조 젬 창 감지 실패: {sp_path.name}")
                self.assertEqual(detect_gem_cutting_mode(ds768, rect_full), "support")

        # 3) 레벨별 보조 젬 추천 목록 및 획득 가능 레벨(Lv.) 표기 확인
        sup_early = get_recommended_support_gems(10)
        self.assertIn("번개 화살", sup_early[0]["skill"])
        self.assertIn("Lv.1", sup_early[0]["skill"])
        self.assertTrue(all("Lv." in s for s in sup_early[0]["supports"]))
        sup_mid = get_recommended_support_gems(35)
        self.assertIn("얼음 화살", sup_mid[0]["skill"])
        self.assertIn("Lv.14", sup_mid[0]["skill"])
        self.assertTrue(all("Lv." in s for s in sup_mid[0]["supports"]))

    def test_detect_skills_panel_g_key_and_reject_social_zero_false_positive(self) -> None:
        # 1) G 키 스킬 창 단독 + 16:9 좌측 배치 (768w 축소 포함) 정상 감지
        if SKILLS_PANEL_SHOT.is_file():
            sk = cv2.imread(str(SKILLS_PANEL_SHOT))
            t0 = time.perf_counter()
            rect_solo = detect_skills_panel(sk)
            ms = (time.perf_counter() - t0) * 1000.0
            self.assertIsNotNone(rect_solo, "G 키 스킬 창 단독 감지 실패")
            self.assertLess(ms, 40.0)
            # 젬 가공 창으로는 오탐되지 않아야 함
            self.assertIsNone(detect_gem_cutting_panel(sk))

            # 16:9 전체 화면 좌측 배치 + 768w 축소 (실제 _poll_gem_cutting_panel 입력과 동일)
            canvas = np.full((1080, 1920, 3), 24, dtype=np.uint8)
            sh, sw = sk.shape[:2]
            sc = 1040.0 / float(sh)
            rz = cv2.resize(sk, (int(sw * sc), int(sh * sc)))
            canvas[0 : rz.shape[0], 0 : rz.shape[1]] = rz
            ds768 = cv2.resize(canvas, (768, 432), interpolation=cv2.INTER_AREA)
            rect_16_9 = detect_skills_panel(ds768)
            self.assertIsNotNone(rect_16_9, "16:9 768w G 키 스킬 창 감지 실패")
            px, py, pw, ph = rect_16_9
            self.assertLess(px, 40)
            self.assertTrue(220 <= pw <= 340, f"비정상 패널 폭: {pw}")

        # 2) 소셜 창 단독 + 16:9 좌측 배치 -> 스킬 창 & 젬 가공 창 둘 다 100% None!
        if SOCIAL_SHOT.is_file():
            soc = cv2.imread(str(SOCIAL_SHOT))
            self.assertIsNone(detect_skills_panel(soc), "소셜 창 단독이 스킬 창으로 오탐됨")
            self.assertIsNone(detect_gem_cutting_panel(soc))

            canvas_soc = np.full((1080, 1920, 3), 24, dtype=np.uint8)
            sh, sw = soc.shape[:2]
            sc = 1040.0 / float(sh)
            rz = cv2.resize(soc, (int(sw * sc), int(sh * sc)))
            canvas_soc[0 : rz.shape[0], 0 : rz.shape[1]] = rz
            ds768_soc = cv2.resize(canvas_soc, (768, 432), interpolation=cv2.INTER_AREA)
            self.assertIsNone(detect_skills_panel(ds768_soc), "16:9 소셜 창이 스킬 창으로 오탐됨")
            self.assertIsNone(detect_gem_cutting_panel(ds768_soc))

        # 3) 패시브 트리 / 보조 젬 창 / 빈 화면 -> 스킬 창 100% None!
        for neg_path in (PASSIVE_SHOT, SUPPORT_SHOT_2):
            if neg_path.is_file():
                self.assertIsNone(detect_skills_panel(cv2.imread(str(neg_path))))
        self.assertIsNone(detect_skills_panel(np.full((432, 768, 3), 18, dtype=np.uint8)))

    def test_wide_2048x1080_small_scale_support_gem_and_skills_panel(self) -> None:
        """실제 사용자 POE2 해상도(2048x1080 -> 768x405 축소)에서 72~88% 스케일 보조 젬 창 & G 스킬 창 100% 감지 검증."""
        if SUPPORT_SHOT_3.is_file():
            sup = cv2.imread(str(SUPPORT_SHOT_3))
            sh, sw = sup.shape[:2]
            for frac in (0.72, 0.76, 0.85):
                canvas = np.full((1080, 2048, 3), 26, dtype=np.uint8)
                sc = (1080.0 * frac) / float(sh)
                rz = cv2.resize(sup, (int(sw * sc), int(sh * sc)))
                cy, cx = (1080 - rz.shape[0]) // 2, (2048 - rz.shape[1]) // 2
                canvas[cy : cy + rz.shape[0], cx : cx + rz.shape[1]] = rz
                ds = cv2.resize(canvas, (768, 405), interpolation=cv2.INTER_AREA)
                rect = detect_gem_cutting_panel(ds)
                self.assertIsNotNone(rect, f"2048x1080(768x405) frac={frac} 보조 젬 창 감지 실패")
                self.assertEqual(detect_gem_cutting_mode(ds, rect), "support")

        if SKILLS_PANEL_SHOT_2.is_file():
            sk = cv2.imread(str(SKILLS_PANEL_SHOT_2))
            self.assertIsNotNone(detect_skills_panel(sk))
            canvas = np.full((1080, 2048, 3), 26, dtype=np.uint8)
            sh, sw = sk.shape[:2]
            sc = (1080.0 * 0.92) / float(sh)
            rz = cv2.resize(sk, (int(sw * sc), int(sh * sc)))
            canvas[0 : rz.shape[0], 0 : rz.shape[1]] = rz
            ds = cv2.resize(canvas, (768, 405), interpolation=cv2.INTER_AREA)
            self.assertIsNotNone(detect_skills_panel(ds), "2048x1080(768x405) G 스킬 창 감지 실패")
            self.assertIsNone(detect_gem_cutting_panel(ds))

    def test_detect_support_all_gems_tab_solo_and_wide_2048(self) -> None:
        """보조 젬 [모든 젬 / 유효한 모든 항목] 탭(좌측 I 배지 1개 + 4x7 꽉 찬 그리드) 100% 감지 및 support 모드 판별."""
        if not SUPPORT_ALL_GEMS_SHOT.is_file():
            self.skipTest("SUPPORT_ALL_GEMS_SHOT 없음")

        bgr = cv2.imread(str(SUPPORT_ALL_GEMS_SHOT))
        rect_solo = detect_gem_cutting_panel(bgr)
        self.assertIsNotNone(rect_solo, "보조 젬 [모든 젬] 탭 단독 감지 실패")
        self.assertEqual(detect_gem_cutting_mode(bgr, rect_solo), "support")
        self.assertIsNone(detect_skills_panel(bgr))

        sh, sw = bgr.shape[:2]
        for frac in (0.72, 0.76, 0.85):
            canvas = np.full((1080, 2048, 3), 26, dtype=np.uint8)
            sc = (1080.0 * frac) / float(sh)
            rz = cv2.resize(bgr, (int(sw * sc), int(sh * sc)))
            cy, cx = (1080 - rz.shape[0]) // 2, (2048 - rz.shape[1]) // 2
            canvas[cy : cy + rz.shape[0], cx : cx + rz.shape[1]] = rz
            ds = cv2.resize(canvas, (768, 405), interpolation=cv2.INTER_AREA)
            rect = detect_gem_cutting_panel(ds)
            self.assertIsNotNone(rect, f"2048x1080(768x405) frac={frac} 보조 젬 [모든 젬] 탭 감지 실패")
            self.assertEqual(detect_gem_cutting_mode(ds, rect), "support")

    def test_skill_links_guide_tiers_and_overlay_gui_smoke(self) -> None:
        g_early = get_skill_links_guide(12)
        self.assertIn("번개", g_early["stage_label"])
        self.assertTrue(any("번개 화살" in r["skill"] for r in g_early["rows"]))
        self.assertTrue(any("피뢰침" in r["skill"] for r in g_early["rows"]))
        early_skills = " ".join(r["skill"] for r in g_early["rows"])
        early_sups = " ".join(" ".join(r["supports"]) for r in g_early["rows"])
        self.assertIn("다중 사격 I", early_sups)
        self.assertIn("번개 조율", early_sups)
        self.assertIn("천둥의 전령", early_skills)
        self.assertIn("바람의 무희", early_skills)
        self.assertNotIn("분산 사격", early_sups)
        self.assertIn("Lv.14", g_early["footer_tip"])

        g_mid = get_skill_links_guide(45)
        self.assertIn("아이스샷", g_mid["stage_label"])
        mid_skills = " ".join(r["skill"] for r in g_mid["rows"])
        self.assertIn("얼음 화살", mid_skills)
        self.assertIn("얼음의 전령", mid_skills)
        self.assertIn("저격수의 징표", mid_skills)
        mid_sups = " ".join(" ".join(r["supports"]) for r in g_mid["rows"])
        self.assertIn("빠른 공격 I", mid_sups)
        self.assertIn("냉기 조율", mid_sups)
        self.assertIn("원소 병기 I", mid_sups)
        self.assertIn("모래시계", mid_sups)
        self.assertIn("원소 병기 I", mid_sups)

        g_end = get_skill_links_guide(78)
        self.assertIn("엔드게임", g_end["stage_label"])
        end_skills = " ".join(r["skill"] for r in g_end["rows"])
        self.assertIn("얼음 화살", end_skills)
        self.assertIn("연발 사격", end_skills)
        end_sups = " ".join(" ".join(r["supports"]) for r in g_end["rows"])
        self.assertIn("초치명타", end_sups)
        self.assertIn("바람의 무희", end_skills)

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtCore, QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        ov = SkillLinksOverlay()
        try:
            self.assertTrue(bool(ov.windowFlags() & QtCore.Qt.WindowType.WindowTransparentForInput))
            self.assertTrue(bool(ov.windowFlags() & QtCore.Qt.WindowType.WindowDoesNotAcceptFocus))
            ov.set_level(12)
            ov.resize(390, 460)
            ov.show()
            ov.repaint()
            self.assertTrue(ov.isVisible())
            ov.set_level(45)
            ov.repaint()
            ov.set_level(78)
            ov.repaint()
            ov.hide()
            self.assertFalse(ov.isVisible())
        finally:
            ov.close()
            app.processEvents()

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

    def test_support_mode_places_side_card_outside_panel_without_overlap(self) -> None:
        """보조 젬 모드(support)에서는 추천 가이드가 젬 가공 창 오른쪽 바깥(>= panel_right + 10)에 배치되어 목록을 가리지 않아야 함."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        ov = GemCuttingOverlay()
        try:
            ov.set_level(24)
            ov.set_mode("support")
            ov.show()
            # 1920x1080 게임 창 중앙(x=540..1380)에 젬 가공 창 배치 -> 오른쪽 바깥 공간 충분
            panel_x, panel_y, panel_w, panel_h = 540, 120, 840, 820
            ov.sync_to_panel_rect(
                panel_x,
                panel_y,
                panel_w,
                panel_h,
                bounds_rect=(0, 0, 1920, 1080),
            )
            ov.repaint()
            rect = ov._last_target_rect
            self.assertIsNotNone(rect)
            ov_l, ov_t, ov_r, ov_b = rect
            self.assertGreaterEqual(
                ov_l,
                panel_x + panel_w + 10,
                f"보조 젬 추천 카드가 젬 가공 창 오른쪽 바깥에 배치되지 않음: overlay={rect}, panel_right={panel_x + panel_w}",
            )
            self.assertLessEqual(ov_r, 1920)

            # 오른쪽 공간이 부족하면 왼쪽 바깥(ov_r <= panel_x - 10)으로 자동 폴백
            ov.sync_to_panel_rect(
                1050,
                120,
                840,
                820,
                bounds_rect=(0, 0, 1920, 1080),
            )
            rect_left = ov._last_target_rect
            self.assertLessEqual(
                rect_left[2],
                1050 - 10,
                f"우측 공간 부족 시 왼쪽 바깥 폴백 실패: overlay={rect_left}",
            )
        finally:
            ov.close()
            app.processEvents()

    def test_poll_gem_cutting_and_skills_require_2_consecutive_hits_debounce(self) -> None:
        """스킬/젬 추천 오버레이는 1프레임 단발 오탐에서는 뜨지 않고 2프레임 연속 감지 시에만 표시되어야 함."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from unittest.mock import patch
        import numpy as np
        from PySide6 import QtWidgets
        from overlay_ui import Poe2OverlayWindow
        from win_utils import WindowRectInfo

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        win = Poe2OverlayWindow()
        try:
            win.guide_active = True
            win.show_ingame_ui_overlays = True
            win._last_poe_rect = WindowRectInfo(
                hwnd=12345,
                title="Path of Exile 2",
                class_name="POEWindowClass",
                left=0,
                top=0,
                right=1920,
                bottom=1080,
                width=1920,
                height=1080,
                is_foreground=True,
                is_minimized=False,
            )
            fake_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)

            # 1) 스킬 창 1프레임 단발 감지 -> show() 안 됨
            with (
                patch.object(win, "_is_poe2_active_foreground", return_value=True),
                patch("overlay_ui.get_client_rect_physical", return_value=(0, 0, 1920, 1080)),
                patch("overlay_ui.capture_rect_physical_bgr", return_value=fake_bgr),
                patch("overlay_ui.is_passive_tree_bgr", return_value=False),
                patch("overlay_ui.detect_gem_cutting_panel", return_value=None),
                patch("overlay_ui.detect_skills_panel", return_value=(40, 80, 520, 760)),
            ):
                win._poll_gem_cutting_panel()
                self.assertFalse(
                    win.skill_links_overlay.isVisible(),
                    "1프레임 단발 감지에서 skill_links_overlay가 뜨면 안 됩니다",
                )
                # 2프레임 연속 감지 -> 정상 표시
                win._poll_gem_cutting_panel()
                self.assertTrue(
                    win.skill_links_overlay.isVisible(),
                    "2프레임 연속 감지 시 skill_links_overlay가 표시되어야 합니다",
                )

            win.skill_links_overlay.hide()
            win._skill_links_hit_streak = 0

            # 2) 젬 가공 창(레거시 폴백 경로) 1프레임 단발 감지 -> show() 안 됨, 2프레임 연속 -> 정상 표시
            with (
                patch.object(win, "_is_poe2_active_foreground", return_value=True),
                patch("overlay_ui.has_ui_header_templates", return_value=False),
                patch("overlay_ui.get_client_rect_physical", return_value=(0, 0, 1920, 1080)),
                patch("overlay_ui.capture_rect_physical_bgr", return_value=fake_bgr),
                patch("overlay_ui.is_passive_tree_bgr", return_value=False),
                patch("overlay_ui.detect_gem_cutting_panel", return_value=(500, 120, 840, 820)),
                patch("overlay_ui.detect_gem_cutting_mode", return_value="support"),
            ):
                win._poll_gem_cutting_panel()
                self.assertFalse(
                    win.gem_cutting_overlay.isVisible(),
                    "1프레임 단발 감지에서 gem_cutting_overlay가 뜨면 안 됩니다",
                )
                win._poll_gem_cutting_panel()
                self.assertTrue(
                    win.gem_cutting_overlay.isVisible(),
                    "2프레임 연속 감지 시 gem_cutting_overlay가 표시되어야 합니다",
                )
        finally:
            win._quitting = True
            win.close()
            app.processEvents()

    def test_spirit_gem_mode_detection_and_side_card_recommendations(self) -> None:
        """정신력 스킬 젬(mode='spirit') 감지, 레벨별 TOP 3 추천, 우측 바깥 사이드 카드 배치 검증."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import numpy as np
        from PySide6 import QtWidgets
        from gem_cutting_overlay import (
            GemCuttingOverlay,
            detect_gem_cutting_mode,
            get_recommended_spirit_gems,
        )

        # 1) 부제목 텍스트 기반 spirit 모드 감지
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertEqual(detect_gem_cutting_mode(dummy, (300, 80, 600, 560), subtitle_text="정신력 스킬 젬"), "spirit")
        self.assertEqual(detect_gem_cutting_mode(dummy, (300, 80, 600, 560), subtitle_text="Spirit Skill Gems"), "spirit")

        # 2) 레벨별 TOP 3 추천 검증 (최신 1.0: Lv.1~13 번개, Lv.14+ 얼음의 전령 1순위)
        early = get_recommended_spirit_gems(level=10)
        self.assertEqual(len(early), 3)
        self.assertIn("천둥의 전령", early[0]["name"])
        self.assertIn("바람", early[1]["name"])
        self.assertIn("얼음의 전령", early[2]["name"])

        ice = get_recommended_spirit_gems(level=15)
        self.assertEqual(len(ice), 3)
        self.assertIn("얼음의 전령", ice[0]["name"])
        self.assertIn("바람", ice[1]["name"])
        self.assertIn("천둥의 전령", ice[2]["name"])

        # 3) spirit 모드 사이드 카드가 젬 가공 창 오른쪽 바깥에 겹침 0%로 배치·렌더링되는지 검증
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        ov = GemCuttingOverlay()
        try:
            ov.set_level(14)
            ov.set_mode("spirit")
            self.assertEqual(ov._mode, "spirit")
            ov.show()
            panel_x, panel_y, panel_w, panel_h = 500, 100, 820, 800
            ov.sync_to_panel_rect(panel_x, panel_y, panel_w, panel_h, bounds_rect=(0, 0, 1920, 1080))
            ov.repaint()
            rect = ov._last_target_rect
            self.assertIsNotNone(rect)
            self.assertGreaterEqual(rect[0], panel_x + panel_w + 10, f"우측 바깥 배치 실패: {rect}")
        finally:
            ov.close()
            app.processEvents()

    def test_g_hotkey_immediately_toggles_skill_links_overlay_and_protects_from_vision_miss(self) -> None:
        """SafeGlobalHotkeyPoller에 G 키 포함 + POE2 포그라운드 G 키 토글 시 SkillLinksOverlay 즉시 표시/ESC 닫힘 검증."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from unittest.mock import patch
        from PySide6 import QtWidgets
        from overlay_ui import Poe2OverlayWindow
        from win_utils import SafeGlobalHotkeyPoller, VK_G, WindowRectInfo

        poller = SafeGlobalHotkeyPoller()
        self.assertEqual(poller.vk_codes.get("G"), VK_G)

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        win = Poe2OverlayWindow()
        try:
            win.guide_active = True
            win.show_ingame_ui_overlays = True
            win._last_poe_rect = WindowRectInfo(
                hwnd=12345,
                title="Path of Exile 2",
                class_name="POEWindowClass",
                left=0,
                top=0,
                right=1920,
                bottom=1080,
                width=1920,
                height=1080,
                is_foreground=True,
                is_minimized=False,
            )
            with patch("overlay_ui.QtCore.QTimer.singleShot") as mock_shot:
                win._handle_hotkey("G", poe_fg=True)
                self.assertFalse(win.skill_links_overlay.isVisible(), "G 키가 블라인드 토글로 즉시 표시되면 안 됨")
                self.assertTrue(mock_shot.called, "G 키 입력 시 화면 감시 singleShot이 예약되어야 함")

            # ESC 키 -> 열려 있던 스킬 링크 오버레이 즉시 닫힘
            win.skill_links_overlay.show()
            win._handle_hotkey("ESC", poe_fg=True)
            self.assertFalse(win.skill_links_overlay.isVisible())
        finally:
            win._quitting = True
            win.close()
            app.processEvents()

    def test_lv15_poe2_1_0_iceshot_passive_skill_spirit_and_links_alignment(self) -> None:
        """최신 POE2 1.0 기준 Lv.14 해금 -> Lv.15에서 패시브·스킬젬·정신력젬·보조젬·스킬 링크 모두 얼음 화살 전환 구간이어야 함."""
        from data_loader import GuideDataStore
        from gem_cutting_overlay import get_recommended_spirit_gems
        from gem_guide import evaluate_gem_clipboard

        # 1) 패시브 단계: Lv.1~13 번개, Lv.15는 즉시 Stage 2 (얼음 화살 전환 + 번개 리스펙)
        store = GuideDataStore()
        st13 = store.match_passive_stage(13)
        st15 = store.match_passive_stage(15)
        self.assertEqual(st13["id"], "stage1_act1_2_lightning")
        self.assertEqual(st13["level_max"], 13)
        self.assertEqual(st15["id"], "stage2_act3_iceshot_swap")
        self.assertEqual(st15["level_min"], 14)
        self.assertTrue(len(st15.get("respec_remove", [])) >= 1)

        # 2) 스킬 젬 가공 추천: Lv.15에서 1순위는 얼음 화살
        bow15 = get_recommended_bow_gems(15)
        self.assertEqual(bow15[0]["name"], "얼음 화살")

        # 3) 정신력 젬 가공 추천: Lv.10 천둥의 전령 1순위, Lv.15 얼음의 전령 1순위
        spirit10 = get_recommended_spirit_gems(10)
        spirit15 = get_recommended_spirit_gems(15)
        self.assertIn("천둥의 전령", spirit10[0]["name"])
        self.assertIn("얼음의 전령", spirit15[0]["name"])

        # 4) 보조 젬 추천 & G키 스킬 링크 가이드: Lv.15에서 지금 배울 수 있는 스킬만 포함, 미해금 고레벨 스킬 제외!
        sup15 = get_recommended_support_gems(15)
        self.assertIn("얼음 화살", sup15[0]["skill"])
        links15 = get_skill_links_guide(15)
        self.assertIn("얼음 화살", links15["stage_label"])
        all_link_text = " ".join(
            r["skill"] + " " + " ".join(r["supports"]) for r in links15["rows"]
        )
        for kw in ("얼음 화살", "저격", "탈출 사격", "얼음의 전령", "바람의 무희"):
            self.assertIn(kw, all_link_text, f"Lv.15 스킬 링크 가이드에 {kw} 누락: {all_link_text}")
        self.assertNotIn("얼어붙는 포화", all_link_text)
        for locked_kw in ("전투 격분", "회오리 사격", "혼의 춤", "초치명타"):
            self.assertNotIn(locked_kw, all_link_text, f"Lv.15 미해금 스킬({locked_kw})이 섞여 있음: {all_link_text}")
            self.assertFalse(
                any(locked_kw in s["name"] for s in spirit15),
                f"Lv.15 정신력 추천에 미해금({locked_kw})이 섞여 있음",
            )

        # 5) Ctrl+C 젬 평가: Lv.15에서 얼음 화살은 즉시 교체 추천
        res = evaluate_gem_clipboard(
            "아이템 종류: 스킬 젬\n아이템 희귀도: 젬\n얼음 화살\n--------\n레벨: 5\n",
            level=15,
        )
        self.assertIsNotNone(res)
        self.assertEqual(res["verdict_kind"], "replace")

        # 6) 현재 레벨 맞춤 구매 추천 장비(build_level_buy_recommendations): 장착 중 vs 구매 추천 + 미해금 고레벨 제외
        from overlay_ui import build_level_buy_recommendations

        recs_lv15 = build_level_buy_recommendations(
            15,
            {"bow": {"name": "과부우박 (Widowhail)"}},
        )
        joined15 = "\n".join(recs_lv15)
        self.assertIn("✅ 장착 중", joined15)
        self.assertIn("과부우박", joined15)
        self.assertIn("🛒 지금 구매 추천", joined15)
        self.assertIn("방랑벽", joined15)
        self.assertNotIn("록토니얼", joined15, "Lv.15에 Lv.16+ 록토니얼의 손길이 추천되면 안 됨")
        self.assertNotIn("전율강철", joined15, "Lv.15에 Lv.27+ 전율강철이 추천되면 안 됨")

        recs_lv28 = build_level_buy_recommendations(28, {})
        joined28 = "\n".join(recs_lv28)
        self.assertIn("록토니얼의 손길", joined28)
        self.assertIn("전율강철", joined28)

    def test_official_poe2_korean_gem_names_zero_legacy_freezing_salvo(self) -> None:
        """data/skill_gem_guide.json, gem_cutting_overlay.py, data_loader.py에서 공식 한글명(얼어붙는 포화·바람의 무희) 통일 및 빙결 일제 사격 잔존 0건."""
        root = Path(__file__).resolve().parent
        for rel in ("data/skill_gem_guide.json", "gem_cutting_overlay.py", "data_loader.py"):
            txt = (root / rel).read_text(encoding="utf-8")
            self.assertNotIn("빙결 일제 사격", txt, f"{rel}에 구명칭 '빙결 일제 사격' 잔존")
            self.assertNotIn("빙결 일제사격", txt, f"{rel}에 구명칭 '빙결 일제사격' 잔존")

        from gem_cutting_overlay import get_recommended_spirit_gems

        spirit15 = get_recommended_spirit_gems(15)
        self.assertEqual(spirit15[1]["name"], "바람의 무희 (Lv.14)")
        links15 = get_skill_links_guide(15)
        all_txt = " ".join(r["skill"] + " " + " ".join(r["supports"]) for r in links15["rows"])
        self.assertIn("저격", all_txt)
        self.assertNotIn("얼어붙는 포화", all_txt)
        self.assertIn("바람의 무희", all_txt)

        # 감지용 그리드 좌표에는 얼어붙는 포화를 유지하고, Lv.41 추천에는 저격 1~4등급 보조 5종만 노출
        self.assertIn("얼어붙는 포화", BOW_GEM_POSITIONS)
        links41 = get_skill_links_guide(41)
        snipe_rows = [r for r in links41["rows"] if r["skill"].split("(")[0].strip() == "저격"]
        self.assertEqual(len(snipe_rows), 1)
        self.assertEqual(
            snipe_rows[0]["supports"],
            ["기회의 창 I(Lv.1)", "모래시계(Lv.1)", "원거리 사격 I(Lv.14)", "요지부동 II(Lv.31)", "완벽(Lv.41)"],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
