"""카카오 POE2 Ctrl+C 한글 아이템 파싱 · 3단 판정 · 1:1 장착 비교 · 인게임 카드 GUI 스모크 테스트."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

from clipboard_eval import ItemClipboardEvaluator
from equipped_compare import (
    UpgradeToastBanner,
    compare_with_equipped,
    decide_item_action,
    item_eval_to_equipped_record,
)
from trade_price import PriceQuote

REPO_DIR = Path(__file__).resolve().parent
RULES = json.loads((REPO_DIR / "data" / "item_eval_rules.json").read_text(encoding="utf-8"))

# 실제 카카오 POE2 인게임 Ctrl+C 원문 (일반 활)
KAKAO_NORMAL_BOW = """아이템 종류: 활
아이템 희귀도: 일반
조잡한 활
--------
물리 피해: 6-9
치명타 명중 확률: 5.00%
초당 공격 횟수: 1.20
--------
아이템 레벨: 1
"""

# 카카오 POE2 희귀 활 (초반~중반 업그레이드)
KAKAO_RARE_BOW_GOOD = """아이템 종류: 활
아이템 희귀도: 희귀
서리의 송곳니
전문 이중시위 활
--------
물리 피해: 112-215
치명타 명중 확률: 6.50%
초당 공격 횟수: 1.44
--------
요구 사항:
레벨: 45
--------
아이템 레벨: 62
--------
화살 1개 추가 발사
물리 피해 135% 증가
냉기 피해 38~74 추가
공격 속도 16% 증가
"""

# 카카오 POE2 희귀 활 (기존 장착용 하위 활)
KAKAO_RARE_BOW_OLD = """아이템 종류: 활
아이템 희귀도: 희귀
낡은 나무 활
짧은 활
--------
물리 피해: 30-55
치명타 명중 확률: 5.00%
초당 공격 횟수: 1.20
--------
아이템 레벨: 28
--------
물리 피해 45% 증가
"""

# 카카오 POE2 희귀 화살통
KAKAO_RARE_QUIVER = """아이템 종류: 화살통
아이템 희귀도: 희귀
서리깃 화살통
준비된 화살통
--------
아이템 레벨: 70
--------
활 스킬로 주는 피해 32% 증가
모든 투사체 스킬 레벨 +2
공격 속도 12% 증가
치명타 피해 보너스 28% 증가
"""

# 카카오 POE2 고유 허리띠 (비빌드/하위여도 시세 높으면 판매 추천)
KAKAO_UNIQUE_BELT = """아이템 종류: 허리띠
아이템 희귀도: 고유
헤드헌터
무거운 허리띠
--------
아이템 레벨: 80
--------
힘 +35
"""


class TestKakaoItemEvalAndVerdict(unittest.TestCase):
    def setUp(self) -> None:
        self.ev = ItemClipboardEvaluator(RULES)

    def test_real_kakao_normal_bow_recognized_and_base_stats_not_falsely_scored(self):
        self.assertTrue(ItemClipboardEvaluator.is_poe_item_text(KAKAO_NORMAL_BOW))
        res = self.ev.evaluate(KAKAO_NORMAL_BOW, current_level=10)
        self.assertTrue(res.is_poe_item)
        self.assertEqual(res.slot_key, "bow")
        self.assertEqual(res.rarity, "일반")
        self.assertEqual(res.name, "조잡한 활")
        self.assertEqual(res.score, 0)
        self.assertEqual(res.grade, "C")

        comp = compare_with_equipped(res, None)
        verdict = decide_item_action(res, comp, quote=None)
        self.assertEqual(verdict.action_key, "salvage")
        self.assertIn("상점 분해", verdict.badge_text)

    def test_kakao_rare_bow_and_quiver_upgrade_and_keep_comparison(self):
        old_bow = self.ev.evaluate(KAKAO_RARE_BOW_OLD, current_level=50)
        good_bow = self.ev.evaluate(KAKAO_RARE_BOW_GOOD, current_level=50)
        quiver = self.ev.evaluate(KAKAO_RARE_QUIVER, current_level=72)

        self.assertTrue(old_bow.is_poe_item and good_bow.is_poe_item and quiver.is_poe_item)
        self.assertEqual(quiver.slot_key, "quiver")
        self.assertIn(good_bow.grade, ("S", "A"))
        self.assertIn(quiver.grade, ("S", "A"))

        # 기존 활 등록 후 새 활 비교 -> 업그레이드 & 착용 추천
        eq_old = item_eval_to_equipped_record(old_bow)
        comp_up = compare_with_equipped(good_bow, eq_old)
        self.assertEqual(comp_up.status, "upgrade")
        self.assertGreater(comp_up.delta, 0)
        self.assertEqual(comp_up.equipped_name, old_bow.name)
        v_up = decide_item_action(good_bow, comp_up, quote=None)
        self.assertEqual(v_up.action_key, "equip")
        self.assertIn("착용 추천", v_up.badge_text)

        # 좋은 활 등록 후 낡은 활 비교 -> keep & 상점 분해
        eq_good = item_eval_to_equipped_record(good_bow)
        comp_down = compare_with_equipped(old_bow, eq_good)
        self.assertEqual(comp_down.status, "keep")
        self.assertLess(comp_down.delta, 0)
        self.assertTrue(len(comp_down.missing_mods) > 0)
        v_down = decide_item_action(old_bow, comp_down, quote=None)
        self.assertEqual(v_down.action_key, "salvage")

    def test_high_trade_value_item_gets_sell_recommendation(self):
        belt = self.ev.evaluate(KAKAO_UNIQUE_BELT, current_level=85)
        self.assertTrue(belt.is_poe_item)
        self.assertEqual(belt.slot_key, "belt")

        # 이미 좋은 벨트 장착 중이라 착용은 비추천이지만 시세가 230디바인 -> 거래소 판매 추천
        eq_belt = {"slot_key": "belt", "name": "내 종결 허리띠", "score": 90, "mod_labels": ["최대 생명력"]}
        comp = compare_with_equipped(belt, eq_belt)
        self.assertEqual(comp.status, "keep")

        quote = PriceQuote(
            found=True,
            summary="약 230 디바인 (≈ 29,900 엑잘)",
            divine_value=230.0,
            exalt_value=29900.0,
            source="poe2scout 실시간",
            trade_url="https://www.pathofexile.com/trade2/search/poe2/Conquerors%20of%20Wraeclast",
            league="Conquerors of Wraeclast",
        )
        verdict = decide_item_action(belt, comp, quote=quote)
        self.assertEqual(verdict.action_key, "sell")
        self.assertIn("거래소 판매 추천", verdict.badge_text)


class TestInGameItemCardGUISmoke(unittest.TestCase):
    def test_upgrade_toast_card_render_price_update_and_register_signal(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        ev_engine = ItemClipboardEvaluator(RULES)
        belt = ev_engine.evaluate(KAKAO_UNIQUE_BELT, current_level=85)
        eq_belt = {"slot_key": "belt", "name": "내 종결 허리띠", "score": 90, "mod_labels": ["최대 생명력"]}
        comp = compare_with_equipped(belt, eq_belt)

        card = UpgradeToastBanner()
        clicked = []
        card.register_equipped_requested.connect(lambda: clicked.append(True))

        card.show_comparison(
            comp,
            poe_rect=None,
            duration_ms=9000,
            context_line="Lv.85 엔드게임",
            price_line="💰 거래소 시세: 조회 중...",
            ev=belt,
        )
        self.assertIn("상점 분해", card.lbl_badge.text())
        self.assertIn("내 종결 허리띠 (90점)", card.lbl_compare_line.text())

        # 비동기 시세 도착 시 결론 배지가 '거래소 판매 추천'으로 동적 갱신되는지 확인
        quote = PriceQuote(
            found=True,
            summary="약 15 엑잘",
            divine_value=0.12,
            exalt_value=15.0,
            source="poe2scout 실시간",
            trade_url="https://www.pathofexile.com/trade2/search/poe2/Conquerors%20of%20Wraeclast",
            league="Conquerors of Wraeclast",
        )
        card.update_price_quote(quote, "💰 거래소 시세: 약 15 엑잘 (0.12 디바인)")
        self.assertIn("거래소 판매 추천", card.lbl_badge.text())
        self.assertIn("15 엑잘", card.lbl_price.text())

        # 하단 [내 현재 장비로 등록] 버튼 클릭 시그널 + 350ms 자동 닫힘 확인
        card.btn_register_eq.click()
        self.assertEqual(clicked, [True])
        self.assertFalse(card.btn_register_eq.isEnabled())
        self.assertIn("등록 완료", card.btn_register_eq.text())

        import time
        deadline = time.monotonic() + 0.8
        while card.isVisible() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        self.assertFalse(card.isVisible())

        # 이미 등록된 내 장비와 동일한 아이템 -> '🛡️ 현재 장착 중인 내 장비' 배지 + 등록 버튼 숨김!
        from equipped_compare import is_same_as_equipped
        eq_same = item_eval_to_equipped_record(belt)
        self.assertTrue(is_same_as_equipped(belt, eq_same))
        card.show_comparison(
            compare_with_equipped(belt, eq_same),
            poe_rect=None,
            duration_ms=9000,
            ev=belt,
            is_already_equipped=True,
        )
        self.assertIn("현재 장착 중인 내 장비", card.lbl_badge.text())
        self.assertFalse(card.btn_register_eq.isVisible())

        # 비거래/빈 시세 도착 시 인게임 카드에서 시세 줄이 깔끔히 숨겨지는지 검증
        empty_q = PriceQuote(
            found=False,
            summary="",
            divine_value=None,
            exalt_value=None,
            source="거래 비대상",
            trade_url="",
            league="Conquerors of Wraeclast",
        )
        card.update_price_quote(empty_q, "")
        self.assertFalse(card.lbl_price.isVisible())

        card.close()
        app.processEvents()

    def test_tutorial_guide_banner_all_methods_manual_close_only(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from equipped_compare import TutorialGuideBanner

        app = QApplication.instance() or QApplication([])
        banner = TutorialGuideBanner()
        try:
            # 1) 구역 입장 안내: duration_ms가 넘어와도 자동 닫힘 타이머 비활성 + 수동 닫기 전용!
            banner.show_zone_entry(1, "진흙 토굴", "보스 처치", "클리어펠", duration_ms=7000)
            self.assertTrue(banner.isVisible())
            self.assertFalse(banner._hide_timer.isActive())
            self.assertTrue(banner.btn_close.isVisible())
            self.assertTrue(banner.has_pending_manual_banner())

            # 2) 레벨업 안내: 기존 배너 자연 갱신 + 자동 닫힘 타이머 비활성 + 수동 닫기 전용!
            banner.show_level_up(12, "활 교체 점검", duration_ms=8000)
            self.assertIn("Lv.12", banner.lbl_title.text())
            self.assertFalse(banner._hide_timer.isActive())
            self.assertTrue(banner.btn_close.isVisible())
            self.assertTrue(banner.has_pending_manual_banner())

            # 3) 커스텀/일반 상단 가이드(show_custom_banner / show_guide): 자동 닫힘 타이머 비활성!
            banner.show_custom_banner("안내", "테스트 본문", duration_ms=7000)
            self.assertFalse(banner._hide_timer.isActive())
            self.assertTrue(banner.btn_close.isVisible())
            self.assertTrue(banner.has_pending_manual_banner())

            banner.show_guide("가이드 제목", "가이드 본문", auto_close_ms=5000)
            self.assertFalse(banner._hide_timer.isActive())
            self.assertTrue(banner.btn_close.isVisible())
            self.assertTrue(banner.has_pending_manual_banner())

            # 4) 다른 앱 전환 임시 hide() 후 POE2 복귀 시 미확인 배너 복원
            banner.hide()
            self.assertTrue(banner.has_pending_manual_banner())
            banner.restore_if_pending(None)
            self.assertTrue(banner.isVisible())

            # 5) 사용자가 [× 닫기](dismiss_by_user) 클릭 시에만 완전 종료!
            banner.btn_close.click()
            self.assertFalse(banner.isVisible())
            self.assertFalse(banner.has_pending_manual_banner())

            # 6) 하단 중앙 배치: 경험치 바(최하단 1.5~2%) 바로 위 여백(2.5~4%) 검증
            bx_1080, by_1080 = banner.compute_bottom_center_pos(0, 0, 1920, 1080, 540, 88)
            gap_1080 = 1080 - (by_1080 + 88)
            self.assertEqual(bx_1080, (1920 - 540) // 2)
            self.assertEqual(gap_1080, 30)  # round(1080 * 0.028) = 30

            bx_1550, by_1550 = banner.compute_bottom_center_pos(0, 0, 2560, 1550, 540, 88)
            gap_1550 = 1550 - (by_1550 + 88)
            self.assertEqual(bx_1550, (2560 - 540) // 2)
            self.assertEqual(gap_1550, 43)  # round(1550 * 0.028) = 43
        finally:
            banner.close()
            app.processEvents()

    def test_hotkey_auto_tab_switch_and_dashboard_return(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from overlay_ui import Poe2OverlayWindow

        app = QApplication.instance() or QApplication([])
        win = Poe2OverlayWindow()
        try:
            win.guide_active = True
            win.show_passive_overlay = True
            self.assertEqual(win.stack.currentIndex(), 0)

            # 1) I 첫 입력 -> 아이템 탭(3), I 두 번째 입력 -> 대시보드(0) 복귀
            win._handle_hotkey("I", poe_fg=True)
            self.assertEqual(win.stack.currentIndex(), 3)
            self.assertEqual(win._auto_switched_from_key, "I")
            win._handle_hotkey("I", poe_fg=True)
            self.assertEqual(win.stack.currentIndex(), 0)
            self.assertIsNone(win._auto_switched_from_key)

            # 2) I 첫 입력 -> 아이템 탭(3), ESC 입력 -> 대시보드(0) 복귀
            win._handle_hotkey("I", poe_fg=True)
            self.assertEqual(win.stack.currentIndex(), 3)
            win._handle_hotkey("ESC", poe_fg=True)
            self.assertEqual(win.stack.currentIndex(), 0)
            self.assertIsNone(win._auto_switched_from_key)

            # 3-a) P 열기 -> 패시브 탭(2), P 닫기 -> 대시보드(0) 복귀
            win._handle_hotkey("P", poe_fg=True)
            self.assertTrue(win.passive_canvas.isVisible())
            self.assertEqual(win.stack.currentIndex(), 2)
            self.assertEqual(win._auto_switched_from_key, "P")
            win._handle_hotkey("P", poe_fg=True)
            self.assertFalse(win.passive_canvas.isVisible())
            self.assertEqual(win.stack.currentIndex(), 0)
            self.assertIsNone(win._auto_switched_from_key)

            # 3-b) P 열기 -> 패시브 탭(2), ESC 닫기 -> 대시보드(0) 복귀
            win._handle_hotkey("P", poe_fg=True)
            self.assertTrue(win.passive_canvas.isVisible())
            self.assertEqual(win.stack.currentIndex(), 2)
            win._handle_hotkey("ESC", poe_fg=True)
            self.assertFalse(win.passive_canvas.isVisible())
            self.assertEqual(win.stack.currentIndex(), 0)
            self.assertIsNone(win._auto_switched_from_key)

            # 4) 수동 탭 클릭 후 ESC -> 사용자가 고른 탭 유지
            win.nav_buttons[3].click()
            self.assertEqual(win.stack.currentIndex(), 3)
            self.assertIsNone(win._auto_switched_from_key)
            win._handle_hotkey("ESC", poe_fg=True)
            self.assertEqual(win.stack.currentIndex(), 3)
        finally:
            win._quitting = True
            win.close()
            app.processEvents()

    def test_inventory_ctrl_c_item_preserves_i_and_esc_dashboard_return(self):
        """I로 인벤토리 열기 -> Ctrl+C 아이템 평가(switch_page=True) -> I 또는 ESC로 닫을 때 대시보드(0) 자동 복귀."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication
        from overlay_ui import Poe2OverlayWindow

        app = QApplication.instance() or QApplication([])
        win = Poe2OverlayWindow()
        try:
            win.guide_active = True
            win.show_item_toast = False
            with patch.object(win, "_start_async_price_lookup"):
                # 1) I 열기 -> Ctrl+C 아이템 평가 -> I 닫기 -> 대시보드(0) 복귀
                win._handle_hotkey("I", poe_fg=True)
                self.assertEqual(win.stack.currentIndex(), 3)
                self.assertEqual(win._auto_switched_from_key, "I")

                win._evaluate_and_display_item(KAKAO_RARE_BOW_GOOD, switch_page=True)
                self.assertEqual(win.stack.currentIndex(), 3)
                self.assertEqual(win._auto_switched_from_key, "I")

                win._handle_hotkey("I", poe_fg=True)
                self.assertEqual(win.stack.currentIndex(), 0)
                self.assertIsNone(win._auto_switched_from_key)

                # 2) I 열기 -> Ctrl+C 아이템 평가 -> ESC 닫기 -> 대시보드(0) 복귀
                win._handle_hotkey("I", poe_fg=True)
                self.assertEqual(win.stack.currentIndex(), 3)
                win._evaluate_and_display_item(KAKAO_RARE_BOW_GOOD, switch_page=True)
                self.assertEqual(win._auto_switched_from_key, "I")

                win._handle_hotkey("ESC", poe_fg=True)
                self.assertEqual(win.stack.currentIndex(), 0)
                self.assertIsNone(win._auto_switched_from_key)
        finally:
            win._quitting = True
            win.close()
            app.processEvents()

    def test_is_passive_tree_bgr_detects_real_passive_screen_and_rejects_gameplay(self):
        """순수 BGR 판별 함수 is_passive_tree_bgr이 실제 패시브 스킬 창은 True, 일반 게임 화면·전체 밝은 배너는 False를 반환해야 함."""
        import cv2
        import numpy as np
        from pathlib import Path
        from passive_canvas import is_passive_tree_bgr

        # 1) 합성 패시브 스킬 상단 14% 띠 (중앙 황금 배너 + 아래/우상단 어두운 배경) -> True
        band = np.full((150, 1280, 3), (18, 16, 14), dtype=np.uint8)
        band[4:38, int(1280 * 0.43) : int(1280 * 0.57)] = (85, 165, 210)  # BGR 황금색 배너
        self.assertTrue(is_passive_tree_bgr(band))

        # 2) 화면 전체 폭에 걸쳐 밝은 황금색이 퍼진 비패시브 UI -> False
        wide_gold = band.copy()
        wide_gold[4:38, int(1280 * 0.15) : int(1280 * 0.85)] = (85, 165, 210)
        self.assertFalse(is_passive_tree_bgr(wide_gold))

        # 3) 실제 패시브 스킬 창 스샷(전체 + 상단 14% 띠 모두 True)
        passive_shot = Path(
            r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797234892153_95a9b14d.jpg"
        )
        if passive_shot.is_file():
            img_p = cv2.imread(str(passive_shot))
            self.assertTrue(is_passive_tree_bgr(img_p), "실제 패시브 스킬 창 전체 이미지를 감지하지 못함")
            top_p = img_p[: max(20, int(img_p.shape[0] * 0.14)), :]
            self.assertTrue(is_passive_tree_bgr(top_p), "실제 패시브 스킬 창 상단 14% 띠를 감지하지 못함")

        # 4) 실제 일반 게임 화면 2장 -> False (오탐 0%)
        for fname in ("media_1797306958399_51162105.jpg", "media_1797306219060_3bcaebfc.jpg"):
            gpath = Path(r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded") / fname
            if gpath.is_file():
                img_g = cv2.imread(str(gpath))
                self.assertFalse(is_passive_tree_bgr(img_g), f"일반 게임 화면을 패시브 창으로 오탐: {fname}")

    def test_mouse_passive_auto_detect_opens_overlay_switches_tab_and_returns_dashboard(self):
        """마우스 +1 버튼 등으로 패시브 창이 자동 감지되면 오버레이 열림 + 패시브 탭(1) 전환, 닫히면 대시보드(0) 복귀."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication
        from overlay_ui import Poe2OverlayWindow
        from win_utils import WindowRectInfo

        app = QApplication.instance() or QApplication([])
        win = Poe2OverlayWindow()
        try:
            win.guide_active = True
            win.show_passive_overlay = True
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
            win.switch_page(0, manual=True)
            self.assertEqual(win.stack.currentIndex(), 0)

            from ui_header_detector import UiHeaderState

            win._last_ui_headers = UiHeaderState(visible_panels={"passive"}, pause_minimap=True)
            with (
                patch.object(win, "_is_poe2_active_foreground", return_value=True),
                patch("overlay_ui.is_passive_tree_screen_open", return_value=True),
                patch.object(win.passive_canvas, "open_overlay") as mock_open,
                patch.object(win.passive_canvas, "isVisible", return_value=False),
            ):
                win._poll_passive_tree_screen()
                win._poll_passive_tree_screen()
                mock_open.assert_called_once()
                self.assertEqual(win.stack.currentIndex(), 2, "마우스 자동 감지 시 패시브 탭(2)으로 전환되어야 함")
                self.assertEqual(win._auto_switched_from_key, "P")

            # 창 닫힘 감지(3회 미검출) -> 오버레이 닫힘 + 대시보드(0) 자동 복귀
            win._last_ui_headers = UiHeaderState()
            with (
                patch.object(win, "_is_poe2_active_foreground", return_value=True),
                patch("overlay_ui.is_passive_tree_screen_open", return_value=False),
                patch.object(win.passive_canvas, "close_overlay") as mock_close,
                patch.object(win.passive_canvas, "isVisible", return_value=True),
            ):
                win._poll_passive_tree_screen()
                win._poll_passive_tree_screen()
                win._poll_passive_tree_screen()
                mock_close.assert_called_once()
                self.assertEqual(win.stack.currentIndex(), 0, "패시브 창 닫힘 시 대시보드(0)로 자동 복귀해야 함")
                self.assertIsNone(win._auto_switched_from_key)
        finally:
            win._quitting = True
            win.close()
            app.processEvents()

    def test_is_passive_tree_screen_open_unpacks_client_rect_as_ltrb(self) -> None:
        """get_client_rect_physical()의 (left, top, right, bottom)을 (x, y, width, height)로 정확히 변환해 캡처해야 함."""
        from unittest.mock import patch
        from passive_canvas import is_passive_tree_screen_open
        from win_utils import WindowRectInfo

        poe_rect = WindowRectInfo(
            hwnd=99999,
            title="Path of Exile 2",
            class_name="POEWindowClass",
            left=1920,
            top=40,
            right=3840,
            bottom=1120,
            width=1920,
            height=1080,
            is_foreground=True,
            is_minimized=False,
        )
        captured_args = []

        def _fake_capture(x: int, y: int, w: int, h: int, max_width: int = 960):
            captured_args.append((x, y, w, h, max_width))
            return None

        with (
            patch("win_utils.get_client_rect_physical", return_value=(1920, 40, 3840, 1120)),
            patch("win_utils.capture_rect_physical_bgr", side_effect=_fake_capture),
        ):
            is_passive_tree_screen_open(poe_rect)

        self.assertEqual(len(captured_args), 1)
        x, y, w, h, max_w = captured_args[0]
        self.assertEqual((x, y), (1920, 40))
        self.assertEqual(w, 1920, f"right(3840)가 아닌 width(right-left=1920)여야 함: {w}")
        self.assertEqual(h, 151, f"round((1120-40)*0.14)=151이어야 함: {h}")
        self.assertEqual(max_w, 960)


if __name__ == "__main__":
    unittest.main(verbosity=2)
