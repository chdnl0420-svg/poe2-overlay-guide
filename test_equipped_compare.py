"""UpgradeToastBanner 반복 Ctrl+C 닫기 무반응 방지 회귀 테스트."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets

from equipped_compare import ComparisonResult, UpgradeToastBanner
from trade_price import PriceQuote


def _make_sample_comp() -> ComparisonResult:
    return ComparisonResult(
        status="upgrade",
        delta=24,
        headline="업그레이드 활",
        detail="물리 피해 증가",
        gained_mods=["물리 피해 120% 증가"],
        equipped_name="낡은 활",
        equipped_score=50,
        missing_mods=[],
    )


class TestUpgradeToastBannerCloseReliability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def _make_banner(self) -> UpgradeToastBanner:
        return UpgradeToastBanner()

    def test_dismiss_by_user_stops_timer_sets_flag_and_resets_on_reshow(self) -> None:
        banner = self._make_banner()
        try:
            banner.show_comparison(_make_sample_comp(), duration_ms=9000)
            self.assertTrue(banner.isVisible())
            self.assertFalse(getattr(banner, "_dismissed_by_user", True))
            self.assertTrue(banner._hide_timer.isActive())

            banner.dismiss_by_user()
            self.assertFalse(banner.isVisible())
            self.assertTrue(banner._dismissed_by_user)
            self.assertFalse(banner._hide_timer.isActive())

            # show_comparison 재호출 시 플래그 초기화 및 정상 표시
            banner.show_comparison(_make_sample_comp(), duration_ms=9000)
            self.assertTrue(banner.isVisible())
            self.assertFalse(banner._dismissed_by_user)

            banner.dismiss_by_user()
            self.assertTrue(banner._dismissed_by_user)

            # show_gem_guide 재호출 시에도 플래그 초기화 및 정상 표시
            banner.show_gem_guide({"gem_name": "번개 화살", "verdict_kind": "equip", "verdict_badge": "장착"})
            self.assertTrue(banner.isVisible())
            self.assertFalse(banner._dismissed_by_user)
        finally:
            banner.close()
            self._app.processEvents()

    def test_close_buttons_pressed_immediately_dismisses_banner(self) -> None:
        banner = self._make_banner()
        try:
            # 상단 X 버튼 pressed 시그널만으로 즉시 닫힘
            banner.show_comparison(_make_sample_comp())
            self.assertTrue(banner.isVisible())
            banner.btn_close_top.pressed.emit()
            self.assertFalse(banner.isVisible(), "btn_close_top.pressed 시 즉시 닫혀야 합니다")
            self.assertTrue(banner._dismissed_by_user)

            # 하단 닫기 버튼 pressed 시그널만으로 즉시 닫힘
            banner.show_comparison(_make_sample_comp())
            self.assertTrue(banner.isVisible())
            banner.btn_close_bottom.pressed.emit()
            self.assertFalse(banner.isVisible(), "btn_close_bottom.pressed 시 즉시 닫혀야 합니다")
            self.assertTrue(banner._dismissed_by_user)
        finally:
            banner.close()
            self._app.processEvents()

    def test_place_card_caches_win32_styles_once_per_hwnd_on_rapid_ctrl_c(self) -> None:
        banner = self._make_banner()
        try:
            with (
                patch("equipped_compare.set_window_click_through") as mock_ct,
                patch("equipped_compare.set_window_no_activate") as mock_na,
                patch("equipped_compare.set_exclude_from_capture") as mock_ec,
            ):
                for _ in range(5):
                    banner.show_comparison(_make_sample_comp())
                quote = PriceQuote(
                    found=True,
                    summary="약 25 엑잘",
                    divine_value=0.17,
                    exalt_value=25.0,
                    source="poe2scout",
                    trade_url="https://poe2.kakaogames.com/trade/search/poe2",
                    league="Conquerors of Wraeclast",
                )
                for _ in range(3):
                    banner.update_price_quote(quote, "💰 시세: 약 25 엑잘")

                self.assertEqual(mock_ct.call_count, 1, "반복 Ctrl+C에서도 Win32 스타일은 hwnd당 1회만 적용해야 함")
                self.assertEqual(mock_na.call_count, 1)
                self.assertEqual(mock_ec.call_count, 1)
        finally:
            banner.close()
            self._app.processEvents()

    def test_delayed_price_update_ignored_after_dismiss_or_hide(self) -> None:
        banner = self._make_banner()
        try:
            banner.show_comparison(_make_sample_comp())
            banner.dismiss_by_user()
            self.assertFalse(banner.isVisible())

            quote = PriceQuote(
                found=True,
                summary="약 30 엑잘",
                divine_value=0.20,
                exalt_value=30.0,
                source="poe2scout",
                trade_url="https://poe2.kakaogames.com/trade/search/poe2",
                league="Conquerors of Wraeclast",
            )
            with (
                patch.object(banner, "adjustSize") as mock_adj,
                patch.object(banner, "_place_card") as mock_place,
            ):
                banner.update_price_quote(quote, "💰 시세: 약 30 엑잘")
                banner.update_price_line("💰 시세: 약 30 엑잘")
                self.assertEqual(mock_adj.call_count, 0, "닫힌 뒤 지연 시세에서 adjustSize() 호출 금지")
                self.assertEqual(mock_place.call_count, 0, "닫힌 뒤 지연 시세에서 _place_card() 호출 금지")
                self.assertFalse(banner.isVisible())
        finally:
            banner.close()
            self._app.processEvents()

    def test_register_and_open_trade_buttons_respond_on_pressed_without_duplicate_fire(self) -> None:
        """등록/거래소 버튼이 pressed 시 즉시 동작하고, 이어지는 clicked에서는 중복 발행되지 않아야 함."""
        banner = self._make_banner()
        try:
            reg_calls = []
            trade_calls = []
            banner.register_equipped_requested.connect(lambda: reg_calls.append(1))
            banner.open_trade_requested.connect(trade_calls.append)

            quote = PriceQuote(
                found=True,
                summary="약 25 엑잘",
                divine_value=0.17,
                exalt_value=25.0,
                source="poe2scout",
                trade_url="https://poe2.kakaogames.com/trade/search/poe2",
                league="Conquerors of Wraeclast",
            )
            banner.show_comparison(_make_sample_comp(), quote=quote)
            banner.btn_register_eq.setEnabled(True)

            # pressed 시 즉시 1회 발행, 이어지는 clicked에서는 중복 발행 없음
            banner.btn_register_eq.pressed.emit()
            self.assertEqual(len(reg_calls), 1, "등록 버튼은 pressed 즉시 발행되어야 함")
            banner.btn_register_eq.clicked.emit()
            self.assertEqual(len(reg_calls), 1, "이어지는 clicked에서는 중복 발행되면 안 됨")

            banner.btn_open_trade.pressed.emit()
            self.assertEqual(len(trade_calls), 1, "거래소 버튼은 pressed 즉시 발행되어야 함")
            banner.btn_open_trade.clicked.emit()
            self.assertEqual(len(trade_calls), 1, "0.5초 디바운스로 중복 발행되면 안 됨")
            self.assertEqual(trade_calls[0], "https://poe2.kakaogames.com/trade/search/poe2")
        finally:
            banner.close()
            self._app.processEvents()

    def test_is_cursor_in_equipped_slot_area_distinguishes_equipped_vs_bag_and_ground(self) -> None:
        """장착 슬롯 영역(x: 62~99%, y: 8~50%)만 True, 가방(y>=52%)·바닥(x<62%)은 False."""
        from equipped_compare import is_cursor_in_equipped_slot_area
        from win_utils import WindowRectInfo

        rect = WindowRectInfo(
            hwnd=1,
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
        # 장착 슬롯(활/갑옷/투구 등): x=78%, y=28%
        self.assertTrue(is_cursor_in_equipped_slot_area((int(1920 * 0.78), int(1080 * 0.28)), rect))
        # 가방 칸: x=78%, y=65%
        self.assertFalse(is_cursor_in_equipped_slot_area((int(1920 * 0.78), int(1080 * 0.65)), rect))
        # 좌측 바닥/상점: x=30%, y=28%
        self.assertFalse(is_cursor_in_equipped_slot_area((int(1920 * 0.30), int(1080 * 0.28)), rect))
        self.assertFalse(is_cursor_in_equipped_slot_area(None, rect))

    def test_win_utils_64bit_window_long_ptr_argtypes_configured(self) -> None:
        """64비트 Windows에서 GetWindowLongPtrW / SetWindowLongPtrW의 argtypes와 restype이 명시되어야 함."""
        import ctypes
        import win_utils

        if not win_utils.IS_WINDOWS:
            self.skipTest("Windows 전용 테스트")
        get_fn, set_fn = win_utils._get_window_long_ptr_funcs()
        self.assertIsNotNone(get_fn.argtypes)
        self.assertEqual(get_fn.restype, ctypes.c_ssize_t)
        self.assertIsNotNone(set_fn.argtypes)
        self.assertEqual(set_fn.restype, ctypes.c_ssize_t)

    def test_status_pill_defaults_off_even_with_legacy_user_state_true(self) -> None:
        """기존 user_state에 show_status_pill=True가 남아 있어도 show_status_pill_v2 기본값 False로 꺼져 있어야 함."""
        from overlay_ui import Poe2OverlayWindow

        legacy_state = {"show_status_pill": True}
        with patch("overlay_ui.load_user_state", return_value=dict(legacy_state)):
            win = Poe2OverlayWindow()
            try:
                self.assertFalse(win.show_status_pill, "show_status_pill_v2 기본값은 False여야 함")
                self.assertFalse(win.chk_status_pill.isChecked())
            finally:
                win._quitting = True
                win.close()
                self._app.processEvents()

    def test_toast_banner_no_focus_block_right_click_and_esc_dismiss(self) -> None:
        """UpgradeToastBanner는 WindowDoesNotAcceptFocus 없이 WA_ShowWithoutActivating을 유지하고, 우클릭 및 ESC로 즉시 닫혀야 함."""
        from PySide6 import QtCore, QtGui
        from overlay_ui import Poe2OverlayWindow

        banner = self._make_banner()
        try:
            self.assertFalse(
                bool(banner.windowFlags() & QtCore.Qt.WindowType.WindowDoesNotAcceptFocus),
                "UpgradeToastBanner에서 WindowDoesNotAcceptFocus가 제거되어야 클릭이 차단되지 않음",
            )
            self.assertTrue(banner.testAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating))
            banner.show_comparison(_make_sample_comp())
            self.assertTrue(banner.isVisible())

            # 우클릭 시 즉시 닫힘
            ev = QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                QtCore.QPointF(20.0, 20.0),
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
            banner.mousePressEvent(ev)
            self.assertFalse(banner.isVisible(), "카드 우클릭 시 즉시 닫혀야 함")
        finally:
            banner.close()
            self._app.processEvents()

        # ESC 키로 toast_banner 닫힘 검증
        with patch("overlay_ui.load_user_state", return_value={}):
            win = Poe2OverlayWindow()
            try:
                win.toast_banner.show_comparison(_make_sample_comp())
                self.assertTrue(win.toast_banner.isVisible())
                win._handle_hotkey("ESC", poe_fg=True)
                self.assertFalse(win.toast_banner.isVisible(), "ESC 키로 toast_banner가 즉시 닫혀야 함")
            finally:
                win._quitting = True
                win.close()
                self._app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
