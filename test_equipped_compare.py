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
                    trade_url="https://poe2.kakaogames.com/trade2/search/poe2",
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
                trade_url="https://poe2.kakaogames.com/trade2/search/poe2",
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
