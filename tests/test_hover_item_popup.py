"""v1.1.3: 인벤토리 호버 자동 소형 평가 팝업 · 장착 자동 등록 · 호버 이탈 즉시 닫힘 · Ctrl+C 시세 전용 창 TDD 테스트."""
from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from PySide6 import QtCore, QtWidgets

from clipboard_eval import ItemEvaluation, MatchedMod
from equipped_compare import compare_with_equipped
from win_utils import WindowRectInfo


SAMPLE_RING_TEXT = """아이템 종류: 반지
아이템 희귀도: 희귀
구울의 유지
진주 반지
--------
요구 사항:
레벨: 32
--------
아이템 레벨: 35
--------
시전 속도 7% 증가 (implicit)
--------
생명력 최대치 +94
모든 원소 저항 +8%
화염 저항 +14%
마나 재생 속도 19% 증가
"""


def _make_poe_rect(hwnd: int = 1, w: int = 2560, h: int = 1440) -> WindowRectInfo:
    return WindowRectInfo(
        hwnd=hwnd,
        title="Path of Exile 2",
        class_name="POEWindowClass",
        left=0,
        top=0,
        right=w,
        bottom=h,
        width=w,
        height=h,
        is_foreground=True,
        is_minimized=False,
    )


class TestHoverItemPopupAndPriceWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_hover_zone_and_beside_tooltip_position(self) -> None:
        """인벤토리/장착/보관함 호버 영역 판별 및 아이템 상세창 옆 바짝 붙는 좌표 계산 검증."""
        from equipped_compare import (
            compute_hover_popup_position,
            is_cursor_in_item_hover_zone,
        )

        poe_rect = _make_poe_rect(hwnd=1)

        # 1) 우측 인벤토리 & 장착 칸 -> 호버 허용
        self.assertTrue(is_cursor_in_item_hover_zone((2100, 900), poe_rect))
        self.assertTrue(is_cursor_in_item_hover_zone((2250, 410), poe_rect))
        # 좌측 보관함/상인 -> 호버 허용
        self.assertTrue(is_cursor_in_item_hover_zone((500, 600), poe_rect))
        # 중앙 사냥터 영역 -> 호버 비활성 (전투 중 오작동 방지)
        self.assertFalse(is_cursor_in_item_hover_zone((1280, 720), poe_rect))

        # 2) 우측 인벤토리 커서 -> POE2 툴팁(커서 왼쪽) 바로 옆 왼쪽에 바짝 배치, 화면 밖으로 안 나감
        px, py = compute_hover_popup_position((2100, 900), poe_rect, popup_size=(260, 130))
        self.assertGreaterEqual(px, poe_rect.left + 8)
        self.assertLessEqual(px + 260, 2100)
        self.assertGreaterEqual(py, poe_rect.top + 8)
        self.assertLessEqual(py + 130, poe_rect.top + poe_rect.height - 8)

        # 3) 좌측 보관함 커서 -> POE2 툴팁(커서 오른쪽) 바로 옆 오른쪽에 바짝 배치
        lx, ly = compute_hover_popup_position((400, 600), poe_rect, popup_size=(260, 130))
        self.assertGreaterEqual(lx, 400)
        self.assertLessEqual(lx + 260, poe_rect.left + poe_rect.width - 8)

    def test_hover_eval_popup_is_compact_and_shows_core_info_only(self) -> None:
        """HoverItemEvalPopup은 작은 폭(<=280px)으로 핵심 정보만 표시하고 클릭 통과·포커스 미탈취 속성을 가짐."""
        from equipped_compare import HoverItemEvalPopup

        popup = HoverItemEvalPopup()
        try:
            self.assertLessEqual(popup.maximumWidth(), 280)
            self.assertTrue(bool(popup.windowFlags() & QtCore.Qt.WindowType.WindowTransparentForInput))

            ev = ItemEvaluation(
                is_poe_item=True,
                slot_key="ring",
                slot_label_ko="반지",
                item_class="반지",
                rarity="희귀",
                name="구울의 유지 진주 반지",
                item_level=35,
                req_level=32,
                score=78,
                grade="A",
                verdict="장착 추천",
                matched_mods=[
                    MatchedMod(label="최대 생명력", line="생명력 최대치 +94", weight=28),
                    MatchedMod(label="모든 원소 저항", line="모든 원소 저항 +8%", weight=26),
                ],
            )
            comp = compare_with_equipped(ev, None)
            poe_rect = _make_poe_rect(hwnd=1)
            popup.show_hover_eval(
                ev=ev,
                comp=comp,
                cursor_xy=(2100, 900),
                poe_rect=poe_rect,
                auto_registered=True,
            )
            self._app.processEvents()
            self.assertTrue(popup.isVisible())
            self.assertLessEqual(popup.width(), 280)
            all_text = " ".join(lbl.text() for lbl in popup.findChildren(QtWidgets.QLabel))
            self.assertIn("구울의 유지", all_text)
            self.assertIn("78점", all_text)
            self.assertIn("자동 등록", all_text)
            self.assertIn("Ctrl+C", all_text)
        finally:
            popup.close()
            self._app.processEvents()

    def test_price_check_window_displays_loading_and_quote(self) -> None:
        """Ctrl+C 전용 ItemPriceCheckWindow가 조회 중 상태 -> 실거래소 시세 결과를 별도 창에 표시."""
        from equipped_compare import ItemPriceCheckWindow

        win = ItemPriceCheckWindow()
        try:
            poe_rect = _make_poe_rect(hwnd=1)
            win.show_loading(
                item_name="구울의 유지 진주 반지",
                meta_text="희귀 · 반지 · iLv.35",
                poe_rect=poe_rect,
                cursor_xy=(2100, 900),
            )
            self._app.processEvents()
            self.assertTrue(win.isVisible())
            self.assertIn("조회 중", win.lbl_price.text())

            class _FakeQuote:
                found = True
                summary = "최저 1 엑잘 · 중앙값 2 엑잘 (14건)"
                source = "카카오 거래소"
                trade_url = "https://poe2.kakaogames.com/trade/search/poe2/test"

            win.update_quote(_FakeQuote(), "💰 최저 1 엑잘 · 중앙값 2 엑잘 (14건)")
            self._app.processEvents()
            self.assertIn("1 엑잘", win.lbl_price.text())
            self.assertTrue(win.btn_open_trade.isVisible())
        finally:
            win.close()
            self._app.processEvents()

    def test_overlay_hover_auto_registers_equipped_closes_on_leave_and_ctrl_c_opens_price_only(self) -> None:
        """호버 시 소형 팝업+장착 자동등록(시세조회 X), 호버 이탈 시 즉시 닫힘, 수동 Ctrl+C 시 시세 전용창만 열림."""
        from overlay_ui import Poe2OverlayWindow

        poe_rect = _make_poe_rect(hwnd=100)
        saved_states = []
        with (
            patch("overlay_ui.load_user_state", return_value={"equipped_items": {}, "guide_active": True}),
            patch("overlay_ui.save_user_state", side_effect=lambda s: saved_states.append(dict(s))),
        ):
            win = Poe2OverlayWindow()
            try:
                for _tattr in ("log_timer", "watcher_timer", "poe_timer", "hover_timer"):
                    if hasattr(win, _tattr):
                        getattr(win, _tattr).stop()
                win.guide_active = True
                win._last_poe_rect = poe_rect

                # 1) 장착 슬롯 위 호버 평가 -> 소형 팝업 표시 + 장착 장비 자동 등록 + 시세 조회 호출 안 함!
                with (
                    patch.object(win, "_is_poe2_active_foreground", return_value=True),
                    patch("overlay_ui.get_cursor_pos_physical", return_value=(2260, 415)),
                    patch.object(win, "_start_async_price_lookup") as mock_price,
                ):
                    win._handle_hover_item_text(SAMPLE_RING_TEXT, cursor_xy=(2260, 415))
                    self._app.processEvents()

                    self.assertTrue(win.hover_eval_popup.isVisible())
                    self.assertFalse(win.price_check_window.isVisible())
                    self.assertIn("ring", win.user_state.get("equipped_items", {}))
                    mock_price.assert_not_called()

                # 2) 커서를 아이템에서 치우면(>=28px 이동) 소형 팝업 즉시 닫힘!
                with (
                    patch.object(win, "_is_poe2_active_foreground", return_value=True),
                    patch("overlay_ui.get_cursor_pos_physical", return_value=(2260 + 80, 415 + 80)),
                ):
                    win._poll_hover_item_eval()
                    self._app.processEvents()
                    self.assertFalse(win.hover_eval_popup.isVisible())

                # 3) 사용자가 직접 Ctrl+C -> 별도 시세 전용 창(price_check_window)만 열리고 시세 조회 시작!
                with (
                    patch.object(win, "_is_poe2_active_foreground", return_value=True),
                    patch("overlay_ui.get_cursor_pos_physical", return_value=(2100, 900)),
                    patch.object(win, "_start_async_price_lookup") as mock_price2,
                ):
                    win._handle_manual_ctrl_c_price_check(SAMPLE_RING_TEXT)
                    self._app.processEvents()

                    self.assertTrue(win.price_check_window.isVisible())
                    mock_price2.assert_called_once()
            finally:
                win._quitting = True
                win.close()
                self._app.processEvents()

    def test_opencv_detects_wide_and_narrow_tooltip_and_places_flush_left_without_overlap(self) -> None:
        """v1.1.4: OpenCV로 실제 아이템 상세창(좁은 반지/넓은 고유 활) 경계를 픽셀 단위로 탐지해 왼쪽에 겹침 없이 바짝 배치."""
        import numpy as np
        from equipped_compare import (
            compute_hover_popup_position,
            detect_item_tooltip_rect_bgr,
        )

        # 1) 1280x720 가상 POE2 화면(회색 배경) + 넓은 고유 활 상세창 (x=540..920, y=120..360)
        frame = np.full((720, 1280, 3), 78, dtype=np.uint8)
        frame[140:360, 540:920] = (5, 5, 5)  # 짙은 검정 툴팁 본문
        frame[120:142, 540:920] = (20, 55, 110)  # 고유 주황 헤더
        # 텍스트 노이즈(흰색/파란색 줄) 삽입
        frame[180:186, 600:860] = (220, 220, 220)
        frame[210:216, 580:880] = (240, 160, 100)

        rect = detect_item_tooltip_rect_bgr(frame, cursor_rel_xy=(950, 240), is_right_panel=True)
        self.assertIsNotNone(rect)
        tx0, ty0, tx1, ty1 = rect
        self.assertLessEqual(abs(tx0 - 540), 12)
        self.assertLessEqual(abs(tx1 - 920), 12)

        # 2) 탐지된 tooltip_rect 왼쪽에 바짝 배치 -> 단 1px도 겹치지 않음!
        poe_rect = _make_poe_rect(hwnd=1, w=1280, h=720)
        px, py = compute_hover_popup_position(
            (950, 240), poe_rect, popup_size=(250, 120), tooltip_rect=rect
        )
        self.assertLessEqual(px + 250, tx0 - 4, f"팝업 우측({px + 250})이 상세창 좌측({tx0})과 겹침!")
        self.assertGreaterEqual(px + 250, tx0 - 14, "팝업이 상세창 왼쪽에 바짝 붙지 않음!")
        self.assertEqual(py, max(poe_rect.top + 8, ty0))

        # 3) 왼쪽 공간이 부족한 경우(상세창이 화면 맨 왼쪽 x=100에 있을 때) -> 상세창 오른쪽으로 깔끔하게 전환(무겹침!)
        px_r, _ = compute_hover_popup_position(
            (180, 240), poe_rect, popup_size=(250, 120), tooltip_rect=(100, 120, 420, 360)
        )
        self.assertGreaterEqual(px_r, 420 + 4)

    def test_dpi_scaling_uses_physical_popup_width_so_zero_overlap_at_125_and_150_percent(self) -> None:
        """v1.1.5: Windows 125%/150% DPI 배율에서 논리 폭이 아닌 물리 폭(pw * dpr)을 빼서 상세창과 1px도 겹치지 않음."""
        from equipped_compare import HoverItemEvalPopup

        popup = HoverItemEvalPopup()
        try:
            poe_rect = _make_poe_rect(hwnd=1, w=2560, h=1440)
            tooltip_rect = (1520, 60, 1980, 420)  # 실제 물리 좌표 기준 상세창
            moved_calls = []

            def fake_move(hwnd: int, x: int, y: int) -> bool:
                moved_calls.append((x, y))
                return True

            # 125% DPI (실제 사용자 모니터): get_window_rect_physical은 실제 Win32 4-튜플 (l, t, r, b)을 반환!
            phys_tuple_125 = (100, 100, 440, 260)  # width=340, height=160
            with (
                patch.object(popup, "devicePixelRatioF", return_value=1.25),
                patch("equipped_compare.get_window_rect_physical", return_value=phys_tuple_125),
                patch("equipped_compare.move_window_physical", side_effect=fake_move),
            ):
                popup._place_and_show((2100, 220), poe_rect, tooltip_rect=tooltip_rect)
                self._app.processEvents()
                # 두 번째 아이템(다른 위치) 호버 시 팝업도 새 위치로 따라 이동해야 함!
                popup._place_and_show((1900, 820), poe_rect, tooltip_rect=(1280, 620, 1740, 960))
                self._app.processEvents()

            self.assertEqual(len(moved_calls), 2)
            tx1, ty1 = moved_calls[0]
            tx2, ty2 = moved_calls[1]
            # 물리 우측 끝(tx + 340)이 상세창 좌측(1520)보다 최소 8px 왼쪽에 있어야 0px 겹침!
            self.assertLessEqual(tx1 + 340, 1520 - 8, f"125% DPI 물리 우측({tx1 + 340})이 상세창 좌측(1520)과 겹침!")
            self.assertEqual(ty1, 60)
            self.assertLessEqual(tx2 + 340, 1280 - 8)
            self.assertEqual(ty2, 620)
            self.assertNotEqual((tx1, ty1), (tx2, ty2))
        finally:
            popup.close()
            self._app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
