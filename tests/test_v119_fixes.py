"""TDD tests for v1.1.9 fixes (CAP:implement):
1. Roadmap trade button calls resolve_slot_trade_url with valid signature (recommended_unique=) and gets filtered /id URL.
2. Currency stash scanner uses live working model (gemini-3-flash-preview) with fallback + JSON mode + POE2 grid layout.
3. ItemPriceCheckWindow clamps physical width (DPI-aware) strictly inside poe_rect so close button never clips off-screen.
"""
from __future__ import annotations

import json
from unittest import mock

from PySide6 import QtWidgets

from currency_stash_scanner import DEFAULT_STASH_SCAN_MODEL, _STASH_SCAN_PROMPT
from equipped_compare import ItemPriceCheckWindow
from in_app_game_views import InAppBuildRoadmapWidget
from win_utils import WindowRectInfo


def test_roadmap_trade_button_passes_valid_signature_and_gets_filtered_id():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    opened = []
    w = InAppBuildRoadmapWidget(level=31, exalted=3, divine=0, on_open_trade_url=lambda u: opened.append(u))

    class _FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({"id": "H4sI_FILTERED_TEST_ID", "total": 12}).encode("utf-8")

    # Do NOT mock resolve_slot_trade_url; mock only network urlopen so real signature TypeError is caught!
    with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
        w._open_upgrade_trade({"slot": "amulet", "title": "목걸이", "unique_name": ""})

    assert len(opened) == 1
    assert opened[0].endswith("/H4sI_FILTERED_TEST_ID"), f"Expected filtered POST search ID URL, got: {opened[0]}"


def test_stash_scanner_uses_live_model_and_grid_prompt():
    assert DEFAULT_STASH_SCAN_MODEL == "gemini-3-flash-preview"
    assert "4행" in _STASH_SCAN_PROMPT and "엑잘티드" in _STASH_SCAN_PROMPT


def test_price_check_window_clamps_inside_poe_rect_with_dpi():
    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = ItemPriceCheckWindow()
    poe_rect = WindowRectInfo(
        hwnd=1, title="Path of Exile 2", class_name="POEWindowClass",
        left=1165, top=1429, right=3747, bottom=2979,
        width=2582, height=1550, is_minimized=False, is_foreground=True,
    )
    moved_coords = []

    with mock.patch.object(win, "devicePixelRatioF", return_value=1.25), \
         mock.patch("equipped_compare.move_window_physical", side_effect=lambda h, x, y: (moved_coords.append((x, y)) or True)):
        win.show_loading("테스트 반지", "희귀", poe_rect)

    assert len(moved_coords) == 1
    tx, ty = moved_coords[0]
    pw_phys = int(round(max(310, win.width() or 340) * 1.25))
    assert tx + pw_phys <= poe_rect.right - 20, f"Right edge {tx + pw_phys} clips past {poe_rect.right}"
    assert tx >= poe_rect.left + 12
    assert ty >= poe_rect.top + 36
    win.hide()
