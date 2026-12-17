"""TDD tests for v1.1.7:
1. Golden '보관함' banner auto-detection in detect_currency_stash_panel.
2. High-resolution lossless PNG + gemini-2.5-flash scanning in scan_currency_stash_image.
3. Read-only scan-driven currency displays + reliable trade URL opening in InAppBuildRoadmapWidget.
"""
from __future__ import annotations

import json
import os
from unittest import mock

import cv2
import numpy as np
import pytest

from currency_stash_scanner import (
    DEFAULT_STASH_SCAN_MODEL,
    detect_currency_stash_panel,
    scan_currency_stash_image,
)


def test_detect_currency_stash_panel_matches_golden_banner_template():
    tpl_path = os.path.join(os.path.dirname(__file__), "..", "assets", "header_stash_banner.png")
    tpl = cv2.imread(tpl_path)
    assert tpl is not None, "header_stash_banner.png must exist"

    # Simulate a bright/varied 2560x1600 POE2 frame where old dark-panel heuristic fails
    frame = np.full((1600, 2560, 3), 120, dtype=np.uint8)
    th, tw = tpl.shape[:2]
    # Place golden '보관함' banner at top-left stash header area (x=280, y=58)
    frame[58 : 58 + th, 280 : 280 + tw] = tpl

    rect = detect_currency_stash_panel(frame)
    assert rect is not None, "Must detect stash panel via golden '보관함' header banner"


def test_scan_currency_stash_image_uses_high_res_png_and_flash_model():
    assert "lite" not in DEFAULT_STASH_SCAN_MODEL.lower(), "Must use high-accuracy non-lite model"

    frame = np.zeros((1600, 2560, 3), dtype=np.uint8)
    captured_payload = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": '{"is_currency_stash": true, "currencies": {"exalted": 3, "divine": 0}}'
                                    }
                                ]
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    def _fake_urlopen(req, timeout=12.0):
        captured_payload["url"] = req.full_url
        captured_payload["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp()

    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        res = scan_currency_stash_image(frame, api_key="test-key")

    assert res is not None and res["exalted"] == 3 and res["divine"] == 0
    parts = captured_payload["body"]["contents"][0]["parts"]
    inline = parts[1]["inline_data"]
    assert inline["mime_type"] == "image/png", "Must encode stash crop as lossless PNG for crisp orb numbers"


def test_roadmap_currency_fields_readonly_and_trade_button_opens():
    from PySide6 import QtWidgets
    from in_app_game_views import InAppBuildRoadmapWidget

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    opened_urls = []
    widget = InAppBuildRoadmapWidget(
        level=31,
        exalted=3,
        divine=0,
        on_open_trade_url=lambda u: opened_urls.append(u),
    )

    # Currency displays must be read-only (updated by scan, not manual typing)
    assert widget.spin_exalted.isReadOnly() is True
    assert widget.spin_divine.isReadOnly() is True

    # Clicking trade action must invoke on_open_trade_url cleanly without blocking/swallowing
    with mock.patch(
        "in_app_game_views.resolve_slot_trade_url",
        return_value="https://poe2.kakaogames.com/trade/search/poe2/Standard/abc123",
    ):
        widget._open_upgrade_trade({"slot": "amulet", "title": "목걸이"})

    assert len(opened_urls) == 1
    assert "poe2.kakaogames.com/trade" in opened_urls[0]
