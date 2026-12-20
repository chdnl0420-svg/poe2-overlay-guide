"""POE2 화폐 보관함 자동 감지 & 커런시 스캐너(currency_stash_scanner.py) 단위 테스트."""
from __future__ import annotations

import os
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class TestCurrencyStashScanner(unittest.TestCase):
    def test_parse_currency_counts_from_json_text_variants(self) -> None:
        from currency_stash_scanner import parse_currency_counts_from_json_text

        # 1) 순수 JSON
        ok1 = parse_currency_counts_from_json_text(
            '{"is_currency_stash": true, "exalted": 12, "divine": 2, "chaos": 5}'
        )
        self.assertIsNotNone(ok1)
        assert ok1 is not None
        self.assertTrue(ok1["is_currency_stash"])
        self.assertEqual(ok1["exalted"], 12)
        self.assertEqual(ok1["divine"], 2)
        self.assertEqual(ok1["chaos"], 5)

        # 2) 마크다운 코드블록 JSON
        ok2 = parse_currency_counts_from_json_text(
            '```json\n{"is_currency_stash": true, "exalted": "7", "divine": 0, "chaos": 3}\n```'
        )
        self.assertIsNotNone(ok2)
        assert ok2 is not None
        self.assertEqual(ok2["exalted"], 7)
        self.assertEqual(ok2["divine"], 0)

        # 3) 화폐 보관함이 아닌 경우 -> None
        self.assertIsNone(
            parse_currency_counts_from_json_text(
                '{"is_currency_stash": false, "exalted": 99, "divine": 99}'
            )
        )

        # 4) 잘못된 문자열 -> None
        self.assertIsNone(parse_currency_counts_from_json_text("not json at all"))
        self.assertIsNone(parse_currency_counts_from_json_text(""))

    def test_detect_currency_stash_panel_rejects_empty_and_noise(self) -> None:
        from currency_stash_scanner import detect_currency_stash_panel

        empty = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertIsNone(detect_currency_stash_panel(empty))

        rng = np.random.default_rng(42)
        noise = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        self.assertIsNone(detect_currency_stash_panel(noise))
        self.assertIsNone(detect_currency_stash_panel(None))

    def test_stash_open_transition_cooldown_state_machine(self) -> None:
        from currency_stash_scanner import CurrencyStashTriggerGuard

        guard = CurrencyStashTriggerGuard(cooldown_sec=10.0)
        # 닫힘 -> 열림 (t=100): 1회 트리거
        self.assertTrue(guard.should_trigger(is_open=True, now=100.0))
        # 열린 채 유지 (t=101, t=120): 중복 호출 0회
        self.assertFalse(guard.should_trigger(is_open=True, now=101.0))
        self.assertFalse(guard.should_trigger(is_open=True, now=120.0))
        # 닫혔다가 쿨다운(10초) 이내 재오픈 (t=105): 차단
        self.assertFalse(guard.should_trigger(is_open=False, now=103.0))
        self.assertFalse(guard.should_trigger(is_open=True, now=105.0))
        # 닫혔다가 쿨다운(10초) 경과 후 재오픈 (t=115): 재트리거 성공!
        self.assertFalse(guard.should_trigger(is_open=False, now=111.0))
        self.assertTrue(guard.should_trigger(is_open=True, now=115.0))

    def test_roadmap_widget_update_currency_updates_ui_and_badge(self) -> None:
        from PySide6 import QtWidgets
        from in_app_game_views import InAppBuildRoadmapWidget

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        w = InAppBuildRoadmapWidget(level=29, exalted=0, divine=0)
        try:
            w.update_currency(exalted=12, divine=3, source="보관함 자동 인식")
            app.processEvents()
            self.assertEqual(w.spin_exalted.value(), 12)
            self.assertEqual(w.spin_divine.value(), 3)
            self.assertIn("보관함 자동 갱신", w.lbl_scan_status.text())
            self.assertIn("12", w.lbl_scan_status.text())
            self.assertIn("3", w.lbl_scan_status.text())
            self.assertEqual(w.pb_save_progress.value(), 100)
        finally:
            w.close()
            app.processEvents()

    def test_compute_currency_net_worth_and_total_wealth_roadmap_recommendation(self) -> None:
        from currency_stash_scanner import compute_currency_net_worth
        from in_app_game_views import get_roadmap_recommendation

        # 1) 전체 화폐 총 환산 재산 & 가치 내림차순 breakdown 검증
        # exalted: 2*1.0 = 2.0, chaos: 10*3.0 = 30.0, vaal: 5*1.2 = 6.0 => total = 38.0 Ex
        nw = compute_currency_net_worth({"exalted": 2, "chaos": 10, "vaal": 5})
        self.assertAlmostEqual(nw["total_exalted"], 38.0, places=2)
        self.assertAlmostEqual(nw["other_exalted"], 36.0, places=2)
        self.assertEqual([b["key"] for b in nw["breakdown"]], ["chaos", "vaal", "exalted"])

        # 2) 순수 엑잘은 1개뿐이어도 카오스 6개(18Ex) 포함 총 재산 19Ex로 Stage 1 업그레이드 구매 가능 & 15엑잘 저축 100% 달성!
        rec = get_roadmap_recommendation(
            level=29,
            exalted=1,
            divine=0,
            currencies={"exalted": 1, "chaos": 6},
        )
        self.assertAlmostEqual(rec["total_ex"], 19.0, places=2)
        self.assertTrue(rec["upgrades"][0]["can_afford"])
        self.assertIn("화폐 정리 시", rec["upgrades"][0]["shortfall_text"])
        self.assertEqual(rec["save_progress_pct"], 100)

    def test_scan_never_uses_an_api_key(self):
        from unittest.mock import patch
        from currency_stash_scanner import scan_currency_stash_image
        with patch("urllib.request.urlopen",side_effect=AssertionError("network disabled")):
            self.assertIsNone(scan_currency_stash_image(None,api_key="unused"))
            self.assertIsNone(scan_currency_stash_image(np.zeros((576,960,3),np.uint8)))
