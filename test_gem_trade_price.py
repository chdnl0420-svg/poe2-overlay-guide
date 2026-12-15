"""POE2 스킬젬·보조젬·정신력젬·미가공젬 실시간 거래소 시세 조회 단위 테스트 (Mock + UI 스모크)."""
from __future__ import annotations

import os
import unittest
import urllib.error
from typing import Any, Dict, List, Optional

from gem_trade_price import (
    GemSearchCriteria,
    GemTradeEstimate,
    GemTradeSearcher,
    build_gem_trade2_payload,
    extract_gem_search_criteria,
    resolve_gem_name_en,
)


KAKAO_UNCUT_SKILL_19 = """아이템 종류: 미가공 스킬 젬
아이템 희귀도: 화폐
미가공 스킬 젬 (레벨 19)
--------
우클릭하여 스킬 젬을 조각합니다.
"""

KAKAO_UNCUT_SUPPORT_3 = """아이템 종류: 미가공 보조 젬
아이템 희귀도: 화폐
미가공 보조 젬 (레벨 3)
--------
우클릭하여 보조 젬을 조각합니다.
"""

KAKAO_UNCUT_SPIRIT_19 = """아이템 종류: 미가공 정신력 젬
아이템 희귀도: 화폐
미가공 정신력 젬 (레벨 19)
--------
우클릭하여 정신력 젬을 조각합니다.
"""

KAKAO_HIGH_LIGHTNING_ARROW = """아이템 종류: 스킬 젬
아이템 희귀도: 젬
번개 화살
--------
레벨: 19
퀄리티: +20% (augmented)
홈: G G G G
--------
타락
"""

KAKAO_LIGHTNING_ROD_BASIC = """아이템 종류: 스킬 젬
아이템 희귀도: 젬
피뢰침
--------
레벨: 5
"""

KAKAO_FIREBALL_NON_GUIDE = """아이템 종류: 스킬 젬
아이템 희귀도: 젬
화염구
--------
레벨: 10
"""


class TestGemTradePriceCore(unittest.TestCase):
    def test_resolve_korean_gem_names_across_all_tiers(self) -> None:
        # 1차: skill_gem_guide.json
        self.assertEqual(resolve_gem_name_en("번개 화살"), "Lightning Arrow")
        self.assertEqual(resolve_gem_name_en("피뢰침"), "Lightning Rod")
        self.assertEqual(resolve_gem_name_en("얼음의 전령"), "Herald of Ice")
        # 2차: 미가공 젬
        self.assertEqual(resolve_gem_name_en("미가공 스킬 젬", uncut_kind="skill"), "Uncut Skill Gem")
        self.assertEqual(resolve_gem_name_en("미가공 보조 젬", uncut_kind="support"), "Uncut Support Gem")
        self.assertEqual(resolve_gem_name_en("미가공 정신력 젬", uncut_kind="spirit"), "Uncut Spirit Gem")
        # 3차: 가이드 외 일반 POE2 젬(내장 사전)
        self.assertEqual(resolve_gem_name_en("화염구"), "Fireball")
        # 구 영문명/별칭 -> 공식 POE2 1.0 거래소 타입명 보정
        catalog = {"Rapid Attacks I", "Multishot I", "Cold Attunement", "Lightning Arrow"}
        self.assertEqual(resolve_gem_name_en("빠른 공격 I", official_types=catalog), "Rapid Attacks I")
        self.assertEqual(resolve_gem_name_en("다중 사격 I", official_types=catalog), "Multishot I")

    def test_build_payload_for_uncut_and_processed_gems(self) -> None:
        c_uncut = extract_gem_search_criteria(KAKAO_UNCUT_SKILL_19)
        self.assertIsNotNone(c_uncut)
        self.assertTrue(c_uncut.is_uncut)
        self.assertEqual(c_uncut.gem_level, 19)
        p_uncut = build_gem_trade2_payload(c_uncut)
        self.assertEqual(p_uncut["query"]["type"], "Uncut Skill Gem (Level 19)")
        self.assertEqual(p_uncut["sort"], {"price": "asc"})

        c_high = extract_gem_search_criteria(KAKAO_HIGH_LIGHTNING_ARROW)
        self.assertIsNotNone(c_high)
        p_high = build_gem_trade2_payload(c_high)
        self.assertEqual(p_high["query"]["type"], "Lightning Arrow")
        self.assertEqual(p_high["query"]["filters"]["type_filters"]["filters"]["quality"]["min"], 20)
        self.assertEqual(p_high["query"]["filters"]["misc_filters"]["filters"]["gem_level"]["min"], 19)
        self.assertEqual(p_high["query"]["filters"]["misc_filters"]["filters"]["gem_sockets"]["min"], 4)

        c_basic = extract_gem_search_criteria(KAKAO_LIGHTNING_ROD_BASIC)
        self.assertIsNotNone(c_basic)
        p_basic = build_gem_trade2_payload(c_basic)
        self.assertEqual(p_basic["query"]["type"], "Lightning Rod")
        self.assertNotIn("filters", p_basic["query"])

    def test_progressive_relaxation_when_strict_query_returns_zero(self) -> None:
        calls: List[Dict[str, Any]] = []

        def fake_http(url: str, payload: Optional[Dict[str, Any]], timeout: float) -> Any:
            if "/data/leagues" in url:
                return {"result": [{"id": "Conquerors of Wraeclast", "realm": "poe2"}]}
            if "/data/items" in url:
                return {"result": [{"id": "gem", "entries": [{"type": "Lightning Arrow"}]}]}
            if "/search/poe2/" in url:
                assert payload is not None
                calls.append(payload)
                # 1차(레벨+퀄리티+홈 전부) -> 0건, 2차(퀄리티 제거) -> 12건 반환
                has_quality = "type_filters" in payload.get("query", {}).get("filters", {})
                if has_quality:
                    return {"id": "q_empty", "total": 0, "result": []}
                return {"id": "q_relaxed", "total": 12, "result": ["id1", "id2", "id3"]}
            if "/fetch/" in url:
                return {
                    "result": [
                        {"listing": {"price": {"amount": 5, "currency": "exalted"}}, "item": {"typeLine": "Lightning Arrow"}},
                        {"listing": {"price": {"amount": 8, "currency": "exalted"}}, "item": {"typeLine": "Lightning Arrow"}},
                        {"listing": {"price": {"amount": 10, "currency": "exalted"}}, "item": {"typeLine": "Lightning Arrow"}},
                    ]
                }
            raise AssertionError(f"Unexpected URL: {url}")

        searcher = GemTradeSearcher(http_request=fake_http)
        est = searcher.search_gem_price(KAKAO_HIGH_LIGHTNING_ARROW)
        self.assertTrue(est.found)
        self.assertEqual(est.total_count, 12)
        self.assertEqual(est.min_amount, 5.0)
        self.assertEqual(est.median_amount, 8.0)
        self.assertEqual(est.currency_ko, "엑잘")
        self.assertIn("q_relaxed", est.trade_url)
        self.assertGreaterEqual(len(calls), 2)

    def test_http_429_and_network_error_handled_gracefully(self) -> None:
        def fake_429(url: str, payload: Optional[Dict[str, Any]], timeout: float) -> Any:
            if "/data/leagues" in url:
                return {"result": [{"id": "Conquerors of Wraeclast", "realm": "poe2"}]}
            if "/data/items" in url:
                return {"result": [{"id": "gem", "entries": [{"type": "Lightning Rod"}]}]}
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)

        searcher = GemTradeSearcher(http_request=fake_429)
        est = searcher.search_gem_price(KAKAO_LIGHTNING_ROD_BASIC)
        self.assertFalse(est.found)
        self.assertEqual(est.error, "HTTP 429")
        self.assertIn("429", est.summary)
        self.assertIn("poe2.kakaogames.com/trade2/search/poe2", est.trade_url)

    def test_ui_smoke_gem_card_price_and_trade_button(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from equipped_compare import UpgradeToastBanner
        from gem_guide import evaluate_gem_clipboard

        app = QApplication.instance() or QApplication([])
        gem_res = evaluate_gem_clipboard(KAKAO_UNCUT_SKILL_19, level=80)
        self.assertIsNotNone(gem_res)

        card = UpgradeToastBanner()
        opened_urls: List[str] = []
        card.open_trade_requested.connect(lambda u: opened_urls.append(u))
        try:
            card.show_gem_guide(
                gem_res,
                poe_rect=None,
                duration_ms=9000,
                price_line="💰 거래소 시세: 조회 중...",
            )
            self.assertTrue(card.lbl_price.isVisible())
            self.assertIn("조회 중", card.lbl_price.text())

            est = GemTradeEstimate(
                found=True,
                summary="약 3~5 엑잘 (452건)",
                min_amount=3.0,
                median_amount=5.0,
                currency="exalted",
                currency_ko="엑잘",
                total_count=452,
                sample_count=5,
                listings=[],
                trade_url="https://www.pathofexile.com/trade2/search/poe2/Conquerors%20of%20Wraeclast/abc123",
                league="Conquerors of Wraeclast",
                source="공식 거래소",
            )
            card.update_price_quote(est, f"💰 거래소 시세: {est.summary}")
            self.assertIn("3~5 엑잘", card.lbl_price.text())
            self.assertTrue(card.btn_open_trade.isVisible())

            card.btn_open_trade.click()
            self.assertEqual(opened_urls, [est.trade_url])
        finally:
            card.close()
            app.processEvents()

    def test_overlay_window_gem_eval_updates_main_tab_and_price(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication
        from gem_guide import evaluate_gem_clipboard
        from overlay_ui import Poe2OverlayWindow

        app = QApplication.instance() or QApplication([])
        win = Poe2OverlayWindow()
        try:
            gem_res = evaluate_gem_clipboard(KAKAO_UNCUT_SKILL_19, level=80)
            self.assertIsNotNone(gem_res)

            fake_est = GemTradeEstimate(
                found=True,
                summary="약 3~5 엑잘 (매물 452건)",
                min_amount=3.0,
                median_amount=5.0,
                currency="exalted",
                currency_ko="엑잘",
                total_count=452,
                sample_count=5,
                listings=[],
                trade_url="https://www.pathofexile.com/trade2/search/poe2/Conquerors%20of%20Wraeclast/live123",
                league="Conquerors of Wraeclast",
                source="공식 거래소",
            )
            with patch("overlay_ui.threading.Thread") as mock_thread:
                win._evaluate_and_display_gem(KAKAO_UNCUT_SKILL_19, gem_res)
                self.assertTrue(mock_thread.called)

            # 0ms 즉시 갱신 확인
            self.assertEqual(win.lbl_item_grade.text(), "💎")
            self.assertIn("미가공 스킬 젬", win.lbl_item_name.text())
            self.assertIn("조회 중", win.lbl_price_summary.text())

            # 비동기 시세 도착 콜백 시뮬레이션
            win._on_price_quote_ready(win._price_req_seq, fake_est)
            self.assertIn("3~5 엑잘", win.lbl_price_summary.text())
            self.assertEqual(win._current_trade_url, fake_est.trade_url)
        finally:
            win._quitting = True
            win.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
