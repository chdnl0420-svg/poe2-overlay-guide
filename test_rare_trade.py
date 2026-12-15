"""POE2 공식 거래소 API 희귀 장비 실제 매물 시세 조회 모듈(rare_trade_search.py) 단위 + 라이브 테스트."""
from __future__ import annotations

import unittest
import urllib.error

from rare_trade_search import (
    SLOT_TO_TRADE_CATEGORY,
    RareTradeSearcher,
    build_trade2_query_payload,
    extract_rare_search_criteria,
)

SAMPLE_KO_BOOTS = """아이템 종류: 장화
아이템 희귀도: 희귀
폭풍 발걸음
가죽 장화
--------
회피: 92
--------
요구 레벨: 45
--------
이동 속도 30% 증가
최대 생명력 +80
화염 저항 +35%
냉기 저항 +28%
"""

SAMPLE_KO_BOW = """아이템 종류: 활
아이템 희귀도: 희귀
파멸의 시위
감시자 활
--------
물리 피해: 110-210
원소 피해: 40-80
초당 공격 횟수: 1.50
--------
요구 레벨: 55
--------
모든 투사체 스킬 레벨 +2
최대 생명력 +45
"""


class TestRareTradeSearch(unittest.TestCase):
    def test_all_required_categories_mapped(self) -> None:
        expected = {
            "bow": "weapon.bow",
            "boots": "armour.boots",
            "helmet": "armour.helmet",
            "chest": "armour.chest",
            "body": "armour.chest",
            "gloves": "armour.gloves",
            "quiver": "armour.quiver",
            "ring": "accessory.ring",
            "amulet": "accessory.amulet",
            "belt": "accessory.belt",
        }
        for slot, cat in expected.items():
            self.assertEqual(SLOT_TO_TRADE_CATEGORY.get(slot), cat)

    def test_extract_criteria_80_percent_floor_boots_and_bow(self) -> None:
        boots = extract_rare_search_criteria(SAMPLE_KO_BOOTS, slot_key="boots")
        self.assertIsNotNone(boots)
        assert boots is not None
        self.assertEqual(boots.category, "armour.boots")
        self.assertEqual(boots.rarity, "rare")
        stat_map = {sid: val for sid, val, _ in boots.stat_filters}
        self.assertEqual(stat_map["pseudo.pseudo_increased_movement_speed"], 24)  # 30 * 0.8
        self.assertEqual(stat_map["explicit.stat_3299347043"], 64)  # 80 * 0.8
        self.assertEqual(stat_map["pseudo.pseudo_total_fire_resistance"], 28)  # 35 * 0.8

        bow = extract_rare_search_criteria(SAMPLE_KO_BOW, slot_key="bow")
        self.assertIsNotNone(bow)
        assert bow is not None
        self.assertEqual(bow.category, "weapon.bow")
        # avg phys 160 + avg elem 60 = 220 * 1.5 = 330 DPS -> 80% = 264
        self.assertEqual(bow.min_dps, 264)
        payload = build_trade2_query_payload(bow)
        self.assertEqual(payload["query"]["filters"]["equipment_filters"]["filters"]["dps"]["min"], 264)

    def test_mock_search_fetch_summary_and_cache_hit(self) -> None:
        calls = []

        def _fake_http(url: str, payload, timeout: float):
            calls.append(url)
            if url.endswith("/data/leagues"):
                return {
                    "result": [
                        {"id": "Conquerors of Wraeclast", "realm": "poe2"},
                        {"id": "Standard", "realm": "poe2"},
                    ]
                }
            if "/search/poe2/" in url:
                return {
                    "id": "mock_qid_123",
                    "total": 42,
                    "result": ["id1", "id2", "id3", "id4", "id5"],
                }
            if "/fetch/" in url:
                return {
                    "result": [
                        {"listing": {"price": {"amount": 3, "currency": "exalted"}}, "item": {"name": "A"}},
                        {"listing": {"price": {"amount": 4, "currency": "exalted"}}, "item": {"name": "B"}},
                        {"listing": {"price": {"amount": 5, "currency": "exalted"}}, "item": {"name": "C"}},
                        {"listing": {"price": {"amount": 6, "currency": "exalted"}}, "item": {"name": "D"}},
                        {"listing": {"price": {"amount": 8, "currency": "exalted"}}, "item": {"name": "E"}},
                    ]
                }
            raise AssertionError(f"Unexpected URL: {url}")

        searcher = RareTradeSearcher(http_request=_fake_http)
        est1 = searcher.search_similar_rare(SAMPLE_KO_BOOTS, slot_key="boots")
        self.assertTrue(est1.found)
        self.assertEqual(est1.min_amount, 3.0)
        self.assertEqual(est1.median_amount, 5.0)
        self.assertEqual(est1.total_count, 42)
        self.assertEqual(est1.summary, "실제 거래소 최저 3 엑잘 · 중앙 5 엑잘 (42건)")
        self.assertTrue(est1.trade_url.endswith("/mock_qid_123"))
        self.assertEqual(len(calls), 3)  # leagues + search + fetch

        # 2차 동일 조회는 메모리 TTL 캐시 히트 -> 추가 HTTP 호출 0회
        est2 = searcher.search_similar_rare(SAMPLE_KO_BOOTS, slot_key="boots")
        self.assertEqual(est2.summary, est1.summary)
        self.assertEqual(len(calls), 3)

    def test_mock_http_error_handled_gracefully(self) -> None:
        def _err_http(url: str, payload, timeout: float):
            if url.endswith("/data/leagues"):
                return {"result": [{"id": "Conquerors of Wraeclast", "realm": "poe2"}]}
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)

        searcher = RareTradeSearcher(http_request=_err_http)
        est = searcher.search_similar_rare(SAMPLE_KO_BOOTS, slot_key="boots")
        self.assertFalse(est.found)
        self.assertIn("429", est.error)
        self.assertIn("공식 거래소", est.summary)

    def test_live_poe2_trade2_api_boots_search(self) -> None:
        """실제 POE2 공식 거래소 API 라이브 조회 검증 (장화 1건)."""
        searcher = RareTradeSearcher(timeout=10.0)
        est = searcher.search_similar_rare(SAMPLE_KO_BOOTS, slot_key="boots", max_listings=5)
        self.assertTrue(est.found, msg=f"라이브 조회 실패: {est}")
        self.assertGreater(est.total_count, 0)
        self.assertGreaterEqual(est.sample_count, 1)
        self.assertIsNotNone(est.min_amount)
        self.assertGreater(est.min_amount or 0, 0)
        self.assertIn("실제 거래소 최저", est.summary)
        self.assertTrue(est.trade_url.startswith("https://www.pathofexile.com/trade2/search/poe2/"))

    def test_trade_price_client_integration_and_fallback(self) -> None:
        from unittest.mock import patch
        from trade_price import TradePriceClient

        client = TradePriceClient(fetcher=lambda url, timeout: {"value": "Conquerors of Wraeclast", "divinePrice": 100})
        mock_found = {
            "found": True,
            "summary": "실제 거래소 최저 3 엑잘 · 중앙 5 엑잘 (42건)",
            "exalted_value": 3.0,
            "divine_value": 0.03,
            "trade_url": "https://www.pathofexile.com/trade2/search/poe2/Conquerors%20of%20Wraeclast/qid99",
            "source": "official_trade2",
            "league": "Conquerors of Wraeclast",
        }
        with patch("rare_trade_search.fetch_rare_trade_price", return_value=mock_found):
            q = client.lookup("폭풍 발걸음", rarity="희귀", item_class="장화", slot_key="boots", raw_text=SAMPLE_KO_BOOTS)
            self.assertTrue(q.found)
            self.assertEqual(q.source, "official_trade2")
            self.assertEqual(q.exalt_value, 3.0)
            self.assertEqual(q.summary, "실제 거래소 최저 3 엑잘 · 중앙 5 엑잘 (42건)")
            self.assertTrue(q.trade_url.endswith("/qid99"))

        with patch("rare_trade_search.fetch_rare_trade_price", return_value={"found": False}):
            q_fb = client.lookup("폭풍 발걸음", rarity="희귀", item_class="장화", slot_key="boots", raw_text=SAMPLE_KO_BOOTS)
            self.assertFalse(q_fb.found)
            self.assertIn("거래소 유사 매물 없음", q_fb.summary)
            self.assertNotIn("시세 데이터 미등록", q_fb.summary)


if __name__ == "__main__":
    unittest.main()
