"""trade_price.py 단위 테스트 (모의 응답 + 한글 매핑 + 레어 URL + 라이브 API 검증)."""

from __future__ import annotations

import unittest
import urllib.error

from trade_price import DEFAULT_LEAGUE, PriceQuote, TradePriceClient


class TestTradePriceOffline(unittest.TestCase):
    def _make_mock_client(self):
        calls = []

        def fake_fetcher(url: str, timeout: float):
            calls.append(url)
            if url.endswith("/poe2/Leagues"):
                return [
                    {"Value": "Old League", "IsCurrent": False, "DivinePrice": 300.0},
                    {"Value": "HC Conquerors of Wraeclast", "IsCurrent": True, "DivinePrice": 50.0},
                    {"Value": "Conquerors of Wraeclast", "IsCurrent": True, "DivinePrice": 125.0},
                ]
            if "/Currencies/ByCategory" in url:
                return {
                    "Items": [
                        {"Text": "Divine Orb", "CurrentPrice": 125.0},
                        {"Text": "Chaos Orb", "CurrentPrice": 2.5},
                        {"Text": "Mirror of Kalandra", "CurrentPrice": 50000.0},
                    ]
                }
            if "/Uniques/ByCategory" in url:
                if "Headhunter" in url and "category=accessory" in url:
                    return {
                        "Items": [
                            {"Name": "Headhunter", "Text": "Headhunter Heavy Belt", "CurrentPrice": 25000.0}
                        ]
                    }
                if "Hyrri" in url and "category=armour" in url:
                    return {
                        "Items": [
                            {"Name": "Hyrri's Ire", "Text": "Hyrri's Ire", "CurrentPrice": 375.0}
                        ]
                    }
                return {"Items": []}
            raise AssertionError(f"Unexpected URL: {url}")

        return TradePriceClient(timeout=2.0, cache_ttl=600.0, fetcher=fake_fetcher), calls

    def test_korean_unique_mapping_and_price(self):
        client, calls = self._make_mock_client()
        q = client.lookup("헤드헌터", rarity="고유", item_class="허리띠", slot_key="belt")
        self.assertIsInstance(q, PriceQuote)
        self.assertTrue(q.found)
        self.assertEqual(q.league, "Conquerors of Wraeclast")
        self.assertAlmostEqual(q.exalt_value, 25000.0)
        self.assertAlmostEqual(q.divine_value, 200.0)
        self.assertIn("200 디바인", q.summary)
        self.assertIn("poe2.kakaogames.com/trade/search/poe2/Conquerors%20of%20Wraeclast", q.trade_url)
        self.assertIn("Headhunter", q.trade_url)

        # 캐시 히트 확인: 두 번째 호출은 HTTP 호출 증가 없음
        count_before = len(calls)
        q2 = client.lookup("헤드헌터", rarity="고유", item_class="허리띠", slot_key="belt")
        self.assertEqual(len(calls), count_before)
        self.assertEqual(q2.summary, q.summary)

    def test_korean_hyrri_unique(self):
        client, _ = self._make_mock_client()
        q = client.lookup("히리의 진노", rarity="고유", item_class="갑옷", slot_key="body")
        self.assertTrue(q.found)
        self.assertAlmostEqual(q.divine_value, 3.0)
        self.assertIn("3.0 디바인", q.summary)

    def test_korean_currency_lookup(self):
        client, _ = self._make_mock_client()
        q_div = client.lookup("신성한 오브", rarity="화폐", item_class="화폐")
        self.assertTrue(q_div.found)
        self.assertAlmostEqual(q_div.divine_value, 1.0)
        self.assertAlmostEqual(q_div.exalt_value, 125.0)

        q_chaos = client.lookup("카오스 오브", rarity="화폐", item_class="화폐")
        self.assertTrue(q_chaos.found)
        self.assertIn("2.5 엑잘", q_chaos.summary)

    def test_rare_item_returns_trade_url_without_api_search(self):
        client, calls = self._make_mock_client()
        q = client.lookup("혹한의 송곳니", rarity="희귀", item_class="활", slot_key="bow")
        self.assertFalse(q.found)
        self.assertIn("옵션별 시세 상이", q.summary)
        self.assertEqual(client.translate_name("엑잘티드 오브"), "Exalted Orb")
        self.assertEqual(client.translate_name("장인의 오브"), "Artificer's Orb")
        self.assertEqual(client.translate_name("머리사냥꾼"), "Headhunter")
        self.assertEqual(client.translate_name("독창성"), "Ingenuity")
        self.assertEqual(client.translate_name("위도우헤일"), "Widowhail")
        self.assertEqual(client.translate_name("별의 보석"), "Astramentis")
        self.assertEqual(q.source, "공식 거래소 링크")
        self.assertIn("poe2.kakaogames.com/trade/search/poe2/", q.trade_url)
        # 리그 정보만 1회 조회, Uniques/Currencies 호출 없음
        self.assertFalse(any("/Uniques/" in u or "/Currencies/" in u for u in calls))

    def test_network_error_fallback_never_crashes(self):
        def broken_fetcher(url: str, timeout: float):
            raise urllib.error.URLError("simulated offline")

        client = TradePriceClient(timeout=1.0, fetcher=broken_fetcher)
        q = client.lookup("헤드헌터", rarity="고유", item_class="허리띠", slot_key="belt")
        self.assertFalse(q.found)
        self.assertEqual(q.league, DEFAULT_LEAGUE)
        self.assertEqual(q.source, "공식 거래소 링크")
        self.assertIn("Headhunter", q.trade_url)
        self.assertNotIn("시세 데이터 미등록", q.summary)

    def test_non_tradeable_normal_magic_flask_returns_empty_summary_without_unregistered_text(self):
        from trade_price import is_non_tradeable_item

        self.assertTrue(is_non_tradeable_item("일반", "활"))
        self.assertTrue(is_non_tradeable_item("마법", "장화"))
        self.assertTrue(is_non_tradeable_item("일반", "생명력 플라스크"))
        self.assertTrue(is_non_tradeable_item("마법", "Life Flasks"))
        self.assertTrue(is_non_tradeable_item("일반", "부적"))
        self.assertFalse(is_non_tradeable_item("고유", "허리띠"))
        self.assertFalse(is_non_tradeable_item("화폐", "화폐"))
        self.assertFalse(is_non_tradeable_item("희귀", "활"))

        client, calls = self._make_mock_client()
        for name, rarity, cls, slot in (
            ("조잡한 활", "일반", "활", "bow"),
            ("신속의 장화", "마법", "장화", "boots"),
            ("소형 생명력 플라스크", "일반", "생명력 플라스크", "flask"),
            ("고유 플라스크", "고유", "Life Flasks", "flask"),
        ):
            q = client.lookup(name, rarity=rarity, item_class=cls, slot_key=slot)
            self.assertFalse(q.found)
            self.assertEqual(q.summary, "")
            self.assertEqual(q.source, "거래 비대상")
            self.assertNotIn("미등록", q.summary)

    def test_official_trade2_secondary_lookup_when_poe2scout_misses(self):
        client, _ = self._make_mock_client()
        trade2_calls = []

        def fake_trade2(url: str, payload, timeout: float):
            trade2_calls.append((url, payload))
            if "/search/poe2/" in url:
                return {"id": "q_sec_1", "total": 18, "result": ["r1", "r2", "r3"]}
            if "/fetch/" in url:
                return {
                    "result": [
                        {"listing": {"price": {"amount": 4, "currency": "exalted"}}, "item": {"name": "Goldrim"}},
                        {"listing": {"price": {"amount": 5, "currency": "exalted"}}, "item": {"name": "Goldrim"}},
                        {"listing": {"price": {"amount": 6, "currency": "exalted"}}, "item": {"name": "Goldrim"}},
                    ]
                }
            raise AssertionError(f"Unexpected trade2 URL: {url}")

        client._trade2_http = fake_trade2
        # poe2scout mock에는 '금테'(Goldrim)가 없으므로 공식 Trade2 API 2차 조회로 찾아야 함
        q = client.lookup("금테", rarity="고유", item_class="투구", slot_key="helmet")
        self.assertTrue(q.found)
        self.assertIn("엑잘", q.summary)
        self.assertIn("q_sec_1", q.trade_url)
        self.assertGreaterEqual(len(trade2_calls), 2)

        # 2차 조회에서도 매물 0건일 때 절대 '시세 데이터 미등록'을 반환하지 않음
        def fake_trade2_empty(url: str, payload, timeout: float):
            if "/search/poe2/" in url:
                return {"id": "q_zero", "total": 0, "result": []}
            return {"result": []}

        client._trade2_http = fake_trade2_empty
        q_empty = client.lookup("없는고유템XYZ", rarity="고유", item_class="투구", slot_key="helmet")
        self.assertFalse(q_empty.found)
        self.assertEqual(q_empty.summary, "")
        self.assertNotIn("시세 데이터 미등록", q_empty.summary)

    def test_kakao_trade_live_fallback_for_korean_unique_and_currency(self):
        """poe2scout 미등록 한글 고유/화폐 아이템은 카카오 POE2 공식 거래소 API 실시간 최저가로 폴백 조회되어야 함."""
        client, _ = self._make_mock_client()
        kakao_calls = []

        def fake_kakao_http(url: str, payload, timeout: float):
            kakao_calls.append((url, payload))
            if "poe2.kakaogames.com/api/trade/search/poe2/" in url:
                q_obj = (payload or {}).get("query") or {}
                if q_obj.get("name") == "과부우박":
                    return {"id": "kakao_u1", "total": 42, "result": ["id1", "id2", "id3", "id4"]}
                if q_obj.get("term") == "제왕의 오브":
                    return {"id": "kakao_c1", "total": 120, "result": ["c1", "c2"]}
                return {"id": "kakao_0", "total": 0, "result": []}
            if "poe2.kakaogames.com/api/trade/fetch/" in url:
                if "query=kakao_u1" in url:
                    return {
                        "result": [
                            {"listing": {"price": {"amount": 5, "currency": "exalted"}}},
                            {"listing": {"price": {"amount": 8, "currency": "exalted"}}},
                        ]
                    }
                if "query=kakao_c1" in url:
                    return {
                        "result": [
                            {"listing": {"price": {"amount": 3, "currency": "regal"}}},
                        ]
                    }
            return {"result": []}

        client._trade2_http = fake_kakao_http
        # 1) 한글 고유 아이템 '과부우박' -> 카카오 거래소 실시간 최저가
        q_u = client.lookup("과부우박", rarity="고유", item_class="활", slot_key="bow")
        self.assertTrue(q_u.found)
        self.assertEqual(q_u.source, "카카오 거래소 실시간")
        self.assertEqual(q_u.summary, "최저 5 엑잘티드 (총 42건)")
        self.assertAlmostEqual(q_u.exalt_value, 5.0)
        self.assertIn("poe2.kakaogames.com/trade/search/poe2/", q_u.trade_url)
        self.assertIn("kakao_u1", q_u.trade_url)

        # 2) 한글 화폐 '제왕의 오브' -> term 검색 + regal 한글 매핑
        q_c = client.lookup("제왕의 오브", rarity="화폐", item_class="화폐")
        self.assertTrue(q_c.found)
        self.assertEqual(q_c.source, "카카오 거래소 실시간")
        self.assertEqual(q_c.summary, "최저 3 제왕의 오브 (총 120건)")
        self.assertIn("kakao_c1", q_c.trade_url)


class TestTradePriceLiveAPI(unittest.TestCase):
    def test_live_poe2scout_lookup(self):
        client = TradePriceClient(timeout=5.0)
        league, div_rate = client.get_current_league_info()
        self.assertTrue(bool(league))
        print(f"\n[LIVE] League={league}, 1 Divine={div_rate} Exalted")

        q_hh = client.lookup("헤드헌터", rarity="고유", item_class="허리띠", slot_key="belt")
        print(f"[LIVE] 헤드헌터 -> {q_hh.summary} ({q_hh.source})")
        self.assertTrue(q_hh.found, f"Expected live quote for Headhunter, got: {q_hh}")
        self.assertGreater(q_hh.exalt_value or 0, 0)

        q_div = client.lookup("신성한 오브", rarity="화폐", item_class="화폐")
        print(f"[LIVE] 신성한 오브 -> {q_div.summary} ({q_div.source})")
        self.assertTrue(q_div.found, f"Expected live quote for Divine Orb, got: {q_div}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
