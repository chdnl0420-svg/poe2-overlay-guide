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
        self.assertTrue(est.trade_url.startswith("https://poe2.kakaogames.com/trade/search/poe2/"))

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

    def test_jewel_progressive_relaxation_4_to_2_and_kakao_h4si_url(self) -> None:
        """주얼(에메랄드, 4개 옵션)에서 k=4(0건) -> k=3(0건) -> k=2(15건) 완화 매칭 시 유사 2/4옵션 (-2개 제외) + 최저가 + H4sI URL 반환 검증."""
        from rare_trade_search import TRADE2_API_BASE, match_explicit_mod_filters

        self.assertEqual(SLOT_TO_TRADE_CATEGORY.get("jewel"), "jewel")
        self.assertTrue(TRADE2_API_BASE.startswith("https://poe2.kakaogames.com/api/trade"))

        sample_jewel = """아이템 종류: 주얼
아이템 희귀도: 희귀
역병 파편
에메랄드
--------
아이템 레벨: 52
--------
공격 피해 11% 증가
반려수의 최대 생명력 13% 증가
플라스크 충전량 8% 증가
육척봉 사용 시 동결 축적 12% 증가
"""
        fake_stats_resp = {
            "result": [
                {
                    "id": "explicit",
                    "entries": [
                        {"id": "explicit.stat_1001", "text": "공격 피해 #% 증가"},
                        {"id": "explicit.stat_1002", "text": "반려수의 최대 생명력 #% 증가"},
                        {"id": "explicit.stat_1003", "text": "플라스크 충전량 #% 증가"},
                        {"id": "explicit.stat_1004", "text": "육척봉 사용 시 동결 축적 #% 증가"},
                    ],
                }
            ]
        }

        stat_map = {
            "공격 피해 #% 증가": "explicit.stat_1001",
            "반려수의 최대 생명력 #% 증가": "explicit.stat_1002",
            "플라스크 충전량 #% 증가": "explicit.stat_1003",
            "육척봉 사용 시 동결 축적 #% 증가": "explicit.stat_1004",
        }
        matched_mods = match_explicit_mod_filters(sample_jewel, stat_map)
        self.assertEqual(len(matched_mods), 4)
        self.assertEqual(matched_mods[0][0], "explicit.stat_1001")
        self.assertEqual(matched_mods[0][1], 8)  # floor(11 * 0.8) = 8

        search_payloads = []

        def _fake_http(url: str, payload, timeout: float):
            if url.endswith("/data/leagues"):
                return {"result": [{"id": "Conquerors of Wraeclast", "realm": "poe2"}]}
            if url.endswith("/data/stats"):
                return fake_stats_resp
            if "/search/poe2/" in url:
                search_payloads.append(payload)
                st_block = (payload.get("query") or {}).get("stats", [{}])[0]
                if st_block.get("type") == "count":
                    k = int((st_block.get("value") or {}).get("min", 0))
                else:
                    k = len(st_block.get("filters") or [])
                if k >= 3:
                    return {"id": f"H4sIZero{k}", "total": 0, "result": []}
                if k == 2:
                    return {"id": "H4sIJewelMatch2", "total": 15, "result": ["j1", "j2", "j3"]}
                return {"id": "H4sIOther", "total": 1, "result": ["j1"]}
            if "/fetch/" in url:
                return {
                    "result": [
                        {"listing": {"price": {"amount": 2, "currency": "exalted"}}, "item": {"name": "에메랄드1"}},
                        {"listing": {"price": {"amount": 4, "currency": "exalted"}}, "item": {"name": "에메랄드2"}},
                        {"listing": {"price": {"amount": 5, "currency": "exalted"}}, "item": {"name": "에메랄드3"}},
                    ]
                }
            raise AssertionError(f"Unexpected URL: {url}")

        searcher = RareTradeSearcher(http_request=_fake_http)
        est = searcher.search_similar_rare(sample_jewel)
        self.assertTrue(est.found)
        self.assertEqual(est.total_count, 15)
        self.assertEqual(est.min_amount, 2.0)
        self.assertEqual(len(search_payloads), 3)  # k=4(0건) -> k=3(0건) -> k=2(15건)
        self.assertIn("유사 2/4옵션 (-2개 제외)", est.summary)
        self.assertIn("유사 2/4옵션 (-2개 제외)", est.format_summary())
        self.assertEqual(
            est.trade_url,
            "https://poe2.kakaogames.com/trade/search/poe2/Conquerors%20of%20Wraeclast/H4sIJewelMatch2",
        )

    def test_count_400_learned_cache_skips_further_count_queries_and_caps_relaxation_steps(self) -> None:
        """비로그인 API가 count 쿼리에 400을 1회 반환하면 학습 캐시해 이후 단계·다음 Ctrl+C에서 count 호출 0회."""
        stat_types_called = []

        def _fake_http(url: str, payload, timeout: float):
            if url.endswith("/data/leagues"):
                return {"result": [{"id": "Conquerors of Wraeclast", "realm": "poe2"}]}
            if "/search/poe2/" in url:
                st_block = (payload.get("query") or {}).get("stats", [{}])[0]
                st_type = st_block.get("type", "")
                stat_types_called.append(st_type)
                if st_type == "count":
                    raise urllib.error.HTTPError(url, 400, "Bad Request", {}, None)
                n_f = len(st_block.get("filters") or [])
                if n_f >= 3:
                    return {"id": f"H4sIZero{n_f}", "total": 0, "result": []}
                return {"id": "H4sIAnd2", "total": 8, "result": ["r1"]}
            if "/fetch/" in url:
                return {"result": [{"listing": {"price": {"amount": 2, "currency": "exalted"}}, "item": {"name": "장화"}}]}
            raise AssertionError(f"Unexpected URL: {url}")

        searcher = RareTradeSearcher(http_request=_fake_http, min_request_interval_sec=0.0)
        est = searcher.search_similar_rare(SAMPLE_KO_BOOTS, slot_key="boots")
        self.assertTrue(est.found)
        self.assertTrue(searcher._count_query_unsupported)
        self.assertEqual(stat_types_called.count("count"), 1, f"count는 최초 1회만 호출돼야 함: {stat_types_called}")

        # 두 번째 다른 아이템 조회 시 count 호출은 0회여야 함
        stat_types_called.clear()
        boots2 = SAMPLE_KO_BOOTS.replace("+72", "+78")
        est2 = searcher.search_similar_rare(boots2, slot_key="boots")
        self.assertTrue(est2.found)
        self.assertEqual(stat_types_called.count("count"), 0, f"학습 후 count가 재호출됨: {stat_types_called}")

    def test_http_429_retry_after_cooldown_blocks_spam_and_returns_remaining_seconds(self) -> None:
        """HTTP 429 + Retry-After: 30 수신 후 즉시 재호출 시 네트워크 호출 0회 & 남은 초 안내 반환, <=5초는 1회 자동 재시도."""
        from unittest.mock import patch

        search_calls = []

        def _err_429(url: str, payload, timeout: float):
            if url.endswith("/data/leagues"):
                return {"result": [{"id": "Conquerors of Wraeclast", "realm": "poe2"}]}
            search_calls.append(url)
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {"Retry-After": "30"}, None)

        searcher = RareTradeSearcher(http_request=_err_429, min_request_interval_sec=0.0)
        est1 = searcher.search_similar_rare(SAMPLE_KO_BOOTS, slot_key="boots")
        self.assertFalse(est1.found)
        self.assertIn("429", est1.error)
        self.assertIn("자동 해제", est1.summary)
        self.assertEqual(len(search_calls), 1)

        # 쿨다운 중 즉시 재호출 -> 추가 HTTP 호출 0회!
        est2 = searcher.search_similar_rare(SAMPLE_KO_BOOTS, slot_key="boots")
        self.assertFalse(est2.found)
        self.assertEqual(len(search_calls), 1, "429 쿨다운 중 불필요한 네트워크 호출이 발생함")
        self.assertIn("자동 해제", est2.summary)

        # Retry-After <= 5초면 대기 후 1회 자동 재시도해 성공
        attempts = {"n": 0}

        def _short_429_then_ok(url: str, payload, timeout: float):
            if url.endswith("/data/leagues"):
                return {"result": [{"id": "Conquerors of Wraeclast", "realm": "poe2"}]}
            if "/search/poe2/" in url:
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise urllib.error.HTTPError(url, 429, "Too Many Requests", {"Retry-After": "2"}, None)
                return {"id": "H4sIRetried", "total": 5, "result": ["x1"]}
            if "/fetch/" in url:
                return {"result": [{"listing": {"price": {"amount": 4, "currency": "exalted"}}, "item": {"name": "장화"}}]}
            raise AssertionError(f"Unexpected URL: {url}")

        s_retry = RareTradeSearcher(http_request=_short_429_then_ok, min_request_interval_sec=0.0)
        with patch("rare_trade_search.time.sleep") as mock_sleep:
            est_ok = s_retry.search_similar_rare(SAMPLE_KO_BOOTS, slot_key="boots")
        self.assertTrue(est_ok.found)
        self.assertEqual(attempts["n"], 2)
        mock_sleep.assert_called()


if __name__ == "__main__":
    unittest.main()
