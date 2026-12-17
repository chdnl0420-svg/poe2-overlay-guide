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

    def test_scan_key_priority_timeout_and_retry_guard(self) -> None:
        import inspect
        import urllib.error
        from unittest import mock

        import currency_stash_scanner as mod

        # 1) 기본 timeout은 고해상도 Vision 응답을 감당하도록 25초 이상이어야 함
        sig = inspect.signature(mod.scan_currency_stash_image)
        self.assertGreaterEqual(float(sig.parameters["timeout"].default), 25.0)

        # 2) AIza 유료 키가 비-AIza(AQ. 등) 키보다 우선 시도되고, 400/403/429 시 같은 키의 타 모델을 낭비하지 않아야 함
        called_urls = []

        class _FakeResp:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return self._payload

        def _fake_urlopen(req, timeout=0):
            url = req.full_url
            called_urls.append(url)
            if "key=AIzaPaidKey123" in url:
                body = b'{"candidates":[{"content":{"parts":[{"text":"{\\"is_currency_stash\\":true,\\"currencies\\":{\\"exalted\\":3,\\"chaos\\":1}}"}]}}]}'
                return _FakeResp(body)
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)

        img = np.full((600, 1000, 3), 40, dtype=np.uint8)
        with mock.patch.object(mod, "_load_computer_use_gemini_key", return_value="AIzaPaidKey123"), \
             mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            res = mod.scan_currency_stash_image(img, api_key="AQ.InvalidVertexKey")
        self.assertIsNotNone(res)
        self.assertEqual(res["exalted"], 3)
        self.assertEqual(len(called_urls), 1)
        self.assertIn("key=AIzaPaidKey123", called_urls[0])

        # 3) 스캔 실패 시 reset_for_retry() 호출 후 쿨다운이 지나면 보관함이 계속 열려 있어도 자동 재시도 가능해야 함
        guard = mod.CurrencyStashTriggerGuard(cooldown_sec=5.0)
        self.assertTrue(guard.should_trigger(is_open=True, now=100.0))
        self.assertFalse(guard.should_trigger(is_open=True, now=106.0))
        guard.reset_for_retry()
        self.assertFalse(guard.should_trigger(is_open=True, now=102.0))
        self.assertTrue(guard.should_trigger(is_open=True, now=106.0))

    def test_stash_scan_prompt_specifies_exact_poe2_slot_layout_and_excludes_scrolls_runes(self) -> None:
        from currency_stash_scanner import _STASH_SCAN_PROMPT

        # 감정 주문서/룬/파편이 mirror·divine·jeweller로 오인식되지 않도록 슬롯 배치와 제외 규칙이 명시돼야 함
        self.assertIn("감정 주문서", _STASH_SCAN_PROMPT)
        self.assertIn("룬", _STASH_SCAN_PROMPT)
        self.assertIn("중앙 2행", _STASH_SCAN_PROMPT)
        self.assertIn("우측 상단", _STASH_SCAN_PROMPT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
