"""quest_tracker_ocr.py, acts_zones.json 액트 1 교정, overlay_ui · Jev 퀘스트 연동 단위·GUI 스모크 테스트."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets

from ai_direction_guide import query_jev_direction
from data_loader import GuideDataStore
from log_watcher import match_zone
from quest_tracker_ocr import (
    QuestTrackerWatcher,
    crop_quest_tracker_region,
    extract_active_quests,
    format_active_quest_summary,
    quest_tracker_signature,
)

QUEST_SHOT = Path(
    r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\.user_uploaded\media_1797298079165_cc265a78.jpg"
)


class _FakeHttpResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestQuestTrackerAndSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_extract_active_quests_and_watcher_dedup_on_real_screenshot(self) -> None:
        if QUEST_SHOT.is_file():
            crop = cv2.imread(str(QUEST_SHOT))
        else:
            crop = np.full((340, 740, 3), 18, dtype=np.uint8)
            cv2.putText(crop, "Quest Line 1", (360, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 210, 180), 2)

        # 1) 16:9 전체 화면에서 우측 퀘스트 추적창 크롭(x: 66~100%, y: 18~66%) 확인
        full = np.full((1080, 1920, 3), 20, dtype=np.uint8)
        roi = crop_quest_tracker_region(full)
        self.assertEqual(roi.shape[1], 1920 - int(1920 * 0.66))
        self.assertEqual(roi.shape[0], int(1080 * 0.66) - int(1080 * 0.18))

        # 2) 목 Gemini JSON 응답 파싱 + 빈 키/빈 응답 폴백
        sample_quests = [
            {"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"},
            {"title": "소집", "objective": "클리어펠 야영지(으)로 이동하기"},
        ]

        def fake_post_ok(_url: str, _payload: bytes, _timeout: float) -> bytes:
            body = {
                "candidates": [
                    {"content": {"parts": [{"text": json.dumps(sample_quests, ensure_ascii=False)}]}}
                ]
            }
            return json.dumps(body).encode("utf-8")

        parsed = extract_active_quests(crop, "fake-key", http_post=fake_post_ok)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["title"], "수수께끼의 그늘")
        self.assertIn("으스스한 덩굴", parsed[0]["objective"])
        self.assertEqual(extract_active_quests(crop, "", http_post=fake_post_ok), [])

        # 3) 노이즈 내성 해시 + 동일 퀘스트 중복 호출 차단 + 퀘스트 변경 시 재추출
        noisy = np.clip(crop.astype(np.int16) + 1, 0, 255).astype(np.uint8)
        self.assertEqual(quest_tracker_signature(crop), quest_tracker_signature(noisy))

        changed = crop.copy()
        h, w = changed.shape[:2]
        changed[int(h * 0.20) : int(h * 0.85), int(w * 0.35) : int(w * 0.96)] = 16
        cv2.putText(changed, "NEW QUEST OBJECTIVE", (int(w * 0.40), int(h * 0.55)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 230, 200), 2)
        self.assertNotEqual(quest_tracker_signature(crop), quest_tracker_signature(changed))

        calls = []
        delivered = []

        def fake_extractor(_img: np.ndarray, _key: str):
            calls.append(1)
            if len(calls) == 1:
                return sample_quests
            return [{"title": "붉은 골짜기", "objective": "부식된 제단 3곳에서 룬 수집"}]

        watcher = QuestTrackerWatcher(extractor=fake_extractor)
        watcher.process_frame(crop, "fake-key", delivered.append, already_cropped=True, blocking=True)
        watcher.process_frame(noisy, "fake-key", delivered.append, already_cropped=True, blocking=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(delivered), 1)
        self.assertEqual(delivered[0][0]["title"], "수수께끼의 그늘")

        watcher.process_frame(changed, "fake-key", delivered.append, already_cropped=True, blocking=True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(delivered), 2)
        self.assertEqual(delivered[-1][0]["title"], "붉은 골짜기")

    def test_acts_zones_act1_official_kakao_zones_present(self) -> None:
        store = GuideDataStore()
        required_act1 = [
            "강둑",
            "클리어펠 야영지",
            "클리어펠",
            "진흙 토굴",
            "그렐우드",
            "으스스한 덩굴",
            "붉은 골짜기",
            "영원한 자의 공동묘지",
            "사냥터",
            "오검 농지",
            "오검 마을",
            "오검 저택",
        ]
        zones = store.get_zones()
        for zname in required_act1:
            z = match_zone(zname, zones)
            self.assertIsNotNone(z, f"acts_zones.json에 액트 1 구역 누락: {zname}")
            self.assertEqual(z.get("act"), 1)

    def test_jev_payload_includes_active_quest_and_overlay_banner_updates(self) -> None:
        captured = {}

        def _fake_urlopen(req, timeout=15.0):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHttpResponse(
                {
                    "answers": {
                        "best_direction": {"type": "choice", "choice": "NE", "confidence": 0.88},
                        "reason_category": {"type": "choice", "choice": "quest_marker", "confidence": 0.85},
                    }
                }
            )

        q_summary = format_active_quest_summary(
            [{"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}]
        )
        self.assertIn("수수께끼의 그늘", q_summary)

        with patch("ai_direction_guide.urllib.request.urlopen", side_effect=_fake_urlopen):
            res = query_jev_direction("AAAA", "BBBB", "그렐우드", api_key="ts-key", active_quest=q_summary)
        self.assertEqual(res.direction, "NE")
        self.assertIn("으스스한 덩굴", captured["body"]["state"].get("active_quest", ""))

    def test_watcher_retries_after_empty_failure_and_refreshes_after_max_stale_sec(self) -> None:
        """1차 추출 실패/빈 응답 후 같은 sig여도 재시도 성공 + max_stale_sec 경과 시 같은 sig여도 강제 재추출."""
        import time

        crop = np.full((340, 640, 3), 18, dtype=np.uint8)
        cv2.putText(crop, "Quest A", (320, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 210, 180), 2)

        calls = []
        delivered = []

        def flaky_extractor(_img: np.ndarray, _key: str):
            calls.append(1)
            if len(calls) == 1:
                return []  # 1차 일시 실패/빈 응답
            if len(calls) == 2:
                return [{"title": "슬픔의 그림자", "objective": "라클란 처치"}]
            return [{"title": "슬픔의 그림자", "objective": "라클란 백작의 반지를 우나에게 가져오기"}]

        watcher = QuestTrackerWatcher(extractor=flaky_extractor, max_stale_sec=0.05)
        # 1차 실패 -> _last_sig 고정되지 않아야 함
        watcher.process_frame(crop, "fake-key", delivered.append, already_cropped=True, blocking=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(delivered), 0)

        # 2차 같은 프레임(같은 sig) -> 재시도 성공!
        watcher.process_frame(crop, "fake-key", delivered.append, already_cropped=True, blocking=True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(delivered), 1)
        self.assertIn("라클란 처치", delivered[-1][0]["objective"])

        # max_stale_sec(0.05초) 경과 후 같은 sig여도 강제 재추출 -> 새 퀘스트 목표 갱신!
        time.sleep(0.07)
        watcher.process_frame(crop, "fake-key", delivered.append, already_cropped=True, blocking=True)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(delivered), 2)
        self.assertIn("우나에게 가져오기", delivered[-1][0]["objective"])

    def test_open_trade_url_normalizes_global_to_kakao_poe2(self) -> None:
        """_open_trade_url()은 글로벌·구 도메인·/trade2 링크가 들어와도 공식 카카오 poe2.kakaogames.com/trade 경로로 치환해 열어야 함."""
        from overlay_ui import Poe2OverlayWindow

        opened = []
        win = Poe2OverlayWindow()
        try:
            with patch("overlay_ui.webbrowser.open", side_effect=opened.append):
                win._open_trade_url("https://www.pathofexile.com/trade2/search/poe2/Conquerors%20of%20Wraeclast/abc123")
                win._open_trade_url("https://pathofexile.com/trade2/search/poe2/Conquerors%20of%20Wraeclast/def456")
                win._open_trade_url("https://poe.game.daum.net/trade2/search/poe2/Conquerors%20of%20Wraeclast/xyz789")
                win._open_trade_url("https://poe2.kakaogames.com/trade2/search/poe2/Conquerors%20of%20Wraeclast/kak001")
                win._open_trade_url("")
            self.assertEqual(
                opened,
                [
                    "https://poe2.kakaogames.com/trade/search/poe2/Conquerors%20of%20Wraeclast/abc123",
                    "https://poe2.kakaogames.com/trade/search/poe2/Conquerors%20of%20Wraeclast/def456",
                    "https://poe2.kakaogames.com/trade/search/poe2/Conquerors%20of%20Wraeclast/xyz789",
                    "https://poe2.kakaogames.com/trade/search/poe2/Conquerors%20of%20Wraeclast/kak001",
                    "https://poe2.kakaogames.com/trade/search/poe2",
                ],
            )
        finally:
            win._quitting = True
            win.close()
            self._app.processEvents()

        # overlay_ui.py GUI 스모크: on_quests_changed 수신 시 상단 배너 즉시 갱신
        from overlay_ui import Poe2OverlayWindow

        win = Poe2OverlayWindow()
        try:
            self.assertFalse(win.show_zone_tutorial)
            win.show_zone_tutorial = True
            win.current_zone_name = "그렐우드"
            win.current_zone_data = match_zone("그렐우드", win.store.get_zones())
            win._on_active_quests_changed(
                [
                    {"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"},
                    {"title": "소집", "objective": "클리어펠 야영지(으)로 이동하기"},
                ]
            )
            self.assertEqual(len(win._active_quests), 2)
            self.assertIn("수수께끼의 그늘", win.lbl_todo_list.text())
            self.assertIn("으스스한 덩굴", win.tutorial_banner.lbl_body.text())

            # 액트 가이드 배너가 상단 적 체력 바를 가리지 않고 화면 최하단 경험치 바 살짝 위(하단 2.5~4% 여백)에 배치되는지 검증
            bx, by = win.tutorial_banner.compute_bottom_center_pos(0, 0, 1920, 1080, 540, 88)
            bottom_gap = 1080 - (by + 88)
            self.assertGreaterEqual(bottom_gap, 26)
            self.assertLessEqual(bottom_gap, 45)
            self.assertEqual(bx, (1920 - 540) // 2)
        finally:
            win._quitting = True
            win.close()
            self._app.processEvents()

    def test_vertex_aq_key_uses_aiplatform_and_role_user_for_quest_and_npc_dubber(self) -> None:
        """AQ. Vertex AI Express 키 전달 시 quest_tracker_ocr과 npc_dialog_dubber가 aiplatform.googleapis.com 및 role='user'를 사용해야 함."""
        import json
        import numpy as np
        from quest_tracker_ocr import build_gemini_quest_endpoint, extract_active_quests
        from npc_dialog_dubber import extract_and_translate_dialog

        # 1) build_gemini_quest_endpoint 통일 확인 (AQ. / AIza 모두 generativelanguage gemini-flash-latest)
        self.assertIn(
            "generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key=AQ.TestVertexKey",
            build_gemini_quest_endpoint("AQ.TestVertexKey"),
        )
        self.assertIn(
            "generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key=AIzaTestStudioKey",
            build_gemini_quest_endpoint("AIzaTestStudioKey"),
        )

        # 2) extract_active_quests: AQ. 키 -> aiplatform URL + role='user' + thinkingBudget=0
        crop = np.full((120, 240, 3), 24, dtype=np.uint8)
        captured_q = {}

        def _fake_q_post(url: str, payload: bytes, timeout: float) -> bytes:
            captured_q["url"] = url
            captured_q["body"] = json.loads(payload.decode("utf-8"))
            return json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": '[{"title": "불길한 제단", "objective": "의식 제단을 찾아 정화하기"}]'}
                                ]
                            }
                        }
                    ]
                }
            ).encode("utf-8")

        res_q = extract_active_quests(crop, "AQ.TestVertexKey", http_post=_fake_q_post)
        self.assertEqual(len(res_q), 1)
        self.assertIn("generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent", captured_q["url"])
        self.assertEqual(captured_q["body"]["contents"][0].get("role"), "user")
        self.assertEqual(captured_q["body"]["generationConfig"].get("thinkingConfig"), {"thinkingBudget": 0})

        # 3) npc_dialog_dubber.extract_and_translate_dialog: AQ. 키 -> aiplatform URL + role='user'
        captured_npc = {}

        def _fake_npc_post(url: str, payload: bytes, timeout: float) -> bytes:
            captured_npc["url"] = url
            captured_npc["body"] = json.loads(payload.decode("utf-8"))
            return json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": '{"speaker": "바릭", "korean_text": "어서 오게, 유배자."}'}
                                ]
                            }
                        }
                    ]
                }
            ).encode("utf-8")

        res_npc = extract_and_translate_dialog(crop, "AQ.TestVertexKey", http_post=_fake_npc_post)
        self.assertEqual(res_npc, ("바릭", "어서 오게, 유배자."))
        self.assertIn("generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent", captured_npc["url"])
        self.assertEqual(captured_npc["body"]["contents"][0].get("role"), "user")


if __name__ == "__main__":
    unittest.main(verbosity=2)
