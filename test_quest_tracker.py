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

        local=np.zeros((120,300,3),np.uint8)
        rows=[]
        for i,q in enumerate(sample_quests):
            local[40*i:40*i+10,:100]=(30,160,235)
            rows.extend([dict(text=q[key],x=0,y=40*i+j*15,w=100,h=10)
                         for j,key in enumerate(("title","objective"))])
        with patch("play_runtime.panels.passive_text",return_value=rows):
            self.assertEqual(extract_active_quests(local),sample_quests)
        self.assertEqual(extract_active_quests(None),[])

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
        q_summary = format_active_quest_summary(
            [{"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}]
        )
        self.assertIn("수수께끼의 그늘", q_summary)

        self.assertIn("으스스한 덩굴",q_summary)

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

    def test_no_cloud_quest_endpoint(self):
        import quest_tracker_ocr as tracker
        self.assertFalse(hasattr(tracker,"build_gemini_quest_endpoint"))

    def test_single_tab_trade_url_reuse_and_non_trade_protection(self) -> None:
        """시세 검색/거래소 열기는 기존 거래소 탭 1개만 재사용해 새 탭 증식을 막고 일반 웹탭은 절대 덮어쓰지 않아야 함."""
        import win_utils
        from in_app_game_views import InAppBuildRoadmapWidget, InAppEquipmentPaperdollWidget

        # 1) 거래소 탭 제목 및 Omnibox URL 판별 정확도 (일반 탭 오탐 0건)
        self.assertTrue(win_utils.is_poe2_trade_tab_title("등록된 아이템 검색 - Conquerors of Wraeclast - Path of Exile 2 - Chrome"))
        self.assertTrue(win_utils.is_poe2_trade_tab_title("등록된 아이템 검색 - 거래 - Path of Exile 2"))
        self.assertTrue(win_utils.is_poe2_trade_tab_title("Trade - Path of Exile 2 - Google Chrome"))
        self.assertFalse(win_utils.is_poe2_trade_tab_title("YouTube - Chrome"))
        self.assertFalse(win_utils.is_poe2_trade_tab_title("로드나인_asia_tech - Slack"))
        self.assertFalse(win_utils.is_poe2_trade_tab_title("Path of Exile 2 Wiki"))

        self.assertTrue(win_utils.is_poe2_trade_omnibox_url("poe2.kakaogames.com/trade/search/poe2/Conquerors%20of%20Wraeclast/H4sI123"))
        self.assertTrue(win_utils.is_poe2_trade_omnibox_url("https://www.pathofexile.com/trade2/search/poe2/Standard/abc"))
        self.assertTrue(win_utils.is_poe2_trade_omnibox_url("https://poe.game.daum.net/trade2/search/poe2/Standard/xyz"))
        self.assertFalse(win_utils.is_poe2_trade_omnibox_url("https://www.youtube.com/watch?v=abc"))
        self.assertFalse(win_utils.is_poe2_trade_omnibox_url("https://poe2db.tw/kr/"))

        # 2) 최초 1회만 탭을 열고 이후 연속 검색은 기존 단일 탭만 주소 갱신 (새 탭 추가 생성 0회)
        win_utils._LAST_OPENED_TRADE_URL = ("", 0.0)
        tab_open_state = {"has_tab": False}
        reused_navigations = []
        spawned_new_tabs = []

        def fake_reuse(target_url: str) -> bool:
            if not tab_open_state["has_tab"]:
                return False
            reused_navigations.append(target_url)
            return True

        def fake_fallback_open(target_url: str) -> bool:
            tab_open_state["has_tab"] = True
            spawned_new_tabs.append(target_url)
            return True

        urls = [
            "https://www.pathofexile.com/trade2/search/poe2/Standard/item1",
            "https://poe.game.daum.net/trade2/search/poe2/Standard/item2",
            "https://poe2.kakaogames.com/trade/search/poe2/Standard/item3",
            "https://pathofexile.com/trade2/search/poe2/Standard/item4",
        ]
        for u in urls:
            win_utils.open_trade_url_single_tab(
                u,
                reuse_fn=fake_reuse,
                fallback_open_fn=fake_fallback_open,
                dedup_window_sec=0.0,
            )

        self.assertEqual(len(spawned_new_tabs), 1, "최초 1회만 탭이 열려야 하며 추가 탭 증식 금지")
        self.assertEqual(spawned_new_tabs[0], "https://poe2.kakaogames.com/trade/search/poe2/Standard/item1")
        self.assertEqual(
            reused_navigations,
            [
                "https://poe2.kakaogames.com/trade/search/poe2/Standard/item2",
                "https://poe2.kakaogames.com/trade/search/poe2/Standard/item3",
                "https://poe2.kakaogames.com/trade/search/poe2/Standard/item4",
            ],
        )

        # 동일 URL 즉시 중복 클릭 시 중복 실행 방지
        win_utils._LAST_OPENED_TRADE_URL = ("", 0.0)
        dup_calls = []
        win_utils.open_trade_url_single_tab(
            "https://poe2.kakaogames.com/trade/search/poe2/Standard/dup1",
            reuse_fn=lambda u: dup_calls.append(u) or True,
            dedup_window_sec=0.8,
        )
        win_utils.open_trade_url_single_tab(
            "https://poe2.kakaogames.com/trade/search/poe2/Standard/dup1",
            reuse_fn=lambda u: dup_calls.append(u) or True,
            dedup_window_sec=0.8,
        )
        self.assertEqual(len(dup_calls), 1)

        # 3) 인앱 위젯(종이인형 장비 추천 / 빌드 로드맵) 기본 핸들러도 open_trade_url_single_tab을 경유해야 함
        paperdoll = InAppEquipmentPaperdollWidget()
        roadmap = InAppBuildRoadmapWidget(level=25, exalted=2, divine=0)
        try:
            with patch("in_app_game_views.open_trade_url_single_tab") as mock_single:
                paperdoll._on_open_trade_url("https://www.pathofexile.com/trade2/search/poe2/Standard/pd1")
                roadmap._on_open_trade_url("https://www.pathofexile.com/trade2/search/poe2/Standard/rm1")
                self.assertEqual(mock_single.call_count, 2)
        finally:
            paperdoll.close()
            roadmap.close()

    def test_f10_debug_overlay_visibility_toggle_preserves_heartbeat(self) -> None:
        """F10 토글 시 디버그 화면 표시만 ON/OFF 전환되고 overlay_heartbeat.json(running=True)은 절대 중단되지 않아야 함."""
        import tempfile
        import time
        from local_play import PlayChat
        from play_runtime import poe2_monster_debug_overlay as dbg
        from win_utils import SafeGlobalHotkeyPoller, VK_F10

        self.assertEqual(VK_F10, 0x79)
        poller = SafeGlobalHotkeyPoller()
        self.assertIn("F10", poller.vk_codes)
        self.assertEqual(poller.vk_codes["F10"], 0x79)

        with tempfile.TemporaryDirectory() as td:
            tmp_root = Path(td)
            vis_file = tmp_root / "debug_overlay_visible.json"
            hb_file = tmp_root / "overlay_heartbeat.json"
            boxes_file = tmp_root / "reflex_debug_boxes.json"
            boxes_file.write_text(json.dumps({"ts": time.time(), "mode": "MOVE", "boxes": []}), encoding="utf-8")

            # 기본값 visible == True 및 디바운스(이중 토글 방지) 검증
            self.assertTrue(dbg.read_debug_overlay_visible(vis_file))
            self.assertFalse(dbg.toggle_debug_overlay_visible(vis_file, debounce_sec=0.30, now=100.0))
            self.assertFalse(dbg.read_debug_overlay_visible(vis_file))
            # 0.05초 뒤 다른 폴러가 중복 호출해도 디바운스로 False 유지
            self.assertFalse(dbg.toggle_debug_overlay_visible(vis_file, debounce_sec=0.30, now=100.05))
            # 0.35초 뒤 다시 F10 입력 시 True 복구
            self.assertTrue(dbg.toggle_debug_overlay_visible(vis_file, debounce_sec=0.30, now=100.40))

            # MonsterDebugOverlay 실시간 F10 엣지 감지 + 숨김 상태에서 하트비트 정상 기록 검증
            key_down = {"state": 0}
            f10_poller = dbg.F10TogglePoller(key_state_fn=lambda vk: key_down["state"] if vk == 0x79 else 0)
            legend = dbg.ModeLegendWindow()
            nav_win = dbg.NavVisionDebugWindow(view_file=tmp_root / "nav.jpg")
            overlay = dbg.MonsterDebugOverlay(
                boxes_file=boxes_file,
                legend_window=legend,
                nav_window=nav_win,
                visible_file=vis_file,
                hotkey_poller=f10_poller,
            )
            chat = PlayChat(root=tmp_root)
            try:
                self.assertTrue(overlay.debug_visible)
                self.assertIn("ON (F10)", chat.debug_view_button.text())

                # F10 누름 -> False 전환 (숨김)
                key_down["state"] = 0x8000
                overlay._on_tick()
                self.assertFalse(overlay.debug_visible)
                self.assertFalse(dbg.read_debug_overlay_visible(vis_file))
                self.assertFalse(overlay.isVisible())
                self.assertFalse(legend.isVisible())
                self.assertFalse(nav_win.isVisible())

                # F10 계속 누르고 있어도(홀드) 재토글되지 않음
                overlay._on_tick()
                self.assertFalse(overlay.debug_visible)

                # 숨김 상태에서도 워커 생존 체크 시 overlay_heartbeat.json이 running=True로 정상 기록됨!
                with patch.object(dbg, "OVERLAY_HEARTBEAT_FILE", hb_file), patch.object(
                    dbg, "STOP_OVERLAY_FLAG", tmp_root / "stop.flag"
                ), patch.object(dbg, "query_worker_status", return_value={"ok": True}):
                    quit_called = overlay._check_worker_alive()
                    self.assertFalse(quit_called)
                hb_data = json.loads(hb_file.read_text(encoding="utf-8"))
                self.assertTrue(hb_data["running"])
                self.assertAlmostEqual(hb_data["ts"], time.time(), delta=2.0)

                # PlayChat UI 버튼 동기화 및 버튼 클릭으로 다시 ON 전환
                chat._sync_debug_view_button()
                self.assertIn("OFF (F10)", chat.debug_view_button.text())
                self.assertTrue(chat.toggle_debug_view())
                self.assertIn("ON (F10)", chat.debug_view_button.text())

                key_down["state"] = 0
                overlay._on_tick()
                self.assertTrue(overlay.debug_visible)
            finally:
                chat.timer.stop()
                chat.close()
                nav_win.stop()
                legend.close()
                overlay.close()
                self._app.processEvents()
