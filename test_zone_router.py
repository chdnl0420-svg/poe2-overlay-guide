"""POE2 구역 연결 그래프 · BFS 최단 경로 · 무관 구역 경고 · 목표 유형 라우터 단위 테스트."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from zone_router import ZoneRouteAdvice, analyze_zone_route, find_shortest_path

ACTS_ZONES_PATH = Path(__file__).resolve().parent / "data" / "acts_zones.json"


class TestZoneRouter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = json.loads(ACTS_ZONES_PATH.read_text(encoding="utf-8"))
        cls.zones = cls.data.get("zones", [])

    def test_acts_zones_json_has_graph_and_permanent_rewards(self) -> None:
        by_name = {z["name_ko"]: z for z in self.zones}
        for required in ("클리어펠", "진흙 토굴", "그렐우드", "붉은 골짜기", "으스스한 덩굴", "사냥터", "프레이쏜", "오검 저택"):
            self.assertIn(required, by_name, f"필수 구역 누락: {required}")
            z = by_name[required]
            self.assertTrue(isinstance(z.get("connected_zones"), list) and len(z["connected_zones"]) >= 1)
            self.assertIn("permanent_reward", z)
            self.assertIn("default_goal_type", z)
            self.assertIn("default_goal_target", z)
            self.assertIn("layout_hint", z)

        # 주요 영구 보상 구역 검증
        self.assertIn("냉기 저항", by_name["클리어펠"]["permanent_reward"])
        self.assertIn("패시브", by_name["사냥터"]["permanent_reward"])
        self.assertIn("정신력", by_name["프레이쏜"]["permanent_reward"])
        self.assertIn("생명력", by_name["오검 저택"]["permanent_reward"])

    def test_scenario1_wrong_zone_red_vale_when_quest_is_in_grellwood(self) -> None:
        quests = [
            {"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}
        ]
        # prev_zone='그렐우드'에서 샛길 '붉은 계곡'(붉은 골짜기 별칭) 진입 -> 무관 구역 경고!
        advice = analyze_zone_route("붉은 계곡", quests, self.zones, prev_zone="그렐우드")
        self.assertIsInstance(advice, ZoneRouteAdvice)
        self.assertEqual(advice.status, "wrong_zone")
        self.assertTrue(advice.is_wrong_zone)
        self.assertEqual(advice.next_exit_zone, "그렐우드")
        self.assertIn("붉은 계곡", advice.banner_title)
        self.assertIn("⚠️", advice.banner_title)
        self.assertIn("그렐우드 입구", advice.goal_target)

        # prev_zone 없이도 단말 샛길 '붉은 골짜기' 진입 시 무관 구역으로 판별
        advice_no_prev = analyze_zone_route("붉은 골짜기", quests, self.zones)
        self.assertTrue(advice_no_prev.is_wrong_zone)
        self.assertEqual(advice_no_prev.next_exit_zone, "그렐우드")

    def test_scenario2_normal_transit_a_to_b_to_c_no_false_warning(self) -> None:
        quests = [
            {"title": "수수께끼의 그늘", "objective": "으스스한 덩굴 통과하기"}
        ]
        # 클리어펠 야영지(A) -> 클리어펠(B) -> 그렐우드 -> 으스스한 덩굴(C)
        path = find_shortest_path("클리어펠 야영지", "으스스한 덩굴", self.zones)
        self.assertEqual(path, ["클리어펠 야영지", "클리어펠", "그렐우드", "으스스한 덩굴"])

        advice = analyze_zone_route("클리어펠", quests, self.zones, prev_zone="클리어펠 야영지")
        self.assertEqual(advice.status, "transit")
        self.assertFalse(advice.is_wrong_zone)
        self.assertEqual(advice.next_exit_zone, "그렐우드")
        self.assertEqual(advice.goal_type, "경유지 출구")
        self.assertIn("그렐우드 입구", advice.goal_target)

    def test_scenario3_on_target_grellwood_entrance_goal(self) -> None:
        quests = [
            {"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}
        ]
        advice = analyze_zone_route("그렐우드", quests, self.zones, prev_zone="클리어펠")
        self.assertEqual(advice.status, "on_target")
        self.assertFalse(advice.is_wrong_zone)
        self.assertEqual(advice.goal_type, "맵 입구")
        self.assertEqual(advice.goal_target, "으스스한 덩굴 입구")
        self.assertIn("🎯", advice.banner_title)

    def test_scenario4_boss_and_object_goal_type_extraction(self) -> None:
        boss_q = [{"title": "부패한 무리", "objective": "클리어펠에서 부패한 무리 베이라 처치"}]
        adv_boss = analyze_zone_route("클리어펠", boss_q, self.zones)
        self.assertEqual(adv_boss.status, "on_target")
        self.assertEqual(adv_boss.goal_type, "몬스터·보스")
        self.assertIn("베이라", adv_boss.goal_target)

        obj_q = [{"title": "우나의 류트", "objective": "오검 농지에서 우나의 류트 회수"}]
        adv_obj = analyze_zone_route("오검 농지", obj_q, self.zones)
        self.assertEqual(adv_obj.status, "on_target")
        self.assertEqual(adv_obj.goal_type, "오브젝트")
        self.assertIn("우나의 류트", adv_obj.goal_target)

    def test_scenario5_permanent_rewards_auto_included(self) -> None:
        for zname, expected_kw in (
            ("클리어펠", "냉기 저항"),
            ("프레이손", "정신력"),
            ("사냥터", "패시브"),
        ):
            adv = analyze_zone_route(zname, [], self.zones)
            self.assertIn(expected_kw, adv.permanent_reward)

    def test_scenario6_generic_quest_without_zone_never_warns_wrong_zone(self) -> None:
        quests = [{"title": "소집", "objective": "장비를 정비하고 스킬을 강화하세요"}]
        adv = analyze_zone_route("붉은 계곡", quests, self.zones, prev_zone="그렐우드")
        self.assertEqual(adv.status, "neutral")
        self.assertFalse(adv.is_wrong_zone)

        # 마을 구역도 절대 무관 구역 경고 없음
        town_adv = analyze_zone_route(
            "클리어펠 야영지",
            [{"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}],
            self.zones,
        )
        self.assertEqual(town_adv.status, "town")
        self.assertFalse(town_adv.is_wrong_zone)

    def test_overlay_ui_wrong_zone_warning_and_jev_goal_portal_forwarding(self) -> None:
        """overlay_ui 연동: 붉은 계곡 오진입 경고 배너 표시 + request_judge에 goal/portal/layout_hint 전달 검증."""
        import os
        from unittest.mock import patch
        import numpy as np

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from overlay_ui import Poe2OverlayWindow
        from win_utils import WindowRectInfo

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        with patch("overlay_ui.save_user_state"):
            win = Poe2OverlayWindow()
            try:
                # 0) 기본값(show_zone_tutorial=False): 무관 구역 경고 배너도 하단에 뜨지 않음 (대시보드 텍스트만 갱신)
                self.assertFalse(win.show_zone_tutorial)
                win._active_quests = [
                    {"title": "수수께끼의 그늘", "objective": "그렐우드에 있는 으스스한 덩굴 입구 찾기"}
                ]
                win._apply_zone_info("그렐우드", None)
                win._apply_zone_info("붉은 계곡", None)
                self.assertEqual(win._prev_zone_name, "그렐우드")
                self.assertFalse(win.tutorial_banner.isVisible())
                self.assertIn("그렐우드", win.lbl_next_zone_pill.text())

                # 1) show_zone_tutorial=True 명시 활성화 시 경고 배너 표시
                win.show_zone_tutorial = True
                win._apply_zone_info("그렐우드", None)
                win._apply_zone_info("붉은 계곡", None)
                self.assertTrue(win.tutorial_banner.isVisible())
                self.assertIn("⚠️", win.tutorial_banner.lbl_title.text())
                self.assertIn("붉은 계곡", win.tutorial_banner.lbl_title.text())
                self.assertIn("그렐우드", win.lbl_next_zone_pill.text())

                # 2) _poll_ai_direction()이 request_judge에 goal_type/goal_target/discovered_portals/layout_hint 전달
                win.guide_active = True
                win.ai_nav_enabled = True
                win._last_poe_rect = WindowRectInfo(
                    hwnd=12345,
                    title="Path of Exile 2",
                    class_name="POEWindowClass",
                    left=0,
                    top=0,
                    right=1280,
                    bottom=720,
                    width=1280,
                    height=720,
                    is_foreground=True,
                    is_minimized=False,
                )
                win.minimap_stitcher.portals = [(win.minimap_stitcher.pos_x - 60.0, win.minimap_stitcher.pos_y - 60.0)]
                dummy_bgr = np.full((405, 768, 3), 20, dtype=np.uint8)
                captured_kwargs = {}

                def _fake_judge(*args, **kwargs):
                    captured_kwargs.update(kwargs)
                    return True

                with (
                    patch("overlay_ui.get_client_rect_physical", return_value=(0, 0, 1280, 720)),
                    patch("overlay_ui.capture_rect_physical_bgr", return_value=dummy_bgr),
                    patch.object(win.ai_direction_engine, "request_judge", side_effect=_fake_judge),
                ):
                    win._poll_ai_direction(force=True)

                self.assertEqual(captured_kwargs.get("goal_type"), "맵 입구")
                self.assertIn("그렐우드 입구", captured_kwargs.get("goal_target", ""))
                self.assertIn("NW", captured_kwargs.get("discovered_portals", ""))
                self.assertTrue(len(captured_kwargs.get("layout_hint", "")) > 0)
            finally:
                win._quitting = True
                win.close()
                app.processEvents()

    def test_active_quest_overrides_static_default_goal_target_in_ogham_farmlands(self) -> None:
        """실제 현재 퀘스트가 있으면 정적 default_goal_target('우나의 류트')을 덮어쓰지 않고 실제 퀘스트를 최우선 분석해야 함."""
        # 1) 우나의 류트를 이미 회수해 '우나에게 류트 가져가기'로 바뀐 상태 -> 마을 복귀 (절대 '우나의 류트' 아님!)
        adv1 = analyze_zone_route(
            "오검 농지",
            ["우나에게 류트 가져가기"],
            self.zones,
        )
        self.assertEqual(adv1.goal_type, "마을 복귀")
        self.assertEqual(adv1.goal_target, "우나에게 류트 가져가기")
        self.assertNotEqual(adv1.goal_target, "우나의 류트")

        # 2) 마을 보고('우나에게 류트 가져가기') + 필드 진행('오검 마을로 이동하기') 동시 존재 -> 필드 진행(오검 마을 입구) 우선!
        adv2 = analyze_zone_route(
            "오검 농지",
            ["우나에게 류트 가져가기", "오검 마을로 이동하기"],
            self.zones,
        )
        self.assertEqual(adv2.next_exit_zone, "오검 마을")
        self.assertIn("오검 마을", adv2.goal_target)
        self.assertNotIn("우나의 류트", adv2.goal_target)

        # 2-b) 마을 구역('클리어펠 야영지')과 필드 구역('오검 마을')이 모두 target_zones에 있어도 필드에서 필드 진행 우선!
        adv2b = analyze_zone_route(
            "오검 농지",
            ["클리어펠 야영지의 우나에게 류트 가져가기", "오검 마을로 이동하기"],
            self.zones,
        )
        self.assertEqual(adv2b.next_exit_zone, "오검 마을")
        self.assertIn("오검 마을", adv2b.goal_target)

        # 3) 구역명 없는 보스 처치 퀘스트('처형자 처치') -> 정적 '우나의 류트' 대신 ('몬스터·보스', '처형자')
        adv3 = analyze_zone_route(
            "오검 농지",
            ["처형자 처치"],
            self.zones,
        )
        self.assertEqual(adv3.goal_type, "몬스터·보스")
        self.assertEqual(adv3.goal_target, "처형자")

        # 4) 활성 퀘스트가 완전히 비어 있을 때만 정적 default_goal_target('우나의 류트') 폴백 사용
        adv4 = analyze_zone_route(
            "오검 농지",
            [],
            self.zones,
        )
        self.assertEqual(adv4.goal_type, "오브젝트")
        self.assertEqual(adv4.goal_target, "우나의 류트")

    def test_current_map_boss_or_object_prioritized_over_next_map_transition(self) -> None:
        """현재 맵 내부 목표(보스·오브젝트)가 1순위, 다음 맵 이동이 2순위, 마을 보고가 3순위로 동작해야 함."""
        # 1) 다른 맵 이동('오검 마을로 이동하기') + 현재 맵 보스('처형자 처치') 공존 -> 1순위 보스('처형자') 선택!
        adv_boss = analyze_zone_route(
            "오검 농지",
            ["오검 마을로 이동하기", "처형자 처치", "우나에게 류트 가져가기"],
            self.zones,
        )
        self.assertEqual(adv_boss.status, "on_target")
        self.assertEqual(adv_boss.goal_type, "몬스터·보스")
        self.assertEqual(adv_boss.goal_target, "처형자")

        # 2) 보스 퀘스트 완료 후 사라지면 -> 자동으로 2순위 다음 맵 이동('오검 마을 입구') 선택!
        adv_next = analyze_zone_route(
            "오검 농지",
            ["오검 마을로 이동하기", "우나에게 류트 가져가기"],
            self.zones,
        )
        self.assertEqual(adv_next.next_exit_zone, "오검 마을")
        self.assertIn("오검 마을", adv_next.goal_target)

        # 3) 다른 구역명이 명시된 보스 퀘스트('사냥터에서 크로우벨 처치')는 현재 맵 내부 목표가 아닌 경유지 이동(2순위)
        adv_other_boss = analyze_zone_route(
            "오검 농지",
            ["사냥터에서 크로우벨 처치"],
            self.zones,
        )
        self.assertEqual(adv_other_boss.next_exit_zone, "사냥터")
        self.assertIn("사냥터", adv_other_boss.goal_target)

        # 4) 5개 퀘스트 동시 존재 시 '의식 제단을 찾아 정화하기'가 1순위 오브젝트('의식 제단')로 깔끔 추출
        adv_altar = analyze_zone_route(
            "프레이쏜",
            [
                {"title": "대장간 찾기", "objective": "오검 마을로 가기"},
                {"title": "타락의 흔적", "objective": "오검 농지(으)로 이동하기"},
                {"title": "소집", "objective": "클리어펠 야영지(으)로 이동하기"},
                {"title": "피로 벼려지다", "objective": "집정관의 능묘(으)로 이동하기"},
                {"title": "불길한 제단", "objective": "의식 제단을 찾아 정화하기"},
            ],
            self.zones,
        )
        self.assertEqual(adv_altar.status, "on_target")
        self.assertEqual(adv_altar.goal_type, "오브젝트")
        self.assertEqual(adv_altar.goal_target, "의식 제단")

    def test_rank_quests_for_current_zone_sorts_by_priority_and_overlay_selection_switches_target(self) -> None:
        """이 맵 목표(100) > 바로 연결 출구(75) > 경유 이동(50) > 마을 복귀(20) 순 정렬 및 클릭 선택 반영 검증."""
        from zone_router import rank_quests_for_current_zone

        quests = [
            {"title": "소집", "objective": "클리어펠 야영지(으)로 이동하기"},
            {"title": "피로 벼려지다", "objective": "집정관의 무덤(으)로 이동하기"},
            {"title": "오검 마을", "objective": "오검 마을로 이동하기"},
            {"title": "불길한 제단", "objective": "의식 제단을 찾아 정화하기"},
        ]
        # 오검 농지 기준: '의식 제단'=100(이 맵 목표), '오검 마을'=75(바로 연결 출구), '집정관의 능묘'=50(경유 이동), '클리어펠 야영지'=20(마을 복귀)
        ranked = rank_quests_for_current_zone("오검 농지", quests, self.zones)
        self.assertEqual(len(ranked), 4)
        self.assertEqual([r["score"] for r in ranked], [100, 75, 50, 20])
        self.assertIn("이 맵 목표", ranked[0]["badge"])
        self.assertIn("바로 연결 출구", ranked[1]["badge"])
        self.assertIn("경유 이동", ranked[2]["badge"])
        self.assertIn("마을 복귀", ranked[3]["badge"])

        # overlay_ui 대시보드 QListWidget 클릭 선택 시 AI 탐색 목표가 즉시 전환되는지 검증
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from overlay_ui import Poe2OverlayWindow

        app = QApplication.instance() or QApplication([])
        win = Poe2OverlayWindow()
        try:
            win.current_zone_name = "오검 농지"
            win._active_quests = list(quests)
            win._refresh_ai_quest_list()
            self.assertEqual(win.list_ai_quests.count(), 4)
            # 기본 자동 선택은 1순위('의식 제단')
            adv_default = win._compute_zone_route_advice()
            self.assertEqual(adv_default.goal_target, "의식 제단")

            # 사용자가 2순위('오검 마을') 클릭 -> 즉시 탐색 목표가 오검 마을로 전환!
            item_1 = win.list_ai_quests.item(1)
            win.list_ai_quests.setCurrentItem(item_1)
            win._on_ai_quest_selected(item_1)
            adv_clicked = win._compute_zone_route_advice()
            self.assertIn("오검 마을", adv_clicked.goal_target)
            self.assertIn("오검 마을", win.lbl_ai_nav_target.text())
        finally:
            win._quitting = True
            win.close()
            app.processEvents()

    def test_rank_quests_normalizes_multiline_and_list_ai_quests_compact(self) -> None:
        """퀘스트 문구의 줄바꿈·연속 공백을 1줄로 정규화하고 list_ai_quests가 컴팩트 1줄 설정인지 검증."""
        from zone_router import rank_quests_for_current_zone

        quests = [
            {
                "title": "불길한\n  제단",
                "objective": "의식 제단을\r\n찾아   정화하기",
            },
            "오검\n마을로   이동하기",
        ]
        ranked = rank_quests_for_current_zone("오검 농지", quests, self.zones)
        self.assertEqual(len(ranked), 2)
        for entry in ranked:
            for field in ("title", "objective", "display_text"):
                val = entry[field]
                self.assertNotIn("\n", val)
                self.assertNotIn("\r", val)
                self.assertNotIn("  ", val)
        self.assertEqual(ranked[0]["title"], "불길한 제단")
        self.assertEqual(ranked[0]["objective"], "의식 제단을 찾아 정화하기")

        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtCore
        from PySide6.QtWidgets import QApplication
        from overlay_ui import Poe2OverlayWindow

        app = QApplication.instance() or QApplication([])
        win = Poe2OverlayWindow()
        try:
            lw = win.list_ai_quests
            self.assertEqual(lw.maximumHeight(), 92)
            self.assertEqual(lw.spacing(), 1)
            self.assertFalse(lw.wordWrap())
            self.assertEqual(lw.textElideMode(), QtCore.Qt.TextElideMode.ElideRight)
            ss = lw.styleSheet()
            self.assertIn("padding: 2px 6px", ss)
            self.assertIn("min-height: 18px", ss)
        finally:
            win._quitting = True
            win.close()
            app.processEvents()

    def test_optional_no_reward_boss_excluded_while_main_and_reward_bosses_kept(self) -> None:
        """메인 퀘스트 필수 보스·영구 보상 보스·활성 퀘스트 명시 보스는 유지하고, 보상 없는 선택 보스는 찾는 대상에서 제외해 다음 출구로 전환."""
        from zone_router import MAIN_STORY_BOSS_KEYWORDS, is_optional_no_reward_boss

        self.assertTrue(len(MAIN_STORY_BOSS_KEYWORDS) >= 5)
        # 보상 없는 선택 보스 (진흙 토굴 포식자 등, 활성 퀘스트 미언급) -> 제외 대상(True)
        self.assertTrue(is_optional_no_reward_boss("포식자", "", ""))
        # 메인 스토리 필수 보스 -> 유지(False)
        self.assertFalse(is_optional_no_reward_boss("지오노르", "", ""))
        self.assertFalse(is_optional_no_reward_boss("도리아니", "", ""))
        # 영구 보상 보스 -> 유지(False)
        self.assertFalse(is_optional_no_reward_boss("부패한 무리 베이라", "냉기 저항 +10%", ""))
        # 활성 퀘스트에 명시된 보스 -> 유지(False)
        self.assertFalse(is_optional_no_reward_boss("포식자", "", "진흙 토굴에서 포식자 처치"))

        # 실제 진흙 토굴(영구 보상 없음, default_goal_type='boss', default_goal_target='포식자')에 퀘스트 없이 진입 시
        adv = analyze_zone_route("진흙 토굴", [], self.zones)
        self.assertNotEqual(adv.goal_type, "몬스터·보스")
        self.assertNotIn("포식자", adv.goal_target)
        self.assertIn(adv.goal_type, ("맵 입구", "탐색"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
