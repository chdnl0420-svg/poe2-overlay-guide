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


if __name__ == "__main__":
    unittest.main(verbosity=2)
