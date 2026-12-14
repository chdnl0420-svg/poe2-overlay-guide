"""POE2 스킬젬·정신력젬·보조젬·미가공 젬 가이드 단위 테스트."""
from __future__ import annotations

import unittest

from gem_guide import evaluate_gem_clipboard, is_gem_clipboard


class TestGemGuide(unittest.TestCase):
    def test_non_gem_clipboard_returns_false_and_none(self) -> None:
        bow_text = (
            "아이템 종류: 활\n"
            "아이템 희귀도: 희귀\n"
            "서리송곳니\n"
            "이중 시위 활\n"
            "--------\n"
            "물리 피해: 45-88\n"
        )
        self.assertFalse(is_gem_clipboard(bow_text))
        self.assertIsNone(evaluate_gem_clipboard(bow_text, level=35))
        self.assertFalse(is_gem_clipboard("일반 메모 텍스트"))

    def test_lv10_lightning_arrow_equip_korean_and_english(self) -> None:
        ko_text = (
            "아이템 종류: 스킬 젬\n"
            "아이템 희귀도: 젬\n"
            "번개 화살\n"
            "--------\n"
            "레벨: 3\n"
        )
        en_text = (
            "Item Class: Skill Gems\n"
            "Rarity: Gem\n"
            "Lightning Arrow\n"
            "--------\n"
            "Level: 3\n"
        )
        for txt in (ko_text, en_text):
            self.assertTrue(is_gem_clipboard(txt))
            res = evaluate_gem_clipboard(txt, level=10)
            self.assertIsNotNone(res)
            self.assertEqual(res["verdict_kind"], "equip")
            self.assertIn("바로 장착 추천", res["verdict_badge"])
            self.assertEqual(res["gem_level"], 3)
            self.assertIn("메인 공격", res["where_to_socket"])

    def test_lv35_ice_shot_replace_lightning_arrow(self) -> None:
        ko_text = (
            "아이템 종류: 스킬 젬\n"
            "아이템 희귀도: 젬\n"
            "얼음 화살\n"
            "--------\n"
            "레벨: 9\n"
        )
        res = evaluate_gem_clipboard(ko_text, level=35)
        self.assertIsNotNone(res)
        self.assertEqual(res["verdict_kind"], "replace")
        self.assertIn("교체 추천", res["verdict_badge"])
        self.assertIn("번개 화살", res["replace_target"])
        self.assertIn("메인 공격", res["where_to_socket"])
        self.assertGreaterEqual(len(res["recommended_supports"]), 3)

    def test_lv20_ice_shot_keep_for_later(self) -> None:
        en_text = (
            "Item Class: Skill Gems\n"
            "Rarity: Gem\n"
            "Ice Shot\n"
            "--------\n"
            "Level: 9\n"
        )
        res = evaluate_gem_clipboard(en_text, level=20)
        self.assertIsNotNone(res)
        self.assertEqual(res["verdict_kind"], "keep")
        self.assertIn("나중에 사용", res["verdict_badge"])
        self.assertIn("번개 화살", res["replace_target"])

    def test_lv35_cold_infusion_support_gem_sockets_into_ice_shot(self) -> None:
        ko_text = (
            "아이템 종류: 보조 젬\n"
            "아이템 희귀도: 젬\n"
            "냉기 주입\n"
            "--------\n"
            "냉기 피해 25% 증폭\n"
        )
        res = evaluate_gem_clipboard(ko_text, level=35)
        self.assertIsNotNone(res)
        self.assertEqual(res["gem_category"], "보조 젬")
        self.assertIn(res["verdict_kind"], ("equip", "replace"))
        self.assertIn("얼음 화살", res["where_to_socket"])
        self.assertIn("번개 주입", res["replace_target"])

    def test_lv35_uncut_skill_gem_top3_recommendations(self) -> None:
        ko_uncut = (
            "아이템 종류: 미가공 스킬 젬\n"
            "아이템 희귀도: 화폐\n"
            "미가공 스킬 젬 (레벨 9)\n"
            "--------\n"
            "우클릭하여 스킬 젬을 조각합니다.\n"
        )
        en_uncut = (
            "Item Class: Uncut Skill Gems\n"
            "Rarity: Currency\n"
            "Uncut Skill Gem (Level 9)\n"
            "--------\n"
            "Right click to engrave a Skill Gem.\n"
        )
        for txt in (ko_uncut, en_uncut):
            self.assertTrue(is_gem_clipboard(txt))
            res = evaluate_gem_clipboard(txt, level=35)
            self.assertIsNotNone(res)
            self.assertTrue(res["is_uncut"])
            self.assertEqual(res["gem_level"], 9)
            self.assertEqual(res["gem_category"], "미가공 젬")
            self.assertEqual(len(res["recommended_top3"]), 3)
            self.assertEqual(res["recommended_top3"][0]["name_ko"], "얼음 화살")

    def test_unrelated_gem_returns_skip(self) -> None:
        ko_text = (
            "아이템 종류: 스킬 젬\n"
            "아이템 희귀도: 젬\n"
            "좀비 소환\n"
            "--------\n"
            "레벨: 5\n"
        )
        res = evaluate_gem_clipboard(ko_text, level=35)
        self.assertIsNotNone(res)
        self.assertEqual(res["verdict_kind"], "skip")
        self.assertIn("불필요", res["verdict_badge"])

    def test_spirit_gem_herald_of_ice_at_lv35(self) -> None:
        ko_text = (
            "아이템 종류: 정신력 젬\n"
            "아이템 희귀도: 젬\n"
            "얼음의 전령\n"
            "--------\n"
            "레벨: 8\n"
        )
        res = evaluate_gem_clipboard(ko_text, level=35)
        self.assertIsNotNone(res)
        self.assertEqual(res["gem_category"], "정신력 젬")
        self.assertEqual(res["verdict_kind"], "replace")
        self.assertIn("번개의 전령", res["replace_target"])
        self.assertIn("정신력", res["where_to_socket"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
