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

    def test_lv10_ice_shot_keep_for_later(self) -> None:
        en_text = (
            "Item Class: Skill Gems\n"
            "Rarity: Gem\n"
            "Ice Shot\n"
            "--------\n"
            "Level: 5\n"
        )
        res = evaluate_gem_clipboard(en_text, level=10)
        self.assertIsNotNone(res)
        self.assertEqual(res["verdict_kind"], "keep")
        self.assertIn("나중에 사용", res["verdict_badge"])
        self.assertIn("번개 화살", res["replace_target"])

    def test_lv35_cold_infusion_support_gem_sockets_into_ice_shot(self) -> None:
        ko_text = (
            "아이템 종류: 보조 젬\n"
            "아이템 희귀도: 젬\n"
            "냉기 조율\n"
            "--------\n"
            "피해의 25%를 추가 냉기 피해로 획득\n"
        )
        res = evaluate_gem_clipboard(ko_text, level=35)
        self.assertIsNotNone(res)
        self.assertEqual(res["gem_category"], "보조 젬")
        self.assertIn(res["verdict_kind"], ("equip", "replace"))
        self.assertIn("얼음 화살", res["where_to_socket"])
        self.assertIn("번개 조율", res["replace_target"])

    def test_official_kakao_gem_names_and_legacy_alias_compatibility(self) -> None:
        # 1) 공식 카카오 POE2 한글명 출력 및 구명칭/영문 별칭 Ctrl+C 호환 검증
        cases = [
            ("보조 젬", "다중 사격 I", "다중 사격 I"),
            ("보조 젬", "분산 사격", "다중 사격 I"),
            ("보조 젬", "Scattershot", "다중 사격 I"),
            ("보조 젬", "빠른 공격 I", "빠른 공격 I"),
            ("보조 젬", "무술 속도", "빠른 공격 I"),
            ("보조 젬", "Martial Tempo", "빠른 공격 I"),
            ("보조 젬", "원소 병기 I", "원소 병기 I"),
            ("보조 젬", "원소 무장 I", "원소 병기 I"),
            ("보조 젬", "원시 무장", "원소 병기 I"),
            ("보조 젬", "살을 에는 서리", "살을 에는 서리 I"),
            ("보조 젬", "살을 에는 서리 I", "살을 에는 서리 I"),
            ("보조 젬", "효율 I", "효율 I"),
            ("보조 젬", "과증폭", "과증폭"),
            ("보조 젬", "초치명타", "초치명타"),
            ("스킬 젬", "피뢰침", "피뢰침"),
            ("스킬 젬", "번개 빗발", "피뢰침"),
            ("스킬 젬", "연발 사격", "연발 사격"),
            ("정신력 젬", "천둥의 전령", "천둥의 전령"),
            ("정신력 젬", "바람 무희", "바람의 무희"),
            ("정신력 젬", "바람의 무희", "바람의 무희"),
            ("정신력 젬", "혼의 춤", "혼의 춤"),
            ("정신력 젬", "전투 격분", "전투 격분"),
        ]
        for cat, clip_name, expected_ko in cases:
            txt = f"아이템 종류: {cat}\n아이템 희귀도: 젬\n{clip_name}\n--------\n레벨: 5\n"
            res = evaluate_gem_clipboard(txt, level=35)
            self.assertIsNotNone(res, f"매칭 실패: {clip_name}")
            self.assertTrue(
                res["gem_name"].startswith(expected_ko),
                f"{clip_name} -> {res['gem_name']} does not start with {expected_ko}",
            )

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
        self.assertIn("천둥의 전령", res["replace_target"])
        self.assertIn("정신력", res["where_to_socket"])

    def test_parse_quality_sockets_and_corrupted_korean_and_english(self) -> None:
        from gem_guide import parse_gem_clipboard

        ko_gem = (
            "아이템 종류: 스킬 젬\n"
            "아이템 희귀도: 젬\n"
            "번개 화살\n"
            "--------\n"
            "레벨: 19\n"
            "퀄리티: +20% (augmented)\n"
            "홈: G G G G\n"
            "--------\n"
            "타락\n"
        )
        parsed_ko = parse_gem_clipboard(ko_gem)
        self.assertIsNotNone(parsed_ko)
        self.assertEqual(parsed_ko["gem_name"], "번개 화살")
        self.assertEqual(parsed_ko["gem_level"], 19)
        self.assertEqual(parsed_ko["quality"], 20)
        self.assertEqual(parsed_ko["gem_sockets"], 4)
        self.assertTrue(parsed_ko["corrupted"])

        en_gem = (
            "Item Class: Skill Gems\n"
            "Rarity: Gem\n"
            "Ice Shot\n"
            "--------\n"
            "Level: 20\n"
            "Quality: +18%\n"
            "Sockets: G-G-G-G-G\n"
            "--------\n"
            "Corrupted\n"
        )
        parsed_en = parse_gem_clipboard(en_gem)
        self.assertIsNotNone(parsed_en)
        self.assertEqual(parsed_en["gem_name"], "Ice Shot")
        self.assertEqual(parsed_en["gem_level"], 20)
        self.assertEqual(parsed_en["quality"], 18)
        self.assertEqual(parsed_en["gem_sockets"], 5)
        self.assertTrue(parsed_en["corrupted"])

        # evaluate_gem_clipboard 결과에도 quality / gem_sockets / corrupted가 포함되어야 함
        eval_res = evaluate_gem_clipboard(ko_gem, level=80)
        self.assertIsNotNone(eval_res)
        self.assertEqual(eval_res["quality"], 20)
        self.assertEqual(eval_res["gem_sockets"], 4)
        self.assertTrue(eval_res["corrupted"])

    def test_snipe_boss_main_skill_and_freezing_salvo_skipped(self) -> None:
        snipe_txt = "아이템 종류: 스킬 젬\n아이템 희귀도: 젬\n저격\n--------\n레벨: 3\n"
        for lv in (6, 15, 41):
            res = evaluate_gem_clipboard(snipe_txt, level=lv)
            self.assertIsNotNone(res)
            self.assertEqual(res["verdict_kind"], "equip")
            self.assertEqual(
                res["recommended_supports"],
                ["기회의 창 I", "모래시계", "원거리 사격 I", "요지부동 II", "완벽"],
            )
            joined = " ".join(res["summary_lines"])
            self.assertIn("얼음 화살로 동결 후 저격 집중 유지, 완벽한 타이밍에 직접 명중해 동결 소모로 폭발 강화.", joined)
            self.assertNotIn("확정 치명타", joined)
            self.assertNotIn("얼어붙는 포화", joined)

        salvo_txt = "아이템 종류: 스킬 젬\n아이템 희귀도: 젬\n얼어붙는 포화\n--------\n레벨: 3\n"
        res_salvo = evaluate_gem_clipboard(salvo_txt, level=41)
        self.assertIsNotNone(res_salvo)
        self.assertEqual(res_salvo["verdict_kind"], "skip")

        uncut_lv41 = (
            "아이템 종류: 미가공 스킬 젬\n"
            "아이템 희귀도: 화폐\n"
            "미가공 스킬 젬 (레벨 11)\n"
            "--------\n"
            "우클릭하여 스킬 젬을 조각합니다.\n"
        )
        res_uncut = evaluate_gem_clipboard(uncut_lv41, level=41)
        self.assertIsNotNone(res_uncut)
        top_names = [it["name_ko"] for it in res_uncut["recommended_top3"]]
        self.assertEqual(top_names[:2], ["얼음 화살", "저격"])
        self.assertNotIn("얼어붙는 포화", top_names)

        for sup_name in ("기회의 창 I", "모래시계", "원거리 사격 I", "요지부동 II", "완벽"):
            sup_txt = f"아이템 종류: 보조 젬\n아이템 희귀도: 젬\n{sup_name}\n--------\n레벨: 1\n"
            res_sup = evaluate_gem_clipboard(sup_txt, level=41)
            self.assertIsNotNone(res_sup, f"{sup_name} 매칭 실패")
            self.assertEqual(res_sup["verdict_kind"], "equip", f"{sup_name} Lv.41 장착 추천 실패")


if __name__ == "__main__":
    unittest.main(verbosity=2)
