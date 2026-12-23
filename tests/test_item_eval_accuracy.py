from __future__ import annotations

import json
from pathlib import Path
import unittest

from clipboard_eval import ItemClipboardEvaluator
from data_loader import GuideDataStore

REPO_DIR = Path(__file__).resolve().parent.parent
RULES_PATH = REPO_DIR / "data" / "item_eval_rules.json"
PRESET_RULES_PATH = REPO_DIR / "data" / "presets" / "default_deadeye_iceshot" / "item_eval_rules.json"


class TestDeadeyeItemEvaluationAccuracy(unittest.TestCase):
    def setUp(self) -> None:
        self.store = GuideDataStore(data_dir=REPO_DIR / "data")
        self.evaluator = ItemClipboardEvaluator(self.store.item_eval_rules)

    def test_rules_and_default_preset_are_in_sync_and_aligned_with_deadeye_skills(self) -> None:
        main_rules = json.loads(RULES_PATH.read_text(encoding="utf-8-sig"))
        preset_rules = json.loads(PRESET_RULES_PATH.read_text(encoding="utf-8-sig"))
        self.assertEqual(main_rules, preset_rules)
        self.assertEqual(main_rules.get("ruleset_profile"), "deadeye_iceshot")

        bow_tip = main_rules["slots"]["bow"]["stage_tip"]
        quiver_tip = main_rules["slots"]["quiver"]["stage_tip"]
        self.assertIn("얼음 화살", bow_tip)
        self.assertIn("저격", bow_tip)
        self.assertIn("80%", bow_tip)
        self.assertNotIn("3배", bow_tip.replace("3배 보장 아님", ""))
        self.assertIn("회오리 사격", f"{bow_tip} {quiver_tip}")

    def test_physical_bow_dps_and_flat_physical_outscore_low_dps_extra_arrow_bow(self) -> None:
        high_phys_bow = """아이템 종류: 활
아이템 희귀도: 희귀
폭풍시위 전문가 활
전문가 장궁
--------
물리 피해: 155-285 (augmented)
치명타 명중 확률: 5.00%
초당 공격 횟수: 1.48 (augmented)
--------
요구 사항:
레벨: 52
민첩: 118
--------
아이템 레벨: 60
--------
물리 피해 135% 증가
물리 피해 22~42 추가
공격 속도 18% 증가
"""
        low_dps_extra_arrow_bow = """아이템 종류: 활
아이템 희귀도: 희귀
쌍줄 잡활
이중시위 활
--------
물리 피해: 34-62
치명타 명중 확률: 5.00%
초당 공격 횟수: 1.20
--------
요구 사항:
레벨: 28
민첩: 64
--------
아이템 레벨: 45
--------
화살 1개 추가 발사 (implicit)
--------
물리 피해 18% 증가
"""
        ev_phys = self.evaluator.evaluate(
            high_phys_bow, current_level=56, stage_id="stage3_act4_6_freeze_complete"
        )
        ev_arrow = self.evaluator.evaluate(
            low_dps_extra_arrow_bow, current_level=56, stage_id="stage3_act4_6_freeze_complete"
        )

        self.assertIn(ev_phys.grade, ("S", "A"))
        self.assertGreaterEqual(ev_phys.score - ev_arrow.score, 35)
        self.assertIn(ev_arrow.grade, ("B", "C"))
        self.assertLess(ev_arrow.score, 40)
        self.assertTrue(any("물리" in m.label for m in ev_phys.matched_mods))

    def test_flat_physical_on_ring_and_quiver_valued_strongly_for_cold_conversion(self) -> None:
        phys_quiver = """아이템 종류: 화살통
아이템 희귀도: 희귀
송곳니 화살통
가벼운 화살통
--------
아이템 레벨: 55
--------
활 스킬로 주는 피해 32% 증가
공격에 물리 피해 15~29 추가
공격 속도 12% 증가
투사체 속도 24% 증가
"""
        phys_ring = """아이템 종류: 반지
아이템 희귀도: 희귀
서리 매듭 반지
루비 반지
--------
아이템 레벨: 55
--------
공격에 물리 피해 14~26 추가
생명력 최대치 +82
냉기 저항 +34%
"""
        ev_quiver = self.evaluator.evaluate(
            phys_quiver, current_level=58, stage_id="stage3_act4_6_freeze_complete"
        )
        ev_ring = self.evaluator.evaluate(
            phys_ring, current_level=58, stage_id="stage3_act4_6_freeze_complete"
        )

        self.assertIn(ev_quiver.grade, ("S", "A"))
        self.assertGreaterEqual(len(ev_quiver.matched_mods), 4)
        self.assertIn(ev_ring.grade, ("S", "A"))
        self.assertTrue(any("물리" in m.label for m in ev_ring.matched_mods))

    def test_early_and_mid_noncrit_phases_discount_crit_relative_to_flat_and_speed(self) -> None:
        crit_only_bow = """아이템 종류: 활
아이템 희귀도: 희귀
날카로운 활
짧은 활
--------
물리 피해: 35-60
치명타 명중 확률: 7.20% (augmented)
초당 공격 횟수: 1.20
--------
아이템 레벨: 38
--------
치명타 확률 30% 증가
치명타 피해 보너스 +30%
"""
        flat_speed_bow = """아이템 종류: 활
아이템 희귀도: 희귀
서리바람 활
짧은 활
--------
물리 피해: 75-135 (augmented)
치명타 명중 확률: 5.00%
초당 공격 횟수: 1.42 (augmented)
--------
아이템 레벨: 38
--------
물리 피해 105% 증가
냉기 피해 24~48 추가
공격 속도 15% 증가
"""
        ev_crit_mid = self.evaluator.evaluate(
            crit_only_bow, current_level=36, stage_id="stage2_act3_iceshot_swap"
        )
        ev_flat_mid = self.evaluator.evaluate(
            flat_speed_bow, current_level=36, stage_id="stage2_act3_iceshot_swap"
        )
        ev_crit_end = self.evaluator.evaluate(
            crit_only_bow, current_level=85, stage_id="stage5_endgame_crit_hybrid_swap"
        )

        self.assertGreater(ev_flat_mid.score, ev_crit_mid.score + 35)
        self.assertLess(ev_crit_mid.score, 30)
        self.assertGreater(ev_crit_end.score, ev_crit_mid.score + 15)

    def test_level_14_to_30_without_stage_id_enters_iceshot_phase_not_lightning(self) -> None:
        cold_bow = """아이템 종류: 활
아이템 희귀도: 희귀
서리 활
감시자 활
--------
아이템 레벨: 22
--------
냉기 피해 18~34 추가
물리 피해 75% 증가
공격 속도 12% 증가
"""
        ev_lv22 = self.evaluator.evaluate(cold_bow, current_level=22)
        self.assertIn("얼음 화살", ev_lv22.context_summary)
        self.assertNotIn("번개 육성", ev_lv22.context_summary)

    def test_boots_movement_speed_not_double_counted_and_scales_by_value(self) -> None:
        boots_30_only = """아이템 종류: 장화
아이템 희귀도: 마법
신속의 장화
가죽 장화
--------
아이템 레벨: 55
--------
이동 속도 30% 증가
"""
        boots_10_only = """아이템 종류: 장화
아이템 희귀도: 마법
느린 장화
가죽 장화
--------
아이템 레벨: 55
--------
이동 속도 10% 증가
"""
        boots_30_complete = """아이템 종류: 장화
아이템 희귀도: 희귀
질풍의 장화
가죽 장화
--------
아이템 레벨: 65
--------
이동 속도 30% 증가
생명력 최대치 +88
화염 저항 +36%
냉기 저항 +34%
"""
        ev_30 = self.evaluator.evaluate(boots_30_only, current_level=55)
        ev_10 = self.evaluator.evaluate(boots_10_only, current_level=55)
        ev_full = self.evaluator.evaluate(boots_30_complete, current_level=65)

        self.assertEqual(len(ev_30.matched_mods), 1)
        self.assertGreater(ev_30.score, ev_10.score + 12)
        self.assertLess(ev_30.score, 50)
        self.assertEqual(ev_full.grade, "S")

    def test_chest_life_and_evasion_prioritized_and_body_slot_key_endgame_works(self) -> None:
        life_ev_chest = """아이템 종류: 갑옷
아이템 희귀도: 희귀
바람의 흉갑
사냥꾼 외투
--------
회피: 980 (augmented)
--------
요구 사항:
레벨: 58
민첩: 112
--------
아이템 레벨: 65
--------
회피 95% 증가
생명력 최대치 +112
화염 저항 +35%
번개 저항 +30%
"""
        armour_only_chest = """아이템 종류: 갑옷
아이템 희귀도: 희귀
무거운 판금 갑옷
판금 갑옷
--------
방어도: 850 (augmented)
--------
요구 사항:
레벨: 58
힘: 145
--------
아이템 레벨: 65
--------
방어도 95% 증가
생명력 최대치 +18
"""
        ev_good = self.evaluator.evaluate(
            life_ev_chest, current_level=62, stage_id="stage3_act4_6_freeze_complete"
        )
        ev_good_end = self.evaluator.evaluate(
            life_ev_chest, current_level=85, stage_id="stage5_endgame_crit_hybrid_swap"
        )
        ev_armour = self.evaluator.evaluate(
            armour_only_chest, current_level=62, stage_id="stage3_act4_6_freeze_complete"
        )

        self.assertEqual(ev_good.slot_key, "body")
        self.assertEqual(ev_good.grade, "S")
        self.assertGreaterEqual(ev_good_end.score, ev_good.score)
        self.assertEqual(ev_armour.grade, "C")
        self.assertLess(ev_armour.score, 20)
        self.assertEqual(ev_armour.req_attributes.get("str"), 145)

    def test_multiple_elemental_resistances_counted_and_shortfalls_beat_overcap(self) -> None:
        tri_res_ring = """아이템 종류: 반지
아이템 희귀도: 희귀
균형의 반지
금 반지
--------
아이템 레벨: 65
--------
화염 저항 +35%
냉기 저항 +35%
번개 저항 +35%
"""
        single_low_res_ring = """아이템 종류: 반지
아이템 희귀도: 마법
작은 불꽃 반지
금 반지
--------
아이템 레벨: 65
--------
화염 저항 +8%
"""
        fire_res_ring = """아이템 종류: 반지
아이템 희귀도: 마법
화염 반지
금 반지
--------
아이템 레벨: 65
--------
화염 저항 +40%
"""
        ev_tri = self.evaluator.evaluate(tri_res_ring, current_level=65)
        ev_low = self.evaluator.evaluate(single_low_res_ring, current_level=65)

        self.assertGreater(ev_tri.score, ev_low.score + 18)
        self.assertLess(ev_tri.score, 75)

        ev_shortfall = self.evaluator.evaluate(
            fire_res_ring,
            current_level=65,
            character_resists={"fire": 30, "cold": 75, "lightning": 75},
        )
        ev_overcap = self.evaluator.evaluate(
            fire_res_ring,
            current_level=65,
            character_resists={"fire": 95, "cold": 40, "lightning": 40},
        )
        self.assertGreater(ev_shortfall.score, ev_overcap.score + 8)

    def test_unusable_affixes_and_requirements_and_flavor_never_produce_false_scores(self) -> None:
        unusable_bow = """아이템 종류: 활
아이템 희귀도: 희귀
쓸모없는 활
조잡한 활
--------
요구 사항:
레벨: 45
힘: 88
지능: 72
--------
아이템 레벨: 55
--------
주문에 냉기 피해 25~50 추가
주문 치명타 확률 45% 증가
주문 치명타 피해 보너스 +35%
소환수의 공격 속도 18% 증가
소환수의 모든 원소 저항 +30%
근접 공격 속도 15% 증가
"""
        unusable_ring = """아이템 종류: 반지
아이템 희귀도: 고유
이상한 반지
금 반지
--------
요구 사항:
레벨: 40
힘: 50
지능: 50
--------
아이템 레벨: 50
--------
화염 저항 -20%
이동 속도 10% 감소
적중 시 힘줄 절단 유발
소환수의 생명력 최대치 25% 증가
에너지 보호막 재충전 속도 20% 증가
--------
강한 힘과 정신력으로 냉기를 견딘 자의 유품이다.
"""
        base_charm_belt = """아이템 종류: 허리띠
아이템 희귀도: 일반
가죽 허리띠
--------
호신부 슬롯: 1
--------
아이템 레벨: 20
"""
        ev_bad_bow = self.evaluator.evaluate(unusable_bow, current_level=60)
        ev_bad_ring = self.evaluator.evaluate(unusable_ring, current_level=60)
        ev_belt = self.evaluator.evaluate(base_charm_belt, current_level=20)

        self.assertEqual(ev_bad_bow.score, 0)
        self.assertEqual(ev_bad_bow.grade, "C")
        self.assertEqual(ev_bad_bow.matched_mods, [])

        self.assertEqual(ev_bad_ring.score, 0)
        self.assertEqual(ev_bad_ring.grade, "C")
        self.assertEqual(ev_bad_ring.matched_mods, [])

        self.assertEqual(ev_belt.score, 0)
        self.assertEqual(ev_belt.grade, "C")

    def test_low_tier_rolls_avoid_false_perfect_scores_compared_to_high_tier_rolls(self) -> None:
        tiny_roll_bow = """아이템 종류: 활
아이템 희귀도: 희귀
저티어 활
짧은 활
--------
아이템 레벨: 60
--------
물리 피해 12% 증가
물리 피해 1~3 추가
냉기 피해 2~4 추가
공격 속도 5% 증가
"""
        high_roll_bow = """아이템 종류: 활
아이템 희귀도: 희귀
고티어 활
쌍줄 활
--------
아이템 레벨: 60
--------
물리 피해 145% 증가
물리 피해 24~46 추가
냉기 피해 38~74 추가
공격 속도 20% 증가
"""
        ev_tiny = self.evaluator.evaluate(tiny_roll_bow, current_level=60)
        ev_high = self.evaluator.evaluate(high_roll_bow, current_level=60)

        self.assertLess(ev_tiny.score, 40)
        self.assertNotIn(ev_tiny.grade, ("S", "A"))
        self.assertEqual(ev_high.grade, "S")
        self.assertGreater(ev_high.score, ev_tiny.score + 45)

    def test_widowhail_quiver_amplification_scales_by_roll_value(self) -> None:
        widowhail_high = """아이템 종류: 활
아이템 희귀도: 고유
과부우박
조잡한 활
--------
물리 피해: 6-9
치명타 명중 확률: 5.00%
초당 공격 횟수: 1.20
--------
아이템 레벨: 32
--------
장착된 화살통에서 얻는 보너스 245% 증가
"""
        widowhail_low = """아이템 종류: 활
아이템 희귀도: 고유
과부우박
조잡한 활
--------
물리 피해: 6-9
치명타 명중 확률: 5.00%
초당 공격 횟수: 1.20
--------
아이템 레벨: 32
--------
장착된 화살통에서 얻는 보너스 155% 증가
"""
        ev_hi = self.evaluator.evaluate(widowhail_high, current_level=35)
        ev_lo = self.evaluator.evaluate(widowhail_low, current_level=35)

        self.assertIn(ev_hi.grade, ("S", "A"))
        self.assertGreater(ev_hi.score, ev_lo.score + 10)

    def test_preserves_stat_and_spirit_requirements_without_inventing_live_stats(self) -> None:
        amulet_req_support = """아이템 종류: 목걸이
아이템 희귀도: 희귀
균형 목걸이
호박 목걸이
--------
요구 사항:
레벨: 48
--------
아이템 레벨: 55
--------
정신력 +38
모든 투사체 스킬 레벨 +2
모든 능력치 +18
생명력 최대치 +76
"""
        ev = self.evaluator.evaluate(amulet_req_support, current_level=55)
        self.assertEqual(ev.grade, "S")
        self.assertTrue(any("정신력" in m.label for m in ev.matched_mods))
        self.assertTrue(any("능력치" in m.label for m in ev.matched_mods))
        self.assertNotIn("현재 화염 저항", ev.context_summary)
        self.assertNotIn("현재 민첩", ev.context_summary)

    def test_custom_setup_rules_remain_intact_without_deadeye_contamination(self) -> None:
        custom_sorc_rules = {
            "build_name": "Spark Archmage Stormweaver (소서리스 Stormweaver)",
            "slots": {
                "weapon": {
                    "label_ko": "마법봉 / 지팡이 (주무기)",
                    "class_keywords": ["마법봉", "Wand"],
                    "good_mods": [
                        {
                            "pattern": r"모든\s*(?:번개|주문)\s*스킬\s*레벨|Level\s+of\s+all\s+(?:Lightning|Spell)\s+Skills",
                            "label": "주문/번개 스킬 레벨 +",
                            "weight": 35,
                        },
                        {
                            "pattern": r"주문\s*피해.*증가|increased\s+Spell\s+Damage",
                            "label": "주문 피해 % 증가",
                            "weight": 28,
                        },
                        {
                            "pattern": r"시전\s*속도|Cast\s+Speed",
                            "label": "시전 속도 증가",
                            "weight": 25,
                        },
                    ],
                    "stage_tip": "주문 빌드는 스킬 레벨 + > 주문 피해 % > 시전 속도 순입니다.",
                }
            },
        }
        wand_text = """아이템 종류: 마법봉
아이템 희귀도: 희귀
번개 마법봉
조율 마법봉
--------
아이템 레벨: 50
--------
모든 번개 스킬 레벨 +2
주문 피해 85% 증가
시전 속도 18% 증가
"""
        custom_ev = ItemClipboardEvaluator(custom_sorc_rules)
        res = custom_ev.evaluate(wand_text, current_level=22)
        self.assertTrue(res.is_poe_item)
        self.assertEqual(res.slot_key, "weapon")
        self.assertEqual(res.grade, "S")
        self.assertEqual(len(res.matched_mods), 3)
        self.assertNotIn("아이스샷", res.context_summary)
        self.assertNotIn("얼음 화살", res.context_summary)
        self.assertIn("Spark Archmage Stormweaver", res.context_summary)

    def test_small_implicit_does_not_shadow_strong_explicit_roll(self) -> None:
        belt_with_implicit_and_explicit_life = """아이템 종류: 허리띠
아이템 희귀도: 희귀
튼튼한 가죽 허리띠
가죽 허리띠
--------
호신부 슬롯: 1
--------
아이템 레벨: 60
--------
생명력 최대치 +18 (implicit)
--------
생명력 최대치 +105
화염 저항 +36%
냉기 저항 +34%
"""
        ev = self.evaluator.evaluate(belt_with_implicit_and_explicit_life, current_level=62)
        life_mods = [m for m in ev.matched_mods if "생명력" in m.label]
        self.assertEqual(len(life_mods), 1)
        self.assertIn("+105", life_mods[0].line)
        self.assertGreaterEqual(life_mods[0].weight, 24)

    def test_unidentified_item_and_offclass_stat_requirement_and_english_hybrid_res(self) -> None:
        unid_bow = """아이템 종류: 활
아이템 희귀도: 희귀
미확인 활
전문가 장궁
--------
아이템 레벨: 60
--------
미확인
"""
        ev_unid = self.evaluator.evaluate(unid_bow, current_level=60)
        self.assertEqual(ev_unid.score, 0)
        self.assertEqual(ev_unid.grade, "C")
        self.assertIn("미확인", ev_unid.verdict)

        heavy_str_chest = """아이템 종류: 갑옷
아이템 희귀도: 희귀
철갑 흉갑
판금 갑옷
--------
방어도: 700
--------
요구 사항:
레벨: 55
힘: 132
--------
아이템 레벨: 60
--------
생명력 최대치 +95
화염 저항 +35%
"""
        ev_str = self.evaluator.evaluate(heavy_str_chest, current_level=60)
        self.assertEqual(ev_str.req_attributes.get("str"), 132)
        self.assertIn("힘 132", ev_str.context_summary)

        en_ring = """Item Class: Rings
Rarity: Rare
Storm Loop
Ruby Ring
--------
Item Level: 64
--------
Adds 14 to 28 Physical Damage to Attacks
Adds 18 to 35 Cold Damage to Spells
+84 to maximum Life
+16% to Fire and Cold Resistances
"""
        ev_en = self.evaluator.evaluate(en_ring, current_level=64)
        self.assertTrue(any("물리" in m.label for m in ev_en.matched_mods))
        self.assertFalse(any("Spells" in m.line for m in ev_en.matched_mods))
        self.assertTrue(any("저항" in m.label for m in ev_en.matched_mods))

    def test_real_path_equipped_compare_and_verdict_prefers_phys_dps_over_extra_arrow_only(self) -> None:
        from equipped_compare import compare_with_equipped, decide_item_action, item_eval_to_equipped_record

        extra_arrow_weak = """아이템 종류: 활
아이템 희귀도: 희귀
쌍줄 연습활
이중시위 활
--------
물리 피해: 38-66
치명타 명중 확률: 5.00%
초당 공격 횟수: 1.20
--------
아이템 레벨: 48
--------
화살 2개 추가 발사
물리 피해 20% 증가
"""
        strong_phys = """아이템 종류: 활
아이템 희귀도: 희귀
서리파쇄 장궁
전문가 장궁
--------
물리 피해: 160-290 (augmented)
치명타 명중 확률: 5.00%
초당 공격 횟수: 1.45 (augmented)
--------
아이템 레벨: 60
--------
물리 피해 130% 증가
물리 피해 20~38 추가
공격 속도 16% 증가
"""
        ev_arrow = self.evaluator.evaluate(extra_arrow_weak, current_level=56, stage_id="stage3_act4_6_freeze_complete")
        ev_phys = self.evaluator.evaluate(strong_phys, current_level=56, stage_id="stage3_act4_6_freeze_complete")

        comp = compare_with_equipped(ev_phys, item_eval_to_equipped_record(ev_arrow))
        verdict = decide_item_action(ev_phys, comp)
        self.assertEqual(comp.status, "upgrade")
        self.assertEqual(verdict.action_key, "equip")


if __name__ == "__main__":
    unittest.main(verbosity=2)
