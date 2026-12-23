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

    def test_deadeye_trio_verified_facts_and_boundary_levels(self) -> None:
        snipe_txt = "아이템 종류: 스킬 젬\n아이템 희귀도: 젬\n저격\n--------\n레벨: 3\n"
        snipe_lv5 = evaluate_gem_clipboard(snipe_txt, level=5)
        self.assertIsNotNone(snipe_lv5)
        self.assertEqual(snipe_lv5["verdict_kind"], "keep")
        self.assertIn("Lv.6", snipe_lv5["verdict_badge"])

        snipe_lv6 = evaluate_gem_clipboard(snipe_txt, level=6)
        self.assertIsNotNone(snipe_lv6)
        self.assertEqual(snipe_lv6["verdict_kind"], "equip")
        snipe_blob = " ".join([snipe_lv6["stage_label"], snipe_lv6["where_to_socket"], snipe_lv6["replace_target"]] + snipe_lv6["summary_lines"])
        self.assertIn("민첩 14", snipe_blob)
        self.assertIn("미가공 스킬 젬 3레벨", snipe_blob)
        self.assertIn("회오리를 피해", snipe_blob)
        self.assertNotIn("·", snipe_blob)

        ice_txt = "아이템 종류: 스킬 젬\n아이템 희귀도: 젬\n얼음 화살\n--------\n레벨: 5\n"
        ice_lv13 = evaluate_gem_clipboard(ice_txt, level=13)
        self.assertIsNotNone(ice_lv13)
        self.assertEqual(ice_lv13["verdict_kind"], "keep")
        self.assertIn("Lv.14", ice_lv13["verdict_badge"])

        ice_lv14 = evaluate_gem_clipboard(ice_txt, level=14)
        self.assertIsNotNone(ice_lv14)
        self.assertEqual(ice_lv14["verdict_kind"], "replace")
        ice_blob = " ".join([ice_lv14["stage_label"], ice_lv14["where_to_socket"], ice_lv14["replace_target"]] + ice_lv14["summary_lines"])
        self.assertIn("민첩 28", ice_blob)
        self.assertIn("미가공 스킬 젬 5레벨", ice_blob)
        self.assertIn("80%", ice_blob)
        self.assertNotIn("·", ice_blob)

        for clip_name in ("회오리 사격", "토네이도", "Tornado Shot"):
            ts_txt = f"아이템 종류: 스킬 젬\n아이템 희귀도: 젬\n{clip_name}\n--------\n레벨: 11\n"
            ts_lv40 = evaluate_gem_clipboard(ts_txt, level=40)
            self.assertIsNotNone(ts_lv40, f"{clip_name} 매칭 실패")
            self.assertEqual(ts_lv40["verdict_kind"], "keep")
            self.assertIn("Lv.41", ts_lv40["verdict_badge"])
            self.assertNotIn("Lv.52", ts_lv40["verdict_badge"])

            for lv in (41, 51, 52, 64, 65, 100):
                ts_res = evaluate_gem_clipboard(ts_txt, level=lv)
                self.assertIsNotNone(ts_res)
                self.assertEqual(ts_res["verdict_kind"], "equip", f"{clip_name} Lv.{lv} 장착 추천 실패")
                self.assertTrue(ts_res["gem_name"].startswith("회오리 사격"))
                self.assertEqual(
                    ts_res["recommended_supports"],
                    ["지속시간 연장 I", "힘줄 절단", "지속시간 연장 II", "효율 II"],
                )
                ts_blob = " ".join([ts_res["stage_label"], ts_res["where_to_socket"], ts_res["replace_target"]] + ts_res["summary_lines"])
                for kw in ("민첩 74", "미가공 스킬 젬 11레벨", "정지한 보스", "1개", "얼음 화살", "6m", "감소된 피해", "3발", "방사형", "7~8회", "15초", "회오리를 피해"):
                    self.assertIn(kw, ts_blob, f"{clip_name} Lv.{lv} 누락 키워드: {kw}")
                self.assertIn("아님", ts_blob)
                self.assertNotIn("Lv.52", ts_blob)
                self.assertNotIn("·", ts_blob)

    def test_uncut_skill_gem_recommends_trio_from_lv41_through_endgame(self) -> None:
        uncut_txt = (
            "아이템 종류: 미가공 스킬 젬\n"
            "아이템 희귀도: 화폐\n"
            "미가공 스킬 젬 (레벨 11)\n"
            "--------\n"
            "우클릭하여 스킬 젬을 조각합니다.\n"
        )
        res40 = evaluate_gem_clipboard(uncut_txt, level=40)
        self.assertIsNotNone(res40)
        top40 = [it["name_ko"] for it in res40["recommended_top3"]]
        self.assertNotIn("회오리 사격", top40)
        self.assertEqual(top40[:2], ["얼음 화살", "저격"])

        for lv in (41, 52, 64, 65, 80, 100):
            res = evaluate_gem_clipboard(uncut_txt, level=lv)
            self.assertIsNotNone(res)
            top = [it["name_ko"] for it in res["recommended_top3"]]
            self.assertEqual(top, ["얼음 화살", "저격", "회오리 사격"], f"Lv.{lv} TOP3 불일치: {top}")
            self.assertNotIn("·", res["stage_label"])

    def test_tornado_supports_and_efficiency_separation(self) -> None:
        pd1_txt = "아이템 종류: 보조 젬\n아이템 희귀도: 젬\n지속시간 연장 I\n--------\n레벨: 1\n"
        pd1_lv40 = evaluate_gem_clipboard(pd1_txt, level=40)
        self.assertIsNotNone(pd1_lv40)
        self.assertEqual(pd1_lv40["verdict_kind"], "keep")
        pd1_lv41 = evaluate_gem_clipboard(pd1_txt, level=41)
        self.assertIsNotNone(pd1_lv41)
        self.assertEqual(pd1_lv41["verdict_kind"], "equip")
        self.assertTrue(pd1_lv41["gem_name"].startswith("지속시간 연장 I"))
        self.assertIn("회오리 사격", pd1_lv41["where_to_socket"])
        self.assertIn("지속시간 연장 II", pd1_lv41["replace_target"])
        self.assertNotIn("·", " ".join([pd1_lv41["stage_label"], pd1_lv41["where_to_socket"], pd1_lv41["replace_target"]] + pd1_lv41["summary_lines"]))

        pd2_txt = "아이템 종류: 보조 젬\n아이템 희귀도: 젬\n지속시간 연장 II\n--------\n레벨: 1\n"
        pd2_lv40 = evaluate_gem_clipboard(pd2_txt, level=40)
        self.assertIsNotNone(pd2_lv40)
        self.assertEqual(pd2_lv40["verdict_kind"], "keep")
        for lv in (41, 65):
            pd2 = evaluate_gem_clipboard(pd2_txt, level=lv)
            self.assertIsNotNone(pd2)
            self.assertEqual(pd2["verdict_kind"], "replace")
            self.assertTrue(pd2["gem_name"].startswith("지속시간 연장 II"))
            self.assertIn("회오리 사격", pd2["where_to_socket"])
            self.assertIn("지속시간 연장 I", pd2["replace_target"])
            self.assertNotIn("·", " ".join([pd2["stage_label"], pd2["where_to_socket"], pd2["replace_target"]] + pd2["summary_lines"]))

        maim_txt = "아이템 종류: 보조 젬\n아이템 희귀도: 젬\n힘줄 절단\n--------\n레벨: 1\n"
        for lv in (14, 41, 65):
            maim = evaluate_gem_clipboard(maim_txt, level=lv)
            self.assertIsNotNone(maim)
            self.assertEqual(maim["verdict_kind"], "equip")
            self.assertTrue(maim["gem_name"].startswith("힘줄 절단"))
            self.assertIn("회오리 사격", maim["where_to_socket"])
            self.assertNotIn("·", " ".join([maim["stage_label"], maim["where_to_socket"], maim["replace_target"]] + maim["summary_lines"]))

        eff2_txt = "아이템 종류: 보조 젬\n아이템 희귀도: 젬\n효율 II\n--------\n레벨: 1\n"
        eff2_lv40 = evaluate_gem_clipboard(eff2_txt, level=40)
        self.assertIsNotNone(eff2_lv40)
        self.assertEqual(eff2_lv40["verdict_kind"], "keep")
        for lv in (41, 65):
            eff2 = evaluate_gem_clipboard(eff2_txt, level=lv)
            self.assertIsNotNone(eff2)
            self.assertEqual(eff2["verdict_kind"], "equip")
            self.assertTrue(eff2["gem_name"].startswith("효율 II"))
            self.assertIn("회오리 사격", eff2["where_to_socket"])
            self.assertNotIn("·", " ".join([eff2["stage_label"], eff2["where_to_socket"], eff2["replace_target"]] + eff2["summary_lines"]))

        eff1_txt = "아이템 종류: 보조 젬\n아이템 희귀도: 젬\n효율 I\n--------\n레벨: 1\n"
        eff1 = evaluate_gem_clipboard(eff1_txt, level=35)
        self.assertIsNotNone(eff1)
        self.assertTrue(eff1["gem_name"].startswith("효율 I"))
        self.assertEqual(eff1["verdict_kind"], "equip")

    def test_data_loader_level_build_tip_trio_boundaries_and_custom_preservation(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from data_loader import GuideDataStore

        store = GuideDataStore()
        for lv in (1, 5):
            tip = store.get_level_build_tip(lv)
            self.assertIn("Lv.6", tip)
            self.assertIn("저격", tip)
            self.assertIn("민첩 14", tip)
            self.assertNotIn("·", tip)

        for lv in (6, 13):
            tip = store.get_level_build_tip(lv)
            self.assertIn("저격", tip)
            self.assertIn("Lv.14", tip)
            self.assertIn("얼음 화살", tip)
            self.assertNotIn("·", tip)

        for lv in (14, 25):
            tip = store.get_level_build_tip(lv)
            self.assertIn("얼음 화살", tip)
            self.assertIn("80%", tip)
            self.assertIn("저격", tip)
            self.assertNotIn("회오리 사격", tip)
            self.assertNotIn("·", tip)

        for lv in (26, 40):
            tip = store.get_level_build_tip(lv)
            self.assertIn("얼음 화살", tip)
            self.assertIn("저격", tip)
            self.assertIn("Lv.41", tip)
            self.assertIn("회오리 사격", tip)
            self.assertIn("민첩 74", tip)
            self.assertIn("11레벨", tip)
            self.assertNotIn("·", tip)

        for lv in (41, 52, 55):
            tip = store.get_level_build_tip(lv)
            for kw in ("얼음 화살", "저격", "회오리 사격", "민첩 74", "11레벨", "6m", "7~8회", "15초", "회오리를 피해"):
                self.assertIn(kw, tip, f"Lv.{lv} tip 누락: {kw}")
            self.assertNotIn("·", tip)

        for lv in (56, 65, 100):
            tip = store.get_level_build_tip(lv)
            for kw in ("얼음 화살", "저격", "회오리 사격", "회오리를 피해"):
                self.assertIn(kw, tip, f"Lv.{lv} tip 누락: {kw}")
            self.assertNotIn("·", tip)

        with tempfile.TemporaryDirectory() as tmp:
            custom_guide = Path(tmp) / "custom_skill_gem_guide.json"
            custom_guide.write_text(
                json.dumps(
                    {
                        "build_id": "custom_test_build",
                        "build_name": "커스텀 테스트 빌드",
                        "stages": [
                            {
                                "id": "custom_stage",
                                "label": "커스텀 구간",
                                "min_level": 1,
                                "max_level": 100,
                                "recommended_uncut_skill": ["화염구"],
                                "recommended_uncut_spirit": [],
                                "recommended_uncut_support": [],
                            }
                        ],
                        "gems": [
                            {
                                "id": "custom_fireball",
                                "name_ko": "화염구",
                                "name_en": "Fireball",
                                "aliases": [],
                                "role": "active",
                                "min_level": 1,
                                "max_level": 100,
                                "stage_range": "Lv.1~100",
                                "socket_target": "커스텀 슬롯",
                                "replaces": "빈 슬롯",
                                "replace_action": "equip",
                                "recommended_supports": [],
                                "reason": "커스텀 빌드 보존 확인",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            custom_res = evaluate_gem_clipboard(
                "아이템 종류: 스킬 젬\n아이템 희귀도: 젬\n화염구\n--------\n레벨: 5\n",
                level=41,
                guide_path=custom_guide,
            )
            self.assertIsNotNone(custom_res)
            self.assertEqual(custom_res["verdict_kind"], "equip")
            self.assertEqual(custom_res["where_to_socket"], "커스텀 슬롯")


if __name__ == "__main__":
    unittest.main(verbosity=2)
