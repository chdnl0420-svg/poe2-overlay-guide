"""v1.1.349 체크리스트 4-2(빌드·패시브·장비 자율 개선) & 4-3(고수익 아틀라스 티어·컨텐츠 선택) 회귀 테스트."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from play_runtime.poe2_build_calculator import evaluate_item_text_upgrade
from play_runtime.vision_atlas_rl import (
    AtlasRLRuntime,
    AtlasStateFeatures,
    select_atlas_tier_and_content,
)
from play_runtime.vision_build_rl import (
    BuildRLRuntime,
    BuildStateFeatures,
    evaluate_live_build_strategy,
)
from play_runtime.vision_hideout_rl import VisionHideoutPolicyRL


class TestVisionTier4BuildAtlasV349(unittest.TestCase):
    def test_frequent_deaths_trigger_ehp_focus_and_tier_down(self) -> None:
        # 1) 사망 다발 -> build_rl은 EHP 우선 & 화살통 고정
        g = evaluate_live_build_strategy(
            deaths_count=3,
            recent_death_rate=0.8,
            flask_uses=4,
            hp_ratio=0.45,
            clear_speed_norm=0.4,
        )
        self.assertEqual(g["recommended_focus"], "ehp")
        self.assertEqual(g["upgrade_action"], "upgrade_armor_ehp_keep_quiver")
        self.assertTrue(g["quiver_locked"])

        # 2) 높은 티어(T8)에서 사망 다발 -> atlas_rl은 티어 하향(T7) & 안전 매핑
        plan = select_atlas_tier_and_content(
            current_tier=8,
            deaths_count=2,
            recent_death_rate=0.66,
            clear_speed_norm=0.4,
            pickups=0,
            currency_per_hour=5.0,
        )
        self.assertEqual(plan["tier_action"], "down")
        self.assertEqual(plan["target_tier"], 7)
        self.assertEqual(plan["selected_content"], "safe_standard_mapping")

    def test_stable_high_profit_triggers_dps_focus_tier_up_and_high_yield_content(self) -> None:
        # 1) 사망 0 + 생존 여유 -> 얼음화살 DPS 우선 & 화살통 고정
        g = evaluate_live_build_strategy(
            deaths_count=0,
            recent_death_rate=0.0,
            flask_uses=0,
            attacks=6,
            dodges=1,
            hp_ratio=0.92,
            clear_speed_norm=0.52,
            dps_weight=0.60,
            ehp_weight=0.40,
        )
        self.assertEqual(g["recommended_focus"], "dps")
        self.assertEqual(g["next_passive_goal"], "ice_shot_cold_bow_dps_nodes")
        self.assertEqual(g["bow_rule"], "ice_shot_dps_only")
        self.assertTrue(g["quiver_locked"])

        # 2) 사망 0 + 안정적 파밍·고수익 -> 상위 티어 상승 + 고수익 컨텐츠(breach_delirium)
        plan = select_atlas_tier_and_content(
            current_tier=10,
            deaths_count=0,
            recent_death_rate=0.0,
            clear_speed_norm=0.75,
            pickups=3,
            currency_per_hour=55.0,
        )
        self.assertEqual(plan["tier_action"], "up")
        self.assertEqual(plan["target_tier"], 11)
        self.assertEqual(plan["selected_content"], "breach_delirium")

    def test_bow_ice_shot_dps_only_and_quiver_mana_on_kill_rule(self) -> None:
        # 활은 물리 DPS·공속·스킬레벨·추가화살 상승 시 생존력이 줄어도 upgrade 판정
        base_stats = {
            "life": 1400,
            "energy_shield": 0,
            "evasion": 1200,
            "fire_res": 75,
            "cold_res": 75,
            "lightning_res": 75,
            "chaos_res": 10,
            "phys_min": 60,
            "phys_max": 120,
            "aps": 1.3,
            "crit_chance": 5.0,
            "crit_multi": 150.0,
            "skill_preset": "ice_shot",
        }
        old_bow = "아이템 종류: 활\n물리 피해 50-100\n최대 생명력 +80"
        new_bow = "아이템 종류: 활\n물리 피해 90-170\n공격 속도 14% 증가\n투사체 스킬 레벨 +2"
        res = evaluate_item_text_upgrade(base_stats, old_bow, new_bow, slot="bow")
        self.assertEqual(res["recommend"], "upgrade")
        self.assertEqual(res["slot_policy"], "bow_phys_dps_only")

        # 화살통 교체 금지 원칙이 build_rl 런타임에도 고정 유지
        g = evaluate_live_build_strategy(deaths_count=0, hp_ratio=0.95)
        self.assertTrue(g["quiver_locked"])
        self.assertEqual(g["mana_on_kill_slot"], "quiver_only")

    def test_runtime_rl_updates_and_session_diag_exposure_and_hideout_handoff(self) -> None:
        from play_runtime.vision_session import _SessionDiag

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_rl = BuildRLRuntime(root, model_hash="ed23b488db07d5c1", seed=3)
            atlas_rl = AtlasRLRuntime(root, model_hash="ed23b488db07d5c1", seed=3)
            hideout_rl = VisionHideoutPolicyRL(root, model_hash="ed23b488db07d5c1")

            # build_rl: 결정 + 학습 + 실시간 전략 갱신
            b_state = BuildStateFeatures(
                is_hideout=True,
                recent_death_rate=0.0,
                clear_speed_norm=0.5,
                tier_norm=5 / 16.0,
                unspent_passive_norm=0.2,
                weapon_set_gap=0.2,
                respec_budget_norm=0.5,
            )
            build_rl.decide(b_state, esc_pressed=False, foreground_ok=True)
            build_rl.observe_outcome(clear_speed_delta=0.15, survival_delta=0.10, currency_rate_delta=0.20)
            b_guide = build_rl.update_live_guidance(deaths_count=0, hp_ratio=0.92, clear_speed_norm=0.5)
            b_snap = build_rl.snapshot()
            self.assertEqual(b_snap["recommended_focus"], "dps")
            self.assertEqual(b_snap["learns"], 0)
            self.assertFalse(b_snap["policy_changed"])
            self.assertTrue(b_snap["quiver_locked"])

            # atlas_rl: 결정 + 학습 + 고수익 티어/컨텐츠 갱신 -> hideout_rl 전달
            a_state = AtlasStateFeatures(
                tier_norm=5 / 16.0,
                recent_death_rate=0.0,
                has_waystone=True,
                inventory_free_ratio=0.8,
                clear_speed_norm=0.75,
                currency_rate_norm=0.6,
                is_hideout=False,
            )
            decision = atlas_rl.decide(a_state, esc_pressed=False, foreground_ok=True)
            atlas_rl.observe_outcome(map_entered_or_cleared=True, executed_action=decision.action,
                                     reward_evidence=dict(event_id="m1", verified=True, kind="map_cleared"))
            a_plan = atlas_rl.update_live_strategy(
                current_tier=5,
                deaths_count=0,
                clear_speed_norm=0.75,
                pickups=2,
                currency_per_hour=30.0,
            )
            a_snap = atlas_rl.snapshot()
            self.assertEqual(a_snap["tier_action"], "up")
            self.assertEqual(a_snap["target_tier"], 6)
            self.assertEqual(a_snap["selected_content"], "ritual_expedition")
            self.assertEqual(a_snap["learns"], 1)
            self.assertTrue(a_snap["policy_changed"])

            hideout_rl.set_next_map_plan(
                target_tier=int(a_plan["target_tier"]),
                selected_content=str(a_plan["selected_content"]),
            )
            h_snap = hideout_rl.snapshot()
            self.assertEqual(h_snap["target_tier"], 6)
            self.assertEqual(h_snap["selected_content"], "ritual_expedition")

            # _SessionDiag 노출 확인
            diag = _SessionDiag(root, preview=False, practice=True)
            try:
                diag.record_build_rl(b_snap)
                diag.record_build_metrics(b_guide)
                diag.record_atlas_rl(a_snap)
                diag.record_vision_hideout_rl(h_snap)
                payload = diag._build_status_payload_locked()
                self.assertEqual(payload["build_rl"]["recommended_focus"], "dps")
                self.assertEqual(payload["build_metrics"]["bow_rule"], "ice_shot_dps_only")
                self.assertEqual(payload["atlas_rl"]["target_tier"], 6)
                self.assertEqual(payload["atlas_rl"]["selected_content"], "ritual_expedition")
                self.assertEqual(payload["vision_hideout_rl"]["target_tier"], 6)
            finally:
                diag.close()


if __name__ == "__main__":
    unittest.main()
