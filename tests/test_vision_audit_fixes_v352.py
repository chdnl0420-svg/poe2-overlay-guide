"""v1.1.352 독립 교차 감사 5가지 결함(채팅 스팸, 누적 중복, 0% 학습, 구형 route_rl, 휴식 중 lost_state) 회귀 테스트."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from play_runtime.vision_build_rl import BuildRLRuntime, BuildStateFeatures
from play_runtime.vision_currency_counter import parse_currency_exalt_from_log_line
from play_runtime.vision_meta_rl import MetaRLRuntime, MetaStateFeatures, allowed_axes_for_state
from play_runtime.vision_trade_rl import TradeRLRuntime, TradeStateFeatures


class TestVisionAuditFixesV352(unittest.TestCase):
    def test_chat_and_rmt_spam_lines_are_never_counted_as_currency(self) -> None:
        spam_lines = [
            "2026/12/26 11:00:01 12345 [INFO Client 100] $장사꾼: 신성한 오브 10개 거래 완료 디바인 [ 90 원 ]",
            "2026/12/26 11:00:02 12345 [INFO Client 100] #전체채팅: 엑잘티드 오브 x50 획득 카톡 문의",
            "2026/12/26 11:00:03 12345 [INFO Client 100] &길드원: 카오스 오브 5개 받았어요",
            "2026/12/26 11:00:04 12345 [INFO Client 100] %파티원: 엑잘티드 오브 획득!",
            "2026/12/26 11:00:05 12345 [INFO Client 100] @귓속말: 신성한 오브 거래 완료",
            "2026/12/26 11:00:06 12345 [INFO Client 100] <길드>유저: 엑잘티드 오브 수령",
            "2026/12/26 11:00:07 12345 [INFO Client 100] From Trader: Divine Orb received",
            "2026/12/26 11:00:08 12345 [INFO Client 100] 신성한 오브 거래 완료 90원 http://spam.kr",
        ]
        for line in spam_lines:
            self.assertEqual(parse_currency_exalt_from_log_line(line), 0.0, f"Spam leaked: {line}")

        # 진짜 시스템 획득 로그는 정상 집계
        self.assertEqual(
            parse_currency_exalt_from_log_line("2026/12/26 11:00:10 [INFO Client 100] 신성한 오브 x1 획득"),
            100.0,
        )
        self.assertEqual(
            parse_currency_exalt_from_log_line("2026/12/26 11:00:11 [INFO Client 100] 엑잘티드 오브 x2 수령"),
            2.0,
        )

    def test_build_and_trade_rl_do_not_update_actor_weights_with_field_planning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            build_rl = BuildRLRuntime(root, model_hash="ed23b488db07d5c1", seed=11)
            b_initial_policy_id = build_rl.agent.policy_id
            b_state = BuildStateFeatures(
                is_hideout=False,
                recent_death_rate=0.33,
                clear_speed_norm=0.65,
                tier_norm=0.25,
                unspent_passive_norm=0.0,
                weapon_set_gap=0.0,
                respec_budget_norm=0.0,
            )
            dec = build_rl.decide(b_state, esc_pressed=False, foreground_ok=True, allow_planning_in_field=True)
            self.assertTrue(dec.active)
            self.assertGreater(len(dec.allowed_actions), 1)
            self.assertLess(dec.prob, 0.999)
            b_entry = build_rl.observe_outcome(clear_speed_delta=0.20, survival_delta=0.15)
            self.assertTrue(b_entry is None or float(b_entry.get("reward", 0.0)) <= 0.0)
            b_snap = build_rl.snapshot()
            self.assertTrue(b_snap["last_reward"] is None or float(b_snap["last_reward"]) <= 0.0)
            max_abs_w = max(abs(w) for row in build_rl.agent.actor_weight for w in row)
            self.assertEqual(max_abs_w, 0.0)
            self.assertEqual(build_rl.agent.policy_id, b_initial_policy_id)
            self.assertEqual(b_snap["learns"], 0)
            self.assertFalse(b_snap["policy_changed"])

            trade_rl = TradeRLRuntime(root, model_hash="ed23b488db07d5c1", seed=11)
            t_initial_policy_id = trade_rl.agent.policy_id
            t_state = TradeStateFeatures(
                is_hideout=False,
                currency_count_norm=0.3,
                currency_per_hour_norm=0.2,
                stash_sellable_norm=0.0,
                upgrade_gap_norm=0.2,
                craft_ev_margin=0.0,
                market_active=False,
            )
            t_dec = trade_rl.decide(t_state, esc_pressed=False, foreground_ok=True, allow_planning_in_field=True)
            self.assertTrue(t_dec.active)
            self.assertGreater(len(t_dec.allowed_actions), 1)
            self.assertLess(t_dec.prob, 0.999)
            t_entry = trade_rl.observe_outcome(cph_delta_norm=0.25, profitable_craft_or_upgrade=True)
            self.assertTrue(t_entry is None or float(t_entry.get("reward", 0.0)) <= 0.0)
            t_snap = trade_rl.snapshot()
            self.assertTrue(t_snap["last_reward"] is None or float(t_snap["last_reward"]) <= 0.0)
            max_abs_tw = max(abs(w) for row in trade_rl.agent.actor_weight for w in row)
            self.assertEqual(max_abs_tw, 0.0)
            self.assertEqual(trade_rl.agent.policy_id, t_initial_policy_id)
            self.assertEqual(t_snap["learns"], 0)
            self.assertFalse(t_snap["policy_changed"])

    def test_meta_rl_excludes_legacy_route_rl_in_pure_vision_mode(self) -> None:
        field_state = MetaStateFeatures(
            is_hideout=False,
            is_field=True,
            enemy_count_norm=0.0,
            hp_ratio=0.95,
            recent_death_rate=0.0,
            has_waystone=True,
            inventory_free_ratio=0.8,
            currency_rate_norm=0.1,
            last_axis_reward=0.0,
        )
        allowed = allowed_axes_for_state(field_state, exclude_legacy_route=True)
        self.assertNotIn("route_rl", allowed)
        self.assertIn("combat_rl", allowed)

        with tempfile.TemporaryDirectory() as td:
            meta_rl = MetaRLRuntime(Path(td), model_hash="ed23b488db07d5c1", seed=7)
            for _ in range(30):
                d = meta_rl.decide(field_state, esc_pressed=False, foreground_ok=True, exclude_legacy_route=True)
                self.assertNotEqual(d.selected_axis, "route_rl")

    def test_rest_loop_checks_rest_before_guard_and_clears_lost_and_atlas_uses_delta_pickups(self) -> None:
        vs_path = Path(__file__).resolve().parent.parent / "play_runtime" / "vision_session.py"
        src = vs_path.read_text(encoding="utf-8")
        rest_idx = src.rindex("if rest_scheduler is not None:")
        guard_after_rest = src.index("guard()", rest_idx)
        self.assertGreater(guard_after_rest, rest_idx)
        self.assertIn("lost.clear()", src[rest_idx:guard_after_rest])
        self.assertIn("_arl_delta_pickups = max(0, _arl_pickups - atlas_rl_prev_pickups)", src)
        fabricated_evidence_patterns = (
            "currency_delta_exalted=float(_arl_delta_pickups) * 0.5",
            "restocked_count=2",
            'stashed_count=1 if _h_action == "stash_loot" else 0',
            "profitable_craft_or_upgrade=True",
            "profitable_craft_or_upgrade=(_curr_delta_exalt > 0.0 or _tb_delta_pickups > 0)",
            "clear_speed_delta=0.10, survival_delta=0.10",
            "min(0.5, _tb_delta_pickups * 0.15)",
        )
        for pattern in fabricated_evidence_patterns:
            self.assertFalse(
                pattern in src,
                f"Fabricated evidence pattern still present in vision_session.py: {pattern}",
            )


if __name__ == "__main__":
    unittest.main()
