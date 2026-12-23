import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from play_runtime import demo_teacher as teacher
from play_runtime.demo_training import train


class TeacherTests(unittest.TestCase):
    def test_no_market_price_or_pickup_bonus(self):
        self.assertFalse(hasattr(teacher, "_bonus"))
        self.assertFalse(hasattr(teacher, "_pickup"))
        self.assertEqual(teacher.FIELDS["event"]["enum"], ["unknown", "death", "objective"])
        for legacy_event in ("drop", "pickup", "probable_pickup"):
            row = dict(enemy="unknown", event=legacy_event, hp_before=None,
                       hp_current=None, hp_after=None, kind="currency",
                       ground="Divine Orb", clicked="Divine Orb", received="Divine Orb")
            self.assertEqual(teacher.score(row), 0)

    def test_separate_safety_and_combat_scoring_never_reduces_lethal_penalty(self):
        base = dict(enemy="unknown", event="unknown", hp_before=None,
                    hp_current=None, hp_after=None)
        self.assertEqual(teacher.score(base), 0)
        self.assertEqual(teacher.safety_score(dict(base, hp_before=100, hp_current=50, hp_after=100)), -25)
        self.assertEqual(teacher.score(dict(base, hp_before=100, hp_current=50, hp_after=100)), -25)
        self.assertEqual(teacher.score(dict(base, hp_before=100, hp_current=60, hp_after=80)), -30)
        self.assertEqual(teacher.score(dict(base, hp_before=50, hp_current=None, hp_after=100)), 0)
        self.assertEqual(teacher.score(dict(base, hp_before=100, hp_current=None, hp_after=50)), -50)

        self.assertEqual(teacher.combat_state_score(dict(base, event="objective")), 50)
        self.assertEqual(teacher.combat_state_score(dict(base, enemy="same_bar_lower")), 10)
        self.assertEqual(teacher.score(dict(base, hp_before=100, hp_current=50, hp_after=100,
                                            enemy="same_bar_lower")), -15)

        lethal_event_with_obj = dict(base, event="death", enemy="same_bar_lower",
                                     hp_before=100, hp_current=50, hp_after=100)
        self.assertEqual(teacher.safety_score(lethal_event_with_obj), -10000)
        self.assertEqual(teacher.combat_state_score(lethal_event_with_obj), 0)
        self.assertEqual(teacher.score(lethal_event_with_obj), -10000)

        hp_zero_after = dict(base, event="objective", enemy="same_bar_lower",
                             hp_before=100, hp_current=40, hp_after=0)
        self.assertEqual(teacher.safety_score(hp_zero_after), -10000)
        self.assertEqual(teacher.combat_state_score(hp_zero_after), 0)
        self.assertEqual(teacher.score(hp_zero_after), -10000)

        hp_zero_current = dict(base, event="objective", hp_before=100, hp_current=0, hp_after=100)
        self.assertEqual(teacher.score(hp_zero_current), -10000)

        ambiguous_respawn = dict(base, event="objective", hp_before=0, hp_current=None, hp_after=100)
        self.assertEqual(teacher.combat_state_score(ambiguous_respawn), 0)
        self.assertEqual(teacher.score(ambiguous_respawn), 0)

        with self.assertRaises(ValueError):
            teacher.score(dict(base, hits=9))
        with self.assertRaises(ValueError):
            teacher.score(dict(base, hp_before=True))

    @patch.object(teacher, "_crop", side_effect=lambda root, s: str(s[0]).encode())
    @patch.object(teacher, "api_key", return_value="mock")
    @patch.object(teacher, "_request")
    def test_overlapping_action_frames_prevent_duplicate_objective_combat_damage_heal_and_death(self, request, key, crop):
        def response(row):
            return dict(status="completed", usage=dict(input_tokens=20, output_tokens=40),
                        output=[dict(type="message", status="completed", role="assistant",
                                     content=[dict(type="output_text", text=json.dumps(row))])])

        def collect(rows, times=(0, .25, .5, .75, 1.125), actions=("", "mouse_right", "mouse_left", "mouse_left", "")):
            request.side_effect = [response(r) for r in rows]
            timeline = [(t, None, None, action, None) for t, action in zip(times, actions)]
            with TemporaryDirectory() as folder:
                return [w for _, _, w in teacher.weights(
                    Path(folder), [timeline], {}, lambda: None, str)]

        obj = dict(enemy="unknown", event="objective", hp_before=None, hp_current=None, hp_after=None)
        self.assertEqual(collect([obj, obj, obj]), [1.5, 1.0, 1.0])

        hit = dict(enemy="same_bar_lower", event="unknown", hp_before=None, hp_current=None, hp_after=None)
        self.assertEqual(collect([hit, hit, hit]), [1.1, 1.0, 1.0])

        dmg_heal = dict(enemy="unknown", event="unknown", hp_before=100, hp_current=50, hp_after=100)
        self.assertEqual(collect([dmg_heal, dmg_heal, dmg_heal]), [0.75, 1.0, 1.0])

        death = dict(enemy="unknown", event="death", hp_before=100, hp_current=0, hp_after=0)
        self.assertEqual(collect([hit, death, death]), [1.1, 0.25, 1.0])

        non_overlap_times = (0.0, 0.4, 0.8, 2.0, 2.4, 2.8)
        non_overlap_actions = ("", "mouse_right", "", "", "mouse_right", "")
        self.assertEqual(collect([obj, obj], times=non_overlap_times, actions=non_overlap_actions), [1.5, 1.5])

    @patch.object(teacher, "_request")
    @patch.object(teacher, "api_key", return_value="")
    def test_no_data_or_key(self, key, request):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            train(root, None, str, api_teacher=True)
            key.assert_not_called()
            self.assertEqual(list(teacher.weights(root, [], {}, lambda: None, str)), [])
            request.assert_not_called()

    @patch.object(teacher, "_crop", side_effect=lambda root, s: str(s[0]).encode())
    @patch.object(teacher, "api_key", return_value="mock")
    @patch.object(teacher, "_request")
    def test_session_window_and_cache(self, request, key, crop):
        request.return_value = dict(status="completed", usage=dict(input_tokens=50,
            output_tokens=30), output=[dict(type="message", status="completed",
            role="assistant", content=[dict(type="output_text", text=json.dumps(
                dict(enemy="same_bar_lower", event="unknown", hp_before=None,
                     hp_current=None, hp_after=None)))])])
        rows = [(t, None, None, "skill_secret", None) for t in (0, .25, .75)]
        with TemporaryDirectory() as folder:
            def collect(sessions):
                return list(teacher.weights(Path(folder), sessions, {}, lambda: None, str))
            self.assertEqual(collect([rows[:2], rows[2:]]), [])
            for _ in range(2):
                self.assertEqual(collect([rows]), [("skill_secret", None, 1.1)])
            request.assert_called_once_with("mock", "skill", [b"0", b"0.25", b"0.75"])
            for action in ("move_up", "mouse_left"):
                collect([[(t, None, None, action, None) for t in (0, .25, .75)]])
            self.assertEqual([call.args[1] for call in request.call_args_list],
                             ["skill", "move", "left click"])

    @patch.object(teacher, "_request", side_effect=TimeoutError)
    def test_failed_attempt(self, request):
        run = teacher.Run("mock")
        self.assertEqual(run.judge("attack", [b"x"] * 3), 1)
        self.assertEqual(run.report["reserved_usd"], .01)
        request.assert_called_once()

    @patch.object(teacher, "_request")
    def test_limit(self, request):
        request.return_value = dict(status="completed", usage=dict(input_tokens=100,
            output_tokens=50), output=[dict(type="message", status="completed",
            role="assistant", content=[dict(type="output_text", text=json.dumps(
                dict(enemy="same_bar_lower", event="unknown", hp_before=None,
                     hp_current=None, hp_after=None)))])])
        run = teacher.Run("mock")
        for _ in range(101):
            run.judge("attack", [b"x"] * 3)
        self.assertEqual(request.call_count, 100)
        self.assertAlmostEqual(run.report["usage_usd"], .012)
        self.assertEqual(run.report["reserved_usd"], 1)
