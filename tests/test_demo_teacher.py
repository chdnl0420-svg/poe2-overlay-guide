import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from play_runtime import demo_teacher as teacher
from play_runtime.demo_training import train


class TeacherTests(unittest.TestCase):
    def test_probable_requires_visible_click_and_matching_name(self):
        row = dict(event="probable_pickup", kind="currency", ground="Divine Orb",
                   clicked="Divine Orb", received=None)
        def marker(cursor, label="mouse_left"):
            return teacher._marker((0, None, None, label, None, cursor))

        for cursor in (None, [True, .5], [.5, float("nan")], [.5, .12],
                       [.2, .5], [.9, .5], [.5, .9], [.5]):
            self.assertIsNone(marker(cursor))
        self.assertIsNone(marker([.5, .5], "move_up"))
        point = marker([.5, .5])
        self.assertEqual(point, (384, 232))
        self.assertIsNone(teacher._pickup(row, "mouse_left"))
        self.assertIsNone(teacher._pickup(row, "mouse_left+move_up", point))
        self.assertIsNone(teacher._pickup(dict(row, clicked="Chaos Orb"), "mouse_left", point))

    @patch("trade_price.TradePriceClient")
    @patch.object(teacher, "_crop", side_effect=lambda root, s: str(s[0]).encode())
    @patch.object(teacher, "api_key", return_value="mock")
    @patch.object(teacher, "_request")
    def test_pickup_weights(self, request, key, crop, client):
        market = client.return_value
        market.get_current_league_info.return_value = ("League", 50)
        name = "Divine Orb"
        pickup = dict(enemy="unknown", event="pickup", hp_before=None,
                      hp_current=None, hp_after=None, kind="currency",
                      ground=name, clicked=name, received=name)
        combat = dict(enemy="same_bar_lower", event="unknown", hp_before=None,
                      hp_current=None, hp_after=None)

        def response(row):
            return dict(status="completed", usage=dict(input_tokens=20, output_tokens=40),
                        output=[dict(type="message", status="completed", role="assistant",
                                     content=[dict(type="output_text", text=json.dumps(row))])])

        def collect(row, label="mouse_left"):
            request.side_effect = [response(combat), response(row), response(row)]
            timeline = [(t, None, None, action, None) for t, action in zip(
                (0, .25, .5, .75, 1.125), ("", "mouse_right", label, label, ""))]
            with TemporaryDirectory() as folder:
                def run():
                    return [w for _, _, w in teacher.weights(
                        Path(folder), [timeline], {}, lambda: None, str)]
                values = run()
                self.assertEqual(run(), values)
                return values

        for price, expected in [(1, 2.5), (15, 4)]:
            market._get_currency_table.return_value = [dict(Text=name, CurrentPrice=price)]
            values = collect(pickup)
            self.assertEqual(values[1:], [expected, 1])
            self.assertAlmostEqual(values[0], 1.1 + (expected - 1) / 4)
        self.assertEqual(collect(pickup, "move_up"), [1.1, 1, 1])
        for field in ("ground", "clicked", "received"):
            self.assertEqual(collect(dict(pickup, **{field: None})), [1.1, 1, 1])
        self.assertEqual(collect(dict(pickup, event="drop")), [1.1, 1, 1])
        self.assertEqual(collect(dict(pickup, event="death")), [1.1, .25, .25])
        market._get_currency_table.return_value = [dict(Text=name+"s", CurrentPrice=15)]
        self.assertEqual(collect(pickup), [1.1, 1, 1])
        market._search_unique.return_value = dict(Name="Headhunter", CurrentPrice=3)
        unique = dict(pickup, kind="unique", ground="헤드헌터", clicked="헤드헌터",
                      received="헤드헌터")
        self.assertEqual(collect(unique)[1:], [3, 1])
        market._search_unique.return_value["Name"] += " Replica"
        self.assertEqual(collect(unique), [1.1, 1, 1])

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

    def test_outcome(self):
        row = dict(enemy="unknown", event="unknown", hp_before=None,
                   hp_current=None, hp_after=None)
        self.assertEqual(teacher.score(row), 0)
        self.assertEqual(teacher.score(dict(row, hp_before=100, hp_current=60,
                                            hp_after=80)), -30)
        with self.assertRaises(ValueError):
            teacher.score(dict(row, hits=9))
        with self.assertRaises(ValueError):
            teacher.score(dict(row, hp_before=True))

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
