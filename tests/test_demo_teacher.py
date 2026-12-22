import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from play_runtime import demo_teacher as teacher
from play_runtime.demo_training import train


class TeacherTests(unittest.TestCase):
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
