import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from play_runtime.live import Live, category


class LocalFrameCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.live = Live.__new__(Live)
        self.live.root = Path(tmp.name) / "runtime"
        self.live.last_frame = None
        self.path = self.live.root / "live_capture_cache" / "live_1797932221336271300_1881.jpg"
        self.path.parent.mkdir(parents=True)
        self.jpeg = bytes.fromhex("ffd8ffd9")

    def frame(self, path, ts=10, foreground=True):
        data = dict(mode="MOVE", ts=ts, gameFrame=dict(path=str(path)))
        with (
            patch("play_runtime.live.read", return_value=data),
            patch("play_runtime.live.time.time", return_value=10),
            patch("play_runtime.poe2_local_reflex_bot.foreground_game_hwnd", return_value=foreground),
        ):
            return self.live.frame()

    def test_frame_controls_and_recovery(self):
        self.path.write_bytes(b"incomplete")
        self.assertIsNone(self.frame(self.path))
        self.path.write_bytes(self.jpeg)
        self.assertIsNone(self.frame(self.path, ts=9))
        self.assertIsNone(self.frame(self.path, foreground=False))
        expected = base64.b64encode(self.jpeg).decode()
        self.assertEqual(self.frame(self.path), expected)
        self.assertIsNone(self.frame(self.path))
        legacy = self.live.root / "reflex_live_frames" / "frame_0.jpg"
        legacy.parent.mkdir()
        legacy.write_bytes(self.jpeg)
        self.assertEqual(self.frame(legacy, ts=9.9), expected)

    def test_invalid_paths(self):
        for path in (self.path.with_name("other.jpg"), self.path.parent / "nested" / self.path.name,
                     self.path.parent / ".." / self.path.parent.name / self.path.name):
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(self.jpeg)
            self.assertIsNone(self.frame(path))

    def test_external_link(self):
        outside = self.live.root.parent / "outside.jpg"
        outside.write_bytes(self.jpeg)
        try:
            self.path.symlink_to(outside)
        except OSError as exc:
            self.skipTest(str(exc))
        self.assertIsNone(self.frame(self.path))

    def test_currency_and_skips(self):
        self.assertEqual(category("흰색", "확 장의 오브"), "currency")
        self.assertIsNone(category("파랑", "확장의 오브"))
        self.assertIsNone(category("노랑", "플라스크 확장의 오브"))

    @patch("play_runtime.live.log_event")
    def test_private_throttled_diagnostics(self, log):
        rows = [dict(text="private 플라스크")]
        self.live._classify_loot("흰색", rows, 10)
        self.live._classify_loot("흰색", rows, 10.1)
        log.assert_called_once()
        self.assertEqual(log.call_args.kwargs["reason"], "flask")
        self.assertNotIn("private", str(log.call_args))
        self.assertEqual(self.live._classify_loot("흰색", [dict(text="확장의 오브")], 20), "currency")
        self.assertEqual(log.call_count, 2)
