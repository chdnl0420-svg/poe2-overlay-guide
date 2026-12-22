import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from play_runtime.frame_cache import debug_game_frame


class PreviewCompatTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.output = self.base / "reflex_live_frames"
        self.source = self.base / "live_capture_cache" / "live_123_4.jpg"
        self.source.parent.mkdir()
        self.source.write_bytes(b"original")
        self.frame = {"path": str(self.source), "frameId": 4, "width": 960}

    def test_copy_and_rotation(self):
        original = self.frame.copy()
        for i in range(17):
            data = bytes([i])
            self.source.write_bytes(data)
            result = debug_game_frame(self.base, self.frame)
            path = Path(result["path"])
            self.assertEqual(result, dict(original, path=str(path)))
            self.assertEqual(self.frame, original)
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(self.source.read_bytes(), data)
        self.assertEqual(set(self.output.iterdir()), {
            self.output / f"wgc_preview_{i}.jpg" for i in range(8)})

    def test_replace_failure(self):
        with patch("play_runtime.frame_cache.os.replace", side_effect=PermissionError):
            self.assertEqual(debug_game_frame(self.base, self.frame), self.frame)
        self.assertFalse(list(self.output.iterdir()))

    def test_unrelated_paths(self):
        for path in (self.base / self.source.name, self.source.with_name("live_x_4.jpg")):
            path.write_bytes(b"other")
            frame = {"path": str(path)}
            self.assertEqual(debug_game_frame(self.base, frame), frame)
        self.assertFalse(self.output.exists())

    def test_linked_output(self):
        try:
            self.output.symlink_to(self.source.parent, target_is_directory=True)
        except OSError:
            self.skipTest("Directory symlinks unavailable")
        self.assertEqual(debug_game_frame(self.base, self.frame), self.frame)
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])
