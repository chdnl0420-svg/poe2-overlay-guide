import unittest
from unittest.mock import Mock, patch

import numpy as np

from play_runtime import game_frames as gf
from play_runtime.field_scan import FieldScan


class WgcRecoveryTest(unittest.TestCase):
    @patch("play_runtime.field_scan.log_event")
    def test_dispatcher_failure_releases_native_before_worker(self, audit):
        error = ("InnerNativeWindowsCapture::start threw an exception: "
                 "Failed to create dispatcher queue controller")
        native = Mock()
        native.start.side_effect = RuntimeError(error)
        frames = gf.GameFrames(lambda: 42, lambda: 1)
        image = np.zeros((2, 2, 3), np.uint8)
        alive = []

        def worker():
            alive.append(frames._thread.is_alive())
            return dict(ok=True, frameId=2), image, image, ""

        scan = FieldScan(worker, lambda *_: [], lambda *_: ([], []),
                         lambda: False, native=lambda: frames, cache=Mock)
        with patch.object(gf, "_capture", return_value=native), patch.object(
                gf, "_rect", return_value=(0, 0, 2, 2)):
            try:
                shot, result, _, reason = scan.take()
            finally:
                scan.close()
        self.assertIs(result, image)
        self.assertEqual((shot["captureBackend"], reason), ("worker", ""))
        self.assertFalse(any(alive))
        native.start.assert_called_once()
        audit.assert_called_once_with("agent", "native_capture_fallback", reason=error)

    def test_no_foreground_is_transient(self):
        frames = gf.GameFrames(lambda: None, lambda: 1)
        shot, image = frames.read(0)
        self.assertFalse(shot.get("nativeFatal"))
        self.assertIsNone(image)
