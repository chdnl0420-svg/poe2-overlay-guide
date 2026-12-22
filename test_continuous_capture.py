import threading
import time
import unittest

import numpy as np

from play_runtime.field_scan import FieldScan


class ContinuousCaptureTests(unittest.TestCase):
    def test_native_preview_timing_and_cleanup(self):
        closed = []
        origin = time.monotonic()
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        published = []

        class Frames:
            def start(self):
                pass

            def read(self, timeout=.3, after=None):
                time.sleep(.005)
                return dict(ok=True, frameId=7, captureStart=origin - .01,
                            scanTime=origin, capturedAt=123, captureCount=10,
                            captureFps=59, captureMs=10, captureIntervalMs=17), image

            def close(self):
                closed.append("frames")

        class Cache:
            def start(self):
                pass

            def publish(self, shot, img):
                published.append(threading.current_thread().name)
                shot["path"] = "preview.jpg"
                return True

            def close(self):
                closed.append("cache")

        scan = FieldScan(lambda: self.fail("worker used"), lambda *_: [],
                         lambda *_: ([], []), lambda: False,
                         native=Frames, cache=Cache,
                         validate=lambda shot, img: (shot, img, img, ""))
        try:
            shot = scan.take()[0]
            self.assertEqual(shot["path"], "preview.jpg")
            self.assertEqual(shot["scanTime"], origin)
            self.assertEqual(shot["capturedAt"], 123)
            self.assertEqual(shot["captureFps"], 59)
            self.assertIsNone(scan.next_attack_frame(6, timeout=.025, after=origin))
            self.assertEqual(published, ["field-scan"])
        finally:
            scan.close()
        self.assertCountEqual(closed, ["frames", "cache"])

    def test_failed_read_invalidates_attack_without_worker_retry(self):
        release = threading.Event()
        calls = []
        image = np.zeros((4, 4, 3), dtype=np.uint8)

        class Frames:
            def start(self):
                pass

            def read(self, timeout=.3, after=None):
                if after is None:
                    now = time.monotonic()
                    return dict(ok=True, frameId=9, captureStart=now, scanTime=now,
                                capturedAt=time.time(), captureCount=1), image
                release.wait(1)
                return dict(ok=False, error="NO_FRESH_FRAME"), None

            def close(self):
                calls.append("closed")

        class Cache:
            def start(self):
                pass

            def publish(self, shot, img):
                shot["path"] = "sample.jpg"
                return True

            def close(self):
                pass

        from unittest.mock import patch
        with patch("play_runtime.field_scan.log_event"):
            scan = FieldScan(lambda: calls.append("worker"), lambda *_: [],
                             lambda *_: ([], []), lambda: False,
                             native=Frames, cache=Cache,
                             validate=lambda shot, img: (shot, img, img, ""))
            try:
                self.assertEqual(scan.take()[0]["frameId"], 9)
                release.set()
                self.assertEqual(scan.take()[0]["error"], "NO_FRESH_FRAME")
                self.assertIsNone(scan.attack_frame(0))
            finally:
                release.set()
                scan.close()
        self.assertEqual(calls, ["closed"])
