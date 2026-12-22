import threading
import time
import unittest
from types import SimpleNamespace

from play_runtime.field_scan import FieldScan


class CapturePipelineTests(unittest.TestCase):
    def setUp(self):
        self.release = threading.Event()
        self.entered = threading.Event()
        self.detected = []
        self.sources = []
        self.ui = False

        def capture():
            n = len(self.sources) + 1
            shot = dict(ok=True, frameId=n)
            self.sources.append(shot)
            img = SimpleNamespace(shape=(1,), n=n)
            return shot, img, img, "UI" if self.ui else ""

        def detect(img, hsv):
            self.detected.append(img.n)
            if img.n == 2:
                self.entered.set()
                self.release.wait(3)
            return img.n

        self.scan = FieldScan(capture, detect, lambda a, b: ([], []), lambda: False)
        self.addCleanup(self.scan.close)
        self.addCleanup(self.release.set)
        self.assertEqual(self.scan.take()[0]["frameId"], 1)
        self.assertTrue(self.entered.wait(1))

    def test_latest_only(self):
        raw = self.scan.next_attack_frame(4, 1)[0]
        self.assertNotIn("_fresh_hp", raw)
        self.assertNotIn("scanTime", self.sources[0])
        self.release.set()
        with self.scan._cv:
            self.assertTrue(self.scan._cv.wait_for(
                lambda: self.scan._latest and self.scan._latest[1][0]["frameId"] >= 5, 1))
            shot = self.scan.take()[0]
        self.assertGreaterEqual(self.detected[2], 5)
        self.assertNotIn("_fresh_hp", raw)
        for key in ("captureMs", "analysisMs", "captureIntervalMs", "droppedFrames"):
            self.assertGreaterEqual(shot[key], 0)
        self.assertGreater(shot["droppedFrames"], 0)

    def test_ui_invalidates_inflight(self):
        self.ui = True
        pause = self.scan.take()
        self.assertEqual(pause[3], "UI")
        self.assertEqual(self.scan.attack_frame(1)[3], "UI")
        self.release.set()
        self.ui = False
        shot = self.scan.take()[0]
        self.assertGreater(shot["frameId"], 2)
        self.assertEqual(shot["motionCount"], 0)

    def test_expired_demand_discards_old_work(self):
        with self.scan._cv:
            self.scan._demand -= 2
            self.scan._cv.notify_all()
            self.assertTrue(self.scan._cv.wait_for(lambda: self.scan._captured is None, 1))
        self.release.set()
        shot = self.scan.take()[0]
        self.assertGreater(shot["frameId"], 2)
        self.assertEqual(shot["motionCount"], 0)

    def test_hover_during_capture(self):
        capture = self.scan.capture
        started = threading.Event()
        finish = threading.Event()
        self.addCleanup(finish.set)

        def delayed():
            frame = capture()
            started.set()
            finish.wait(2)
            return frame

        self.scan.capture = delayed
        self.assertTrue(started.wait(1))
        n = len(self.sources)
        after = time.monotonic()
        finish.set()
        shot = self.scan.next_attack_frame(n - 1, 1, after=after)[0]
        self.assertGreater(shot["frameId"], n)

    def test_shutdown(self):
        self.scan.close()
        self.release.set()
        for worker in (self.scan._thread, self.scan._analysis_thread):
            worker.join(.5)
            self.assertFalse(worker.is_alive())
        self.assertIsNone(self.scan.attack_frame(0))
        self.assertIsNone(self.scan._latest)
