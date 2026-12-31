import itertools
import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from play_runtime import game_frames as gf


class FakeCapture:
    def __init__(self, hwnd):
        self.hwnd = hwnd
        self.pending = queue.Queue()
        self.closed = threading.Event()

    def event(self, callback):
        setattr(self, callback.__name__, callback)
        return callback

    def start(self):
        self.thread = threading.current_thread()
        while not self.closed.is_set():
            frame, ack = self.pending.get()
            self.on_frame_arrived(frame, SimpleNamespace(stop=self.closed.set))
            ack.set()
        self.on_closed()

    def emit(self, stamp, pixels):
        ack = threading.Event()
        self.pending.put((SimpleNamespace(timespan=stamp, frame_buffer=pixels), ack))
        if not ack.wait(2):
            raise AssertionError("Missing callback")


class GameFramesTest(unittest.TestCase):
    def setUp(self):
        self.hwnd = 42
        self.rect = (-10, 20, 960, 480)
        self.instances = queue.Queue()
        self.pixels = np.full((480, 960, 4), (1, 2, 3, 255), np.uint8)

        def create(hwnd):
            capture = FakeCapture(hwnd)
            self.current = capture
            self.instances.put(capture)
            return capture

        mocks = patch.multiple(gf, _capture=create, _wake=lambda thread: None,
                               _rect=lambda hwnd: self.rect,
                               _cursor=lambda: (-2, 99), _bounds=lambda hwnd: (-5, 20, 950, 475))
        mocks.start()
        self.addCleanup(mocks.stop)
        self.frames = gf.GameFrames(lambda: self.hwnd, itertools.count(7).__next__).start()
        self.capture = self.instances.get(timeout=2)
        self.addCleanup(self.shutdown)

    def shutdown(self):
        self.hwnd = 0
        self.current.pending.put((None, threading.Event()))
        self.frames.close()
        self.assertFalse(self.frames._thread.is_alive())
        self.assertIsNone(self.frames.read(0)[1])

    def test_latest_owned_once_per_native_timestamp(self):
        self.frames.start()
        self.capture.emit(10, self.pixels)
        self.capture.emit(11, self.pixels)
        self.pixels.fill(0)
        self.capture.emit(11, self.pixels)
        shot, img = self.frames.read(0)
        self.assertTrue(shot["ok"])
        self.assertEqual((shot["frameId"], shot["captureCount"]), (8, 2))
        self.assertGreater(shot["captureFps"], 0)
        self.assertEqual(img[0, 0].tolist(), [1, 2, 3])
        self.assertEqual(shot["cursorX"], -2)
        self.assertIsNone(self.frames.read(0, after=shot["scanTime"])[1])
        self.assertEqual(self.frames.metrics()["captureCount"], 2)
        self.assertTrue(self.capture.thread.daemon)
        self.assertTrue(self.instances.empty())

    def test_preview_reuses_the_current_stream_and_never_changes_focus(self):
        from play_runtime import demo_recording as demo
        target = (self.hwnd, 5, 1.)
        with patch.object(demo, "_foreground_game", return_value=target), patch.object(
            demo, "_target", return_value=target
        ), patch.object(demo, "_client", return_value=self.rect):
            self.capture.emit(1, self.pixels)
            frame, rect, stamp = gf.current_client_frame()
            self.assertEqual(rect, self.rect)
            self.assertEqual(frame.shape, (480, 960, 3))
            self.assertLess(time.monotonic() - stamp, .5)
            self.assertTrue(self.instances.empty())
            self.assertIsNotNone(self.frames.read(0)[1])
            with patch.object(demo, "_target", return_value=None):
                with self.assertRaises(RuntimeError):
                    gf.current_client_frame()
        with patch.object(demo, "_foreground_game", return_value=None):
            with self.assertRaises(RuntimeError):
                gf.current_client_frame()
        time.sleep(.17)
        self.assertIsNone(self.frames.read(0)[1])

    def test_verified_border_and_unknown_size(self):
        self.capture.emit(1, self.pixels[:475, :950])
        shot, img = self.frames.read(0)
        self.assertEqual((shot["cropX"], shot["cropWidth"]), (-10, 960))
        self.assertEqual(img.shape, (480, 960, 3))
        self.assertFalse(img[:, :5].any())
        self.assertTrue(img[0, 5].all())
        self.assertFalse(img[-5:].any())
        self.capture.emit(2, self.pixels[:470])
        self.assertIsNone(self.frames.read(0)[1])
        self.assertEqual(self.frames.metrics()["captureCount"], 1)

    def test_retarget_on_same_thread_and_reject_minimized(self):
        old = self.capture
        old.emit(1, self.pixels)
        self.hwnd = 73
        self.assertIsNone(self.frames.read(0)[1])
        old.emit(2, self.pixels)
        self.capture = self.instances.get(timeout=2)
        self.capture.emit(3, self.pixels)
        self.assertIs(old.thread, self.capture.thread)
        self.assertEqual(self.frames.read(0)[0]["gameHwnd"], 73)
        self.rect = None
        self.assertIsNone(self.frames.read(0)[1])
