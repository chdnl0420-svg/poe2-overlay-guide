from play_runtime.field_scan import FieldScan
import threading
import unittest

import numpy as np

class FieldScanTests(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        self.captured = []
        self.detected = []
        self.motions = []

        def capture():
            n = len(self.captured) + 1
            self.captured.append(n)
            img = np.full((4, 4, 3), n, dtype=np.uint8)
            return dict(ok=True, n=n), img, img, ""

        def detect(img, hsv):
            self.detected.append(int(img[0, 0, 0]))
            return (90, 50)

        def motion(before, img):
            self.motions.append((int(before[0, 0, 0]), int(img[0, 0, 0])))
            return [1, 2], np.zeros_like(img)

        self.scan = FieldScan(capture, detect, motion, self.stop.is_set)
        self.addCleanup(self.scan.close)

    def test_latest_and_detection(self):
        self.assertIsNone(self.scan._thread)
        first = self.scan.take()[0]
        self.assertEqual(first["motionCount"], 0)
        with self.scan._cv:
            self.assertTrue(self.scan._cv.wait_for(
                lambda: self.scan._latest is not None
                and self.scan._latest[1][0]["n"] >= first["n"] + 2,
                timeout=1,
            ))
            newest = self.scan._latest[1][0]["n"]
            shot = self.scan.take()[0]
            self.assertEqual(shot["n"], newest)
            self.assertIsNone(self.scan._latest)
        self.scan.close()
        self.assertEqual(self.detected, self.captured)
        self.assertEqual(shot["_fresh_hp"], (90, 50))
        self.assertEqual(shot["motionCount"], 2)
        self.assertEqual(shot["scanCount"], newest)
        self.assertGreater(shot["scanIntervalMs"], 0)
        self.assertFalse(any(isinstance(v, np.ndarray) for v in shot.values()))

    def test_invalid_resets_motion(self):
        capture = self.scan.capture
        invalid = (dict(ok=False), None, None, "LOADING_SAFE_PAUSE")
        calls = 0

        def alternate():
            nonlocal calls
            calls += 1
            return invalid if calls == 2 else capture()

        self.scan.capture = alternate
        self.scan.take()
        self.assertEqual(self.scan.take(), invalid)
        self.assertEqual(self.scan.take()[0]["motionCount"], 0)
        self.scan.close()
        self.assertEqual(self.detected, self.captured)
        self.assertNotIn((1, 2), self.motions)

    def test_stop_no_hang(self):
        self.scan.take()
        self.stop.set()
        self.scan._thread.join(0.5)
        self.assertFalse(self.scan._thread.is_alive())
        self.assertEqual(self.scan.take()[0], dict(ok=False, error="HTTP_ERROR"))
        self.scan.close()

    def test_close_wakes_consumer(self):
        self.scan.take()
        waiter = threading.Thread(target=self.scan.take, daemon=True)
        waiter.start()
        self.scan.close()
        waiter.join(0.5)
        self.assertFalse(waiter.is_alive())
        self.assertFalse(self.scan._thread.is_alive())


def test_one_probe():
    from types import SimpleNamespace
    from play_runtime.poe2_local_reflex_bot import MonsterTracker, counter_skill

    skills = SimpleNamespace(
        slots={"q": "Mark", "w": "Channel", "e": "Area", "r": "Primary"},
        ready={"q", "w", "e", "r"},
        role={"q": "mark", "w": "channel", "e": "area", "r": "primary"}.get,
        until={},
    )

    assert counter_skill(skills, 20.0) == "r"
    skills.until["Primary"] = 21.0
    assert counter_skill(skills, 20.0) == "e"
    skills.ready.remove("e")
    assert counter_skill(skills, 20.0) is None
    assert counter_skill(skills, 21.0) == "r"
    skills.ready.remove("r")
    assert counter_skill(skills, 21.0) is None

    tr = MonsterTracker()
    for x, now in zip((260, 264, 268), (20.0, 20.1, 20.2)):
        det = dict(x=250, y=180, w=24, h=42, aimX=x, aimY=201, kind="motion")
        out = tr.update([det], img_w=960, img_h=576, now=now)

    track_id = out[0]["trackId"]
    assert tr.record_motion_shot(track_id, 20.3) is True
    assert not tr.update([det], img_w=960, img_h=576, now=20.4)

    hp_det = dict(det, kind="hp_bar", barPixels=20)
    out = tr.update([hp_det], img_w=960, img_h=576, now=20.5)
    assert out[0]["kind"] == "hp_bar"


def test_hover_target(monkeypatch):
    from play_runtime import poe2_local_reflex_bot as b
    from types import SimpleNamespace

    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    shot = dict(
        cursorX=1060,
        cursorY=626,
        cropX=100,
        cropY=50,
        cropWidth=1920,
        cropHeight=1152,
    )
    zones = SimpleNamespace(forbidden=np.zeros((576, 960), dtype=np.uint8))
    mask = np.ones((12, 80), dtype=np.uint8)
    bar = ('rare', 75, mask, None)

    monkeypatch.setattr(b, '_is_in_hud_mask', lambda nx, ny: False)
    monkeypatch.setattr(b, 'attack_marker', lambda zones, pos: False)
    monkeypatch.setattr(b, 'ground_label_at', lambda frame, pos: False)
    monkeypatch.setattr(b, 'same_title', lambda bar, old: np.array_equal(bar[2], old))

    box, prev = b.hover_target(frame, shot, zones, bar, None, 10.0)
    assert box is None
    assert prev[:3] == (10.0, 480, 288)
    assert prev[3] is mask

    box, obs = b.hover_target(frame, shot, zones, bar, prev, 10.2)
    assert box == dict(
        kind='hover', x=472, y=278, w=16, h=20,
        aimX=480, aimY=288, trackId=-77, confirmed=True,
        misses=0, attackAllowed=True, state='ALIVE_CONFIRMED',
        hoverTitle=mask, hits=2,
    )
    assert obs[:3] == (10.2, 480, 288)

    moved = dict(shot, cursorX=1080)
    box, obs = b.hover_target(frame, moved, zones, bar, prev, 10.2)
    assert box is None
    assert obs[:3] == (10.2, 490, 288)

    box, obs = b.hover_target(frame, shot, zones, bar, prev, 10.7)
    assert box is None
    assert obs[:3] == (10.7, 480, 288)

    changed = ('rare', 75, np.zeros_like(mask), None)
    box, obs = b.hover_target(frame, shot, zones, changed, prev, 10.2)
    assert box is None
    assert obs[3] is changed[2]

    with monkeypatch.context() as m:
        m.setattr(b, '_is_in_hud_mask', lambda nx, ny: True)
        assert b.hover_target(frame, shot, zones, bar, prev, 10.2) == (None, None)

    with monkeypatch.context() as m:
        m.setattr(b, 'attack_marker', lambda zones, pos: True)
        assert b.hover_target(frame, shot, zones, bar, prev, 10.2) == (None, None)

    with monkeypatch.context() as m:
        m.setattr(b, 'ground_label_at', lambda frame, pos: True)
        assert b.hover_target(frame, shot, zones, bar, prev, 10.2) == (None, None)

    zones.forbidden[288, 480] = 1
    assert b.hover_target(frame, shot, zones, bar, prev, 10.2) == (None, None)
    zones.forbidden[288, 480] = 0

    for invalid_bar in (None, ('rare', 0, mask, None), ('unique', 75, mask, None)):
        assert b.hover_target(frame, shot, zones, invalid_bar, prev, 10.2) == (None, None)

    for key in shot:
        incomplete = shot.copy()
        del incomplete[key]
        assert b.hover_target(frame, incomplete, zones, bar, prev, 10.2) == (None, None)
